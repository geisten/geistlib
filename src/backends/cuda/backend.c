/*
 * src/backends/cuda/backend.c — the CUDA backend: driver loader, device and
 * context, buffers, and the kernels it has so far.
 *
 * Layer: BACKEND (cuda).
 *
 * Status: skeleton. Buffers and prims->add run on the GPU; every other
 * primitive answers GEIST_E_UNSUPPORTED, there is no weight resolver and
 * no fused table, so no model loads on it yet. The plan (later phases) is
 * the Vulkan backend's shape: primitives, a linear_t over the quantized
 * dtypes, the fused table, then the MoE expert split.
 *
 * Runtime: libcuda is dlopen'd at create (cu_internal.h); kernels are PTX
 * built by the pinned nvcc and committed (kernels/<name>_ptx.h, `make
 * cuda-kernels`), JIT-compiled by the driver when the module loads.
 *
 * Buffers follow the Vulkan backend's placement: host-visible by default
 * (pinned host memory mapped into the device, so buffer_map holds for the
 * arch's host reads), VRAM for GEIST_MEMORY_DEVICE and KV_CACHE-role
 * buffers. Every launch synchronizes the context before it returns.
 * ponytail: one sync per op; streams and CUDA graphs come with the fused
 * table, when ops are batched per token.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "cu_internal.h"

#include "backend_tables.h"
#include "checked.h"
#include "tensor_view.h"

#include "kernels/ew_ptx.h"

#include <geist_util.h> /* struct geist_backend_memory */

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

constexpr CUresult     CU_ERROR_OUT_OF_MEMORY = 2;
constexpr unsigned int CU_BLOCK               = 256;
constexpr unsigned int CU_MAX_GRID            = 1u << 16u; /* grid-stride beyond */

/* A driver call's result as a geist status, with the driver's message in
 * the error slot. */
[[nodiscard]] static enum geist_status
cu_call(struct geist_backend *be, const struct cu_state *st, CUresult r, const char *what) {
    if (r == CU_SUCCESS) {
        return GEIST_OK;
    }
    const char *msg = nullptr;
    if (st->fn.GetErrorString == nullptr || st->fn.GetErrorString(r, &msg) != CU_SUCCESS ||
        msg == nullptr) {
        msg = "unknown error";
    }
    const enum geist_status s = r == CU_ERROR_OUT_OF_MEMORY ? GEIST_E_OOM : GEIST_E_BACKEND;
    geist_backend_set_error(be, s, "cuda: %s failed: %s (%d)", what, msg, r);
    return s;
}

/* The context is current per thread; the engine calls in from several. */
[[nodiscard]] static enum geist_status cu_enter(struct cu_state *st) {
    return cu_call(st->backend, st, st->fn.CtxSetCurrent(st->ctx), "cuCtxSetCurrent");
}

/* ---- Lifecycle ---------------------------------------------------------- */

[[nodiscard]] static enum geist_status cu_load(struct geist_backend *be, struct cu_state *st) {
    static const char *const sonames[] = {"libcuda.so.1", "libcuda.so", nullptr};
    for (size_t i = 0; sonames[i] != nullptr && st->lib == nullptr; ++i) {
        st->lib = dlopen(sonames[i], RTLD_NOW | RTLD_LOCAL);
    }
    if (st->lib == nullptr) {
        const char *why = dlerror();
        geist_backend_set_error(
                be, GEIST_E_UNSUPPORTED, "cuda: no libcuda (%s)", why != nullptr ? why : "?");
        return GEIST_E_UNSUPPORTED;
    }
    /* object -> function pointer through a union: -Wpedantic-clean */
#define CU_LOAD(field, sym)                                                                    \
    {                                                                                          \
        union {                                                                                \
            void                *obj;                                                          \
            typeof(st->fn.field) fn;                                                           \
        } u = {.obj = dlsym(st->lib, (sym))};                                                  \
        if (u.obj == nullptr) {                                                                \
            geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "cuda: libcuda lacks %s", (sym)); \
            return GEIST_E_UNSUPPORTED;                                                        \
        }                                                                                      \
        st->fn.field = u.fn;                                                                   \
    }
    CU_FNS(CU_LOAD)
#undef CU_LOAD
    return GEIST_OK;
}

static void cu_destroy_state(struct geist_backend *be, struct cu_state *st) {
    if (st->ctx_retained) {
        if (st->ew_mod != nullptr && st->fn.CtxSetCurrent(st->ctx) == CU_SUCCESS) {
            (void) st->fn.ModuleUnload(st->ew_mod);
        }
        (void) st->fn.PrimaryCtxRelease(st->dev);
    }
    if (st->lib != nullptr) {
        dlclose(st->lib);
    }
    geist_backend_free(be, st);
}

/* Device 0 and its primary context, then the kernels. A missing driver or
 * device is GEIST_E_UNSUPPORTED (the backend is not there); a failure after
 * that is the backend's. */
[[nodiscard]] static enum geist_status cu_open_device(struct geist_backend *be,
                                                      struct cu_state      *st) {
    if (st->fn.Init(0) != CU_SUCCESS) {
        geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "cuda: cuInit failed (no usable driver)");
        return GEIST_E_UNSUPPORTED;
    }
    int count = 0;
    if (st->fn.DeviceGetCount(&count) != CU_SUCCESS || count < 1) {
        geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "cuda: no CUDA device");
        return GEIST_E_UNSUPPORTED;
    }
    enum geist_status s = cu_call(be, st, st->fn.DeviceGet(&st->dev, 0), "cuDeviceGet");
    if (s == GEIST_OK) {
        s = cu_call(be, st, st->fn.PrimaryCtxRetain(&st->ctx, st->dev), "cuDevicePrimaryCtxRetain");
        st->ctx_retained = s == GEIST_OK;
    }
    if (s == GEIST_OK) {
        s = cu_enter(st);
    }
    if (s == GEIST_OK) {
        s = cu_call(be,
                    st,
                    st->fn.DeviceGetName(st->name, (int) sizeof st->name, st->dev),
                    "cuDeviceGetName");
    }
    if (s == GEIST_OK) {
        s = cu_call(be,
                    st,
                    st->fn.DeviceGetAttribute(&st->cc_major, CU_ATTR_COMPUTE_MAJOR, st->dev),
                    "cuDeviceGetAttribute");
    }
    if (s == GEIST_OK) {
        s = cu_call(be,
                    st,
                    st->fn.DeviceGetAttribute(&st->cc_minor, CU_ATTR_COMPUTE_MINOR, st->dev),
                    "cuDeviceGetAttribute");
    }
    if (s == GEIST_OK) {
        s = cu_call(be, st, st->fn.ModuleLoadData(&st->ew_mod, ew_ptx), "cuModuleLoadData(ew)");
    }
    if (s == GEIST_OK) {
        s = cu_call(be,
                    st,
                    st->fn.ModuleGetFunction(&st->k_add_f32, st->ew_mod, "geist_add_f32"),
                    "cuModuleGetFunction(geist_add_f32)");
    }
    return s;
}

[[nodiscard]] static enum geist_status cu_create(struct geist_backend            *be,
                                                 const struct geist_backend_opts *opts) {
    (void) opts;
    struct cu_state *st = geist_backend_alloc(be, sizeof(*st), alignof(struct cu_state));
    if (st == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "cuda: failed to allocate state");
        return GEIST_E_OOM;
    }
    *st                 = (struct cu_state) {.backend = be};
    enum geist_status s = cu_load(be, st);
    if (s == GEIST_OK) {
        s = cu_open_device(be, st);
    }
    if (s != GEIST_OK) {
        cu_destroy_state(be, st);
        return s;
    }
    be->state = st;
    return GEIST_OK;
}

static void cu_destroy(struct geist_backend *be) {
    if (be->state != nullptr) {
        cu_destroy_state(be, be->state);
        be->state = nullptr;
    }
}

[[nodiscard]] static enum geist_status cu_memory_info(const struct geist_backend  *be,
                                                      struct geist_backend_memory *out) {
    struct cu_state *st = be->state;
    *out                = (struct geist_backend_memory) {0};
    if (st == nullptr) {
        return GEIST_E_INVALID_STATE;
    }
    size_t            free_b = 0, total_b = 0;
    enum geist_status s = cu_enter(st);
    if (s == GEIST_OK) {
        s = cu_call(st->backend, st, st->fn.MemGetInfo(&free_b, &total_b), "cuMemGetInfo");
    }
    if (s == GEIST_OK) {
        *out = (struct geist_backend_memory) {.total_bytes    = total_b,
                                              .free_bytes     = free_b,
                                              .device_wide    = true,
                                              .unified_memory = false};
    }
    return s;
}

/* ---- Buffers ------------------------------------------------------------ */

[[nodiscard]] static enum geist_status cu_buffer_create(struct geist_backend  *be,
                                                        size_t                 bytes,
                                                        enum geist_buffer_role role,
                                                        unsigned int           memory_flags,
                                                        struct geist_buffer  **out) {
    struct cu_state *st = be->state;
    if (bytes == 0 || out == nullptr) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "cuda: bad buffer_create args");
        return GEIST_E_INVALID_ARG;
    }
    *out = nullptr;
    /* As vulkan: the arch maps most buffers (rope tables, scratch, logits),
     * so host-visible unless the caller asks for VRAM; KV caches are read
     * whole every decode step and live in VRAM. */
    const bool           host_req = (memory_flags & (GEIST_MEMORY_HOST | GEIST_MEMORY_HOST_VISIBLE |
                                                     GEIST_MEMORY_MAPPED)) != 0;
    const bool           device   = !host_req && ((memory_flags & GEIST_MEMORY_DEVICE) != 0 ||
                                                  role == GEIST_BUFFER_KV_CACHE);
    struct geist_buffer *buf = geist_backend_alloc(be, sizeof(*buf), alignof(struct geist_buffer));
    if (buf == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "cuda: buffer handle alloc failed");
        return GEIST_E_OOM;
    }
    *buf                = (struct geist_buffer) {.owner        = st,
                                                 .kind         = device ? CU_BUF_DEVICE : CU_BUF_HOST,
                                                 .bytes        = bytes,
                                                 .role         = role,
                                                 .memory_flags = memory_flags};
    enum geist_status s = cu_enter(st);
    if (s == GEIST_OK && device) {
        s = cu_call(be, st, st->fn.MemAlloc(&buf->dev, bytes), "cuMemAlloc");
    } else if (s == GEIST_OK) {
        s = cu_call(be,
                    st,
                    st->fn.MemHostAlloc(&buf->host, bytes, CU_MEMHOSTALLOC_DEVICEMAP),
                    "cuMemHostAlloc");
        if (s == GEIST_OK) {
            s = cu_call(be,
                        st,
                        st->fn.MemHostGetDevicePointer(&buf->dev, buf->host, 0),
                        "cuMemHostGetDevicePointer");
            if (s != GEIST_OK) {
                (void) st->fn.MemFreeHost(buf->host);
            }
        }
    }
    if (s != GEIST_OK) {
        geist_backend_free(be, buf);
        return s;
    }
    *out = buf;
    return GEIST_OK;
}

static void cu_buffer_destroy(struct geist_backend *be, struct geist_buffer *buf) {
    if (buf == nullptr) {
        return;
    }
    struct cu_state *st = buf->owner;
    if (!buf->view && st->fn.CtxSetCurrent(st->ctx) == CU_SUCCESS) {
        switch (buf->kind) {
        case CU_BUF_DEVICE:
            (void) st->fn.MemFree(buf->dev);
            break;
        case CU_BUF_HOST:
            (void) st->fn.MemFreeHost(buf->host);
            break;
        case CU_BUF_ALIAS:
            break; /* the caller owns the bytes */
        }
    }
    geist_backend_free(be, buf);
}

/* Host-only for now: no device address, so a kernel refuses it. Weights
 * reach the GPU through resolve_weight copies (a later phase). */
[[nodiscard]] static enum geist_status cu_buffer_create_aliased(struct geist_backend  *be,
                                                                void                  *host_ptr,
                                                                size_t                 n_bytes,
                                                                enum geist_buffer_role role,
                                                                struct geist_buffer  **out) {
    if (host_ptr == nullptr || out == nullptr) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "cuda: bad buffer_create_aliased args");
        return GEIST_E_INVALID_ARG;
    }
    struct geist_buffer *buf = geist_backend_alloc(be, sizeof(*buf), alignof(struct geist_buffer));
    if (buf == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "cuda: buffer handle alloc failed");
        return GEIST_E_OOM;
    }
    *buf = (struct geist_buffer) {.owner        = be->state,
                                  .kind         = CU_BUF_ALIAS,
                                  .host         = host_ptr,
                                  .bytes        = n_bytes,
                                  .role         = role,
                                  .memory_flags = GEIST_MEMORY_ALIASED};
    *out = buf;
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status cu_buffer_create_view(struct geist_backend  *be,
                                                             struct geist_buffer   *parent,
                                                             size_t                 offset,
                                                             size_t                 n_bytes,
                                                             enum geist_buffer_role role,
                                                             struct geist_buffer  **out) {
    if (parent == nullptr || out == nullptr || n_bytes == 0 || offset > parent->bytes ||
        n_bytes > parent->bytes - offset) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "cuda: view leaves its parent");
        return GEIST_E_INVALID_ARG;
    }
    struct geist_buffer *buf = geist_backend_alloc(be, sizeof(*buf), alignof(struct geist_buffer));
    if (buf == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "cuda: buffer handle alloc failed");
        return GEIST_E_OOM;
    }
    *buf = (struct geist_buffer) {
            .owner        = parent->owner,
            .kind         = parent->kind,
            .view         = true,
            .dev          = parent->dev != 0 ? parent->dev + offset : 0,
            .host         = parent->host != nullptr ? (uint8_t *) parent->host + offset : nullptr,
            .bytes        = n_bytes,
            .role         = role,
            .memory_flags = parent->memory_flags};
    *out = buf;
    return GEIST_OK;
}

/* Host-visible buffers are written in place: no kernel is in flight when a
 * call returns (each launch syncs). */
[[nodiscard]] static enum geist_status
cu_buffer_upload(struct geist_buffer *buf, size_t n_bytes, const uint8_t src[static n_bytes]) {
    struct cu_state *st = buf->owner;
    if (n_bytes > buf->bytes) {
        geist_backend_set_error(st->backend, GEIST_E_INVALID_ARG, "cuda: upload past the buffer");
        return GEIST_E_INVALID_ARG;
    }
    if (buf->host != nullptr) {
        memcpy(buf->host, src, n_bytes);
        return GEIST_OK;
    }
    enum geist_status s = cu_enter(st);
    return s != GEIST_OK ? s
                         : cu_call(st->backend,
                                   st,
                                   st->fn.MemcpyHtoD(buf->dev, src, n_bytes),
                                   "cuMemcpyHtoD");
}

[[nodiscard]] static enum geist_status
cu_buffer_download(size_t n_bytes, uint8_t dst[static n_bytes], const struct geist_buffer *buf) {
    struct cu_state *st = buf->owner;
    if (n_bytes > buf->bytes) {
        geist_backend_set_error(st->backend, GEIST_E_INVALID_ARG, "cuda: download past the buffer");
        return GEIST_E_INVALID_ARG;
    }
    if (buf->host != nullptr) {
        memcpy(dst, buf->host, n_bytes);
        return GEIST_OK;
    }
    enum geist_status s = cu_enter(st);
    return s != GEIST_OK ? s
                         : cu_call(st->backend,
                                   st,
                                   st->fn.MemcpyDtoH(dst, buf->dev, n_bytes),
                                   "cuMemcpyDtoH");
}

[[nodiscard]] static enum geist_status cu_buffer_copy(struct geist_buffer       *dst,
                                                      size_t                     dst_offset,
                                                      const struct geist_buffer *src,
                                                      size_t                     src_offset,
                                                      size_t                     n_bytes) {
    struct cu_state *st = dst->owner;
    if (dst_offset > dst->bytes || n_bytes > dst->bytes - dst_offset || src_offset > src->bytes ||
        n_bytes > src->bytes - src_offset) {
        geist_backend_set_error(st->backend, GEIST_E_INVALID_ARG, "cuda: copy leaves a buffer");
        return GEIST_E_INVALID_ARG;
    }
    if (n_bytes == 0) {
        return GEIST_OK;
    }
    if (dst->dev == 0 && src->dev == 0) { /* both aliased host memory */
        memmove((uint8_t *) dst->host + dst_offset,
                (const uint8_t *) src->host + src_offset,
                n_bytes);
        return GEIST_OK;
    }
    enum geist_status s = cu_enter(st);
    if (s != GEIST_OK) {
        return s;
    }
    if (src->dev == 0) {
        return cu_call(st->backend,
                       st,
                       st->fn.MemcpyHtoD(dst->dev + dst_offset,
                                         (const uint8_t *) src->host + src_offset,
                                         n_bytes),
                       "cuMemcpyHtoD");
    }
    if (dst->dev == 0) {
        return cu_call(st->backend,
                       st,
                       st->fn.MemcpyDtoH(
                               (uint8_t *) dst->host + dst_offset, src->dev + src_offset, n_bytes),
                       "cuMemcpyDtoH");
    }
    return cu_call(st->backend,
                   st,
                   st->fn.MemcpyDtoD(dst->dev + dst_offset, src->dev + src_offset, n_bytes),
                   "cuMemcpyDtoD");
}

/* VRAM has no host address (vtbl contract: nullptr, the caller falls back). */
static void *cu_buffer_map(struct geist_buffer *buf) {
    return buf->host;
}

static void cu_buffer_unmap(struct geist_buffer *buf) {
    (void) buf;
}

/* ---- Primitives --------------------------------------------------------- */

/* The device address of a contiguous F32 DENSE tensor and its element
 * count, or 0 when the view is malformed, runs past its buffer or lives in
 * host-only (aliased) memory. */
[[nodiscard]] static CUdeviceptr cu_f32(const struct geist_tensor *t, size_t *out_n) {
    size_t n = 0, bytes = 0, end = 0;
    if (t == nullptr || t->buffer == nullptr || t->buffer->dev == 0 ||
        t->dtype != GEIST_DTYPE_F32 || t->layout != GEIST_LAYOUT_DENSE ||
        geist_tensor_elems(t, &n) || ckd_mul(&bytes, n, sizeof(float)) ||
        ckd_add(&end, t->offset, bytes) || end > t->buffer->bytes ||
        t->offset % sizeof(float) != 0) {
        return 0;
    }
    *out_n = n;
    return t->buffer->dev + t->offset;
}

/* Launch a 1-D grid-stride kernel over n elements and wait for it. */
[[nodiscard]] static enum geist_status cu_launch_1d(
        struct cu_state *st, CUfunction fn, size_t n, void *params[static 1], const char *what) {
    const size_t       blocks = (n + CU_BLOCK - 1) / CU_BLOCK;
    const unsigned int grid   = blocks < CU_MAX_GRID ? (unsigned int) blocks : CU_MAX_GRID;
    enum geist_status  s      = cu_enter(st);
    if (s == GEIST_OK) {
        s = cu_call(
                st->backend,
                st,
                st->fn.LaunchKernel(fn, grid, 1, 1, CU_BLOCK, 1, 1, 0, nullptr, params, nullptr),
                what);
    }
    if (s == GEIST_OK) {
        s = cu_call(st->backend, st, st->fn.CtxSynchronize(), what);
    }
    return s;
}

[[nodiscard]] static enum geist_status cu_add(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    size_t      na = 0, nb = 0, ny = 0;
    CUdeviceptr pa = cu_f32(a, &na), pb = cu_f32(b, &nb), py = cu_f32(y, &ny);
    if (pa == 0 || pb == 0 || py == 0 || na != nb || na != ny) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "cuda: add: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    unsigned long long n        = na;
    void              *params[] = {&pa, &pb, &py, &n};
    struct cu_state   *st       = be->state;
    return cu_launch_1d(st, st->k_add_f32, na, params, "add");
}

[[nodiscard]] static enum geist_status cu_unimplemented(struct geist_backend *be, const char *op) {
    geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "cuda: %s not implemented yet", op);
    return GEIST_E_UNSUPPORTED;
}

[[nodiscard]] static enum geist_status cu_rmsnorm(struct geist_backend      *be,
                                                  const struct geist_tensor *x,
                                                  const struct geist_tensor *w,
                                                  float                      eps,
                                                  struct geist_tensor       *y) {
    (void) x, (void) w, (void) eps, (void) y;
    return cu_unimplemented(be, "rmsnorm");
}

[[nodiscard]] static enum geist_status cu_mul(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    (void) a, (void) b, (void) y;
    return cu_unimplemented(be, "mul");
}

[[nodiscard]] static enum geist_status
cu_gelu_tanh(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    (void) x, (void) y;
    return cu_unimplemented(be, "gelu_tanh");
}

[[nodiscard]] static enum geist_status
cu_silu(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    (void) x, (void) y;
    return cu_unimplemented(be, "silu");
}

[[nodiscard]] static enum geist_status cu_rope_apply(struct geist_backend      *be,
                                                     struct geist_tensor       *x,
                                                     const struct geist_tensor *cos,
                                                     const struct geist_tensor *sin) {
    (void) x, (void) cos, (void) sin;
    return cu_unimplemented(be, "rope_apply");
}

[[nodiscard]] static enum geist_status cu_attention(struct geist_backend      *be,
                                                    const struct geist_tensor *q,
                                                    const struct geist_tensor *k,
                                                    const struct geist_tensor *v,
                                                    size_t                     q_offset,
                                                    size_t                     sliding_window,
                                                    struct geist_tensor       *out) {
    (void) q, (void) k, (void) v, (void) q_offset, (void) sliding_window, (void) out;
    return cu_unimplemented(be, "attention");
}

/* ---- Tables ------------------------------------------------------------- */

static const struct geist_backend_vtbl cu_vtbl =
        GEIST_BACKEND_VTBL(cu_destroy,
                           cu_buffer_create,
                           cu_buffer_destroy,
                           cu_buffer_create_aliased,
                           cu_buffer_upload,
                           cu_buffer_download,
                           cu_buffer_map,
                           cu_buffer_unmap,
                           .create             = cu_create,
                           .buffer_create_view = cu_buffer_create_view,
                           .buffer_copy        = cu_buffer_copy);

static const struct geist_backend_primitives cu_prims = GEIST_BACKEND_PRIMS(
        cu_rmsnorm, cu_add, cu_mul, cu_gelu_tanh, cu_silu, cu_rope_apply, cu_attention);

/* Caps all off: no fused table, no device weight copies, no KV f16 path
 * yet. The phases that add those turn their bits on. */
const struct geist_backend_descriptor geist_backend_cuda =
        GEIST_BACKEND_DESCRIPTOR("cuda", cu_vtbl, cu_prims, .memory_info = cu_memory_info);
