/*
 * src/backends/cuda/backend.c — the CUDA backend: driver loader, device and
 * context, buffers, primitives, the weight resolver and linear_t.
 *
 * Layer: BACKEND (cuda).
 *
 * Status: dense decode (#625 phase 2). Every primitive runs on the GPU;
 * resolve_weight copies F32 / F16 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K /
 * Q6_K matrices to VRAM and fused->linear_t runs them there; argmax runs
 * on the device. KV caches (FP32) and, where the arch allows it (#488),
 * the scratch pool are VRAM. No fused FFN/attention ops, no F16 KV, no
 * MoE route yet: the arch decomposes into the primitives.
 *
 * Runtime: libcuda is dlopen'd at create (cu_internal.h); kernels are PTX
 * built by the pinned nvcc and committed (kernels/<name>_ptx.h, `make
 * cuda-kernels`), JIT-compiled by the driver when the module loads.
 *
 * Buffers follow the Vulkan backend's placement: host-visible by default
 * (pinned host memory mapped into the device, so buffer_map holds for the
 * arch's host reads), VRAM for GEIST_MEMORY_DEVICE and KV_CACHE-role
 * buffers. An aliased buffer inside a pinned allocation (scratch pool
 * slots, weight arena tensors) gets its device address; one elsewhere
 * (the GGUF mmap) is host-only and kernels refuse it.
 * Launches go out on the legacy stream without waiting; the CPU waits
 * (cu_sync) only before it touches memory a kernel may use: buffer_map, a
 * host-only copy. GEIST_CUDA_SYNC=1 waits after every launch.
 * ponytail: one stream, no CUDA graphs; graphs for the decode step when
 * launch cost dominates.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "cu_internal.h"

#include "backend_tables.h"
#include "checked.h"
#include "tensor_view.h"

#include "env.h"
#include "quant.h"

#include "kernels/ew_ptx.h"
#include "kernels/linear_ptx.h"
#include "kernels/ops_ptx.h"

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
    if (st->ctx_retained && st->fn.CtxSetCurrent(st->ctx) == CU_SUCCESS) {
        for (size_t i = 0; i < st->n_weights; i++) {
            (void) st->fn.MemFree(st->weights[i].dev);
        }
        if (st->q8 != 0) {
            (void) st->fn.MemFree(st->q8);
        }
        if (st->stage != 0) {
            (void) st->fn.MemFree(st->stage);
        }
        if (st->argmax_out != 0) {
            (void) st->fn.MemFree(st->argmax_out);
        }
        CUmodule mods[] = {st->ew_mod, st->ops_mod, st->lin_mod};
        for (size_t i = 0; i < sizeof mods / sizeof mods[0]; i++) {
            if (mods[i] != nullptr) {
                (void) st->fn.ModuleUnload(mods[i]);
            }
        }
    }
    if (st->ctx_retained) {
        (void) st->fn.PrimaryCtxRelease(st->dev);
    }
    if (st->lib != nullptr) {
        dlclose(st->lib);
    }
    geist_backend_free(be, st->weights);
    geist_backend_free(be, st->pinned);
    geist_backend_free(be, st);
}

/* Loads one kernels/<what>.cu module. An empty PTX string is a header that
 * still holds the placeholder (no `make cuda-kernels` since its .cu
 * changed): refused by name instead of by the driver's "invalid image". */
[[nodiscard]] static enum geist_status cu_module(struct geist_backend *be,
                                                 struct cu_state      *st,
                                                 const char           *ptx,
                                                 const char           *what,
                                                 CUmodule             *out) {
    if (ptx[0] == '\0') {
        geist_backend_set_error(be,
                                GEIST_E_BACKEND,
                                "cuda: kernels/%s_ptx.h is a placeholder; run `make cuda-kernels`",
                                what);
        return GEIST_E_BACKEND;
    }
    return cu_call(be, st, st->fn.ModuleLoadData(out, ptx), "cuModuleLoadData");
}

/* The modules and every kernel the backend launches. */
/* ops.cu fa_body's dynamic shared memory: FA_Q + FA_K rows of D + 4. */
static size_t cu_fa_shared(size_t d) {
    return (64 + 32) * (d + 4) * sizeof(float);
}

[[nodiscard]] static enum geist_status cu_load_kernels(struct geist_backend *be,
                                                       struct cu_state      *st) {
    enum geist_status s = cu_module(be, st, ew_ptx, "ew", &st->ew_mod);
    if (s == GEIST_OK) {
        s = cu_module(be, st, ops_ptx, "ops", &st->ops_mod);
    }
    if (s == GEIST_OK) {
        s = cu_module(be, st, linear_ptx, "linear", &st->lin_mod);
    }
    const struct {
        CUfunction *fn;
        CUmodule    mod;
        const char *name;
    } k[] = {
            {&st->k_add_f32, st->ew_mod, "geist_add_f32"},
            {&st->k_mul_f32, st->ops_mod, "geist_mul_f32"},
            {&st->k_scale_f32, st->ops_mod, "geist_scale_f32"},
            {&st->k_add_bias_f32, st->ops_mod, "geist_add_bias_f32"},
            {&st->k_silu_f32, st->ops_mod, "geist_silu_f32"},
            {&st->k_silu_mul_f32, st->ops_mod, "geist_silu_mul_f32"},
            {&st->k_gelu_tanh_f32, st->ops_mod, "geist_gelu_tanh_f32"},
            {&st->k_rmsnorm_f32, st->ops_mod, "geist_rmsnorm_f32"},
            {&st->k_rope_f32, st->ops_mod, "geist_rope_f32"},
            {&st->k_attention, st->ops_mod, "geist_attention"},
            {&st->k_attn_combine, st->ops_mod, "geist_attention_combine"},
            {&st->k_rmsnorm_rows, st->ops_mod, "geist_rmsnorm_rows_f32"},
            {&st->k_attn_fa64, st->ops_mod, "geist_attention_fa64"},
            {&st->k_attn_fa128, st->ops_mod, "geist_attention_fa128"},
            {&st->k_argmax_f32, st->ops_mod, "geist_argmax_f32"},
            {&st->k_linear[CU_W_F32], st->lin_mod, "geist_linear_f32"},
            {&st->k_gemm[CU_W_F32], st->lin_mod, "geist_gemm_f32"},
            {&st->k_gemm2[CU_W_F32], st->lin_mod, "geist_gemm2_f32"},
            {&st->k_linear[CU_W_F16], st->lin_mod, "geist_linear_f16"},
            {&st->k_gemm[CU_W_F16], st->lin_mod, "geist_gemm_f16"},
            {&st->k_gemm2[CU_W_F16], st->lin_mod, "geist_gemm2_f16"},
            {&st->k_linear[CU_W_Q8_0], st->lin_mod, "geist_linear_q8_0"},
            {&st->k_gemm[CU_W_Q8_0], st->lin_mod, "geist_gemm_q8_0"},
            {&st->k_gemm2[CU_W_Q8_0], st->lin_mod, "geist_gemm2_q8_0"},
            {&st->k_linear[CU_W_Q4_0], st->lin_mod, "geist_linear_q4_0"},
            {&st->k_gemm[CU_W_Q4_0], st->lin_mod, "geist_gemm_q4_0"},
            {&st->k_gemm2[CU_W_Q4_0], st->lin_mod, "geist_gemm2_q4_0"},
            {&st->k_linear[CU_W_Q5_0], st->lin_mod, "geist_linear_q5_0"},
            {&st->k_gemm[CU_W_Q5_0], st->lin_mod, "geist_gemm_q5_0"},
            {&st->k_gemm2[CU_W_Q5_0], st->lin_mod, "geist_gemm2_q5_0"},
            {&st->k_linear[CU_W_Q4_K], st->lin_mod, "geist_linear_q4_K"},
            {&st->k_gemm[CU_W_Q4_K], st->lin_mod, "geist_gemm_q4_K"},
            {&st->k_gemm2[CU_W_Q4_K], st->lin_mod, "geist_gemm2_q4_K"},
            {&st->k_linear[CU_W_Q5_K], st->lin_mod, "geist_linear_q5_K"},
            {&st->k_gemm[CU_W_Q5_K], st->lin_mod, "geist_gemm_q5_K"},
            {&st->k_gemm2[CU_W_Q5_K], st->lin_mod, "geist_gemm2_q5_K"},
            {&st->k_linear[CU_W_Q6_K], st->lin_mod, "geist_linear_q6_K"},
            {&st->k_gemm[CU_W_Q6_K], st->lin_mod, "geist_gemm_q6_K"},
            {&st->k_gemm2[CU_W_Q6_K], st->lin_mod, "geist_gemm2_q6_K"},
            {&st->k_quant_q8, st->lin_mod, "geist_quant_q8"},
            {&st->k_x_f16, st->lin_mod, "geist_x_f16"},
            {&st->k_gemvq[CU_W_Q8_0], st->lin_mod, "geist_gemvq_q8_0"},
            {&st->k_mmq[CU_W_Q8_0], st->lin_mod, "geist_mmq_q8_0"},
            {&st->k_gemvq1[CU_W_Q8_0], st->lin_mod, "geist_gemvq1_q8_0"},
            {&st->k_gemvq[CU_W_Q4_0], st->lin_mod, "geist_gemvq_q4_0"},
            {&st->k_mmq[CU_W_Q4_0], st->lin_mod, "geist_mmq_q4_0"},
            {&st->k_gemvq1[CU_W_Q4_0], st->lin_mod, "geist_gemvq1_q4_0"},
            {&st->k_gemvq[CU_W_Q5_0], st->lin_mod, "geist_gemvq_q5_0"},
            {&st->k_mmq[CU_W_Q5_0], st->lin_mod, "geist_mmq_q5_0"},
            {&st->k_gemvq1[CU_W_Q5_0], st->lin_mod, "geist_gemvq1_q5_0"},
            {&st->k_gemvq[CU_W_Q4_K], st->lin_mod, "geist_gemvq_q4_K"},
            {&st->k_mmq[CU_W_Q4_K], st->lin_mod, "geist_mmq_q4_K"},
            {&st->k_gemvq1[CU_W_Q4_K], st->lin_mod, "geist_gemvq1_q4_K"},
            {&st->k_gemvq[CU_W_Q5_K], st->lin_mod, "geist_gemvq_q5_K"},
            {&st->k_mmq[CU_W_Q5_K], st->lin_mod, "geist_mmq_q5_K"},
            {&st->k_gemvq1[CU_W_Q5_K], st->lin_mod, "geist_gemvq1_q5_K"},
            {&st->k_gemvq[CU_W_Q6_K], st->lin_mod, "geist_gemvq_q6_K"},
            {&st->k_mmq[CU_W_Q6_K], st->lin_mod, "geist_mmq_q6_K"},
            {&st->k_gemvq1[CU_W_Q6_K], st->lin_mod, "geist_gemvq1_q6_K"},
    };
    for (size_t i = 0; i < sizeof k / sizeof k[0] && s == GEIST_OK; i++) {
        s = cu_call(be, st, st->fn.ModuleGetFunction(k[i].fn, k[i].mod, k[i].name), k[i].name);
    }
    /* The tiled attention's shared memory is past the 48 KB default. */
    if (s == GEIST_OK) {
        s = cu_call(be,
                    st,
                    st->fn.FuncSetAttribute(st->k_attn_fa128,
                                            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                            (int) cu_fa_shared(128)),
                    "cuFuncSetAttribute(attention_fa128)");
    }
    return s;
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
        s = cu_load_kernels(be, st);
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
    /* GEIST_CUDA_SCRATCH_DEVICE=0 keeps the scratch pool in host-visible
     * memory (as GEIST_VK_SCRATCH_DEVICE=0): slower, every host fallback
     * still maps it. */
    *st = (struct cu_state) {.backend        = be,
                             .scratch_device = geist_env_flag("GEIST_CUDA_SCRATCH_DEVICE", true),
                             .managed        = geist_env_flag("GEIST_CUDA_MANAGED", true),
                             .sync_each      = geist_env_flag("GEIST_CUDA_SYNC", false)};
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

/* Records a pinned allocation for cu_pinned_dev. */
[[nodiscard]] static enum geist_status
cu_pinned_add(struct geist_backend *be, struct cu_state *st, const struct geist_buffer *buf) {
    if (st->n_pinned == st->cap_pinned) {
        const size_t      cap = st->cap_pinned == 0 ? 16 : 2 * st->cap_pinned;
        size_t            bytes;
        struct cu_pinned *np = nullptr;
        if (!ckd_mul(&bytes, cap, sizeof *np)) {
            np = geist_backend_alloc(be, bytes, alignof(struct cu_pinned));
        }
        if (np == nullptr) {
            geist_backend_set_error(be, GEIST_E_OOM, "cuda: pinned table alloc failed");
            return GEIST_E_OOM;
        }
        if (st->n_pinned > 0) {
            memcpy(np, st->pinned, st->n_pinned * sizeof *np);
        }
        geist_backend_free(be, st->pinned);
        st->pinned     = np;
        st->cap_pinned = cap;
    }
    st->pinned[st->n_pinned++] =
            (struct cu_pinned) {.host = buf->host, .dev = buf->dev, .bytes = buf->bytes};
    return GEIST_OK;
}

static void cu_pinned_remove(struct cu_state *st, const void *host) {
    for (size_t i = 0; i < st->n_pinned; i++) {
        if (st->pinned[i].host == host) {
            st->pinned[i] = st->pinned[--st->n_pinned];
            return;
        }
    }
}

/* The device address of host bytes [p, p + n) when they lie inside one
 * pinned allocation, else 0. */
[[nodiscard]] static CUdeviceptr cu_pinned_dev(const struct cu_state *st, const void *p, size_t n) {
    const uintptr_t a = (uintptr_t) p;
    for (size_t i = 0; i < st->n_pinned; i++) {
        const uintptr_t base = (uintptr_t) st->pinned[i].host;
        if (a >= base && a - base <= st->pinned[i].bytes && n <= st->pinned[i].bytes - (a - base)) {
            return st->pinned[i].dev + (CUdeviceptr) (a - base);
        }
    }
    return 0;
}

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
    const bool host_req = (memory_flags & (GEIST_MEMORY_HOST | GEIST_MEMORY_HOST_VISIBLE |
                                           GEIST_MEMORY_MAPPED)) != 0;
    const bool device   = !host_req && (((memory_flags & GEIST_MEMORY_DEVICE) != 0 &&
                                         (role != GEIST_BUFFER_SCRATCH || st->scratch_device)) ||
                                        role == GEIST_BUFFER_KV_CACHE);
    if (!device && bytes >= (1u << 20) && geist_env_flag("GEIST_VERBOSE", false)) {
        fprintf(stderr,
                "geist: cuda: %zu MB host-visible (role %d, flags 0x%x)\n",
                bytes >> 20,
                (int) role,
                memory_flags);
    }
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
    } else if (s == GEIST_OK && st->managed) {
        /* Host-visible = unified memory: the arch's mapped buffers (the
         * hidden state h_a/h_b, logits, the small-weight arena) migrate to
         * VRAM while kernels use them instead of crossing PCIe on every
         * access, as pinned memory does (add/rmsnorm on h ran at ~13 GB/s).
         * Host access is coherent because every launch synchronizes.
         * ponytail: no prefetch hints; add cuMemPrefetchAsync with streams. */
        buf->kind = CU_BUF_MANAGED;
        s = cu_call(be, st, st->fn.MemAllocManaged(&buf->dev, bytes, 1u), "cuMemAllocManaged");
        if (s == GEIST_OK) {
            buf->host = (void *) (uintptr_t) buf->dev;
            s         = cu_pinned_add(be, st, buf);
            if (s != GEIST_OK) {
                (void) st->fn.MemFree(buf->dev);
            }
        }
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
            if (s == GEIST_OK) {
                s = cu_pinned_add(be, st, buf);
            }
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
            cu_pinned_remove(st, buf->host);
            (void) st->fn.MemFreeHost(buf->host);
            break;
        case CU_BUF_MANAGED:
            cu_pinned_remove(st, buf->host);
            (void) st->fn.MemFree(buf->dev);
            break;
        case CU_BUF_ALIAS:
            break; /* the caller owns the bytes */
        }
    }
    geist_backend_free(be, buf);
}

/* Inside a pinned allocation (a scratch pool slot, a weight arena tensor)
 * the buffer gets that memory's device address; elsewhere (the GGUF mmap)
 * it is host-only and kernels refuse it: matrices reach the GPU through
 * resolve_weight's copies. */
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
                                  .dev          = cu_pinned_dev(be->state, host_ptr, n_bytes),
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

/* Buffers with a device address go through the driver, in stream order
 * after the launches in flight; host-only memory is copied by the CPU. */
/* Wait for the launches in flight before the CPU touches memory a kernel
 * may use. Launches go out on the legacy stream without waiting (#625
 * phase 3); the driver's cuMemcpy* calls are ordered after them, so only
 * CPU loads and stores need this. A kernel's own error surfaces here. */
[[nodiscard]] static enum geist_status cu_sync(struct cu_state *st) {
    if (!st->pending) {
        return GEIST_OK;
    }
    st->pending         = false;
    enum geist_status s = cu_enter(st);
    return s != GEIST_OK ? s : cu_call(st->backend, st, st->fn.CtxSynchronize(), "sync");
}

[[nodiscard]] static enum geist_status
cu_buffer_upload(struct geist_buffer *buf, size_t n_bytes, const uint8_t src[static n_bytes]) {
    struct cu_state *st = buf->owner;
    if (n_bytes > buf->bytes) {
        geist_backend_set_error(st->backend, GEIST_E_INVALID_ARG, "cuda: upload past the buffer");
        return GEIST_E_INVALID_ARG;
    }
    if (buf->dev == 0) { /* host-only memory no kernel reads */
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
    if (buf->dev == 0) {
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
    /* Anything with a device address is copied by the driver, in stream
     * order (and without pulling managed pages to the host); host-only
     * memory by the CPU after the launches in flight. */
    if ((dst->dev == 0 || src->dev == 0) && cu_sync(st) != GEIST_OK) {
        return GEIST_E_BACKEND;
    }
    if (dst->dev == 0 && src->dev == 0) {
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
    st->pending = !st->sync_each;
    return cu_call(
            st->backend,
            st,
            st->fn.MemcpyDtoDAsync(dst->dev + dst_offset, src->dev + src_offset, n_bytes, nullptr),
            "cuMemcpyDtoDAsync");
}

/* VRAM has no host address (vtbl contract: nullptr, the caller falls back). */
static void *cu_buffer_map(struct geist_buffer *buf) {
    return buf->host == nullptr || cu_sync(buf->owner) != GEIST_OK ? nullptr : buf->host;
}

static void cu_buffer_unmap(struct geist_buffer *buf) {
    (void) buf;
}

/* ---- Launches ----------------------------------------------------------- */

constexpr unsigned int CU_ROW_BLOCK       = 256; /* rmsnorm: threads per row */
constexpr size_t       CU_ROW_SHORT       = 256; /* rmsnorm: a warp per row up to here (qk-norm) */
constexpr unsigned int CU_ATTN_BLOCK      = 128; /* attention: threads per (row, head) */
constexpr size_t       CU_ATTN_DPT        = 4;   /* ops.cu ATTN_DPT */
constexpr size_t       CU_ATTN_CHUNK      = 64;  /* split attention: keys per block, at least */
constexpr size_t       CU_ATTN_SPLIT_MAX  = 64;  /* split attention: blocks per (row, head) */
constexpr size_t       CU_ATTN_SPLIT_ROWS = 136; /* split below this many (row, head) blocks */
constexpr size_t       CU_FA_ROWS         = 64;  /* ops.cu FA_Q */
constexpr unsigned int CU_FA_THREADS      = 256; /* ops.cu fa_body: 16 x 16 */
constexpr size_t       CU_FA_MIN_ROWS     = 16;  /* tiled attention from this many rows */
constexpr unsigned int CU_LIN_WARPS       = 4;   /* linear.cu LIN_WARPS */
constexpr unsigned int CU_LIN_ROWS        = 8;   /* linear.cu LIN_ROWS */
constexpr size_t       CU_GEMM_TILE       = 64;  /* linear.cu GM = GN */
constexpr unsigned int CU_GQ_WARPS        = 2;   /* linear.cu GQ_WARPS */
constexpr size_t       CU_GEMM2_M         = 128; /* linear.cu G2M */
constexpr size_t       CU_GEMM2_N         = 64;  /* linear.cu G2N */
constexpr size_t       CU_MMQ_M           = 128; /* linear.cu MQ_M */
constexpr size_t       CU_MMQ_N           = 64;  /* linear.cu MQ_N */
constexpr unsigned int CU_MMQ_THREADS     = 256; /* linear.cu MQ_T */
constexpr unsigned int CU_GRID_MAX_X      = 0x7fffffffu;
constexpr unsigned int CU_GRID_MAX_Y      = 0xffffu;

/* Launch fn on a gx x gy grid of bx threads and wait for it.
 * ponytail: a sync per launch (see the file comment). */
[[nodiscard]] static enum geist_status cu_launch_shm(struct cu_state *st,
                                                     CUfunction       fn,
                                                     size_t           gx,
                                                     size_t           gy,
                                                     unsigned int     bx,
                                                     unsigned int     shared_bytes,
                                                     void            *params[static 1],
                                                     const char      *what) {
    if (gx == 0 || gy == 0 || gx > CU_GRID_MAX_X || gy > CU_GRID_MAX_Y) {
        geist_backend_set_error(
                st->backend, GEIST_E_INVALID_ARG, "cuda: %s: grid out of range", what);
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = cu_enter(st);
    if (s == GEIST_OK) {
        s = cu_call(st->backend,
                    st,
                    st->fn.LaunchKernel(fn,
                                        (unsigned int) gx,
                                        (unsigned int) gy,
                                        1,
                                        bx,
                                        1,
                                        1,
                                        shared_bytes,
                                        nullptr,
                                        params,
                                        nullptr),
                    what);
    }
    if (s == GEIST_OK && st->sync_each) {
        s = cu_call(st->backend, st, st->fn.CtxSynchronize(), what);
    }
    st->pending = s == GEIST_OK && !st->sync_each;
    return s;
}

[[nodiscard]] static enum geist_status cu_launch(struct cu_state *st,
                                                 CUfunction       fn,
                                                 size_t           gx,
                                                 size_t           gy,
                                                 unsigned int     bx,
                                                 void            *params[static 1],
                                                 const char      *what) {
    return cu_launch_shm(st, fn, gx, gy, bx, 0, params, what);
}

/* A 1-D grid-stride kernel over n elements. */
[[nodiscard]] static enum geist_status cu_launch_1d(
        struct cu_state *st, CUfunction fn, size_t n, void *params[static 1], const char *what) {
    const size_t blocks = (n + CU_BLOCK - 1) / CU_BLOCK;
    return cu_launch(
            st, fn, blocks < CU_MAX_GRID ? blocks : CU_MAX_GRID, 1, CU_BLOCK, params, what);
}

/* ---- Tensor views ------------------------------------------------------- */

/* The device address of a contiguous DENSE tensor of `dtype` (elements of
 * `elem` bytes) and its element count, or 0 when the view is malformed,
 * runs past its buffer or has no device address (host-only memory). */
[[nodiscard]] static CUdeviceptr
cu_view(const struct geist_tensor *t, enum geist_dtype dtype, size_t elem, size_t *out_n) {
    size_t n = 0, bytes = 0, end = 0;
    if (t == nullptr || t->buffer == nullptr || t->buffer->dev == 0 || t->dtype != dtype ||
        t->layout != GEIST_LAYOUT_DENSE || geist_tensor_elems(t, &n) || ckd_mul(&bytes, n, elem) ||
        ckd_add(&end, t->offset, bytes) || end > t->buffer->bytes || t->offset % elem != 0) {
        return 0;
    }
    *out_n = n;
    return t->buffer->dev + t->offset;
}

[[nodiscard]] static CUdeviceptr cu_f32(const struct geist_tensor *t, size_t *out_n) {
    return cu_view(t, GEIST_DTYPE_F32, sizeof(float), out_n);
}

/* m rows of `cols` F32 elements, row r at r * *out_stride: the device
 * address of row 0, or 0 when the rows run past the buffer or the view has
 * no device address. The stride is the tensor's second-to-last one (its
 * row pitch), `cols` for a 1-D view. */
[[nodiscard]] static CUdeviceptr
cu_rows(size_t m, size_t cols, const struct geist_tensor *t, size_t *out_stride) {
    if (t == nullptr || t->buffer == nullptr || t->buffer->dev == 0 ||
        t->dtype != GEIST_DTYPE_F32 || t->layout != GEIST_LAYOUT_DENSE || t->ndim < 1 || m == 0 ||
        t->offset % sizeof(float) != 0) {
        return 0;
    }
    const int64_t pitch = t->ndim >= 2 ? t->stride[t->ndim - 2] : (int64_t) cols;
    size_t        last = 0, elems = 0, bytes = 0, end = 0;
    if (pitch < (int64_t) cols || ckd_mul(&last, m - 1, (size_t) pitch) ||
        ckd_add(&elems, last, cols) || ckd_mul(&bytes, elems, sizeof(float)) ||
        ckd_add(&end, t->offset, bytes) || end > t->buffer->bytes) {
        return 0;
    }
    *out_stride = (size_t) pitch;
    return t->buffer->dev + t->offset;
}

[[nodiscard]] static enum geist_status cu_bad(struct geist_backend *be, const char *op) {
    geist_backend_set_error(be, GEIST_E_INVALID_ARG, "cuda: %s: bad inputs", op);
    return GEIST_E_INVALID_ARG;
}

/* ---- Primitives --------------------------------------------------------- */

/* y = f(a, b) elementwise, a, b and y of one size. */
[[nodiscard]] static enum geist_status cu_binary(struct geist_backend      *be,
                                                 CUfunction                 fn,
                                                 const struct geist_tensor *a,
                                                 const struct geist_tensor *b,
                                                 struct geist_tensor       *y,
                                                 const char                *op) {
    size_t      na = 0, nb = 0, ny = 0;
    CUdeviceptr pa = cu_f32(a, &na), pb = cu_f32(b, &nb), py = cu_f32(y, &ny);
    if (pa == 0 || pb == 0 || py == 0 || na != nb || na != ny) {
        return cu_bad(be, op);
    }
    unsigned long long n        = na;
    void              *params[] = {&pa, &pb, &py, &n};
    return cu_launch_1d(be->state, fn, na, params, op);
}

/* y = f(x) elementwise. */
[[nodiscard]] static enum geist_status cu_unary(struct geist_backend      *be,
                                                CUfunction                 fn,
                                                const struct geist_tensor *x,
                                                struct geist_tensor       *y,
                                                const char                *op) {
    size_t      nx = 0, ny = 0;
    CUdeviceptr px = cu_f32(x, &nx), py = cu_f32(y, &ny);
    if (px == 0 || py == 0 || nx != ny) {
        return cu_bad(be, op);
    }
    unsigned long long n        = nx;
    void              *params[] = {&px, &py, &n};
    return cu_launch_1d(be->state, fn, nx, params, op);
}

[[nodiscard]] static enum geist_status cu_add(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    return cu_binary(be, ((struct cu_state *) be->state)->k_add_f32, a, b, y, "add");
}

[[nodiscard]] static enum geist_status cu_mul(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    return cu_binary(be, ((struct cu_state *) be->state)->k_mul_f32, a, b, y, "mul");
}

[[nodiscard]] static enum geist_status
cu_silu(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    return cu_unary(be, ((struct cu_state *) be->state)->k_silu_f32, x, y, "silu");
}

[[nodiscard]] static enum geist_status
cu_gelu_tanh(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    return cu_unary(be, ((struct cu_state *) be->state)->k_gelu_tanh_f32, x, y, "gelu_tanh");
}

[[nodiscard]] static enum geist_status cu_scale_f32(struct geist_backend      *be,
                                                    const struct geist_tensor *x,
                                                    float                      scale,
                                                    struct geist_tensor       *y) {
    size_t      nx = 0, ny = 0;
    CUdeviceptr px = cu_f32(x, &nx), py = cu_f32(y, &ny);
    if (px == 0 || py == 0 || nx != ny) {
        return cu_bad(be, "scale_f32");
    }
    unsigned long long n        = nx;
    void              *params[] = {&px, &scale, &py, &n};
    struct cu_state   *st       = be->state;
    return cu_launch_1d(st, st->k_scale_f32, nx, params, "scale_f32");
}

/* y = x + b, b one row of x's last dimension. */
[[nodiscard]] static enum geist_status cu_add_bias(struct geist_backend      *be,
                                                   const struct geist_tensor *x,
                                                   const struct geist_tensor *b,
                                                   struct geist_tensor       *y) {
    size_t      nx = 0, nb = 0, ny = 0;
    CUdeviceptr px = cu_f32(x, &nx), pb = cu_f32(b, &nb), py = cu_f32(y, &ny);
    if (px == 0 || pb == 0 || py == 0 || nx != ny || nb == 0 ||
        (size_t) x->shape[x->ndim - 1] != nb || nx % nb != 0) {
        return cu_bad(be, "add_bias");
    }
    unsigned long long n = nx, cols = nb;
    void              *params[] = {&px, &pb, &py, &n, &cols};
    struct cu_state   *st       = be->state;
    return cu_launch_1d(st, st->k_add_bias_f32, nx, params, "add_bias");
}

/* Per row of x's last dimension; w one such row. */
[[nodiscard]] static enum geist_status cu_rmsnorm(struct geist_backend      *be,
                                                  const struct geist_tensor *x,
                                                  const struct geist_tensor *w,
                                                  float                      eps,
                                                  struct geist_tensor       *y) {
    size_t      nx = 0, nw = 0, ny = 0;
    CUdeviceptr px = cu_f32(x, &nx), pw = cu_f32(w, &nw), py = cu_f32(y, &ny);
    if (px == 0 || pw == 0 || py == 0 || nx != ny || nw == 0 ||
        (size_t) x->shape[x->ndim - 1] != nw || nx % nw != 0) {
        return cu_bad(be, "rmsnorm");
    }
    unsigned long long feat = nw, rows = nx / nw;
    struct cu_state   *st = be->state;
    if (feat <= CU_ROW_SHORT) { /* a warp per row */
        void *rp[] = {&px, &pw, &py, &feat, &eps, &rows};
        return cu_launch(st, st->k_rmsnorm_rows, (rows + 7) / 8, 1, 256, rp, "rmsnorm");
    }
    void *params[] = {&px, &pw, &py, &feat, &eps};
    return cu_launch(st, st->k_rmsnorm_f32, rows, 1, CU_ROW_BLOCK, params, "rmsnorm");
}

/* x [seq, heads, head_dim] in place; cos/sin [seq, n_rot] (rope_apply). */
[[nodiscard]] static enum geist_status cu_rope_apply(struct geist_backend      *be,
                                                     struct geist_tensor       *x,
                                                     const struct geist_tensor *cos,
                                                     const struct geist_tensor *sin) {
    size_t      nx = 0, nc = 0, ns = 0;
    CUdeviceptr px = cu_f32(x, &nx), pc = cu_f32(cos, &nc), ps = cu_f32(sin, &ns);
    if (px == 0 || pc == 0 || ps == 0 || x->ndim != 3) {
        return cu_bad(be, "rope_apply");
    }
    const size_t seq = (size_t) x->shape[0], heads = (size_t) x->shape[1];
    const size_t head_dim = (size_t) x->shape[2];
    const size_t n_rot    = (size_t) cos->shape[cos->ndim - 1];
    size_t       need     = 0;
    if (n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim || ckd_mul(&need, seq, n_rot) ||
        nc < need || ns < need) {
        geist_backend_set_error(
                be, GEIST_E_INVALID_ARG, "cuda: rope_apply: cos/sin do not cover x");
        return GEIST_E_INVALID_ARG;
    }
    unsigned long long a[]      = {seq, heads, head_dim, n_rot};
    void              *params[] = {&px, &pc, &ps, &a[0], &a[1], &a[2], &a[3]};
    struct cu_state   *st       = be->state;
    return cu_launch_1d(st, st->k_rope_f32, seq * heads * (n_rot / 2), params, "rope_apply");
}

[[nodiscard]] static enum geist_status cu_q8_reserve(struct cu_state *st, size_t bytes);

/* q [n_q, hq, d], k and v [n_kv, hkv, d] (F32, or both F16), out like q. */
[[nodiscard]] static enum geist_status cu_attention(struct geist_backend      *be,
                                                    const struct geist_tensor *q,
                                                    const struct geist_tensor *k,
                                                    const struct geist_tensor *v,
                                                    size_t                     q_offset,
                                                    size_t                     sliding_window,
                                                    struct geist_tensor       *out) {
    const bool       f16  = k != nullptr && k->dtype == GEIST_DTYPE_F16;
    const size_t     kvb  = f16 ? sizeof(uint16_t) : sizeof(float);
    enum geist_dtype kvdt = f16 ? GEIST_DTYPE_F16 : GEIST_DTYPE_F32;
    size_t           nq = 0, nk = 0, nv = 0, no = 0;
    CUdeviceptr      pq = cu_f32(q, &nq), pk = cu_view(k, kvdt, kvb, &nk),
                     pv = cu_view(v, kvdt, kvb, &nv), po = cu_f32(out, &no);
    if (pq == 0 || pk == 0 || pv == 0 || po == 0 || q->ndim != 3 || k->ndim != 3 || v->ndim != 3 ||
        out->ndim != 3) {
        return cu_bad(be, "attention");
    }
    const size_t n_q = (size_t) q->shape[0], hq = (size_t) q->shape[1], d = (size_t) q->shape[2];
    const size_t n_kv = (size_t) k->shape[0], hkv = (size_t) k->shape[1];
    if ((size_t) k->shape[2] != d || (size_t) v->shape[0] != n_kv || (size_t) v->shape[1] != hkv ||
        (size_t) v->shape[2] != d || (size_t) out->shape[0] != n_q ||
        (size_t) out->shape[1] != hq || (size_t) out->shape[2] != d || hq % hkv != 0) {
        return cu_bad(be, "attention");
    }
    if (d > (size_t) CU_ATTN_BLOCK * CU_ATTN_DPT) {
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "cuda: attention: head_dim %zu > %zu",
                                d,
                                (size_t) CU_ATTN_BLOCK * CU_ATTN_DPT);
        return GEIST_E_UNSUPPORTED;
    }
    /* Few (row, head) blocks over many keys -- decode -- split the keys
     * (CU_ATTN_CHUNK or more per block) so the SMs fill. */
    struct cu_state *st      = be->state;
    size_t           n_split = 1, chunk = 0;
    if (n_q * hq < CU_ATTN_SPLIT_ROWS && n_kv >= 2 * CU_ATTN_CHUNK) {
        n_split = (n_kv + CU_ATTN_CHUNK - 1) / CU_ATTN_CHUNK;
        n_split = n_split < CU_ATTN_SPLIT_MAX ? n_split : CU_ATTN_SPLIT_MAX;
        chunk   = (n_kv + n_split - 1) / n_split;
    }
    /* Prefill rows with head_dim 64 or 128: the tiled kernel, 64 rows of a
     * head per block sharing each key tile (GEIST_CUDA_FA=0: per row). */
    if (n_split == 1 && n_q >= CU_FA_MIN_ROWS && (d == 64 || d == 128) &&
        geist_env_flag("GEIST_CUDA_FA", true)) {
        unsigned long long fa[] = {n_q, n_kv, q_offset, hq, hkv, sliding_window};
        int                f16v = f16 ? 1 : 0;
        void *fp[] = {&pq, &pk, &pv, &po, &fa[0], &fa[1], &fa[2], &fa[3], &fa[4], &fa[5], &f16v};
        return cu_launch_shm(st,
                             d == 64 ? st->k_attn_fa64 : st->k_attn_fa128,
                             (n_q + CU_FA_ROWS - 1) / CU_FA_ROWS,
                             hq,
                             CU_FA_THREADS,
                             (unsigned int) cu_fa_shared(d),
                             fp,
                             "attention_fa");
    }
    CUdeviceptr part = 0;
    if (n_split > 1) {
        size_t            bytes = 0;
        enum geist_status s     = GEIST_E_OOM;
        if (!ckd_mul(&bytes, n_q * hq * n_split, (d + 2) * sizeof(float))) {
            s = cu_q8_reserve(st, bytes);
        }
        if (s != GEIST_OK) {
            return s;
        }
        part = st->q8;
    }
    unsigned long long a[]      = {n_kv, q_offset, hq, hkv, d, sliding_window, chunk};
    int                is_f16   = f16 ? 1 : 0;
    void              *params[] = {
            &pq, &pk, &pv, &po, &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &is_f16, &part, &a[6]};
    enum geist_status s =
            cu_launch(st, st->k_attention, n_q * hq, n_split, CU_ATTN_BLOCK, params, "attention");
    if (s != GEIST_OK || n_split == 1) {
        return s;
    }
    unsigned long long ca[] = {n_split, d};
    void              *cp[] = {&part, &po, &ca[0], &ca[1]};
    return cu_launch(st, st->k_attn_combine, n_q * hq, 1, CU_ATTN_BLOCK, cp, "attention_combine");
}

/* ---- Weights ------------------------------------------------------------ */

/* The linear.cu kernel and block geometry of a dtype; false for a dtype
 * without one. */
[[nodiscard]] static bool
cu_wtype_of(uint16_t dtype, enum cu_wtype *type, size_t *block_elems, size_t *block_bytes) {
    switch ((enum geist_dtype) dtype) {
    case GEIST_DTYPE_F32:
        *type = CU_W_F32, *block_elems = 1, *block_bytes = sizeof(float);
        return true;
    case GEIST_DTYPE_F16:
        *type = CU_W_F16, *block_elems = 1, *block_bytes = sizeof(uint16_t);
        return true;
    case GEIST_DTYPE_Q8_0:
        *type = CU_W_Q8_0, *block_elems = Q8_0_BLOCK_ELEMS, *block_bytes = Q8_0_BLOCK_BYTES;
        return true;
    case GEIST_DTYPE_Q4_0:
        *type = CU_W_Q4_0, *block_elems = Q4_0_BLOCK_ELEMS, *block_bytes = Q4_0_BLOCK_BYTES;
        return true;
    case GEIST_DTYPE_Q5_0:
        *type = CU_W_Q5_0, *block_elems = Q5_0_BLOCK_ELEMS, *block_bytes = Q5_0_BLOCK_BYTES;
        return true;
    case GEIST_DTYPE_Q4_K:
        *type = CU_W_Q4_K, *block_elems = Q4_K_BLOCK_ELEMS, *block_bytes = Q4_K_BLOCK_BYTES;
        return true;
    case GEIST_DTYPE_Q5_K:
        *type = CU_W_Q5_K, *block_elems = Q5_K_BLOCK_ELEMS, *block_bytes = Q5_K_BLOCK_BYTES;
        return true;
    case GEIST_DTYPE_Q6_K:
        *type = CU_W_Q6_K, *block_elems = Q6_K_BLOCK_ELEMS, *block_bytes = Q6_K_BLOCK_BYTES;
        return true;
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_1:
    case GEIST_DTYPE_Q3_K:
    case GEIST_DTYPE_IQ2_S:
    case GEIST_DTYPE_IQ3_S:
    case GEIST_DTYPE_TQ1_0:
    case GEIST_DTYPE_TQ2_0:
    case GEIST_DTYPE_I2_S:
    case GEIST_DTYPE_IQ4_NL:
    case GEIST_DTYPE_IQ4_XS:
    case GEIST_DTYPE_BINARY:
    case GEIST_DTYPE_TERNARY:
    case GEIST_DTYPE_CUSTOM:
    case GEIST_DTYPE_PQ2_0:
    case GEIST_DTYPE_MXFP4:
    case GEIST_DTYPE_COUNT:
        break;
    }
    return false;
}

/* The VRAM copy of the weight whose host bytes start at raw, or nullptr.
 * ponytail: a linear scan per linear call (a few hundred entries for a
 * dense model); a hash on raw if MoE's thousands of experts need it. */
[[nodiscard]] static const struct cu_weight *cu_weight_find(const struct cu_state *st,
                                                            const void            *raw) {
    for (size_t i = 0; i < st->n_weights; i++) {
        if (st->weights[i].raw == raw) {
            return &st->weights[i];
        }
    }
    return nullptr;
}

/* Device scratch of at least `bytes`, live from one launch to the next
 * (all launches share one stream): the decode GEMV's int8 activations,
 * the prefill GEMM's f16 x, split attention's partials. */
[[nodiscard]] static enum geist_status cu_q8_reserve(struct cu_state *st, size_t bytes) {
    if (st->q8_bytes >= bytes) {
        return GEIST_OK;
    }
    if (st->q8 != 0) {
        (void) st->fn.MemFree(st->q8);
        st->q8       = 0;
        st->q8_bytes = 0;
    }
    const enum geist_status s =
            cu_call(st->backend, st, st->fn.MemAlloc(&st->q8, bytes), "cuMemAlloc(q8)");
    if (s == GEIST_OK) {
        st->q8_bytes = bytes;
    }
    return s;
}

/* Decode y = x W^T: x to int8 (one scale per 32), then dp4a per lane. */
[[nodiscard]] static enum geist_status cu_gemvq(struct cu_state        *st,
                                                const struct cu_weight *cw,
                                                size_t                  n_in,
                                                size_t                  n_out,
                                                size_t                  m,
                                                size_t                  x_stride,
                                                size_t                  y_stride,
                                                CUdeviceptr             x,
                                                CUdeviceptr             w,
                                                CUdeviceptr             y) {
    const size_t      nc = n_in / 32;
    size_t            qb = 0, db = 0, total = 0;
    enum geist_status s = GEIST_E_OOM;
    if (!ckd_mul(&qb, m, n_in) && !ckd_mul(&db, m * nc, sizeof(float)) &&
        !ckd_add(&total, (qb + 15) / 16 * 16, db)) {
        s = cu_q8_reserve(st, total);
    }
    if (s != GEIST_OK) {
        return s;
    }
    CUdeviceptr        qx = st->q8, dx = st->q8 + (qb + 15) / 16 * 16;
    unsigned long long qa[] = {n_in, m, x_stride};
    void              *qp[] = {&x, &qx, &dx, &qa[0], &qa[1], &qa[2]};
    s = st->q8_reuse ? GEIST_OK
                     : cu_launch(st, st->k_quant_q8, (m * nc + 7) / 8, 1, 256, qp, "quant_q8");
    if (s != GEIST_OK) {
        return s;
    }
    unsigned long long a[] = {n_in, n_out, m, cw->row_bytes, y_stride};
    void              *p[] = {&qx, &dx, &w, &y, &a[0], &a[1], &a[2], &a[3], &a[4]};
    if (m == 1) {
        return cu_launch(st, st->k_gemvq1[cw->type], n_out, 1, CU_GQ_WARPS * 32, p, "gemvq1");
    }
    return cu_launch(st,
                     st->k_gemvq[cw->type],
                     (n_out + CU_LIN_WARPS - 1) / CU_LIN_WARPS,
                     1,
                     CU_LIN_WARPS * 32,
                     p,
                     "gemvq");
}

/* Prefill y = x W^T on quantized weights: x to int8, then the int8
 * tensor-core MMQ. n_in % 256 == 0. */
[[nodiscard]] static enum geist_status cu_mmq(struct cu_state        *st,
                                              const struct cu_weight *cw,
                                              size_t                  n_in,
                                              size_t                  n_out,
                                              size_t                  m,
                                              size_t                  x_stride,
                                              size_t                  y_stride,
                                              CUdeviceptr             x,
                                              CUdeviceptr             w,
                                              CUdeviceptr             y) {
    const size_t      nb = n_in / 32; /* x scales: one per 32 */
    size_t            qb = 0, db = 0, total = 0;
    enum geist_status s = GEIST_E_OOM;
    if (!ckd_mul(&qb, m, n_in) && !ckd_mul(&db, m * nb, sizeof(float)) &&
        !ckd_add(&total, (qb + 15) / 16 * 16, db)) {
        s = cu_q8_reserve(st, total);
    }
    if (s != GEIST_OK) {
        return s;
    }
    CUdeviceptr        qx = st->q8, dx = st->q8 + (qb + 15) / 16 * 16;
    unsigned long long qa[] = {n_in, m, x_stride};
    void              *qp[] = {&x, &qx, &dx, &qa[0], &qa[1], &qa[2]};
    s = st->q8_reuse ? GEIST_OK
                     : cu_launch(st, st->k_quant_q8, (m * nb + 7) / 8, 1, 256, qp, "quant");
    if (s != GEIST_OK) {
        return s;
    }
    unsigned long long a[] = {n_in, n_out, m, cw->row_bytes, y_stride};
    void              *p[] = {&qx, &dx, &w, &y, &a[0], &a[1], &a[2], &a[3], &a[4]};
    return cu_launch(st,
                     st->k_mmq[cw->type],
                     (m + CU_MMQ_M - 1) / CU_MMQ_M,
                     (n_out + CU_MMQ_N - 1) / CU_MMQ_N,
                     CU_MMQ_THREADS,
                     p,
                     "mmq");
}

/* Prefill y = x W^T: x to f16 once, then 128 x 64 tensor-core tiles. */
[[nodiscard]] static enum geist_status cu_gemm2(struct cu_state        *st,
                                                const struct cu_weight *cw,
                                                size_t                  n_in,
                                                size_t                  n_out,
                                                size_t                  m,
                                                size_t                  x_stride,
                                                size_t                  y_stride,
                                                CUdeviceptr             x,
                                                CUdeviceptr             w,
                                                CUdeviceptr             y) {
    size_t            n = 0, hb = 0;
    enum geist_status s = GEIST_E_OOM;
    if (!ckd_mul(&n, m, n_in) && !ckd_mul(&hb, n, sizeof(uint16_t))) {
        s = cu_q8_reserve(st, hb);
    }
    if (s != GEIST_OK) {
        return s;
    }
    CUdeviceptr        xh   = st->q8;
    unsigned long long ca[] = {n_in, m, x_stride};
    void              *cp[] = {&x, &xh, &ca[0], &ca[1], &ca[2]};
    s                       = cu_launch(st, st->k_x_f16, (n + 255) / 256, 1, 256, cp, "x_f16");
    if (s != GEIST_OK) {
        return s;
    }
    unsigned long long a[] = {n_in, n_out, m, cw->row_bytes, y_stride};
    void              *p[] = {&xh, &w, &y, &a[0], &a[1], &a[2], &a[3], &a[4]};
    return cu_launch(st,
                     st->k_gemm2[cw->type],
                     (n_out + CU_GEMM2_N - 1) / CU_GEMM2_N,
                     (m + CU_GEMM2_M - 1) / CU_GEMM2_M,
                     256,
                     p,
                     "gemm2");
}

/* y = x W^T for m rows on device addresses. */
[[nodiscard]] static enum geist_status cu_linear_dev(struct cu_state        *st,
                                                     const struct cu_weight *cw,
                                                     size_t                  n_in,
                                                     size_t                  n_out,
                                                     size_t                  m,
                                                     size_t                  x_stride,
                                                     size_t                  y_stride,
                                                     CUdeviceptr             x,
                                                     CUdeviceptr             y) {
    CUdeviceptr        w        = cw->dev;
    unsigned long long a[]      = {n_in, n_out, m, cw->row_bytes, x_stride, y_stride};
    void              *params[] = {&x, &w, &y, &a[0], &a[1], &a[2], &a[3], &a[4], &a[5]};
    /* Quantized weights on int8 activations: the dp4a GEMV for m <= 8, the
     * int8 tensor-core MMQ above (GEIST_CUDA_MMQ=0: the f16 GEMM). */
    const bool int8 = st->k_gemvq[cw->type] != nullptr && n_in % 32 == 0 &&
                      !geist_env_flag("GEIST_CUDA_F32_GEMV", false);
    if (int8 && m <= CU_LIN_ROWS) {
        return cu_gemvq(st, cw, n_in, n_out, m, x_stride, y_stride, x, w, y);
    }
    if (int8 && n_in % 256 == 0 && geist_env_flag("GEIST_CUDA_MMQ", true)) {
        return cu_mmq(st, cw, n_in, n_out, m, x_stride, y_stride, x, w, y);
    }
    if (m > CU_LIN_ROWS && n_in % 8 == 0 && !geist_env_flag("GEIST_CUDA_GEMM_V1", false)) {
        return cu_gemm2(st, cw, n_in, n_out, m, x_stride, y_stride, x, w, y);
    }
    if (m > CU_LIN_ROWS) {
        return cu_launch(st,
                         st->k_gemm[cw->type],
                         (n_out + CU_GEMM_TILE - 1) / CU_GEMM_TILE,
                         (m + CU_GEMM_TILE - 1) / CU_GEMM_TILE,
                         128,
                         params,
                         "gemm");
    }
    return cu_launch(st,
                     st->k_linear[cw->type],
                     (n_out + CU_LIN_WARPS - 1) / CU_LIN_WARPS,
                     1,
                     CU_LIN_WARPS * 32,
                     params,
                     "linear");
}

[[nodiscard]] static enum geist_status cu_linear_t(struct geist_backend      *be,
                                                   const struct geist_tensor *x,
                                                   const struct geist_weight *w,
                                                   const struct geist_tensor *t_w,
                                                   size_t                     m,
                                                   struct geist_tensor       *y) {
    (void) t_w;
    struct cu_state        *st = be->state;
    const struct cu_weight *cw = w != nullptr ? cu_weight_find(st, w->raw) : nullptr;
    if (cw == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t n_in = (size_t) w->n_in, n_out = (size_t) w->n_out;
    size_t       xs = 0, ys = 0;
    CUdeviceptr  px = cu_rows(m, n_in, x, &xs), py = cu_rows(m, n_out, y, &ys);
    if (px == 0 || py == 0) {
        return GEIST_E_UNSUPPORTED; /* host-only views: the resolved kernels stage them */
    }
    return cu_linear_dev(st, cw, n_in, n_out, m, xs, ys, px, py);
}

/* y_i = x w_i^T for weights that all take int8 activations: x is
 * quantized once (st->q8) and each product reuses it. Anything else
 * returns GEIST_E_UNSUPPORTED before any work (the caller runs linear_t). */
[[nodiscard]] static enum geist_status cu_linear_multi(struct geist_backend      *be,
                                                       const struct geist_tensor *x,
                                                       size_t                     n,
                                                       const struct geist_weight *w[static n],
                                                       size_t                     m,
                                                       struct geist_tensor       *y[static n]) {
    struct cu_state        *st = be->state;
    const struct cu_weight *cw[3];
    CUdeviceptr             py[3];
    size_t                  ys[3], xs = 0;
    if (n > 3 || w[0] == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t n_in = (size_t) w[0]->n_in;
    const bool   mmq  = m > CU_LIN_ROWS;
    CUdeviceptr  px   = cu_rows(m, n_in, x, &xs);
    for (size_t i = 0; i < n; i++) {
        cw[i] = w[i] != nullptr ? cu_weight_find(st, w[i]->raw) : nullptr;
        py[i] = cw[i] != nullptr ? cu_rows(m, (size_t) w[i]->n_out, y[i], &ys[i]) : 0;
        if (py[i] == 0 || px == 0 || (size_t) w[i]->n_in != n_in ||
            st->k_gemvq[cw[i]->type] == nullptr) {
            return GEIST_E_UNSUPPORTED;
        }
    }
    if (n_in % 32 != 0 || geist_env_flag("GEIST_CUDA_F32_GEMV", false) ||
        (mmq && (n_in % 256 != 0 || !geist_env_flag("GEIST_CUDA_MMQ", true)))) {
        return GEIST_E_UNSUPPORTED;
    }
    enum geist_status s = GEIST_OK;
    for (size_t i = 0; i < n && s == GEIST_OK; i++) {
        st->q8_reuse = i > 0;
        s = cu_linear_dev(st, cw[i], n_in, (size_t) w[i]->n_out, m, xs, ys[i], px, py[i]);
    }
    st->q8_reuse = false;
    return s;
}

[[nodiscard]] static enum geist_status cu_linear_t_pair(struct geist_backend      *be,
                                                        const struct geist_tensor *x,
                                                        const struct geist_weight *w0,
                                                        const struct geist_tensor *t_w0,
                                                        const struct geist_weight *w1,
                                                        const struct geist_tensor *t_w1,
                                                        size_t                     m,
                                                        struct geist_tensor       *y0,
                                                        struct geist_tensor       *y1) {
    (void) t_w0;
    (void) t_w1;
    const struct geist_weight *w[] = {w0, w1};
    struct geist_tensor       *y[] = {y0, y1};
    return cu_linear_multi(be, x, 2, w, m, y);
}

[[nodiscard]] static enum geist_status cu_linear_t_triple(struct geist_backend      *be,
                                                          const struct geist_tensor *x,
                                                          const struct geist_weight *w0,
                                                          const struct geist_tensor *t_w0,
                                                          const struct geist_weight *w1,
                                                          const struct geist_tensor *t_w1,
                                                          const struct geist_weight *w2,
                                                          const struct geist_tensor *t_w2,
                                                          size_t                     m,
                                                          struct geist_tensor       *y0,
                                                          struct geist_tensor       *y1,
                                                          struct geist_tensor       *y2) {
    (void) t_w0;
    (void) t_w1;
    (void) t_w2;
    const struct geist_weight *w[] = {w0, w1, w2};
    struct geist_tensor       *y[] = {y0, y1, y2};
    return cu_linear_multi(be, x, 3, w, m, y);
}

[[nodiscard]] static enum geist_status cu_silu_mul(struct geist_backend      *be,
                                                   const struct geist_tensor *x,
                                                   const struct geist_tensor *z,
                                                   struct geist_tensor       *y) {
    return cu_binary(be, ((struct cu_state *) be->state)->k_silu_mul_f32, x, z, y, "silu_mul");
}

/* VRAM of at least `bytes` for the staged kernels. */
[[nodiscard]] static enum geist_status cu_stage_reserve(struct cu_state *st, size_t bytes) {
    if (st->stage_bytes >= bytes) {
        return GEIST_OK;
    }
    if (st->stage != 0) {
        (void) st->fn.MemFree(st->stage);
        st->stage       = 0;
        st->stage_bytes = 0;
    }
    const enum geist_status s =
            cu_call(st->backend, st, st->fn.MemAlloc(&st->stage, bytes), "cuMemAlloc(stage)");
    if (s == GEIST_OK) {
        st->stage_bytes = bytes;
    }
    return s;
}

/* The resolver-installed host-pointer kernels: x up, the kernel, y down.
 * No status channel (geist_weight.h): a failure zeroes y and says why on
 * stderr, loud in the parity gate rather than silent garbage (as vulkan). */
static void cu_w_mN(size_t                     m,
                    const float               *x,
                    const struct geist_weight *w,
                    struct geist_backend      *be,
                    float                     *y) {
    struct cu_state        *st    = be->state;
    const struct cu_weight *cw    = cu_weight_find(st, w->raw);
    const size_t            n_in  = (size_t) w->n_in;
    const size_t            n_out = (size_t) w->n_out;
    size_t                  xb = 0, yb = 0, total = 0;
    enum geist_status       s = GEIST_E_INVALID_STATE;
    if (cw != nullptr && !ckd_mul(&xb, m, n_in * sizeof(float)) &&
        !ckd_mul(&yb, m, n_out * sizeof(float)) && !ckd_add(&total, xb, yb)) {
        s = cu_enter(st);
        if (s == GEIST_OK) {
            s = cu_sync(st); /* x and y are CPU pointers, maybe into managed memory */
        }
        if (s == GEIST_OK) {
            s = cu_stage_reserve(st, total);
        }
        if (s == GEIST_OK) {
            s = cu_call(be, st, st->fn.MemcpyHtoD(st->stage, x, xb), "cuMemcpyHtoD");
        }
        if (s == GEIST_OK) {
            s = cu_linear_dev(st, cw, n_in, n_out, m, n_in, n_out, st->stage, st->stage + xb);
        }
        if (s == GEIST_OK) {
            s = cu_call(be, st, st->fn.MemcpyDtoH(y, st->stage + xb, yb), "cuMemcpyDtoH");
        }
    }
    if (s != GEIST_OK) {
        fprintf(stderr,
                "geist cuda: linear failed (%s) — zeroing output\n",
                geist_backend_errmsg(be));
        memset(y, 0, m * n_out * sizeof(float));
    }
}

static void
cu_w_m1(const float *x, const struct geist_weight *w, struct geist_backend *be, float *y) {
    cu_w_mN(1, x, w, be, y);
}

/* The registry slot for raw: the existing one (a reload may bring new
 * bytes at the same address; the latest resolve wins) or a new one. */
[[nodiscard]] static struct cu_weight *
cu_weight_slot(struct geist_backend *be, struct cu_state *st, const void *raw) {
    for (size_t i = 0; i < st->n_weights; i++) {
        if (st->weights[i].raw == raw) {
            (void) st->fn.MemFree(st->weights[i].dev);
            st->weights[i].dev = 0;
            return &st->weights[i];
        }
    }
    if (st->n_weights == st->cap_weights) {
        const size_t      cap = st->cap_weights == 0 ? 64 : 2 * st->cap_weights;
        size_t            bytes;
        struct cu_weight *nw = nullptr;
        if (!ckd_mul(&bytes, cap, sizeof *nw)) {
            nw = geist_backend_alloc(be, bytes, alignof(struct cu_weight));
        }
        if (nw == nullptr) {
            return nullptr;
        }
        if (st->n_weights > 0) {
            memcpy(nw, st->weights, st->n_weights * sizeof *nw);
        }
        geist_backend_free(be, st->weights);
        st->weights     = nw;
        st->cap_weights = cap;
    }
    struct cu_weight *slot = &st->weights[st->n_weights++];
    *slot                  = (struct cu_weight) {.raw = raw};
    return slot;
}

/* Copies the matrix to VRAM verbatim (linear.cu reads the GGUF layout) and
 * installs the staged host-pointer kernels; fused->linear_t then runs it
 * on device views. A dtype without a kernel, or a row that is not whole
 * blocks, is GEIST_E_UNSUPPORTED, final (caps.resolve_weight_complete):
 * the model refuses to load, naming the tensor. */
[[nodiscard]] static enum geist_status cu_resolve_weight(struct geist_backend *be,
                                                         struct geist_weight  *w) {
    struct cu_state *st = be->state;
    if (w == nullptr || w->raw == nullptr || w->n_in <= 0 || w->n_out <= 0 || w->raw_nbytes == 0u) {
        return GEIST_E_INVALID_ARG;
    }
    if (!quant_weight_extent_ok(w)) {
        return GEIST_E_FORMAT;
    }
    enum cu_wtype type;
    size_t        be_elems = 0, be_bytes = 0;
    const size_t  n_in = (size_t) w->n_in, n_out = (size_t) w->n_out;
    if (!cu_wtype_of(w->dtype, &type, &be_elems, &be_bytes) || n_in % be_elems != 0) {
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "cuda: no kernel for weight dtype %u (%zux%zu)",
                                (unsigned) w->dtype,
                                n_out,
                                n_in);
        return GEIST_E_UNSUPPORTED;
    }
    const size_t row_bytes = n_in / be_elems * be_bytes;
    size_t       bytes     = 0;
    if (ckd_mul(&bytes, row_bytes, n_out) || bytes > w->raw_nbytes) {
        geist_backend_set_error(be, GEIST_E_FORMAT, "cuda: weight is shorter than its shape");
        return GEIST_E_FORMAT;
    }
    enum geist_status s = cu_enter(st);
    if (s != GEIST_OK) {
        return s;
    }
    struct cu_weight *slot = cu_weight_slot(be, st, w->raw);
    if (slot == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "cuda: weight table alloc failed");
        return GEIST_E_OOM;
    }
    slot->type      = type;
    slot->row_bytes = row_bytes;
    /* +16: the GEMV reads 2-aligned blocks (Q6_K, Q8_0, ...) as aligned
     * words and may touch up to 3 bytes past the last one. */
    s = cu_call(be, st, st->fn.MemAlloc(&slot->dev, bytes + 16), "cuMemAlloc(weight)");
    if (s == GEIST_OK) {
        s = cu_call(be, st, st->fn.MemcpyHtoD(slot->dev, w->raw, bytes), "cuMemcpyHtoD(weight)");
    }
    if (s != GEIST_OK) {
        if (slot->dev != 0) {
            (void) st->fn.MemFree(slot->dev);
        }
        *slot = st->weights[--st->n_weights]; /* drop it: no stale entry */
        return s;
    }
    w->linear_m1 = cu_w_m1;
    w->linear_mN = cu_w_mN;
    return GEIST_OK;
}

/* ---- Fused -------------------------------------------------------------- */

/* Greedy argmax over a [1, n] row on the device; one int comes back. */
[[nodiscard]] static enum geist_status
cu_argmax_f32(struct geist_backend *be, const struct geist_tensor *logits, int32_t *out_index) {
    struct cu_state *st = be->state;
    size_t           n  = 0;
    CUdeviceptr      px = cu_f32(logits, &n);
    if (px == 0 || out_index == nullptr || n > (size_t) INT32_MAX) {
        return GEIST_E_UNSUPPORTED; /* the arch scans on the host */
    }
    enum geist_status s = cu_enter(st);
    if (s == GEIST_OK && st->argmax_out == 0) {
        s = cu_call(be, st, st->fn.MemAlloc(&st->argmax_out, sizeof(int32_t)), "cuMemAlloc");
    }
    unsigned long long nn       = n;
    CUdeviceptr        out      = st->argmax_out;
    void              *params[] = {&px, &nn, &out};
    if (s == GEIST_OK) {
        s = cu_launch(st, st->k_argmax_f32, 1, 1, 1024, params, "argmax");
    }
    if (s == GEIST_OK) {
        s = cu_call(be,
                    st,
                    st->fn.MemcpyDtoH(out_index, st->argmax_out, sizeof(int32_t)),
                    "cuMemcpyDtoH");
    }
    return s;
}

/* Plan-bound probes: argmax only; every fused FFN / attention op is the
 * arch's decomposition into the primitives. */
static bool cu_fused_supported(struct geist_backend *be, const struct geist_fusion_query *q) {
    (void) be;
    return q != nullptr && (q->op == GEIST_FUSED_ARGMAX_F32 || q->op == GEIST_FUSED_SILU_MUL);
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
                           .buffer_copy        = cu_buffer_copy,
                           .resolve_weight     = cu_resolve_weight);

static const struct geist_backend_primitives cu_prims =
        GEIST_BACKEND_PRIMS(cu_rmsnorm,
                            cu_add,
                            cu_mul,
                            cu_gelu_tanh,
                            cu_silu,
                            cu_rope_apply,
                            cu_attention,
                            .scale_f32 = cu_scale_f32,
                            .add_bias  = cu_add_bias);

static const struct geist_backend_fused cu_fused = {
        .supported       = cu_fused_supported,
        .linear_t        = cu_linear_t,
        .linear_t_pair   = cu_linear_t_pair,
        .linear_t_triple = cu_linear_t_triple,
        .silu_mul        = cu_silu_mul,
        .argmax_f32      = cu_argmax_f32,
};

/* Weights: matrices are copied to VRAM by resolve_weight straight from the
 * mmap (weights_device_copy); the rest (norms, rope rows) lives in the
 * backend arena, pinned host memory the kernels read in place
 * (weights_need_backend_arena). FP32 KV only (no kv_append_f16 yet). */
const struct geist_backend_descriptor geist_backend_cuda =
        GEIST_BACKEND_DESCRIPTOR("cuda",
                                 cu_vtbl,
                                 cu_prims,
                                 .memory_info = cu_memory_info,
                                 .fused       = &cu_fused,
                                 .caps        = {.weights_need_backend_arena = true,
                                                 .weights_device_copy        = true,
                                                 .resolve_weight_complete    = true,
                                                 .preferred_kv_mode          = GEIST_KV_FP32});
