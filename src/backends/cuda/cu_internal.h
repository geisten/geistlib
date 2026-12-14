/*
 * src/backends/cuda/cu_internal.h — the CUDA backend's private state, its
 * buffer layout and the slice of the CUDA driver API it calls.
 *
 * Layer: BACKEND (cuda).
 *
 * No cuda.h and no link-time libcuda: like the Vulkan backend
 * (VK_NO_PROTOTYPES + dlopen), create() dlopens libcuda.so.1 and resolves
 * the entry points below, so a build needs no CUDA toolkit and a machine
 * without the NVIDIA driver gets GEIST_E_UNSUPPORTED from create(). The
 * types and constants are the driver API's own (cuda.h, CUDA 12), declared
 * here for the 64-bit ABI only.
 */
#pragma once

#ifndef GEIST_INTERNAL_BACKEND_LAYER
#error "cu_internal.h is internal to the backend layer."
#endif

#include <geist.h>
#include <geist_backend.h>
#include <geist_types.h>

#include <stddef.h>
#include <stdint.h>

/* ---- Driver API types (cuda.h) ----------------------------------------- */

typedef int                 CUresult; /* CUDA_SUCCESS = 0 */
typedef int                 CUdevice;
typedef unsigned long long  CUdeviceptr; /* CUdeviceptr_v2 */
typedef struct CUctx_st    *CUcontext;
typedef struct CUmod_st    *CUmodule;
typedef struct CUfunc_st   *CUfunction;
typedef struct CUstream_st *CUstream;

static_assert(sizeof(CUdeviceptr) == sizeof(uint64_t), "the 64-bit driver ABI");

constexpr CUresult     CU_SUCCESS                = 0;
constexpr unsigned int CU_MEMHOSTALLOC_DEVICEMAP = 0x02;
constexpr int          CU_ATTR_COMPUTE_MAJOR     = 75; /* ..._COMPUTE_CAPABILITY_MAJOR */
constexpr int          CU_ATTR_COMPUTE_MINOR     = 76; /* ..._COMPUTE_CAPABILITY_MINOR */
constexpr size_t       CU_NAME_MAX               = 128;
constexpr int          CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;

/* The driver entry points create() resolves (cu_load: symbol names in
 * CU_FNS). Every one is mandatory: a miss means a driver older than CUDA
 * 12's API, and create() fails. */
struct cu_fns {
    CUresult (*Init)(unsigned int flags);
    CUresult (*DeviceGetCount)(int *count);
    CUresult (*DeviceGet)(CUdevice *dev, int ordinal);
    CUresult (*DeviceGetName)(char *name, int len, CUdevice dev);
    CUresult (*DeviceGetAttribute)(int *v, int attr, CUdevice dev);
    CUresult (*PrimaryCtxRetain)(CUcontext *ctx, CUdevice dev);
    CUresult (*PrimaryCtxRelease)(CUdevice dev);
    CUresult (*CtxSetCurrent)(CUcontext ctx);
    CUresult (*CtxSynchronize)(void);
    CUresult (*MemAlloc)(CUdeviceptr *dptr, size_t bytes);
    CUresult (*MemFree)(CUdeviceptr dptr);
    CUresult (*MemHostAlloc)(void **pp, size_t bytes, unsigned int flags);
    CUresult (*MemHostGetDevicePointer)(CUdeviceptr *dptr, void *p, unsigned int flags);
    CUresult (*MemFreeHost)(void *p);
    CUresult (*MemAllocManaged)(CUdeviceptr *dptr, size_t bytes, unsigned int flags);
    CUresult (*MemcpyHtoD)(CUdeviceptr dst, const void *src, size_t n);
    CUresult (*MemcpyDtoH)(void *dst, CUdeviceptr src, size_t n);
    CUresult (*MemcpyDtoDAsync)(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream stream);
    CUresult (*MemGetInfo)(size_t *free_bytes, size_t *total_bytes);
    CUresult (*ModuleLoadData)(CUmodule *mod, const void *image);
    CUresult (*ModuleGetFunction)(CUfunction *fn, CUmodule mod, const char *name);
    CUresult (*ModuleUnload)(CUmodule mod);
    CUresult (*FuncSetAttribute)(CUfunction fn, int attrib, int value);
    CUresult (*LaunchKernel)(CUfunction   fn,
                             unsigned int gx,
                             unsigned int gy,
                             unsigned int gz,
                             unsigned int bx,
                             unsigned int by,
                             unsigned int bz,
                             unsigned int shared_bytes,
                             CUstream     stream,
                             void       **params,
                             void       **extra);
    CUresult (*GetErrorString)(CUresult r, const char **str);
};

/* X(field of cu_fns, driver symbol), one per entry point above. */
#define CU_FNS(X)                                              \
    X(Init, "cuInit")                                          \
    X(DeviceGetCount, "cuDeviceGetCount")                      \
    X(DeviceGet, "cuDeviceGet")                                \
    X(DeviceGetName, "cuDeviceGetName")                        \
    X(DeviceGetAttribute, "cuDeviceGetAttribute")              \
    X(PrimaryCtxRetain, "cuDevicePrimaryCtxRetain")            \
    X(PrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2")       \
    X(CtxSetCurrent, "cuCtxSetCurrent")                        \
    X(CtxSynchronize, "cuCtxSynchronize")                      \
    X(MemAlloc, "cuMemAlloc_v2")                               \
    X(MemFree, "cuMemFree_v2")                                 \
    X(MemHostAlloc, "cuMemHostAlloc")                          \
    X(MemHostGetDevicePointer, "cuMemHostGetDevicePointer_v2") \
    X(MemFreeHost, "cuMemFreeHost")                            \
    X(MemAllocManaged, "cuMemAllocManaged")                    \
    X(MemcpyHtoD, "cuMemcpyHtoD_v2")                           \
    X(MemcpyDtoH, "cuMemcpyDtoH_v2")                           \
    X(MemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2")                 \
    X(MemGetInfo, "cuMemGetInfo_v2")                           \
    X(ModuleLoadData, "cuModuleLoadData")                      \
    X(ModuleGetFunction, "cuModuleGetFunction")                \
    X(ModuleUnload, "cuModuleUnload")                          \
    X(FuncSetAttribute, "cuFuncSetAttribute")                  \
    X(LaunchKernel, "cuLaunchKernel")                          \
    X(GetErrorString, "cuGetErrorString")

/* ---- Backend state ------------------------------------------------------ */

/* The weight dtypes linear.cu has a kernel for, in its kernel order. */
enum cu_wtype : uint32_t {
    CU_W_F32,
    CU_W_F16,
    CU_W_Q8_0,
    CU_W_Q4_0,
    CU_W_Q5_0,
    CU_W_Q4_K,
    CU_W_Q5_K,
    CU_W_Q6_K,
    CU_W_COUNT,
};
static_assert(sizeof(enum cu_wtype) == sizeof(uint32_t));

/* A pinned host allocation (CU_BUF_HOST, not a view): an aliased buffer
 * inside one gets its device address (the scratch pool and the weight
 * arena hand out such slices). */
struct cu_pinned {
    void       *host;
    CUdeviceptr dev;
    size_t      bytes;
};

/* A weight resolve_weight copied to VRAM, keyed by the host bytes it came
 * from (geist_weight has no backend slot; Vulkan keys its copies the same
 * way). */
struct cu_weight {
    const void   *raw;
    CUdeviceptr   dev;
    size_t        row_bytes;
    enum cu_wtype type;
};

struct cu_state {
    struct geist_backend *backend; /* for the error slot of buffer calls */
    void                 *lib;     /* dlopen handle of libcuda */
    struct cu_fns         fn;
    CUdevice              dev;
    CUcontext             ctx; /* the device's primary context, retained */
    bool                  ctx_retained;
    bool                  scratch_device; /* GEIST_CUDA_SCRATCH_DEVICE, default on */
    bool                  q8_reuse;       /* st->q8 already holds this x (cu_linear_multi) */
    bool                  sync_each;      /* GEIST_CUDA_SYNC: wait after every launch (debug) */
    bool                  pending;        /* launches since the last wait */
    bool                  managed; /* GEIST_CUDA_MANAGED: host-visible = unified, default on */
    CUmodule              ew_mod;  /* kernels/ew.cu */
    CUmodule              ops_mod; /* kernels/ops.cu */
    CUmodule              lin_mod; /* kernels/linear.cu */
    CUfunction k_add_f32, k_mul_f32, k_scale_f32, k_add_bias_f32, k_silu_f32, k_silu_mul_f32,
            k_gelu_tanh_f32, k_rmsnorm_f32, k_rope_f32, k_attention, k_argmax_f32, k_attn_combine,
            k_attn_fa64, k_attn_fa128, k_rmsnorm_rows;
    CUfunction        k_linear[CU_W_COUNT];
    CUfunction        k_gemm[CU_W_COUNT];
    CUfunction        k_gemvq[CU_W_COUNT];  /* int8 decode GEMV; 0 for F32/F16 */
    CUfunction        k_mmq[CU_W_COUNT];    /* int8 tensor-core prefill; 0 for F32/F16 */
    CUfunction        k_gemvq1[CU_W_COUNT]; /* the same for m == 1, GQ_WARPS warps a row */
    CUfunction        k_quant_q8;
    CUfunction        k_gemm2[CU_W_COUNT]; /* prefill v2 on f16 x */
    CUfunction        k_x_f16;
    struct cu_pinned *pinned;
    size_t            n_pinned, cap_pinned;
    struct cu_weight *weights;
    size_t            n_weights, cap_weights;
    /* VRAM for the host-pointer linear kernels' x and y and for argmax's
     * index, grown on demand, freed at destroy. */
    CUdeviceptr stage;
    size_t      stage_bytes;
    CUdeviceptr q8; /* int8 activations + scales for k_gemvq */
    size_t      q8_bytes;
    CUdeviceptr argmax_out;
    int         cc_major, cc_minor;
    char        name[CU_NAME_MAX];
};

/* Where a buffer's bytes live. */
enum cu_buf_kind : uint32_t {
    CU_BUF_DEVICE,  /* VRAM (cuMemAlloc): dev only, no host mapping */
    CU_BUF_HOST,    /* pinned host memory mapped into the device (cuMemHostAlloc) */
    CU_BUF_MANAGED, /* unified memory: one address, pages migrate (cuMemAllocManaged) */
    CU_BUF_ALIAS,   /* external host memory (buffer_create_aliased): host only */
};
static_assert(sizeof(enum cu_buf_kind) == sizeof(uint32_t));

struct geist_buffer {
    struct cu_state       *owner;
    enum cu_buf_kind       kind;
    bool                   view; /* a slice of another buffer: frees nothing */
    CUdeviceptr            dev;  /* 0 for CU_BUF_ALIAS */
    void                  *host; /* nullptr for CU_BUF_DEVICE */
    size_t                 bytes;
    enum geist_buffer_role role;
    unsigned int           memory_flags;
};
