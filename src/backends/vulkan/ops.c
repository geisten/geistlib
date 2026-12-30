/*
 * src/backends/vulkan/ops.c — op implementations, resolver, probe, and the descriptor.
 *
 * Layer: BACKEND (vulkan).
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "vk_internal.h"
#include "backend_tables.h"

#include "checked.h"
#include "hadamard.h" /* host fallback of hadamard_rotate */
#include "linear_ref.h"
#include "par.h"
#include "sigmoid.h"
#include "tensor_view.h" /* geist_tensor_elems: checked element count */

/* Everything the backend knows per weight dtype, in one place (#465): the
 * file block, how the VRAM copy lays it out, the (matvec, matmul) pipeline
 * pair and the embedding gather's dtype code. A dtype not listed has no GPU
 * path at all; one with has_linear false is only gathered (embedding).
 *
 * Layouts of the VRAM copy:
 *   VERBATIM  the file blocks as they are;
 *   PAD216    Q6_K's 210-byte blocks padded to 216 so every field is 4-byte
 *             aligned (VK_Q6K_GPU_BLOCK);
 *   SOA       struct-of-arrays: every block's quant bytes back to back, then
 *             one f16 scale per block (padded to a whole word). Same bytes
 *             per block as the file, but each lane's quant load is
 *             contiguous and word-aligned. See mv_legacy.glsl. scale_first
 *             says where the scale sits in the file block (ggml's TQ2_0
 *             keeps it last); e8m0_scale that it is one E8M0 byte, not an
 *             f16 (MXFP4, #499);
 *   DENSE     not block-quantized (F32): n_in elements of elem_bytes.
 *
 * block_elems also sets `blocks_per_row` in the push block and the shape
 * rule the resolver enforces (n_in % block_elems == 0); the f32 kernels
 * ignore blocks_per_row, so DENSE keeps 256 there. */
enum vk_layout : uint32_t { VK_LAYOUT_VERBATIM, VK_LAYOUT_PAD216, VK_LAYOUT_SOA, VK_LAYOUT_DENSE };
static_assert(sizeof(enum vk_layout) == sizeof(uint32_t));

struct vk_dtype {
    enum geist_dtype dtype;
    uint32_t         block_elems;
    uint32_t         block_bytes; /* file bytes per block; DENSE: bytes per element */
    enum vk_layout   layout;
    bool             scale_first;
    bool             has_linear;
    enum vk_pipe     mv, mm;
    int32_t          embed_code; /* VK_EMBED_DT_* (vk_limits.h), -1: none */
    bool             e8m0_scale; /* SOA: one-byte scales (MXFP4) */
};

static const struct vk_dtype vk_dtypes[] = {
        {GEIST_DTYPE_F32,
         256,
         sizeof(float),
         VK_LAYOUT_DENSE,
         false,
         true,
         VK_PIPE_MATVEC_F32,
         VK_PIPE_MATMUL_F32,
         VK_EMBED_DT_F32,
         false},
        {GEIST_DTYPE_F16,
         1,
         2,
         VK_LAYOUT_DENSE,
         false,
         false,
         VK_PIPE_COUNT,
         VK_PIPE_COUNT,
         VK_EMBED_DT_F16,
         false},
        {GEIST_DTYPE_BF16,
         1,
         2,
         VK_LAYOUT_DENSE,
         false,
         false,
         VK_PIPE_COUNT,
         VK_PIPE_COUNT,
         VK_EMBED_DT_BF16,
         false},
        {GEIST_DTYPE_Q4_0,
         Q4_0_BLOCK_ELEMS,
         Q4_0_BLOCK_BYTES,
         VK_LAYOUT_SOA,
         true,
         true,
         VK_PIPE_MATVEC_Q4_0,
         VK_PIPE_MATMUL_Q4_0,
         VK_EMBED_DT_Q4_0,
         false},
        {GEIST_DTYPE_Q4_1,
         Q4_1_BLOCK_ELEMS,
         Q4_1_BLOCK_BYTES,
         VK_LAYOUT_VERBATIM,
         false,
         true,
         VK_PIPE_MATVEC_Q4_1,
         VK_PIPE_MATMUL_Q4_1,
         VK_EMBED_DT_Q4_1,
         false},
        {GEIST_DTYPE_Q8_0,
         Q8_0_BLOCK_ELEMS,
         Q8_0_BLOCK_BYTES,
         VK_LAYOUT_SOA,
         true,
         true,
         VK_PIPE_MATVEC_Q8_0,
         VK_PIPE_MATMUL_Q8_0,
         VK_EMBED_DT_Q8_0,
         false},
        {GEIST_DTYPE_Q4_K,
         Q4_K_BLOCK_ELEMS,
         Q4_K_BLOCK_BYTES,
         VK_LAYOUT_VERBATIM,
         false,
         true,
         VK_PIPE_MATVEC_Q4K,
         VK_PIPE_MATMUL_Q4K,
         VK_EMBED_DT_Q4_K,
         false},
        {GEIST_DTYPE_Q5_K,
         Q5_K_BLOCK_ELEMS,
         Q5_K_BLOCK_BYTES,
         VK_LAYOUT_VERBATIM,
         false,
         true,
         VK_PIPE_MATVEC_Q5K,
         VK_PIPE_MATMUL_Q5K,
         VK_EMBED_DT_Q5_K,
         false},
        {GEIST_DTYPE_Q6_K,
         Q6_K_BLOCK_ELEMS,
         Q6_K_BLOCK_BYTES,
         VK_LAYOUT_PAD216,
         false,
         true,
         VK_PIPE_MATVEC_Q6K,
         VK_PIPE_MATMUL_Q6K,
         VK_EMBED_DT_Q6_K,
         false},
        {GEIST_DTYPE_PQ2_0,
         PQ2_0_BLOCK_ELEMS,
         PQ2_0_BLOCK_BYTES,
         VK_LAYOUT_SOA,
         true,
         true,
         VK_PIPE_MATVEC_PQ2_0,
         VK_PIPE_MATMUL_PQ2_0,
         VK_EMBED_DT_PQ2_0,
         false},
        {GEIST_DTYPE_TQ2_0,
         TQ2_0_BLOCK_ELEMS,
         TQ2_0_BLOCK_BYTES,
         VK_LAYOUT_SOA,
         false,
         true,
         VK_PIPE_MATVEC_TQ2_0,
         VK_PIPE_MATMUL_TQ2_0,
         -1,
         false},
        /* #499: DeepSeek-V2-Lite's down experts, GPT-OSS's experts */
        {GEIST_DTYPE_Q5_0,
         Q5_0_BLOCK_ELEMS,
         Q5_0_BLOCK_BYTES,
         VK_LAYOUT_SOA,
         true,
         true,
         VK_PIPE_MATVEC_Q5_0,
         VK_PIPE_MATMUL_Q5_0,
         -1,
         false},
        {GEIST_DTYPE_MXFP4,
         MXFP4_BLOCK_ELEMS,
         MXFP4_BLOCK_BYTES,
         VK_LAYOUT_SOA,
         true,
         true,
         VK_PIPE_MATVEC_MXFP4,
         VK_PIPE_MATMUL_MXFP4,
         -1,
         true},
};

/* The table row of `dt`, or nullptr when the backend has no GPU path. */
static const struct vk_dtype *vk_dtype_of(enum geist_dtype dt) {
    for (size_t i = 0; i < sizeof vk_dtypes / sizeof vk_dtypes[0]; i++) {
        if (vk_dtypes[i].dtype == dt) {
            return &vk_dtypes[i];
        }
    }
    return nullptr;
}

/* The table row of `dt` when it has GPU linear kernels, else nullptr. */
static const struct vk_dtype *vk_linear_dtype(enum geist_dtype dt) {
    const struct vk_dtype *d = vk_dtype_of(dt);
    return d != nullptr && d->has_linear ? d : nullptr;
}

/* Fewest batch rows the register tile below takes: one of its workgroups
 * dequantizes 128 weight rows whether its 64 batch rows are filled or not.
 * On the Ryzen 9950X's integrated Radeon a 2048 x 2048 Q4_K GEMM of 16 rows
 * takes 0.89 ms in the tile and 1.02 ms in the register-tiled kernel, whose
 * time falls with the rows (0.56 ms at 8; runs 4026, 4027, 4030). */
constexpr uint32_t VK_MM_RT_MIN_ROWS = 16;

/* The pipe that runs GEMM `pipe` on a GPU without cooperative matrices
 * (#588), or VK_PIPE_COUNT to keep `pipe`: Q4_K, Q5_K, Q6_K and Q8_0 in a
 * 128 x 64 register tile (mm_rt.glsl), which copies a tile's weights and
 * batch rows into shared memory once per k-step. The register-tiled kernels
 * read every batch row from the scratch buffer once per weight row: on the
 * Ryzen 9950X's integrated Radeon OLMoE-1B-7B's 2048 x 2048 Q4_K GEMMs ran
 * at 130 GFLOPS over 512 rows, and run at 340 in the tile (runs 4026, 4030).
 * The tile uses no subgroup operations, so it also runs where the
 * register-tiled kernels cannot (subgroups that are not 32 lanes and cannot
 * be pinned). A Q8_0 GEMM of at most 2^15 outputs stays with
 * vk_q8_0_narrow's matvec per batch row.
 * x_offset and x_stride in floats, w_offset in bytes, as in struct vk_push. */
static enum vk_pipe vk_linear_rt(const struct vk_state *st,
                                 enum vk_pipe           pipe,
                                 size_t                 rows,
                                 size_t                 n_in,
                                 size_t                 n_out,
                                 size_t                 x_offset,
                                 size_t                 x_stride,
                                 size_t                 w_offset) {
    const enum vk_pipe rt = pipe == VK_PIPE_MATMUL_Q4K    ? VK_PIPE_MM_Q4K_RT
                            : pipe == VK_PIPE_MATMUL_Q5K  ? VK_PIPE_MM_Q5K_RT
                            : pipe == VK_PIPE_MATMUL_Q6K  ? VK_PIPE_MM_Q6K_RT
                            : pipe == VK_PIPE_MATMUL_Q8_0 ? VK_PIPE_MM_Q8_0_RT
                                                          : VK_PIPE_COUNT;
    if (rt == VK_PIPE_COUNT || st->pipes[rt] == VK_NULL_HANDLE || rows < VK_MM_RT_MIN_ROWS ||
        n_in % 32u != 0 || x_offset % 4u != 0 || x_stride % 4u != 0 || w_offset % 16u != 0 ||
        (rt == VK_PIPE_MM_Q8_0_RT && rows <= ((size_t) 1 << 15) / (n_out != 0 ? n_out : 1))) {
        return VK_PIPE_COUNT;
    }
    return rt;
}

[[nodiscard]] static enum geist_status vk_dispatch_linear(struct geist_backend *be,
                                                          enum vk_pipe          pipe,
                                                          struct geist_buffer  *wbuf,
                                                          const float          *x,
                                                          float                *y,
                                                          size_t                m,
                                                          size_t                n_in,
                                                          size_t                n_out,
                                                          size_t                blocks_per_row) {
    struct vk_state *st = be->state;
    size_t           x_bytes, y_bytes;
    uint32_t         n_in32, n_out32, bpr32, m32;
    if (ckd_mul(&x_bytes, m, n_in) || ckd_mul(&x_bytes, x_bytes, sizeof(float)) ||
        ckd_mul(&y_bytes, m, n_out) || ckd_mul(&y_bytes, y_bytes, sizeof(float)) ||
        vk_ckd_u32(n_in, &n_in32) || vk_ckd_u32(n_out, &n_out32) ||
        vk_ckd_u32(blocks_per_row, &bpr32) || vk_ckd_u32(m, &m32)) {
        return vk_too_wide(be, "linear");
    }
    vk_seq_flush(st); /* host x/y round-trip — must not interleave with a batch */
    /* x_stage: the GPU reads it hot (GEMM B tiles), the host only writes —
     * SCRATCH role makes it BAR-eligible. y_stage stays in system RAM
     * (the host reads results back; CPU reads from BAR are uncached). */
    enum geist_status s = vk_stage_reserve_role(be, &st->x_stage, x_bytes, GEIST_BUFFER_SCRATCH);
    if (s == GEIST_OK) {
        s = vk_stage_reserve(be, &st->y_stage, y_bytes);
    }
    if (s != GEIST_OK) {
        return s;
    }
    memcpy(st->x_stage->mapped, x, x_bytes);

    const VkDescriptorBufferInfo binfo[3] = {
            {.buffer = st->x_stage->buf, .range = VK_WHOLE_SIZE},
            {.buffer = wbuf->buf, .range = VK_WHOLE_SIZE},
            {.buffer = st->y_stage->buf, .range = VK_WHOLE_SIZE},
    };
    const struct vk_push push = {.n_in           = n_in32,
                                 .n_out          = n_out32,
                                 .blocks_per_row = bpr32,
                                 .rows           = m32,
                                 .x_stride       = n_in32,
                                 .y_stride       = n_out32};
    s                         = vk_gemm_dispatch(be, pipe, binfo, nullptr, &push);
    if (s != GEIST_OK) {
        return s;
    }
    vk_seq_flush(st);
    if (st->seq_failed) {
        /* y_stage holds no result of this dispatch. The flag stays set: the
         * resolved kernels have no status, so the next readback reports it. */
        geist_backend_set_error(be, GEIST_E_BACKEND, "vulkan: a submitted batch failed");
        return GEIST_E_BACKEND;
    }
    memcpy(y, st->y_stage->mapped, y_bytes);
    return GEIST_OK;
}

/* Resolver-installed kernels. The signature has no error path — failures
 * report to stderr and zero y so a defect is loud in the parity gate
 * rather than silent garbage. */
static void vk_linear_run(size_t                     m,
                          const float               *x,
                          const struct geist_weight *w,
                          struct geist_backend      *be,
                          float                     *y) {
    struct vk_state     *st   = be->state;
    struct geist_buffer *wbuf = vk_weight_lookup(st, w->raw);
    const size_t         n_in = (size_t) w->n_in, n_out = (size_t) w->n_out;
    /* Only dtypes vk_resolve_weight installed these kernels for get here. */
    const struct vk_dtype *ld = vk_linear_dtype((enum geist_dtype) w->dtype);
    if (ld != nullptr && m > 1 && !st->gemm_sg32 &&
        vk_linear_rt(st, ld->mm, m, n_in, n_out, 0, n_in, 0) == VK_PIPE_COUNT) {
        /* The register-tiled GEMM shaders hard-assume 32-lane subgroups;
         * on a device that can neither run nor pin them at 32 (lavapipe:
         * 8 lanes only) they compute garbage. The matvec kernels are
         * subgroup-size-agnostic, so loop them: correct everywhere. The
         * register tile of vk_linear_rt is too, where it applies. */
        for (size_t r = 0; r < m; r++) {
            vk_linear_run(1, x + r * n_in, w, be, y + r * n_out);
        }
        return;
    }
    if (ld == nullptr || wbuf == nullptr ||
        vk_dispatch_linear(
                be, m == 1 ? ld->mv : ld->mm, wbuf, x, y, m, n_in, n_out, n_in / ld->block_elems) !=
                GEIST_OK) {
        fprintf(stderr,
                "geist vulkan: linear dispatch failed (%s) — zeroing output\n",
                geist_backend_errmsg(be));
        memset(y, 0, m * n_out * sizeof(float));
    }
}

/* The m == 1 entry of the host-pointer kernels (vk_linear_run is linear_mN). */
static void
vk_w_m1(const float *x, const struct geist_weight *w, struct geist_backend *be, float *y) {
    vk_linear_run(1, x, w, be, y);
}

/* ---- CPU fallback for dtypes without a GPU kernel (F16/BF16/...) -------
 * geist_linear_ref (common/linear_ref.c), split over output rows with
 * geist_par_for, so mixed-dtype GGUFs still load. Its numerics are
 * cpu_scalar's. */

/* Output rows per work item. */
constexpr size_t VK_HOST_ROWS = 64;

/* One vk_w_cpu_mN call, for vk_host_rows. */
struct vk_host_rows_job {
    const struct geist_weight *w;
    const float               *xs;
    size_t                     m, n_out;
    float                     *ys;
};

/* Work items [t0, t1): output rows [t0 * VK_HOST_ROWS, t1 * VK_HOST_ROWS). */
static void vk_host_rows(void *ctx, size_t t0, size_t t1) {
    const struct vk_host_rows_job *job   = ctx;
    const struct geist_weight     *w     = job->w;
    const float                   *xs    = job->xs;
    const size_t                   m     = job->m;
    const size_t                   n_out = job->n_out;
    float                         *ys    = job->ys;
    for (size_t j0 = t0 * VK_HOST_ROWS; j0 < n_out && j0 < t1 * VK_HOST_ROWS; j0 += VK_HOST_ROWS) {
        const size_t nj = n_out - j0 < VK_HOST_ROWS ? n_out - j0 : VK_HOST_ROWS;
        geist_linear_ref_rows(m, j0, nj, n_out, xs, w, ys + j0);
    }
}

static void vk_w_cpu_mN(size_t                     m,
                        const float               *x,
                        const struct geist_weight *w,
                        struct geist_backend      *be,
                        float                     *y) {
    struct vk_state *st    = be->state;
    const size_t     n_in  = (size_t) w->n_in;
    const size_t     n_out = (size_t) w->n_out;
    st->fallbacks[VK_FB_HOST_LINEAR]++;
    if (!st->host_weights_noted) {
        st->host_weights_noted = true;
        fprintf(stderr,
                "geist vulkan: %zu weight(s), %zu MiB, run on the host row-dequant path "
                "(no GPU kernel for their dtype or row length)\n",
                st->host_weights,
                st->host_weight_bytes >> 20);
    }
    /* x and y are mapped backend buffers, which sit in the BAR window when
     * the device has one: uncached for the CPU. The kernel reads every x
     * element once per output row, so it runs on cached copies (#675: read
     * in place, one Qwen3-0.6B decode step took tens of seconds). The copies
     * live in the backend state (grown on demand, freed at destroy), so the
     * resolved kernels are allocation-free in steady state; a failed grow
     * zeroes y and says why instead of leaving it unwritten. */
    size_t need = 0, need_bytes = 0;
    if (ckd_mul(&need, m, n_in + n_out) || ckd_mul(&need_bytes, need, sizeof(float))) {
        geist_backend_set_error(be, GEIST_E_OOM, "vulkan: host linear scratch size overflows");
        memset(y, 0, m * n_out * sizeof(float));
        return;
    }
    if (st->cpu_row_cap < need) {
        float *bigger = geist_backend_alloc(be, need_bytes, OPTIMAL_ALIGNMENT);
        if (bigger == nullptr) {
            geist_backend_set_error(be, GEIST_E_OOM, "vulkan: host linear scratch alloc failed");
            memset(y, 0, m * n_out * sizeof(float));
            return;
        }
        geist_backend_free(be, st->cpu_row);
        st->cpu_row     = bigger;
        st->cpu_row_cap = need;
    }
    float *xs = st->cpu_row;
    float *ys = xs + m * n_in;
    memcpy(xs, x, m * n_in * sizeof(float));
    struct vk_host_rows_job job = {.w = w, .xs = xs, .m = m, .n_out = n_out, .ys = ys};
    geist_par_for((n_out + VK_HOST_ROWS - 1) / VK_HOST_ROWS, vk_host_rows, &job);
    memcpy(y, ys, m * n_out * sizeof(float));
}

static void
vk_w_cpu_m1(const float *x, const struct geist_weight *w, struct geist_backend *be, float *y) {
    vk_w_cpu_mN(1, x, w, be, y);
}

/* Install the host row-dequant kernels on `w`, or refuse them under
 * GEIST_VK_STRICT=1. Counted so the first host linear can say how much of
 * the model left the GPU (#474). */
[[nodiscard]] static enum geist_status vk_resolve_host(struct geist_backend *be,
                                                       struct geist_weight  *w) {
    struct vk_state *st = be->state;
    if (!geist_linear_ref_decodes(w->dtype)) {
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "vulkan: no kernel for weight dtype %u (%dx%d)",
                                (unsigned) w->dtype,
                                (int) w->n_out,
                                (int) w->n_in);
        return GEIST_E_UNSUPPORTED;
    }
    if (st->strict) {
        geist_backend_set_error(be,
                                GEIST_E_BACKEND,
                                "vulkan: GEIST_VK_STRICT=1 and weight dtype %u (%dx%d) has no "
                                "GPU kernel",
                                (unsigned) w->dtype,
                                (int) w->n_out,
                                (int) w->n_in);
        return GEIST_E_BACKEND;
    }
    st->host_weights++;
    st->host_weight_bytes += w->raw_nbytes;
    w->linear_m1 = vk_w_cpu_m1;
    w->linear_mN = vk_w_cpu_mN;
    return GEIST_OK;
}

/* ---- resolve_weight: upload GPU-supported dtypes to VRAM, register,     */
/*      install kernels; CPU fallback for the rest.                        */

/* GPU copies of Q6_K are repacked to 216-byte blocks (210 + 6 pad) so
 * every field sits 4-byte aligned and the kernels use word loads. */
constexpr int VK_Q6K_GPU_BLOCK = 216;

/* Bytes of an SOA copy of n_blocks blocks with qbytes quant bytes each:
 * the quants, then the scales of sbytes each (f16: 2, E8M0: 1) padded to a
 * whole word. true on overflow. */
[[nodiscard]] static bool vk_soa_bytes(size_t n_blocks, size_t qbytes, size_t sbytes, size_t *out) {
    size_t q, sc;
    if (ckd_mul(&q, n_blocks, qbytes) || ckd_mul(&sc, n_blocks, sbytes) ||
        geist_ckd_round_up_pow2(sc, 4, &sc) || ckd_add(out, q, sc)) {
        return true;
    }
    return false;
}

/* Bytes of the VRAM copy, or 0 on overflow / a dtype without a linear. */
[[nodiscard]] static size_t vk_weight_bytes(const struct geist_weight *w) {
    const struct vk_dtype *d = vk_dtype_of((enum geist_dtype) w->dtype);
    if (d == nullptr || !d->has_linear) {
        return 0;
    }
    const size_t n_in = (size_t) w->n_in, n_out = (size_t) w->n_out;
    size_t       blocks = 0, bytes = 0;
    bool         ovf = false;
    switch (d->layout) {
    case VK_LAYOUT_DENSE:
        ovf = ckd_mul(&blocks, n_out, n_in) || ckd_mul(&bytes, blocks, (size_t) d->block_bytes);
        break;
    case VK_LAYOUT_VERBATIM:
        ovf = ckd_mul(&blocks, n_out, n_in / d->block_elems) ||
              ckd_mul(&bytes, blocks, (size_t) d->block_bytes);
        break;
    case VK_LAYOUT_PAD216:
        ovf = ckd_mul(&blocks, n_out, n_in / d->block_elems) ||
              ckd_mul(&bytes, blocks, (size_t) VK_Q6K_GPU_BLOCK);
        break;
    case VK_LAYOUT_SOA: {
        const size_t sb = d->e8m0_scale ? 1 : 2;
        ovf             = ckd_mul(&blocks, n_out, n_in / d->block_elems) ||
                          vk_soa_bytes(blocks, (size_t) d->block_bytes - sb, sb, &bytes);
        break;
    }
    }
    return ovf ? 0 : bytes;
}

/* One vk_repack_weight call, for the block bodies below. */
struct vk_repack_job {
    const uint8_t *src;
    uint8_t       *packed, *sc;
    size_t         bb, qbytes, qskip, scoff, sbytes;
};

/* Blocks [i0, i1) into the 216-byte padded layout. */
static void vk_repack_pad216(void *ctx, size_t i0, size_t i1) {
    const struct vk_repack_job *job    = ctx;
    const uint8_t              *src    = job->src;
    uint8_t                    *packed = job->packed;
    const size_t                bb     = job->bb;
    for (size_t i = i0; i < i1; ++i) {
        memcpy(packed + i * VK_Q6K_GPU_BLOCK, src + i * bb, bb);
        memset(packed + i * VK_Q6K_GPU_BLOCK + bb, 0, VK_Q6K_GPU_BLOCK - bb);
    }
}

/* Blocks [i0, i1) into the quants-then-scales layout. */
static void vk_repack_soa(void *ctx, size_t i0, size_t i1) {
    const struct vk_repack_job *job    = ctx;
    const uint8_t              *src    = job->src;
    uint8_t                    *qs     = job->packed;
    uint8_t                    *sc     = job->sc;
    const size_t                bb     = job->bb;
    const size_t                qbytes = job->qbytes;
    const size_t                qskip  = job->qskip;
    const size_t                scoff  = job->scoff;
    const size_t                sbytes = job->sbytes;
    for (size_t i = i0; i < i1; ++i) {
        memcpy(qs + i * qbytes, src + i * bb + qskip, qbytes);
        memcpy(sc + i * sbytes, src + i * bb + scoff, sbytes);
    }
}

/* Source layout -> GPU layout for the dtypes that are not uploaded verbatim.
 * `bytes` is vk_weight_bytes(w). Returns a heap block of `bytes` bytes
 * (caller frees), or nullptr when the dtype uploads as-is; `*failed` is set
 * when a repack was needed but the allocation failed. */
[[nodiscard]] static uint8_t *
vk_repack_weight(const struct geist_weight *w, size_t bytes, bool *failed) {
    const struct vk_dtype *d   = vk_dtype_of((enum geist_dtype) w->dtype);
    const uint8_t         *src = (const uint8_t *) w->raw;
    *failed                    = false;
    if (d == nullptr || (d->layout != VK_LAYOUT_PAD216 && d->layout != VK_LAYOUT_SOA)) {
        return nullptr;
    }
    const size_t bb = d->block_bytes;
    /* n_out * blocks_per_row, which vk_weight_bytes already proved fits. */
    const size_t n_blocks = (size_t) w->n_out * ((size_t) w->n_in / d->block_elems);
    uint8_t     *packed   = heap_alloc_aligned(bytes, 64);
    if (packed == nullptr) {
        *failed = true;
        return nullptr;
    }
    struct vk_repack_job job = {.src = src, .packed = packed, .bb = bb};
    if (d->layout == VK_LAYOUT_PAD216) {
        geist_par_for(n_blocks, vk_repack_pad216, &job);
        return packed;
    }
    job.sbytes = d->e8m0_scale ? 1 : 2;
    job.qbytes = bb - job.sbytes;
    job.qskip  = d->scale_first ? job.sbytes : 0;
    job.scoff  = d->scale_first ? 0 : job.qbytes;
    job.sc     = packed + n_blocks * job.qbytes;
    memset(job.sc + n_blocks * job.sbytes,
           0,
           bytes - n_blocks * job.qbytes - n_blocks * job.sbytes); /* word pad */
    geist_par_for(n_blocks, vk_repack_soa, &job);
    return packed;
}

/* linear_t stages up to VK_MAX_M rows of x into the device x ring. Check that
 * against this weight's n_in at load, so a batch that cannot fit fails the load
 * instead of turning into a per-call UNSUPPORTED and a silent host linear, and
 * create the ring and the argmax word here, off the hot path (#474). */
[[nodiscard]] static enum geist_status vk_ring_reserve(struct geist_backend *be, size_t n_in) {
    struct vk_state *st = be->state;
    size_t           need;
    if (ckd_mul(&need, (size_t) VK_MAX_M, n_in) || ckd_mul(&need, need, sizeof(float)) ||
        need > VK_XRING_CAP) {
        geist_backend_set_error(be,
                                GEIST_E_INVALID_ARG,
                                "vulkan: n_in=%zu at max_m=%d does not fit the %u MB x ring",
                                n_in,
                                (int) VK_MAX_M,
                                (unsigned) (VK_XRING_CAP >> 20));
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = GEIST_OK;
    if (st->xring == nullptr) {
        s = vk_buffer_create(
                be, VK_XRING_CAP, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_DEVICE, &st->xring);
    }
    if (s == GEIST_OK && st->argmax_out == nullptr) {
        s = vk_buffer_create(be, 16, GEIST_BUFFER_STAGING, GEIST_MEMORY_AUTO, &st->argmax_out);
    }
    return s;
}

[[nodiscard]] static enum geist_status vk_resolve_weight(struct geist_backend *be,
                                                         struct geist_weight  *w) {
    struct vk_state *st = be->state;
    if (w == nullptr || w->raw == nullptr || w->n_in <= 0 || w->n_out <= 0 || w->raw_nbytes == 0u) {
        return GEIST_E_INVALID_ARG;
    }
    if (st->bare) {
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "vulkan: GEIST_VK_DECKNET_ONLY=1, this backend has no model "
                                "pipelines");
        return GEIST_E_UNSUPPORTED;
    }
    /* vk_weight_bytes(w) below derives the upload size from the shape and
     * reads that many bytes out of `raw`, so a short source is read past
     * its end before it ever reaches the device. */
    if (!quant_weight_extent_ok(w)) {
        return GEIST_E_FORMAT;
    }
    const struct vk_dtype *ld = vk_linear_dtype((enum geist_dtype) w->dtype);
    if (ld == nullptr) {
        switch ((enum geist_dtype) w->dtype) {
        case GEIST_DTYPE_F16:
        case GEIST_DTYPE_BF16:
            /* No half-precision GPU kernel. A small matrix (Bonsai's BF16
             * ssm_alpha / ssm_beta, 48 x 5120) is refused so the arch widens
             * it to F32 at load (weight_load/layer_wiring.c, same rule as
             * metal) and it runs on the device; a large one keeps the host
             * row-dequant path below. Keep the cap in step with
             * widen_max_elems there. */
            if ((size_t) w->n_out * (size_t) w->n_in <= (4u << 20)) {
                return GEIST_E_UNSUPPORTED;
            }
            [[fallthrough]];
        case GEIST_DTYPE_Q3_K:
            return vk_resolve_host(be, w);
        case GEIST_DTYPE_F32:
        case GEIST_DTYPE_I8:
        case GEIST_DTYPE_U8:
        case GEIST_DTYPE_Q4_0:
        case GEIST_DTYPE_Q4_1:
        case GEIST_DTYPE_Q8_0:
        case GEIST_DTYPE_Q4_K:
        case GEIST_DTYPE_Q5_K:
        case GEIST_DTYPE_Q6_K:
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
        case GEIST_DTYPE_Q5_0:
        case GEIST_DTYPE_MXFP4:
        case GEIST_DTYPE_COUNT:
            break;
        }
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "vulkan: no kernel for weight dtype %u (%dx%d)",
                                (unsigned) w->dtype,
                                (int) w->n_out,
                                (int) w->n_in);
        return GEIST_E_UNSUPPORTED;
    }
    if (w->dtype != GEIST_DTYPE_F32 && (size_t) w->n_in % ld->block_elems != 0) {
        /* Row length is not a whole number of blocks: the GPU kernels index
         * by block. Every dtype but the two native k-quants keeps working
         * through the host path (geist_linear_ref). */
        if (w->dtype != GEIST_DTYPE_Q4_K && w->dtype != GEIST_DTYPE_Q6_K) {
            return vk_resolve_host(be, w);
        }
        return GEIST_E_UNSUPPORTED;
    }
    const enum geist_status rs = vk_ring_reserve(be, (size_t) w->n_in);
    if (rs != GEIST_OK) {
        return rs;
    }
    /* Upload to VRAM and register. An existing entry for the same host
     * pointer is REPLACED, not reused: the same address can carry new bytes
     * after a model reload (or a freed+remalloc'd test blob) — the latest
     * resolve is authoritative. Tied weights resolving twice re-upload the
     * same bytes once more at load time; harmless. */
    struct vk_weight_entry *slot  = vk_weight_entry_of(st, w->raw);
    const bool              fresh = slot == nullptr;
    if (fresh) {
        if (st->n_weights == st->cap_weights) {
            const size_t            cap = st->cap_weights == 0 ? 64 : st->cap_weights * 2;
            struct vk_weight_entry *nw =
                    geist_backend_alloc(be, cap * sizeof(*nw), alignof(struct vk_weight_entry));
            if (nw == nullptr) {
                return GEIST_E_OOM;
            }
            if (st->n_weights > 0) { /* weights is nullptr before the first grow */
                memcpy(nw, st->weights, st->n_weights * sizeof(*nw));
            }
            geist_backend_free(be, st->weights);
            st->weights     = nw;
            st->cap_weights = cap;
        }
        slot  = &st->weights[st->n_weights++];
        *slot = (struct vk_weight_entry) {0};
    }
    const size_t bytes = vk_weight_bytes(w);
    if (bytes == 0) {
        geist_backend_set_error(be, GEIST_E_FORMAT, "vulkan: weight size overflows");
        return GEIST_E_FORMAT;
    }
    /* A weight that does not fit the VRAM left over the reserve (or that the
     * driver refuses: another process may hold it) goes to host memory and
     * is read over the bus (#466): a 27B Q4_0 then runs on an 11 GiB card,
     * decode bound by PCIe for the spilled share. GEIST_MEMORY_HOST keeps it
     * out of the 256 MB BAR window the scratch pool needs. */
    struct geist_buffer *gpu   = nullptr;
    bool                 spill = (w->flags & GEIST_W_HOST) != 0 || !vk_weight_fits_vram(st, bytes);
    enum geist_status    s     = vk_buffer_create(
            be, bytes, GEIST_BUFFER_WEIGHT, spill ? GEIST_MEMORY_HOST : GEIST_MEMORY_DEVICE, &gpu);
    if (s == GEIST_E_OOM && !spill) {
        spill = true;
        s     = vk_buffer_create(be, bytes, GEIST_BUFFER_WEIGHT, GEIST_MEMORY_HOST, &gpu);
    }
    if (s == GEIST_OK && spill && (w->flags & GEIST_W_HOST) != 0) {
        st->requested_host_bytes += bytes; /* asked for (#78, #239), not a spill */
    } else if (s == GEIST_OK && spill) {
        if (st->spilled_weights++ == 0) {
            fprintf(stderr,
                    "geist vulkan: device memory is full (%zu MiB in use); further weights "
                    "go to host memory and are read over the bus (#466)\n",
                    st->vram_used >> 20);
        }
        st->spilled_weight_bytes += bytes;
    }
    if (s == GEIST_OK) {
        bool     failed = false;
        uint8_t *packed = vk_repack_weight(w, bytes, &failed);
        if (failed) {
            s = GEIST_E_OOM;
        } else if (packed != nullptr) {
            s = vk_buffer_upload(gpu, bytes, packed);
            safe_free((void **) &packed);
        } else {
            s = vk_buffer_upload(gpu, bytes, (const uint8_t *) w->raw);
        }
    }
    if (s != GEIST_OK) {
        if (gpu != nullptr) {
            vk_buffer_destroy(be, gpu);
        }
        if (fresh) {
            st->n_weights--; /* fresh slot never got a buffer — roll back */
        }
        return s;
    }
    if (slot->gpu != nullptr) {
        vk_buffer_destroy(be, slot->gpu); /* flushes: nothing in flight reads the tables */
        st->n_sel_tabs  = 0;              /* an address table may name the replaced copy */
        st->seltab_used = 0;
    }
    *slot = (struct vk_weight_entry) {.host = w->raw, .gpu = gpu};
    if (fresh) {
        s = vk_weight_index_add(be, (size_t) (slot - st->weights));
        if (s != GEIST_OK) {
            vk_buffer_destroy(be, gpu);
            st->n_weights--; /* unindexed: never reachable, roll back */
            geist_backend_set_error(be, GEIST_E_OOM, "vulkan: weight index alloc failed");
            return s;
        }
    }
    w->linear_m1 = vk_w_m1;
    w->linear_mN = vk_linear_run;
    return GEIST_OK;
}

/* 256-lane workgroups covering n (already narrowed through vk_ckd_u32). */
static uint32_t vk_groups(uint32_t n) {
    return n / 256u + (n % 256u != 0u ? 1u : 0u);
}

/* Dispatch geometry of the linear pipes (rows per workgroup: vk_limits.h).
 * Register-tiled quant GEMMs: 8 output rows x 32 batch rows;
 * matmul_q6k / matmul_f32: 4 x 16. */
uint32_t vk_linear_gx(enum vk_pipe pipe, uint32_t n_out) {
    /* A partial map over ~100 pipes: not an enum switch on purpose (#346). */
    switch ((uint32_t) pipe) {
    case VK_PIPE_MATVEC_Q4K:
    case VK_PIPE_MATVEC_Q6K:
    case VK_PIPE_MATVEC_Q4_0:
    case VK_PIPE_MATVEC_Q4_1:
    case VK_PIPE_MATVEC_Q8_0:
    case VK_PIPE_MATVEC_Q5K:
    case VK_PIPE_MATVEC_TQ2_0:
    case VK_PIPE_MATVEC_Q5_0:
    case VK_PIPE_MATVEC_MXFP4:
        return (n_out + VK_MV_ROWS_PER_WG - 1u) / VK_MV_ROWS_PER_WG;
    case VK_PIPE_MATMUL_Q4K:
    case VK_PIPE_MATMUL_TQ2_0:
    case VK_PIPE_MATMUL_PQ2_0:
    case VK_PIPE_MATMUL_Q4_0:
    case VK_PIPE_MATMUL_Q4_1:
    case VK_PIPE_MATMUL_Q8_0:
    case VK_PIPE_MATMUL_Q5K:
    case VK_PIPE_MATMUL_Q5_0:
    case VK_PIPE_MATMUL_MXFP4:
        return (n_out + VK_MM_ROWS_PER_WG - 1u) / VK_MM_ROWS_PER_WG;
    case VK_PIPE_MATVEC_PQ2_0:
        /* one row per lane x 8 k-slices (warps) */
        return (n_out + VK_MV_PQ2_0_ROWS_PER_WG - 1u) / VK_MV_PQ2_0_ROWS_PER_WG;
    case VK_PIPE_MATMUL_Q6K:
    case VK_PIPE_MATMUL_F32:
        return (n_out + VK_MM_SMALL_ROWS_PER_WG - 1u) / VK_MM_SMALL_ROWS_PER_WG;
    default:
        return n_out;
    }
}

uint32_t vk_linear_gy(enum vk_pipe pipe, uint32_t m) {
    /* A partial map over ~100 pipes: not an enum switch on purpose (#346). */
    switch ((uint32_t) pipe) {
    case VK_PIPE_MATMUL_Q4K:
    case VK_PIPE_MATMUL_Q4_0:
    case VK_PIPE_MATMUL_Q4_1:
    case VK_PIPE_MATMUL_Q8_0:
    case VK_PIPE_MATMUL_Q5K:
    case VK_PIPE_MATMUL_TQ2_0:
    case VK_PIPE_MATMUL_PQ2_0:
    case VK_PIPE_MATMUL_Q5_0:
    case VK_PIPE_MATMUL_MXFP4:
        return (m + VK_MM_TOKENS_PER_WG - 1u) / VK_MM_TOKENS_PER_WG;
    case VK_PIPE_MATMUL_Q6K:
    case VK_PIPE_MATMUL_F32:
        return (m + VK_MM_SMALL_TOKENS_PER_WG - 1u) / VK_MM_SMALL_TOKENS_PER_WG;
    default:
        return m;
    }
}

/* Reroute conforming quant GEMMs onto the tensor-core pipelines. */
void vk_linear_cm_route(struct vk_state *st,
                        enum vk_pipe    *pipe,
                        uint32_t         m,
                        uint32_t         n_in,
                        uint32_t         n_out,
                        uint32_t        *gx,
                        uint32_t        *gy) {
    /* The tensor-core tiles keep the native subgroup size (only the tiled
     * GEMMs are pinned to 32), and they were written for 32 lanes. */
    if (st->subgroup_size != 32u) {
        return;
    }
    /* F32 weights (Gemma 4's PLE projections) in the 128 x 128 frame (#658):
     * the register-tiled matmul_f32 ran them at under 1 TFLOPS */
    if (*pipe == VK_PIPE_MATMUL_F32) {
        if ((m & 15u) == 0 && n_out % 128u == 0 && n_in % 32u == 0 &&
            st->pipes[VK_PIPE_MM_F32_CM128] != VK_NULL_HANDLE) {
            *pipe = VK_PIPE_MM_F32_CM128;
            *gx   = n_out / 128u;
            *gy   = (m + 127u) / 128u;
        }
        return;
    }
    enum vk_pipe cm;
    if (*pipe == VK_PIPE_MATMUL_Q4K) {
        cm = VK_PIPE_MM_Q4K_CM;
    } else if (*pipe == VK_PIPE_MATMUL_Q6K) {
        cm = VK_PIPE_MM_Q6K_CM;
    } else if (*pipe == VK_PIPE_MATMUL_Q5K) {
        cm = VK_PIPE_MM_Q5K_CM;
    } else if (*pipe == VK_PIPE_MATMUL_Q4_1) {
        cm = VK_PIPE_MM_Q4_1_CM;
    } else if (*pipe == VK_PIPE_MATMUL_Q8_0) {
        cm = VK_PIPE_MM_Q8_0_CM;
    } else if (*pipe == VK_PIPE_MATMUL_Q4_0) {
        cm = VK_PIPE_MM_Q4_0_CM;
    } else if (*pipe == VK_PIPE_MATMUL_TQ2_0) {
        cm = VK_PIPE_MM_TQ2_0_CM;
    } else if (*pipe == VK_PIPE_MATMUL_Q5_0) {
        cm = VK_PIPE_MM_Q5_0_CM; /* #499: the 64 x 64 legacy frame */
    } else if (*pipe == VK_PIPE_MATMUL_MXFP4) {
        cm = VK_PIPE_MM_MXFP4_CM;
    } else if (*pipe == VK_PIPE_MATMUL_PQ2_0) {
        /* 128-token tile from a full tile of tokens up; the 128 x 64 tile below
         * it (a 128-wide tile would run half empty at the default chunk of 64) */
        cm = m < 128u ? VK_PIPE_MM_PQ2_0_CM64
                      : (st->pq2_f32_acc ? VK_PIPE_MM_PQ2_0_CM_F32 : VK_PIPE_MM_PQ2_0_CM);
    } else {
        return;
    }
    /* PQ2_0 tiles cover 128 weight rows and 128 (or 64) tokens, the k-quant
     * and Q8_0 / Q4_0 / Q4_1 / TQ2_0 tiles 64 x 64 (TQ2_0 moves to its
     * 128 x 128 tile below) */
    const bool     pq2       = cm == VK_PIPE_MM_PQ2_0_CM || cm == VK_PIPE_MM_PQ2_0_CM_F32 ||
                               cm == VK_PIPE_MM_PQ2_0_CM64;
    const uint32_t tile_rows = pq2 ? 128u : 64u;
    const uint32_t tile_toks = cm == VK_PIPE_MM_PQ2_0_CM64 ? 64u : tile_rows;
    if ((m & 15u) != 0 || n_out % tile_rows != 0 || st->pipes[cm] == VK_NULL_HANDLE) {
        return;
    }
    /* small n_out starves the SMs on the 64-row tile — use the 32x32 one
     * (workgroup count is the wall clock at ~1 workgroup/SM). Only for small
     * batches: from 256 rows the 64 x 64 tile already has workgroups enough
     * (1536 x 512 -> 192) and is ~15-20 % faster end to end (#658). */
    const bool cm32 = cm == VK_PIPE_MM_Q4K_CM && n_out < 4096u && m < 256u &&
                      st->pipes[VK_PIPE_MM_Q4K_CM32] != VK_NULL_HANDLE;
    /* Q4_K / Q6_K / Q5_K in the 128 x 128 PQ2_0 frame (#658, #467): about
     * twice the throughput of the smaller tiles once it has workgroups enough,
     * but one of its workgroups costs the same however few tokens it holds,
     * while the smaller tiles' cost shrinks with n_out * m. Measured on an
     * RTX 2080 Ti across the Gemma 4 / Llama 3.2 / Qwen3.5 shapes: it wins
     * from n_out * m >= 3 * 2^16 against the 32 x 32 tile and from 5 * 2^16
     * against the 64 x 64 one. The legacy types' 64 x 64 tile dequantizes
     * more cheaply, so Q4_0 / Q8_0 / Q4_1 move only from 7 * 2^16 (at 128
     * tokens n_out 3584 and up win, e.g. Q8_0 1024 -> 3584: 116 -> 104 us;
     * 3072 x 128 and 6144 x 64 still lose by 3-25 %). */
    enum vk_pipe c128 = VK_PIPE_COUNT, sb = VK_PIPE_COUNT;
    uint64_t     c128_min = cm32 ? 3u << 16 : 5u << 16;
    /* A partial map over ~100 pipes: not an enum switch on purpose (#346). */
    switch ((uint32_t) cm) {
    case VK_PIPE_MM_Q4K_CM:
        c128 = VK_PIPE_MM_Q4K_CM128;
        sb   = VK_PIPE_MM_Q4K_CM128_SB;
        break;
    case VK_PIPE_MM_Q6K_CM:
        c128 = VK_PIPE_MM_Q6K_CM128;
        sb   = VK_PIPE_MM_Q6K_CM128_SB;
        break;
    case VK_PIPE_MM_Q5K_CM:
        c128 = VK_PIPE_MM_Q5K_CM128;
        sb   = VK_PIPE_MM_Q5K_CM128_SB;
        break;
    case VK_PIPE_MM_Q4_0_CM:
        c128     = VK_PIPE_MM_Q4_0_CM128;
        sb       = VK_PIPE_MM_Q4_0_CM128_SB;
        c128_min = 7u << 16;
        break;
    case VK_PIPE_MM_Q8_0_CM:
        c128     = VK_PIPE_MM_Q8_0_CM128;
        sb       = VK_PIPE_MM_Q8_0_CM128_SB;
        c128_min = 7u << 16;
        break;
    case VK_PIPE_MM_Q4_1_CM:
        c128     = VK_PIPE_MM_Q4_1_CM128;
        sb       = VK_PIPE_MM_Q4_1_CM128_SB;
        c128_min = 7u << 16;
        break;
    default:
        break;
    }
    if (c128 != VK_PIPE_COUNT && n_out % 128u == 0 && st->pipes[c128] != VK_NULL_HANDLE &&
        (uint64_t) n_out * m >= c128_min) {
        *pipe = c128;
        *gx   = n_out / 128u;
        *gy   = (m + 127u) / 128u;
        /* With more workgroups than the GPU has SMs, the single-buffered
         * variant (half the shared memory, two workgroups per SM) wins:
         * 20-45 % on an RTX 2080 Ti (68 SMs) from 72-80 workgroups up (Q4_0
         * 9216 x 128: 360 -> 260 us), 3-7 % slower at 64 and below, where
         * the SMs are not all busy anyway. */
        if (*gx * *gy > 64u && st->pipes[sb] != VK_NULL_HANDLE) {
            *pipe = sb;
        }
        return;
    }
    if (cm32) {
        *pipe = VK_PIPE_MM_Q4K_CM32;
        *gx   = n_out / 32u;
        *gy   = (m + 31u) / 32u;
        return;
    }
    /* TQ2_0 in the 128 x 128 PQ2_0 frame once it has workgroups enough: one
     * of its workgroups costs the same however few tokens it holds. Measured
     * on an RTX 2080 Ti with BitNet b1.58-large (prefill chunk 128): n_out
     * 4096 x 64 tokens wins on it, 1536 x 128 still loses (#467). */
    if (cm == VK_PIPE_MM_TQ2_0_CM && n_out % 128u == 0 &&
        st->pipes[VK_PIPE_MM_TQ2_0_CM128] != VK_NULL_HANDLE && (uint64_t) n_out * m >= 4u << 16) {
        *pipe = VK_PIPE_MM_TQ2_0_CM128;
        *gx   = n_out / 128u;
        *gy   = (m + 127u) / 128u;
        return;
    }
    *pipe = cm;
    *gx   = n_out / tile_rows;
    *gy   = (m + tile_toks - 1u) / tile_toks;
}

/* A Q8_0 GEMM of at most 2^15 outputs runs as a matvec per batch row
 * (matvec_q8_0_mt.comp, #467). The tiled GEMMs walk the whole k range in one
 * workgroup per tile, so a GEMM of few tiles is one long serial loop: Qwen3.5's
 * 32 x 2560 DeltaNet alpha / beta projections at 128 tokens took 164 us on the
 * register-tiled kernel (4 x 4 workgroups) and take 16 us this way; measured
 * on an RTX 2080 Ti, it also beats the 64 x 64 tensor-core tile up to
 * n_out * rows = 2^15 (256 x 128: 145 -> 91 us) and the register-tiled
 * m % 16 tails (2048 x 12: 106 -> 69 us). */
static bool vk_q8_0_narrow(const struct vk_state *st, enum vk_pipe pipe, const struct vk_push *p) {
    return pipe == VK_PIPE_MATMUL_Q8_0 && p->rows > 1 && p->rows <= 65535u &&
           (uint64_t) p->n_out * p->rows <= 1u << 15 && p->x_stride % 4u == 0 &&
           st->pipes[VK_PIPE_MATVEC_Q8_0_MT] != VK_NULL_HANDLE;
}

/* Dispatch one linear of push->rows batch rows through `pipe` (a matvec for
 * one row, else a register-tiled GEMM). The tensor-core kernels need a
 * multiple of 16 rows, so a GEMM whose row count is not one runs its leading
 * m & ~15 rows on the tensor cores and the tail on `pipe` — otherwise a
 * prompt that fits one chunk would miss them 15 times in 16. `acc` may be
 * nullptr (no hazard ranges); both halves are given the whole ranges, which
 * costs at most one barrier between them. */
[[nodiscard]] enum geist_status vk_gemm_dispatch(struct geist_backend         *be,
                                                 enum vk_pipe                  pipe,
                                                 const VkDescriptorBufferInfo *infos,
                                                 const struct vk_access       *acc,
                                                 const struct vk_push         *push) {
    struct vk_state   *st   = be->state;
    const uint32_t     m    = push->rows;
    const uint32_t     m_hi = m & ~15u;
    enum vk_pipe       cm   = pipe;
    uint32_t           gx   = vk_linear_gx(pipe, push->n_out);
    uint32_t           gy   = vk_linear_gy(pipe, m);
    const enum vk_pipe rt   = vk_linear_rt(
            st, pipe, m, push->n_in, push->n_out, push->x_offset, push->x_stride, push->w_offset);
    if (rt != VK_PIPE_COUNT) {
        return vk_seq_dispatch_acc(be,
                                   rt,
                                   infos,
                                   acc,
                                   push,
                                   sizeof(*push),
                                   (m + VK_MOE_MM_BN - 1u) / VK_MOE_MM_BN,
                                   (push->n_out + VK_MOE_MM_ROWS - 1u) / VK_MOE_MM_ROWS,
                                   1);
    }
    /* PQ2_0 at 2..15 tokens (speculative verify, #105): one weight decode
     * for all tokens on the tensor cores, every SM busy at 32 rows per
     * workgroup. */
    if (pipe == VK_PIPE_MATMUL_PQ2_0 && m >= 2u && m < 16u && st->subgroup_size == 32u &&
        push->n_in % 128u == 0 && push->x_offset % 4u == 0 && push->x_stride % 4u == 0 &&
        st->pipes[VK_PIPE_MM_PQ2_0_M16_CM] != VK_NULL_HANDLE) {
        return vk_seq_dispatch_acc(be,
                                   VK_PIPE_MM_PQ2_0_M16_CM,
                                   infos,
                                   acc,
                                   push,
                                   sizeof(*push),
                                   (push->n_out + 31u) / 32u,
                                   1,
                                   1);
    }
    if (vk_q8_0_narrow(st, pipe, push)) {
        return vk_seq_dispatch_acc(be,
                                   VK_PIPE_MATVEC_Q8_0_MT,
                                   infos,
                                   acc,
                                   push,
                                   sizeof(*push),
                                   vk_linear_gx(VK_PIPE_MATVEC_Q8_0, push->n_out),
                                   m,
                                   1);
    }
    if (m > 1 && m_hi != 0) {
        vk_linear_cm_route(st, &cm, m_hi, push->n_in, push->n_out, &gx, &gy);
    }
    if (cm == pipe) {
        return vk_seq_dispatch_acc(be, pipe, infos, acc, push, sizeof(*push), gx, gy, 1);
    }
    struct vk_push head = *push;
    head.rows           = m_hi;
    enum geist_status s = vk_seq_dispatch_acc(be, cm, infos, acc, &head, sizeof(head), gx, gy, 1);
    if (s != GEIST_OK || m_hi == m) {
        return s;
    }
    struct vk_push tail = *push;
    tail.rows           = m - m_hi;
    if (vk_ckd_u32((size_t) push->x_offset + (size_t) m_hi * push->x_stride, &tail.x_offset) ||
        vk_ckd_u32((size_t) push->y_offset + (size_t) m_hi * push->y_stride, &tail.y_offset)) {
        return vk_too_wide(be, "linear");
    }
    if (vk_q8_0_narrow(st, pipe, &tail)) {
        return vk_seq_dispatch_acc(be,
                                   VK_PIPE_MATVEC_Q8_0_MT,
                                   infos,
                                   acc,
                                   &tail,
                                   sizeof(tail),
                                   vk_linear_gx(VK_PIPE_MATVEC_Q8_0, push->n_out),
                                   tail.rows,
                                   1);
    }
    return vk_seq_dispatch_acc(be,
                               pipe,
                               infos,
                               acc,
                               &tail,
                               sizeof(tail),
                               vk_linear_gx(pipe, push->n_out),
                               vk_linear_gy(pipe, tail.rows),
                               1);
}

/* GPU-first attempt for the 3-buffer elementwise family (add, mul, gelu_mul,
 * silu_mul, sigmoid_mul):
 * push {n, a_off, b_off, y_off, cols, a_stride, b_stride, y_stride};
 * cols == 0 → all-contiguous fast path in the shader.
 * GEIST_E_UNSUPPORTED: the shader does not apply (take the host path);
 * any other error is a failed dispatch the caller returns (#474). */
[[nodiscard]] static enum geist_status vk_try_ew3(struct geist_backend      *be,
                                                  enum vk_pipe               pipe,
                                                  const struct geist_tensor *a,
                                                  const struct geist_tensor *b,
                                                  const struct geist_tensor *y) {
    const size_t n = vk_t_n(a);
    if (n == 0 || n != vk_t_n(b) || n != vk_t_n(y)) {
        return GEIST_E_UNSUPPORTED;
    }
    size_t ra, ca, sa, rb, cb, sb, ry, cy, sy;
    if (!vk_t_geom(a, &ra, &ca, &sa) || !vk_t_geom(b, &rb, &cb, &sb) ||
        !vk_t_geom(y, &ry, &cy, &sy)) {
        return GEIST_E_UNSUPPORTED;
    }
    size_t cols = 0;
    if (sa != ca || sb != cb || sy != cy) {
        /* mixed contiguous/strided operands: unify on the strided cols */
        cols = sa != ca ? ca : (sb != cb ? cb : cy);
        if ((sa != ca && ca != cols) || (sb != cb && cb != cols) || (sy != cy && cy != cols) ||
            n % cols != 0) {
            return GEIST_E_UNSUPPORTED;
        }
        if (sa == ca) {
            sa = cols;
        }
        if (sb == cb) {
            sb = cols;
        }
        if (sy == cy) {
            sy = cols;
        }
    }
    VkDescriptorBufferInfo bi[3];
    uint32_t               off[3];
    if (!vk_tensor_gpu(a, &bi[0], &off[0]) || !vk_tensor_gpu(b, &bi[1], &off[1]) ||
        !vk_tensor_gpu(y, &bi[2], &off[2])) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t push[8] = {0, off[0], off[1], off[2]};
    if (vk_ckd_u32(n, &push[0]) || vk_ckd_u32(cols, &push[4]) || vk_ckd_u32(sa, &push[5]) ||
        vk_ckd_u32(sb, &push[6]) || vk_ckd_u32(sy, &push[7])) {
        return vk_too_wide(be, "elementwise");
    }
    const struct vk_access acc[3] = {
            vk_acc_tensor(a, false), vk_acc_tensor(b, false), vk_acc_tensor(y, true)};
    return vk_seq_dispatch_acc(be, pipe, bi, acc, push, sizeof(push), vk_groups(push[0]), 1, 1);
}

/* GPU-first attempt for the unary elementwise family (gelu_tanh, silu,
 * relu_squared): push {n, x_off, y_off, 0}; in place is fine. Results as
 * vk_try_ew3. */
[[nodiscard]] static enum geist_status vk_try_ew2(struct geist_backend      *be,
                                                  enum vk_pipe               pipe,
                                                  const struct geist_tensor *x,
                                                  const struct geist_tensor *y) {
    const size_t           n = vk_t_n(x);
    VkDescriptorBufferInfo bi[2];
    uint32_t               off[2];
    if (n == 0 || n != vk_t_n(y) || !vk_tensor_gpu(x, &bi[0], &off[0]) ||
        !vk_tensor_gpu(y, &bi[1], &off[1])) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t push[4] = {0, off[0], off[1], 0};
    if (vk_ckd_u32(n, &push[0])) {
        return vk_too_wide(be, "elementwise");
    }
    const struct vk_access acc[2] = {vk_acc_tensor(x, false), vk_acc_tensor(y, true)};
    return vk_seq_dispatch_acc(be, pipe, bi, acc, push, sizeof(push), vk_groups(push[0]), 1, 1);
}

/* The 3-buffer elementwise ops (vk_try_ew3 above, vk_ew3_cpu below). */
enum vk_ew3_op : uint32_t { EW3_ADD, EW3_MUL, EW3_GELU_MUL, EW3_SILU_MUL, EW3_SIGMOID_MUL };
static_assert(sizeof(enum vk_ew3_op) == sizeof(uint32_t));

/* Strided-aware CPU fallback core for the 3-buffer elementwise ops. */
[[nodiscard]] static enum geist_status vk_ew3_cpu(struct geist_backend      *be,
                                                  enum vk_ew3_op             op,
                                                  const struct geist_tensor *a,
                                                  const struct geist_tensor *b,
                                                  struct geist_tensor       *y,
                                                  const char                *name) {
    size_t       na = 0, nb = 0, ny = 0;
    const float *ap = vk_tensor_host(a, &na);
    const float *bp = vk_tensor_host(b, &nb);
    float       *yp = vk_tensor_host(y, &ny);
    if (ap == nullptr || bp == nullptr || yp == nullptr || na != nb || na != ny) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan %s: bad inputs", name);
        return GEIST_E_INVALID_ARG;
    }
    size_t ra = 1, ca = na, sa = na, rb = 1, cb = na, sb = na, ry = 1, cy = na, sy = na;
    (void) vk_t_geom(a, &ra, &ca, &sa);
    (void) vk_t_geom(b, &rb, &cb, &sb);
    (void) vk_t_geom(y, &ry, &cy, &sy);
    const size_t cols = sa != ca ? ca : (sb != cb ? cb : cy);
    const size_t rows = (sa != ca || sb != cb || sy != cy) ? na / cols : 1;
    const size_t cc   = rows == 1 ? na : cols;
    if (sa == ca) {
        sa = cc;
    }
    if (sb == cb) {
        sb = cc;
    }
    if (sy == cy) {
        sy = cc;
    }
    for (size_t r = 0; r < rows; r++) {
        const float *arow = ap + r * sa;
        const float *brow = bp + r * sb;
        float       *yrow = yp + r * sy;
        if (op == EW3_GELU_MUL) {
            gelu_tanh_mul_fp32(cc, arow, brow, yrow);
            continue;
        }
        for (size_t i = 0; i < cc; i++) {
            switch (op) {
            case EW3_ADD:
                yrow[i] = arow[i] + brow[i];
                break;
            case EW3_MUL:
                yrow[i] = arow[i] * brow[i];
                break;
            case EW3_SILU_MUL: {
                const float v = arow[i];
                const float e = expf(-fabsf(v));
                yrow[i]       = ((v >= 0.0f) ? v / (1.0f + e) : (v * e) / (1.0f + e)) * brow[i];
                break;
            }
            case EW3_SIGMOID_MUL:
                yrow[i] = arow[i] * sigmoidf(brow[i]);
                break;
            case EW3_GELU_MUL: /* handled per row above */
                break;
            }
        }
    }
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status vk_add(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    const enum geist_status gs = vk_try_ew3(be, VK_PIPE_ADD, a, b, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew3_cpu(be, EW3_ADD, a, b, y, "add");
}

[[nodiscard]] static enum geist_status vk_mul(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    const enum geist_status gs = vk_try_ew3(be, VK_PIPE_MUL, a, b, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew3_cpu(be, EW3_MUL, a, b, y, "mul");
}

/* prims->add_bias (#492): the add shader over contiguous x and y with b's
 * row stride 0, one dispatch for all rows. A slab view or a buffer without
 * a device side is UNSUPPORTED: the arch then adds row by row (vk_add,
 * which has the host fallback). */
[[nodiscard]] static enum geist_status vk_add_bias(struct geist_backend      *be,
                                                   const struct geist_tensor *x,
                                                   const struct geist_tensor *b,
                                                   struct geist_tensor       *y) {
    const size_t n    = vk_t_n(x);
    const size_t cols = vk_t_n(b);
    size_t       rx, cx, sx, ry, cy, sy;
    if (n == 0 || cols == 0 || n != vk_t_n(y) || (size_t) x->shape[x->ndim - 1] != cols ||
        !vk_t_geom(x, &rx, &cx, &sx) || !vk_t_geom(y, &ry, &cy, &sy) || rx != 1 || ry != 1) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo bi[3];
    uint32_t               off[3];
    if (!vk_tensor_gpu(x, &bi[0], &off[0]) || !vk_tensor_gpu(b, &bi[1], &off[1]) ||
        !vk_tensor_gpu(y, &bi[2], &off[2])) {
        return GEIST_E_UNSUPPORTED;
    }
    /* {n, offsets, cols, x / b / y row strides}: b's 0 repeats its row */
    uint32_t push[8] = {0, off[0], off[1], off[2], 0, 0, 0, 0};
    if (vk_ckd_u32(n, &push[0]) || vk_ckd_u32(cols, &push[4])) {
        return vk_too_wide(be, "add_bias");
    }
    push[5]                       = push[4];
    push[7]                       = push[4];
    const struct vk_access acc[3] = {
            vk_acc_tensor(x, false), vk_acc_tensor(b, false), vk_acc_tensor(y, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_ADD, bi, acc, push, sizeof(push), vk_groups(push[0]), 1, 1);
}

/* Host fallback of the unary elementwise ops: `fn` is the shared reference
 * kernel (gemma4_kernels.h) the CPU backends run. */
[[nodiscard]] static enum geist_status vk_ew2_cpu(struct geist_backend *be,
                                                  const char           *name,
                                                  void (*fn)(size_t n, const float *x, float *y),
                                                  const struct geist_tensor *x,
                                                  struct geist_tensor       *y) {
    size_t       nx = 0, ny = 0;
    const float *xp = vk_tensor_host(x, &nx);
    float       *yp = vk_tensor_host(y, &ny);
    if (xp == nullptr || yp == nullptr || nx != ny) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan %s: bad inputs", name);
        return GEIST_E_INVALID_ARG;
    }
    fn(nx, xp, yp);
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status
vk_gelu_tanh(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    const enum geist_status gs = vk_try_ew2(be, VK_PIPE_GELU, x, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew2_cpu(be, "gelu_tanh", gelu_tanh_fp32, x, y);
}

[[nodiscard]] static enum geist_status vk_gelu_tanh_mul(struct geist_backend      *be,
                                                        const struct geist_tensor *x,
                                                        const struct geist_tensor *z,
                                                        struct geist_tensor       *y) {
    const enum geist_status gs = vk_try_ew3(be, VK_PIPE_GELU_MUL, x, z, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew3_cpu(be, EW3_GELU_MUL, x, z, y, "gelu_tanh_mul");
}

[[nodiscard]] static enum geist_status
vk_relu_squared(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    const enum geist_status gs = vk_try_ew2(be, VK_PIPE_RELU2, x, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew2_cpu(be, "relu_squared", relu_squared_fp32, x, y);
}

[[nodiscard]] static enum geist_status
vk_silu(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    const enum geist_status gs = vk_try_ew2(be, VK_PIPE_SILU, x, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew2_cpu(be, "silu", silu_fp32_ooo, x, y);
}

[[nodiscard]] static enum geist_status vk_silu_mul(struct geist_backend      *be,
                                                   const struct geist_tensor *x,
                                                   const struct geist_tensor *z,
                                                   struct geist_tensor       *y) {
    const enum geist_status gs = vk_try_ew3(be, VK_PIPE_SILU_MUL, x, z, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew3_cpu(be, EW3_SILU_MUL, x, z, y, "silu_mul");
}

[[nodiscard]] static enum geist_status vk_sigmoid_mul(struct geist_backend      *be,
                                                      const struct geist_tensor *x,
                                                      const struct geist_tensor *gate,
                                                      struct geist_tensor       *y) {
    const enum geist_status gs = vk_try_ew3(be, VK_PIPE_SIGMOID_MUL, x, gate, y);
    if (gs != GEIST_E_UNSUPPORTED) {
        return gs;
    }
    return vk_ew3_cpu(be, EW3_SIGMOID_MUL, x, gate, y, "sigmoid_mul");
}

/* ---- qwen4exp hyper-connections (fused->grouped_rmsnorm, hc_collapse,
 * hc_scatter). Contiguous F32 rows only; anything else is UNSUPPORTED with
 * nothing dispatched, and the architecture runs its host path. */

/* t's element count when it is one dense run of floats, else 0. */
static size_t vk_dense_n(const struct geist_tensor *t) {
    size_t rows = 0, cols = 0, stride = 0;
    return t != nullptr && t->dtype == GEIST_DTYPE_F32 && vk_t_geom(t, &rows, &cols, &stride) &&
                           (stride == cols || rows == 1)
                   ? vk_t_n(t)
                   : 0;
}

[[nodiscard]] static enum geist_status vk_grouped_rmsnorm(struct geist_backend      *be,
                                                          size_t                     groups,
                                                          float                      eps,
                                                          const struct geist_tensor *x,
                                                          const struct geist_tensor *w,
                                                          struct geist_tensor       *y) {
    const size_t n = vk_dense_n(x), nw = vk_dense_n(w);
    if (groups == 0 || n == 0 || nw == 0 || nw % groups != 0 || n % nw != 0 || vk_dense_n(y) != n) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo bi[3];
    uint32_t               off[3];
    if (!vk_tensor_gpu(x, &bi[0], &off[0]) || !vk_tensor_gpu(w, &bi[1], &off[1]) ||
        !vk_tensor_gpu(y, &bi[2], &off[2])) {
        return GEIST_E_UNSUPPORTED;
    }
    struct {
        uint32_t vecs, feat, groups, x, w, y;
        float    eps;
    } push = {0, 0, 0, off[0], off[1], off[2], eps};
    if (vk_ckd_u32(n / (nw / groups), &push.vecs) || vk_ckd_u32(nw / groups, &push.feat) ||
        vk_ckd_u32(groups, &push.groups) || push.vecs > 65535u) {
        return GEIST_E_UNSUPPORTED;
    }
    const struct vk_access acc[3] = {
            vk_acc_tensor(x, false), vk_acc_tensor(w, false), vk_acc_tensor(y, true)};
    return vk_seq_dispatch_acc(be, VK_PIPE_HC_NORM, bi, acc, &push, sizeof(push), push.vecs, 1, 1);
}

[[nodiscard]] static enum geist_status vk_hc_collapse(struct geist_backend      *be,
                                                      size_t                     hc,
                                                      const struct geist_tensor *x,
                                                      const struct geist_tensor *gate,
                                                      struct geist_tensor       *y) {
    const size_t n = vk_dense_n(y), nx = vk_dense_n(x);
    const size_t d = y != nullptr && y->ndim > 0 ? (size_t) y->shape[y->ndim - 1] : 0;
    if (hc == 0 || n == 0 || d == 0 || nx != n * hc || vk_dense_n(gate) != nx) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo bi[3];
    uint32_t               off[3];
    if (!vk_tensor_gpu(x, &bi[0], &off[0]) || !vk_tensor_gpu(gate, &bi[1], &off[1]) ||
        !vk_tensor_gpu(y, &bi[2], &off[2])) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t push[6] = {0, 0, 0, off[0], off[1], off[2]};
    if (vk_ckd_u32(n, &push[0]) || vk_ckd_u32(d, &push[1]) || vk_ckd_u32(hc, &push[2])) {
        return GEIST_E_UNSUPPORTED;
    }
    const struct vk_access acc[3] = {
            vk_acc_tensor(x, false), vk_acc_tensor(gate, false), vk_acc_tensor(y, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_HC_COLLAPSE, bi, acc, push, sizeof(push), vk_groups(push[0]), 1, 1);
}

[[nodiscard]] static enum geist_status vk_hc_scatter(struct geist_backend      *be,
                                                     size_t                     hc,
                                                     float                      scale,
                                                     bool                       accumulate,
                                                     const struct geist_tensor *inj,
                                                     const struct geist_tensor *o,
                                                     struct geist_tensor       *r) {
    const size_t n = vk_dense_n(r), no = vk_dense_n(o);
    const size_t d = o != nullptr && o->ndim > 0 ? (size_t) o->shape[o->ndim - 1] : 0;
    if (hc == 0 || n == 0 || d == 0 || n != no * hc ||
        (inj != nullptr && vk_dense_n(inj) != no / d * hc)) {
        return GEIST_E_UNSUPPORTED;
    }
    /* No inj: o stands in at binding 0, unread (flag bit 1 clear). */
    const struct geist_tensor *ib = inj != nullptr ? inj : o;
    VkDescriptorBufferInfo     bi[3];
    uint32_t                   off[3];
    if (!vk_tensor_gpu(ib, &bi[0], &off[0]) || !vk_tensor_gpu(o, &bi[1], &off[1]) ||
        !vk_tensor_gpu(r, &bi[2], &off[2])) {
        return GEIST_E_UNSUPPORTED;
    }
    struct {
        uint32_t n, d, hc, inj, o, r;
        float    scale;
        uint32_t flags;
    } push = {0,
              0,
              0,
              off[0],
              off[1],
              off[2],
              scale,
              (accumulate ? 1u : 0u) | (inj != nullptr ? 2u : 0u)};
    if (vk_ckd_u32(n, &push.n) || vk_ckd_u32(d, &push.d) || vk_ckd_u32(hc, &push.hc)) {
        return GEIST_E_UNSUPPORTED;
    }
    const struct vk_access acc[3] = {
            vk_acc_tensor(ib, false), vk_acc_tensor(o, false), vk_acc_tensor(r, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_HC_SCATTER, bi, acc, &push, sizeof(push), vk_groups(push.n), 1, 1);
}

/* qwen35's joint [query | gate] projection split on the device. UNSUPPORTED
 * (nothing dispatched) leaves the architecture's mapped host gather. */
[[nodiscard]] static enum geist_status vk_attn_qgate_split(struct geist_backend      *be,
                                                           const struct geist_tensor *joint,
                                                           size_t                     heads,
                                                           size_t                     head_dim,
                                                           struct geist_tensor       *q,
                                                           struct geist_tensor       *gate) {
    if (joint == nullptr || q == nullptr || gate == nullptr || heads == 0 || head_dim == 0 ||
        joint->ndim != 2 || q->ndim != 2 || gate->ndim != 2) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t rows = (size_t) joint->shape[0];
    if (vk_t_n(joint) == 0 || (size_t) joint->shape[1] != 2 * heads * head_dim ||
        (size_t) q->shape[0] != rows || (size_t) q->shape[1] != heads * head_dim ||
        (size_t) gate->shape[0] != rows || (size_t) gate->shape[1] != heads * head_dim ||
        vk_t_n(q) == 0 || vk_t_n(gate) == 0 || joint->stride[1] != 1 || q->stride[1] != 1 ||
        gate->stride[1] != 1) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo bi[3];
    uint32_t               oj, oq, og;
    if (!vk_tensor_gpu(joint, &bi[0], &oj) || !vk_tensor_gpu(q, &bi[1], &oq) ||
        !vk_tensor_gpu(gate, &bi[2], &og)) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t n, push[9] = {0, 0, 0, oj, oq, og};
    if (vk_ckd_u32(rows * heads * head_dim, &n) || vk_ckd_u32(rows, &push[0]) ||
        vk_ckd_u32(heads, &push[1]) || vk_ckd_u32(head_dim, &push[2]) ||
        vk_ckd_u32((size_t) joint->stride[0], &push[6]) ||
        vk_ckd_u32((size_t) q->stride[0], &push[7]) ||
        vk_ckd_u32((size_t) gate->stride[0], &push[8])) {
        return vk_too_wide(be, "attn_qgate_split");
    }
    const struct vk_access acc[3] = {
            vk_acc_tensor(joint, false), vk_acc_tensor(q, true), vk_acc_tensor(gate, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_QGATE_SPLIT, bi, acc, push, sizeof(push), vk_groups(n), 1, 1);
}

/* An F32 operand as rows of `feat`: contiguous (n / feat rows, stride feat)
 * or a [rows, feat] row view of a wider tensor (stride[0] > feat: #504,
 * deepseek2's latent on its kv_a row). */
static bool vk_feat_rows(const struct geist_tensor *t, size_t feat, size_t *rows, size_t *stride) {
    size_t r, c, rs;
    if (feat == 0 || !vk_t_geom(t, &r, &c, &rs)) {
        return false;
    }
    if (r == 1 && c % feat == 0) {
        *rows   = c / feat;
        *stride = feat;
        return true;
    }
    *rows   = r;
    *stride = rs;
    return c == feat;
}

[[nodiscard]] static enum geist_status vk_rmsnorm(struct geist_backend      *be,
                                                  const struct geist_tensor *x,
                                                  const struct geist_tensor *w,
                                                  float                      eps,
                                                  struct geist_tensor       *y) {
    const size_t n    = vk_t_n(x);
    const size_t feat = n != 0 ? (size_t) x->shape[x->ndim - 1] : 0;
    size_t       rows = 0, xs = 0, yrows = 0, ys = 0;
    if (!vk_feat_rows(x, feat, &rows, &xs) || !vk_feat_rows(y, feat, &yrows, &ys) ||
        yrows != rows || vk_t_n(w) != feat) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan rmsnorm: feature mismatch");
        return GEIST_E_INVALID_ARG;
    }
    {
        VkDescriptorBufferInfo bi[3];
        uint32_t               off[3];
        if (vk_tensor_gpu(x, &bi[0], &off[0]) && vk_tensor_gpu(w, &bi[1], &off[1]) &&
            vk_tensor_gpu(y, &bi[2], &off[2])) {
            struct {
                uint32_t rows, feat, x, w, y;
                float    eps;
                uint32_t xs, ys;
            } push = {0, 0, off[0], off[1], off[2], eps, 0, 0};
            if (vk_ckd_u32(rows, &push.rows) || vk_ckd_u32(feat, &push.feat) ||
                vk_ckd_u32(xs, &push.xs) || vk_ckd_u32(ys, &push.ys)) {
                return vk_too_wide(be, "rmsnorm");
            }
            const struct vk_access acc[3] = {
                    vk_acc_tensor(x, false), vk_acc_tensor(w, false), vk_acc_tensor(y, true)};
            return vk_seq_dispatch_acc(
                    be, VK_PIPE_RMSNORM, bi, acc, &push, sizeof(push), push.rows, 1, 1);
        }
    }
    size_t       nx = 0, nw = 0, ny = 0;
    const float *xp = vk_tensor_host(x, &nx);
    const float *wp = vk_tensor_host(w, &nw);
    float       *yp = vk_tensor_host(y, &ny);
    if (xp == nullptr || wp == nullptr || yp == nullptr) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan rmsnorm: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    for (size_t r = 0; r < rows; r++) {
        const float *row_x = xp + r * xs;
        float       *row_y = yp + r * ys;
        double       sumsq = 0.0;
        for (size_t i = 0; i < feat; i++) {
            sumsq += (double) row_x[i] * (double) row_x[i];
        }
        const float inv = (float) (1.0 / sqrt(sumsq / (double) feat + (double) eps));
        for (size_t i = 0; i < feat; i++) {
            row_y[i] = row_x[i] * inv * wp[i];
        }
    }
    return GEIST_OK;
}

/* prims->layernorm (#523): layernorm_f32.comp, one workgroup per row; on
 * host-visible buffers the CPU backends' double reduction. */
[[nodiscard]] static enum geist_status vk_layernorm(struct geist_backend      *be,
                                                    const struct geist_tensor *x,
                                                    const struct geist_tensor *w,
                                                    const struct geist_tensor *b,
                                                    float                      eps,
                                                    struct geist_tensor       *y) {
    const size_t n    = vk_t_n(x);
    const size_t feat = n != 0 ? (size_t) x->shape[x->ndim - 1] : 0;
    size_t       rows = 0, xs = 0, yrows = 0, ys = 0;
    if (!vk_feat_rows(x, feat, &rows, &xs) || !vk_feat_rows(y, feat, &yrows, &ys) ||
        yrows != rows || vk_t_n(w) != feat || vk_t_n(b) != feat) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan layernorm: feature mismatch");
        return GEIST_E_INVALID_ARG;
    }
    {
        VkDescriptorBufferInfo bi[4];
        uint32_t               off[4];
        if (vk_tensor_gpu(x, &bi[0], &off[0]) && vk_tensor_gpu(w, &bi[1], &off[1]) &&
            vk_tensor_gpu(b, &bi[2], &off[2]) && vk_tensor_gpu(y, &bi[3], &off[3])) {
            struct {
                uint32_t rows, feat, x, w, b, y;
                float    eps;
                uint32_t xs, ys;
            } push = {0, 0, off[0], off[1], off[2], off[3], eps, 0, 0};
            if (vk_ckd_u32(rows, &push.rows) || vk_ckd_u32(feat, &push.feat) ||
                vk_ckd_u32(xs, &push.xs) || vk_ckd_u32(ys, &push.ys)) {
                return vk_too_wide(be, "layernorm");
            }
            const struct vk_access acc[4] = {vk_acc_tensor(x, false),
                                             vk_acc_tensor(w, false),
                                             vk_acc_tensor(b, false),
                                             vk_acc_tensor(y, true)};
            return vk_seq_dispatch_acc(
                    be, VK_PIPE_LAYERNORM, bi, acc, &push, sizeof(push), push.rows, 1, 1);
        }
    }
    size_t       nx = 0, nw = 0, nb = 0, ny = 0;
    const float *xp = vk_tensor_host(x, &nx);
    const float *wp = vk_tensor_host(w, &nw);
    const float *bp = vk_tensor_host(b, &nb);
    float       *yp = vk_tensor_host(y, &ny);
    if (xp == nullptr || wp == nullptr || bp == nullptr || yp == nullptr) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan layernorm: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    for (size_t r = 0; r < rows; r++) {
        const float *row_x = xp + r * xs;
        float       *row_y = yp + r * ys;
        double       sum = 0.0, ss = 0.0;
        for (size_t i = 0; i < feat; i++) {
            sum += (double) row_x[i];
        }
        const double mean = sum / (double) feat;
        for (size_t i = 0; i < feat; i++) {
            const double c = (double) row_x[i] - mean;
            ss += c * c;
        }
        const float inv = (float) (1.0 / sqrt(ss / (double) feat + (double) eps));
        const float m   = (float) mean;
        for (size_t i = 0; i < feat; i++) {
            row_y[i] = (row_x[i] - m) * inv * wp[i] + bp[i];
        }
    }
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status vk_rope_apply(struct geist_backend      *be,
                                                     struct geist_tensor       *x,
                                                     const struct geist_tensor *cos,
                                                     const struct geist_tensor *sin) {
    {
        VkDescriptorBufferInfo bi[3];
        uint32_t               off[3];
        /* cos/sin rows are `rot` wide: the rotated prefix of each head. */
        const size_t rot =
                cos != nullptr && cos->ndim >= 1 ? (size_t) cos->shape[cos->ndim - 1] : 0;
        if (x != nullptr && x->ndim == 3 && vk_t_n(x) != 0 &&
            rope_apply_shape_ok(
                    (size_t) x->shape[0], (size_t) x->shape[2], rot, vk_t_n(cos), vk_t_n(sin)) &&
            vk_tensor_gpu(x, &bi[0], &off[0]) && vk_tensor_gpu(cos, &bi[1], &off[1]) &&
            vk_tensor_gpu(sin, &bi[2], &off[2])) {
            const size_t seq     = (size_t) x->shape[0];
            const size_t heads   = (size_t) x->shape[1];
            const size_t hd      = (size_t) x->shape[2];
            uint32_t     push[7] = {0, 0, 0, off[0], off[1], off[2]};
            if (vk_ckd_u32(seq * heads * (rot / 2), &push[0]) || vk_ckd_u32(heads, &push[1]) ||
                vk_ckd_u32(hd, &push[2]) || vk_ckd_u32(rot, &push[6])) {
                return vk_too_wide(be, "rope_apply");
            }
            const struct vk_access acc[3] = {
                    vk_acc_tensor(x, true), vk_acc_tensor(cos, false), vk_acc_tensor(sin, false)};
            return vk_seq_dispatch_acc(
                    be, VK_PIPE_ROPE, bi, acc, push, sizeof(push), vk_groups(push[0]), 1, 1);
        }
    }
    size_t       nx = 0, nc = 0, ns = 0;
    float       *xp   = vk_tensor_host(x, &nx);
    const float *cosp = vk_tensor_host(cos, &nc);
    const float *sinp = vk_tensor_host(sin, &ns);
    if (xp == nullptr || cosp == nullptr || sinp == nullptr || x->ndim != 3) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan rope_apply: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    /* The cos/sin row width is the rotated width (see rope_apply). */
    const size_t seq = (size_t) x->shape[0], head_dim = (size_t) x->shape[2];
    const size_t n_rot = (size_t) cos->shape[cos->ndim - 1];
    if (!rope_apply_shape_ok(seq, head_dim, n_rot, nc, ns)) {
        geist_backend_set_error(
                be, GEIST_E_INVALID_ARG, "vulkan rope_apply: cos/sin do not cover x");
        return GEIST_E_INVALID_ARG;
    }
    rope_apply(seq, (size_t) x->shape[1], head_dim, n_rot, xp, cosp, sinp);
    return GEIST_OK;
}

/* BitNet activation fake-quant on the device rows (see act_quant_i8_f32.comp).
 * x [rows, n] F32, in place. */
[[nodiscard]] static enum geist_status vk_bitnet_act_quant(struct geist_backend *be,
                                                           struct geist_tensor  *x) {
    /* The pipeline layouts start at two bindings: the second one aliases the
     * first and the shader never reads it. */
    VkDescriptorBufferInfo bi[2];
    uint32_t               off[1];
    /* Rows matter here (one absmax per row), so the geometry is read from the
     * shape: vk_t_geom folds a dense tensor into a single row. */
    if (x == nullptr || vk_t_n(x) == 0 || x->ndim != 2 || x->stride[1] != 1 ||
        x->stride[0] < x->shape[1] || !vk_tensor_gpu(x, &bi[0], &off[0])) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t rows = (size_t) x->shape[0], cols = (size_t) x->shape[1],
                 stride = (size_t) x->stride[0];
    bi[1]               = bi[0];
    uint32_t push[4]    = {0, off[0], 0, 0}, rows32;
    if (vk_ckd_u32(cols, &push[0]) || vk_ckd_u32(stride, &push[2]) || vk_ckd_u32(rows, &rows32)) {
        return vk_too_wide(be, "bitnet_act_quant");
    }
    const struct vk_access acc[2] = {vk_acc_tensor(x, true), vk_acc_tensor(x, true)};
    return vk_seq_dispatch_acc(be, VK_PIPE_ACT_QUANT, bi, acc, push, sizeof(push), rows32, 1, 1);
}

/* hadamard_f32.comp's push block, field for field. */
struct vk_hadamard_push {
    uint32_t width, block, blocks_per_row, perm_hd, perm_nk, perm_rep;
    uint32_t flags; /* bit 0: inverse, bit 1: signs bound */
    uint32_t x_offset, s_offset, y_offset;
    float    scale;
};
static_assert(sizeof(struct vk_hadamard_push) == 11 * 4, "hadamard_f32.comp push block");

/* fused->hadamard_rotate (Ternary-Bonsai's rotated weight basis). The op is not
 * optional — a model that needs it refuses to load without it — so a geometry
 * the shader does not cover (block > VK_HADAMARD_MAX_BLOCK, host-side tensors)
 * runs the shared host implementation on mapped memory instead of failing. */
[[nodiscard]] static enum geist_status vk_hadamard_rotate(struct geist_backend             *be,
                                                          const struct geist_hadamard_args *args) {
    if (args == nullptr || args->x == nullptr || args->y == nullptr || args->x->ndim != 2) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan hadamard_rotate: bad args");
        return GEIST_E_INVALID_ARG;
    }
    const size_t rows = (size_t) args->x->shape[0], width = (size_t) args->x->shape[1];
    const size_t block = args->block, rep = args->perm_rep;
    const bool   geometry_ok =
            block >= 2 && geist_hadamard_geometry_ok(
                                  width, block, args->perm_hd, args->perm_nk, rep, args->inverse);
    VkDescriptorBufferInfo bi[3];
    uint32_t               off[3];
    const bool             has_signs = args->signs != nullptr;
    if (geometry_ok && block <= VK_HADAMARD_MAX_BLOCK && rows != 0 &&
        vk_t_n(args->x) == rows * width && vk_t_n(args->y) == rows * width &&
        vk_tensor_gpu(args->x, &bi[0], &off[0]) && vk_tensor_gpu(args->y, &bi[2], &off[2]) &&
        (!has_signs ||
         (vk_t_n(args->signs) == width && vk_tensor_gpu(args->signs, &bi[1], &off[1])))) {
        if (!has_signs) {
            bi[1]  = bi[0]; /* bound but never read (flags bit 1 clear) */
            off[1] = 0;
        }
        struct vk_hadamard_push push = {
                .flags    = (args->inverse ? 1u : 0u) | (has_signs ? 2u : 0u),
                .x_offset = off[0],
                .s_offset = off[1],
                .y_offset = off[2],
                .scale    = 1.0f / sqrtf((float) block),
        };
        uint32_t groups;
        if (vk_ckd_u32(width, &push.width) || vk_ckd_u32(block, &push.block) ||
            vk_ckd_u32(width / block, &push.blocks_per_row) ||
            vk_ckd_u32(args->perm_hd, &push.perm_hd) || vk_ckd_u32(args->perm_nk, &push.perm_nk) ||
            vk_ckd_u32(rep, &push.perm_rep) || vk_ckd_u32(rows * (width / block), &groups)) {
            return vk_too_wide(be, "hadamard_rotate");
        }
        const struct vk_access acc[3] = {vk_acc_tensor(args->x, false),
                                         has_signs ? vk_acc_tensor(args->signs, false)
                                                   : vk_acc_tensor(args->x, false),
                                         vk_acc_tensor(args->y, true)};
        return vk_seq_dispatch_acc(
                be, VK_PIPE_HADAMARD, bi, acc, &push, sizeof(push), groups, 1, 1);
    }
    size_t                  nx = 0, ns = 0, ny = 0;
    const float            *xp = vk_tensor_host(args->x, &nx);
    const float            *sp = has_signs ? vk_tensor_host(args->signs, &ns) : nullptr;
    float                  *yp = vk_tensor_host(args->y, &ny);
    const enum geist_status s  = xp == nullptr || yp == nullptr || (has_signs && sp == nullptr)
                                         ? GEIST_E_INVALID_ARG
                                         : geist_hadamard_apply(args, nx, ns, ny, xp, sp, yp);
    if (s != GEIST_OK) {
        geist_backend_set_error(be, s, "vulkan hadamard_rotate: bad inputs");
    }
    return s;
}

/* attn_part_f16.comp's and attn_comb.comp's push blocks, field for field. */
struct vk_attn_part_push {
    uint32_t n_q_heads, n_kv_heads, hd, s_lo, s_end, tile, n_tiles, gb;
    uint32_t q_offset, k_offset, v_offset, p_offset, n_spans;
};
static_assert(sizeof(struct vk_attn_part_push) == 13 * 4, "attn_part_f16.comp push block");
struct vk_attn_comb_push {
    uint32_t n_q_heads, hd, n_chunks, p_offset, out_offset;
};
static_assert(sizeof(struct vk_attn_comb_push) == 5 * 4, "attn_comb.comp push block");

/* attn_part_f16's span geometry for `active` keys: enough workgroups
 * (spans x kv-heads x q-head batches) to fill the GPU, otherwise the longest
 * spans (fewest partials for attn_comb). Smaller tiles only when 64-key
 * tiles alone cannot reach the target (few kv-heads, short windows). */
static void vk_attn_part_geometry(uint32_t  active,
                                  uint32_t  wg_per_span,
                                  uint32_t *tile,
                                  uint32_t *n_tiles,
                                  uint32_t *n_spans) {
    const uint32_t target = VK_ATTN_PART_TARGET_WG;
    uint32_t       t      = VK_ATTN_PART_TILE_MAX;
    while (t > 16u && (uint64_t) wg_per_span * (active / t + (active % t != 0u)) < target) {
        t >>= 1u;
    }
    const uint32_t tiles = active == 0u ? 1u : active / t + (active % t != 0u);
    const uint32_t want  = target / wg_per_span + (target % wg_per_span != 0u); /* spans wanted */
    /* want >= 1 (the remainder term); said again for the analyzer's divisor */
    const uint32_t per = want == 0u || want >= tiles ? 1u : (tiles + want - 1u) / want;
    *tile              = t;
    *n_tiles           = per;
    *n_spans           = (tiles + per - 1u) / per;
}

/* fused->attention_sinks (#243): attention_sinks_{f32,f16}.comp, one
 * workgroup per (query row, head). */
[[nodiscard]] static enum geist_status
vk_attention_sinks(struct geist_backend *be, const struct geist_attention_sinks_args *a) {
    if (a == nullptr || a->q == nullptr || a->k == nullptr || a->v == nullptr ||
        a->sinks == nullptr || a->out == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct vk_state       *stt  = be->state;
    const bool             kv16 = a->k->dtype == GEIST_DTYPE_F16;
    const enum vk_pipe     pipe = kv16 ? VK_PIPE_ATTENTION_SINKS_F16 : VK_PIPE_ATTENTION_SINKS;
    VkDescriptorBufferInfo bi[5];
    uint32_t               off[5];
    if (stt->pipes[pipe] == VK_NULL_HANDLE || a->q->ndim != 3 || a->k->ndim != 3 ||
        a->q->shape[2] > VK_ATTN_SINKS_MAX_HEAD_DIM || vk_t_n(a->q) == 0 || vk_t_n(a->out) == 0 ||
        vk_t_n(a->sinks) == 0 || a->sinks->dtype != GEIST_DTYPE_F32 ||
        a->sinks->shape[0] != a->q->shape[1] || a->k->shape[1] <= 0 ||
        a->q->shape[1] % a->k->shape[1] != 0 ||
        !(kv16 ? (vk_t_n16(a->k) != 0 && vk_t_n16(a->v) != 0 &&
                  vk_tensor_gpu_f16(a->k, &bi[1], &off[1]) &&
                  vk_tensor_gpu_f16(a->v, &bi[2], &off[2]))
               : (vk_t_n(a->k) != 0 && vk_t_n(a->v) != 0 && vk_tensor_gpu(a->k, &bi[1], &off[1]) &&
                  vk_tensor_gpu(a->v, &bi[2], &off[2]))) ||
        !vk_tensor_gpu(a->q, &bi[0], &off[0]) || !vk_tensor_gpu(a->sinks, &bi[3], &off[3]) ||
        !vk_tensor_gpu(a->out, &bi[4], &off[4])) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t n_q, qh, hd, n_kv, kvh, qpos, win;
    if (vk_ckd_u32((size_t) a->q->shape[0], &n_q) || vk_ckd_u32((size_t) a->q->shape[1], &qh) ||
        vk_ckd_u32((size_t) a->q->shape[2], &hd) || vk_ckd_u32((size_t) a->k->shape[0], &n_kv) ||
        vk_ckd_u32((size_t) a->k->shape[1], &kvh) || vk_ckd_u32(a->q_offset, &qpos) ||
        vk_ckd_u32(a->sliding_window, &win)) {
        return vk_too_wide(be, "attention_sinks");
    }
    const uint32_t push[12] = {
            n_q, n_kv, qh, kvh, hd, qpos, win, off[0], off[1], off[2], off[4], off[3]};
    const struct vk_access acc[5] = {
            vk_acc_tensor(a->q, false),
            kv16 ? vk_acc_tensor16(a->k, false) : vk_acc_tensor(a->k, false),
            kv16 ? vk_acc_tensor16(a->v, false) : vk_acc_tensor(a->v, false),
            vk_acc_tensor(a->sinks, false),
            vk_acc_tensor(a->out, true)};
    return vk_seq_dispatch_acc(be, pipe, bi, acc, push, sizeof push, n_q, qh, 1);
}

[[nodiscard]] static enum geist_status vk_attention(struct geist_backend      *be,
                                                    const struct geist_tensor *q,
                                                    const struct geist_tensor *k,
                                                    const struct geist_tensor *v,
                                                    size_t                     q_offset,
                                                    size_t                     sliding_window,
                                                    struct geist_tensor       *out) {
    /* Flash-decoding: n_q == 1 with f16 KV and enough context to make the
     * one-workgroup-per-head direct kernel starve the GPU. Partials go into
     * the device x-ring; a combine pass reduces per head. Heads past 512
     * (absorbed MLA's 576, #504) take the _mla variants, from an F16 or the
     * FP32 cache they get by default (#375). */
    struct vk_state *stt = be->state;
    const bool dec   = q != nullptr && k != nullptr && v != nullptr && out != nullptr &&
                       q->ndim == 3 && q->shape[0] == 1 && (size_t) k->shape[0] > 192 &&
                       q->shape[2] % 4 == 0 && k->shape[1] > 0 && q->shape[1] % k->shape[1] == 0 &&
                       vk_t_n(q) != 0;
    const bool kv16d = dec && k->dtype == GEIST_DTYPE_F16 && vk_t_n16(k) != 0;
    const bool mla   = dec && q->shape[2] > VK_ATTN_PART_MAX_HEAD_DIM &&
                       q->shape[2] <= VK_ATTN_MAX_HEAD_DIM && (kv16d || vk_t_n(k) != 0);
    const enum vk_pipe mla_pipe = kv16d ? VK_PIPE_ATTN_PART_MLA_F16 : VK_PIPE_ATTN_PART_MLA_F32;
    if (mla ? stt->pipes[mla_pipe] != VK_NULL_HANDLE
            : kv16d && q->shape[2] <= VK_ATTN_PART_MAX_HEAD_DIM &&
                        stt->pipes[VK_PIPE_ATTN_PART_F16] != VK_NULL_HANDLE &&
                        stt->pipes[VK_PIPE_ATTN_PART_G2_F16] != VK_NULL_HANDLE) {
        uint32_t qh, hd, n_kv, kvh, qpos, win;
        if (vk_ckd_u32((size_t) q->shape[1], &qh) || vk_ckd_u32((size_t) q->shape[2], &hd) ||
            vk_ckd_u32((size_t) k->shape[0], &n_kv) || vk_ckd_u32((size_t) k->shape[1], &kvh) ||
            vk_ckd_u32(q_offset, &qpos) || vk_ckd_u32(sliding_window, &win)) {
            return vk_too_wide(be, "attention");
        }
        /* keys [s_lo, s_end): causal and sliding-window bounds of the query */
        const uint32_t s_end = qpos < n_kv ? qpos + 1u : n_kv;
        const uint32_t s_lo  = win > 0u && qpos >= win ? qpos + 1u - win : 0u;
        /* q-heads per workgroup: the whole GQA group, in batches of at most
         * VK_ATTN_PART_MAX_GROUP; the narrowest variant that holds one */
        const uint32_t grp  = qh / kvh;
        const uint32_t n_zb = grp / VK_ATTN_PART_MAX_GROUP + (grp % VK_ATTN_PART_MAX_GROUP != 0u);
        const uint32_t gb   = grp / n_zb + (grp % n_zb != 0u);
        const enum vk_pipe part_pipe = mla        ? mla_pipe
                                       : gb <= 2u ? VK_PIPE_ATTN_PART_G2_F16
                                                  : VK_PIPE_ATTN_PART_F16;
        uint32_t           tile, n_tiles, n_chunks;
        vk_attn_part_geometry(
                s_lo < s_end ? s_end - s_lo : 0u, kvh * n_zb, &tile, &n_tiles, &n_chunks);
        const size_t           part_bytes = (size_t) qh * n_chunks * (hd + 2u) * 4u;
        VkDescriptorBufferInfo bq, bk, bv, bo;
        uint32_t               qo, ko, vo, oo;
        if (stt->xring == nullptr &&
            vk_buffer_create(
                    be, VK_XRING_CAP, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_DEVICE, &stt->xring) !=
                    GEIST_OK) {
            goto attn_generic;
        }
        if (stt->xring_used + part_bytes > stt->xring->bytes) {
            vk_seq_flush(stt);
        }
        if (part_bytes > stt->xring->bytes || !vk_tensor_gpu(q, &bq, &qo) ||
            !(kv16d ? vk_tensor_gpu_f16(k, &bk, &ko) && vk_tensor_gpu_f16(v, &bv, &vo)
                    : v->dtype == GEIST_DTYPE_F32 && vk_t_n(v) != 0 && vk_tensor_gpu(k, &bk, &ko) &&
                              vk_tensor_gpu(v, &bv, &vo)) ||
            !vk_tensor_gpu(out, &bo, &oo) ||
            ((qo | ko | vo) & 3u) != 0u /* 4-wide K/V/Q streams */) {
            goto attn_generic;
        }
        uint32_t po; /* < VK_XRING_CAP / 4; checked all the same */
        if (vk_ckd_u32(stt->xring_used / 4u, &po)) {
            return vk_too_wide(be, "attention");
        }
        const struct vk_attn_part_push push1 = {
                qh, kvh, hd, s_lo, s_end, tile, n_tiles, gb, qo, ko, vo, po, n_chunks};
        VkDescriptorBufferInfo bi1[4] = {
                bq, bk, bv, {.buffer = stt->xring->buf, .range = VK_WHOLE_SIZE}};
        const struct vk_access acc1[4] = {
                vk_acc_tensor(q, false),
                kv16d ? vk_acc_tensor16(k, false) : vk_acc_tensor(k, false),
                kv16d ? vk_acc_tensor16(v, false) : vk_acc_tensor(v, false),
                vk_acc(stt->xring_used, part_bytes, true)};
        if (vk_seq_dispatch_acc(
                    be, part_pipe, bi1, acc1, &push1, sizeof(push1), n_chunks, kvh, n_zb) !=
            GEIST_OK) {
            goto attn_generic;
        }
        const struct vk_attn_comb_push push2 = {qh, hd, n_chunks, po, oo};
        VkDescriptorBufferInfo bi2[2]  = {{.buffer = stt->xring->buf, .range = VK_WHOLE_SIZE}, bo};
        const struct vk_access acc2[2] = {vk_acc(stt->xring_used, part_bytes, false),
                                          vk_acc_tensor(out, true)};
        stt->xring_used                = (stt->xring_used + part_bytes + 63u) & ~(size_t) 63u;
        const uint32_t hd4             = hd / 4u;
        return vk_seq_dispatch_acc(be,
                                   VK_PIPE_ATTN_COMB,
                                   bi2,
                                   acc2,
                                   &push2,
                                   sizeof(push2),
                                   qh,
                                   hd4 / VK_ATTN_COMB_SLICES + (hd4 % VK_ATTN_COMB_SLICES != 0u),
                                   1);
    }
attn_generic:;
    {
        VkDescriptorBufferInfo bi[4];
        uint32_t               off[4];
        const bool             kv16 = k != nullptr && k->dtype == GEIST_DTYPE_F16;
        if (q != nullptr && k != nullptr && q->ndim == 3 && k->ndim == 3 && vk_t_n(q) != 0 &&
            q->shape[2] <= VK_ATTN_MAX_HEAD_DIM /* q staged in shared memory */ &&
            (kv16 ? (vk_t_n16(k) != 0 && vk_t_n16(v) != 0 &&
                     vk_tensor_gpu_f16(k, &bi[1], &off[1]) && vk_tensor_gpu_f16(v, &bi[2], &off[2]))
                  : (vk_t_n(k) != 0 && vk_t_n(v) != 0 && vk_tensor_gpu(k, &bi[1], &off[1]) &&
                     vk_tensor_gpu(v, &bi[2], &off[2]))) &&
            vk_t_n(out) != 0 && vk_tensor_gpu(q, &bi[0], &off[0]) &&
            vk_tensor_gpu(out, &bi[3], &off[3]) &&
            /* f16 kernel streams q/k/v as 4-wide vectors */
            (!kv16 || ((off[0] | off[1] | off[2]) & 3u) == 0u)) {
            uint32_t n_q, qh, hd, n_kv, kvh, qpos, win;
            if (vk_ckd_u32((size_t) q->shape[0], &n_q) || vk_ckd_u32((size_t) q->shape[1], &qh) ||
                vk_ckd_u32((size_t) q->shape[2], &hd) || vk_ckd_u32((size_t) k->shape[0], &n_kv) ||
                vk_ckd_u32((size_t) k->shape[1], &kvh) || vk_ckd_u32(q_offset, &qpos) ||
                vk_ckd_u32(sliding_window, &win)) {
                return vk_too_wide(be, "attention");
            }
            const uint32_t push[11] = {
                    n_q, n_kv, qh, kvh, hd, qpos, win, off[0], off[1], off[2], off[3]};
            const struct vk_access acc[4] = {
                    vk_acc_tensor(q, false),
                    kv16 ? vk_acc_tensor16(k, false) : vk_acc_tensor(k, false),
                    kv16 ? vk_acc_tensor16(v, false) : vk_acc_tensor(v, false),
                    vk_acc_tensor(out, true)};
            /* Tensor-core kernel: prefill only (n_q > 1; decode has the
             * attn_part_f16/attn_comb path above), one variant per head_dim
             * (96: BitNet b1.58-large; 128: Qwen3; 192: DeepSeek-V2-Lite's
             * decompressed MLA; 256: qwen35/Bonsai, Gemma's local layers; 512:
             * Gemma 4's global layers, two column halves in z; 576: absorbed
             * MLA, thirds in z, also from the FP32 cache, #504). Same push
             * layout and bindings as VK_PIPE_ATTENTION_F16, sliding window
             * included, just a 16-row dispatch. */
            const enum vk_pipe cm_pipe =
                    !kv16       ? (hd == 576 && ((off[0] | off[1] | off[2]) & 3u) == 0u
                                           ? VK_PIPE_ATTENTION_F32_HD576_CM
                                           : VK_PIPE_COUNT)
                    : hd == 96  ? VK_PIPE_ATTENTION_F16_HD96_CM
                    : hd == 128 ? VK_PIPE_ATTENTION_F16_HD128_CM
                    : hd == 192 ? VK_PIPE_ATTENTION_F16_HD192_CM
                    : hd == 256 ? VK_PIPE_ATTENTION_F16_CM
                    : hd == 512 ? VK_PIPE_ATTENTION_F16_HD512_CM
                    : hd == 576 ? VK_PIPE_ATTENTION_F16_HD576_CM
                                : VK_PIPE_COUNT;
            /* Four subgroups per workgroup sharing 64-key steps, one online-
             * softmax pass (#475): written for 32-lane subgroups (it maps
             * subgroup ids and softmax lanes onto that), so other widths keep
             * the one-subgroup kernel, as vk_linear_cm_route does. */
            const enum vk_pipe mw_pipe = hd == 128   ? VK_PIPE_ATTENTION_F16_HD128_MW_CM
                                         : hd == 256 ? VK_PIPE_ATTENTION_F16_MW_CM
                                         : hd == 512 ? VK_PIPE_ATTENTION_F16_HD512_MW_CM
                                                     : VK_PIPE_COUNT;
            /* 576 (absorbed MLA, #504): the same kernel with the q heads of a
             * KV head folded into the 16 rows of a tile (one token's heads
             * at MLA's one latent KV head), so a K / V chunk serves 16 heads
             * and the scores are computed once. Rows of a dispatch: n_q x
             * the group, in tiles of 16 along x. */
            const uint64_t fold_tiles = ((uint64_t) n_q * (qh / kvh) + 15u) / 16u;
            if (kv16 && n_q > 1 && hd == 576 && stt->subgroup_size == 32u &&
                fold_tiles <= 65535u /* x limit Vulkan guarantees */ &&
                stt->pipes[VK_PIPE_ATTENTION_F16_HD576_MW_CM] != VK_NULL_HANDLE) {
                return vk_seq_dispatch_acc(be,
                                           VK_PIPE_ATTENTION_F16_HD576_MW_CM,
                                           bi,
                                           acc,
                                           push,
                                           sizeof(push),
                                           (uint32_t) fold_tiles,
                                           kvh,
                                           1);
            }
            if (kv16 && n_q > 1 && mw_pipe != VK_PIPE_COUNT && stt->subgroup_size == 32u &&
                stt->pipes[mw_pipe] != VK_NULL_HANDLE) {
                return vk_seq_dispatch_acc(be,
                                           mw_pipe,
                                           bi,
                                           acc,
                                           push,
                                           sizeof(push),
                                           n_q / 16u + (n_q % 16u != 0u ? 1u : 0u),
                                           qh,
                                           1);
            }
            if (n_q > 1 && cm_pipe != VK_PIPE_COUNT && stt->pipes[cm_pipe] != VK_NULL_HANDLE) {
                return vk_seq_dispatch_acc(be,
                                           cm_pipe,
                                           bi,
                                           acc,
                                           push,
                                           sizeof(push),
                                           n_q / 16u + (n_q % 16u != 0u ? 1u : 0u),
                                           qh,
                                           hd == 512   ? 2u
                                           : hd == 576 ? 3u
                                                       : 1u);
            }
            /* Without cooperative matrices (#588): one workgroup per 16
             * rows, which reads a key and a value once per tile where the
             * kernel below reads them once per row. On the Ryzen 9950X's
             * integrated Radeon the per-row kernel took a third of
             * OLMoE-1B-7B's pp512 (2.5 of 7.6 s, run 4026) and 43 % of
             * Qwen3-30B-A3B's (11.5 of 26.8 s, run 4028); the tile takes
             * 0.28 s and 1.6 s. */
            if (kv16 && n_q > 1 && hd % 4u == 0 && hd <= VK_ATTN_RT_MAX_HEAD_DIM &&
                stt->pipes[VK_PIPE_ATTENTION_F16_RT] != VK_NULL_HANDLE) {
                return vk_seq_dispatch_acc(be,
                                           VK_PIPE_ATTENTION_F16_RT,
                                           bi,
                                           acc,
                                           push,
                                           sizeof(push),
                                           (n_q + VK_ATTN_RT_ROWS - 1u) / VK_ATTN_RT_ROWS,
                                           qh,
                                           1);
            }
            return vk_seq_dispatch_acc(be,
                                       kv16 ? VK_PIPE_ATTENTION_F16 : VK_PIPE_ATTENTION,
                                       bi,
                                       acc,
                                       push,
                                       sizeof(push),
                                       n_q,
                                       qh,
                                       1);
        }
    }
    size_t       nq = 0, nk = 0, nv = 0, no = 0;
    const float *qp = vk_tensor_host(q, &nq);
    const float *kp = vk_tensor_host(k, &nk);
    const float *vp = vk_tensor_host(v, &nv);
    float       *op = vk_tensor_host(out, &no);
    if (qp == nullptr || kp == nullptr || vp == nullptr || op == nullptr || q->ndim != 3 ||
        k->ndim != 3 || v->ndim != 3) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan attention: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    attention_mqa_causal_kv((size_t) q->shape[0],
                            (size_t) k->shape[0],
                            q_offset,
                            (size_t) q->shape[1],
                            (size_t) k->shape[1],
                            (size_t) q->shape[2],
                            sliding_window,
                            qp,
                            kp,
                            vp,
                            op);
    return GEIST_OK;
}

/* ---- Batched-submit ops ----------------------------------------------- */

[[nodiscard]] static enum geist_status vk_rmsnorm_add(struct geist_backend      *be,
                                                      const struct geist_tensor *res,
                                                      const struct geist_tensor *x,
                                                      const struct geist_tensor *w,
                                                      float                      eps,
                                                      struct geist_tensor       *y) {
    const size_t n    = vk_t_n(x);
    const size_t feat = n != 0 ? (size_t) x->shape[x->ndim - 1] : 0;
    {
        VkDescriptorBufferInfo bi[4];
        uint32_t               off[4];
        if (feat != 0 && n % feat == 0 && vk_t_n(w) == feat && vk_t_n(res) == n && vk_t_n(y) == n &&
            vk_tensor_gpu(x, &bi[0], &off[0]) && vk_tensor_gpu(w, &bi[1], &off[1]) &&
            vk_tensor_gpu(res, &bi[2], &off[2]) && vk_tensor_gpu(y, &bi[3], &off[3])) {
            struct {
                uint32_t rows, feat, x, w, r, y;
                float    eps;
            } push = {0, 0, off[0], off[1], off[2], off[3], eps};
            if (vk_ckd_u32(n / feat, &push.rows) || vk_ckd_u32(feat, &push.feat)) {
                return vk_too_wide(be, "rmsnorm_add");
            }
            const struct vk_access acc[4] = {vk_acc_tensor(x, false),
                                             vk_acc_tensor(w, false),
                                             vk_acc_tensor(res, false),
                                             vk_acc_tensor(y, true)};
            return vk_seq_dispatch_acc(
                    be, VK_PIPE_RMSNORM_ADD, bi, acc, &push, sizeof(push), push.rows, 1, 1);
        }
    }
    /* CPU fallback: y = res + rmsnorm(x) * w */
    size_t       nx = 0, nw = 0, nr = 0, ny = 0;
    const float *xp = vk_tensor_host(x, &nx);
    const float *wp = vk_tensor_host(w, &nw);
    const float *rp = vk_tensor_host(res, &nr);
    float       *yp = vk_tensor_host(y, &ny);
    if (xp == nullptr || wp == nullptr || rp == nullptr || yp == nullptr || nx != ny || nr != nx ||
        feat == 0 || nw != feat || nx % feat != 0) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan rmsnorm_add: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    for (size_t r = 0; r < nx / feat; r++) {
        const float *row_x = xp + r * feat;
        const float *row_r = rp + r * feat;
        float       *row_y = yp + r * feat;
        double       sumsq = 0.0;
        for (size_t i = 0; i < feat; i++) {
            sumsq += (double) row_x[i] * (double) row_x[i];
        }
        const float inv = (float) (1.0 / sqrt(sumsq / (double) feat + (double) eps));
        for (size_t i = 0; i < feat; i++) {
            row_y[i] = row_r[i] + row_x[i] * inv * wp[i];
        }
    }
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status vk_scale_f32(struct geist_backend      *be,
                                                    const struct geist_tensor *x,
                                                    float                      scale,
                                                    struct geist_tensor       *y) {
    /* Contiguous, or two row views of the same rows x cols (#504: deepseek2
     * assembles K, V and q by strided copies, scale 1, and zeros, scale 0). */
    size_t rows = 0, cols = 0, xs = 0, yr = 0, yc = 0, ys = 0;
    if (!vk_t_geom(x, &rows, &cols, &xs) || !vk_t_geom(y, &yr, &yc, &ys) ||
        (yr != rows && !(yr == 1 && rows * cols == yc) && !(rows == 1 && yr * yc == cols))) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan scale_f32: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    /* One side contiguous: its rows follow the other side's. */
    if (rows == 1 && yr > 1) {
        rows = yr;
        cols = yc;
        xs   = yc;
    } else if (yr == 1 && rows > 1) {
        ys = cols;
    } else if (yc != cols) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan scale_f32: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    const size_t n = rows * cols;
    {
        VkDescriptorBufferInfo bi[2];
        uint32_t               off[2];
        if (vk_tensor_gpu(x, &bi[0], &off[0]) && vk_tensor_gpu(y, &bi[1], &off[1])) {
            struct {
                uint32_t n, x, y;
                float    scale;
                uint32_t cols, xs, ys;
            } push = {0, off[0], off[1], scale, 0, 0, 0};
            if (vk_ckd_u32(n, &push.n) || vk_ckd_u32(cols, &push.cols) ||
                vk_ckd_u32(xs, &push.xs) || vk_ckd_u32(ys, &push.ys)) {
                return vk_too_wide(be, "scale_f32");
            }
            const struct vk_access acc[2] = {vk_acc_tensor(x, false), vk_acc_tensor(y, true)};
            return vk_seq_dispatch_acc(
                    be, VK_PIPE_SCALE, bi, acc, &push, sizeof(push), vk_groups(push.n), 1, 1);
        }
    }
    const float *xp = vk_tensor_host(x, nullptr);
    float       *yp = vk_tensor_host(y, nullptr);
    if (xp == nullptr || yp == nullptr) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan scale_f32: bad inputs");
        return GEIST_E_INVALID_ARG;
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            yp[r * ys + c] = xp[r * xs + c] * scale;
        }
    }
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status
vk_argmax_f32(struct geist_backend *be, const struct geist_tensor *logits, int32_t *out_index) {
    struct vk_state       *st = be->state;
    const size_t           n  = vk_t_n(logits);
    VkDescriptorBufferInfo bi[2];
    uint32_t               off[2];
    if (n == 0 || out_index == nullptr || !vk_tensor_gpu(logits, &bi[0], &off[0])) {
        return GEIST_E_UNSUPPORTED; /* arch scans on the host */
    }
    if (st->argmax_out == nullptr) {
        if (vk_buffer_create(be, 16, GEIST_BUFFER_STAGING, GEIST_MEMORY_AUTO, &st->argmax_out) !=
            GEIST_OK) {
            return GEIST_E_UNSUPPORTED;
        }
    }
    bi[1] = (VkDescriptorBufferInfo) {.buffer = st->argmax_out->buf, .range = VK_WHOLE_SIZE};
    uint32_t push[3] = {0, off[0], 0};
    if (vk_ckd_u32(n, &push[0])) {
        return vk_too_wide(be, "argmax");
    }
    const struct vk_access acc[2] = {vk_acc_tensor(logits, false), vk_acc_all(true)};
    enum geist_status      s =
            vk_seq_dispatch_acc(be, VK_PIPE_ARGMAX, bi, acc, push, sizeof(push), 1, 1, 1);
    if (s != GEIST_OK) {
        return s; /* a failed dispatch is an error, not a host scan */
    }
    vk_seq_flush(st); /* the one intended sync point per decoded token */
    if (vk_seq_take_failure(st) != GEIST_OK) {
        return GEIST_E_BACKEND; /* the staging word is not this token's argmax */
    }
    *out_index = ((const int32_t *) st->argmax_out->mapped)[0];
    return GEIST_OK;
}

/* Tensor-path linear: x staged into the VRAM ring, weight from the VRAM
 * registry, y written to its host-visible home — no host round-trip, no
 * flush. The hot path. */
/* Async streaming (#78 phase 2): copy `src` into slot k on the transfer
 * queue, after the slot's last reader is done (tl_comp >= wslot_free[k]);
 * the copy signals tl_copy = wslot_ready[k] when it lands. */
[[nodiscard]] static enum geist_status
vk_xq_copy(struct vk_state *st, uint32_t k, const struct geist_buffer *src) {
    /* The slot's command buffer may still be pending from its last copy. */
    if (st->wslot_ready[k] != 0) {
        const VkSemaphoreWaitInfo wi = {.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                        .semaphoreCount = 1,
                                        .pSemaphores    = &st->tl_copy,
                                        .pValues        = &st->wslot_ready[k]};
        if (st->fn.WaitSemaphores(st->device, &wi, UINT64_MAX) != VK_SUCCESS) {
            return GEIST_E_BACKEND;
        }
    }
    const VkCommandBuffer          cb     = st->xq_cmd[k];
    const VkCommandBufferBeginInfo begin  = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    const VkBufferCopy             region = {
            .srcOffset = src->base_off, .dstOffset = st->wslot[k]->base_off, .size = src->bytes};
    if (st->fn.ResetCommandBuffer(cb, 0) != VK_SUCCESS ||
        st->fn.BeginCommandBuffer(cb, &begin) != VK_SUCCESS) {
        return GEIST_E_BACKEND;
    }
    st->fn.CmdCopyBuffer(cb, src->buf, st->wslot[k]->buf, 1, &region);
    if (st->fn.EndCommandBuffer(cb) != VK_SUCCESS) {
        return GEIST_E_BACKEND;
    }
    const uint64_t                      sig = st->tl_copy_val + 1;
    const VkPipelineStageFlags          wst = VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkTimelineSemaphoreSubmitInfo tl  = {
            .sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount   = 1,
            .pWaitSemaphoreValues      = &st->wslot_free[k],
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues    = &sig};
    const VkSubmitInfo info = {.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                               .pNext                = &tl,
                               .waitSemaphoreCount   = 1,
                               .pWaitSemaphores      = &st->tl_comp,
                               .pWaitDstStageMask    = &wst,
                               .commandBufferCount   = 1,
                               .pCommandBuffers      = &cb,
                               .signalSemaphoreCount = 1,
                               .pSignalSemaphores    = &st->tl_copy};
    if (st->fn.QueueSubmit(st->xq, 1, &info, VK_NULL_HANDLE) != VK_SUCCESS) {
        return GEIST_E_BACKEND;
    }
    st->tl_copy_val    = sig;
    st->wslot_ready[k] = sig;
    st->wslot_src[k]   = src;
    st->stat_streamed++;
    st->stat_streamed_bytes += src->bytes;
    return GEIST_OK;
}

/* Async streaming (#78): the GEMM that reads slot wslot_reader is recorded;
 * its submission signals tl_comp, which frees the slot for the next copy. */
static void vk_weight_done(struct vk_state *st) {
    if (st->wslot_reader < 0) {
        return;
    }
    st->seq_signal_comp              = ++st->tl_comp_val;
    st->wslot_free[st->wslot_reader] = st->tl_comp_val;
    st->wslot_reader                 = -1;
    vk_seq_cut(st);
}

/* ---- MoE prefill staging (#239) --------------------------------------- */

/* Unbinds the staged weights from their slots. */
static void vk_stage_unbind(struct vk_state *st) {
    for (size_t i = 0; i < st->stage_n; ++i) {
        if (st->stage_src[i] != nullptr) {
            st->stage_src[i]->staged = nullptr;
        }
        st->stage_src[i] = nullptr;
    }
    st->stage_n        = 0;
    st->stage_unwaited = false;
}

void vk_stage_release(struct geist_backend *be, struct vk_state *st) {
    vk_seq_flush(st);
    if (st->xq_on) {
        (void) st->fn.QueueWaitIdle(st->xq);
    }
    vk_stage_unbind(st);
    for (size_t i = 0; i < st->stage_cap; ++i) {
        vk_buffer_destroy(be, st->stage_slot[i]);
        st->stage_slot[i] = nullptr;
    }
    st->stage_cap   = 0;
    st->stage_bytes = 0;
}

[[nodiscard]] static enum geist_status
vk_stage_reserve_slots(struct geist_backend            *be,
                       size_t                           n_slots,
                       size_t                           n_like,
                       const struct geist_weight *const like[static n_like]) {
    struct vk_state *st         = be->state;
    size_t           slot_bytes = 0;
    for (size_t i = 0; i < n_like; ++i) {
        const size_t b = like[i] != nullptr ? vk_weight_bytes(like[i]) : 0;
        slot_bytes     = b > slot_bytes ? b : slot_bytes;
    }
    if (n_slots == 0 || slot_bytes == 0 || n_slots > VK_STAGE_MAX) {
        geist_backend_set_error(be,
                                GEIST_E_INVALID_ARG,
                                "vulkan: %zu staging slots (1 to %d)",
                                n_slots,
                                (int) VK_STAGE_MAX);
        return GEIST_E_INVALID_ARG;
    }
    if (n_slots <= st->stage_cap && slot_bytes <= st->stage_bytes) {
        return GEIST_OK;
    }
    const size_t n = n_slots > st->stage_cap ? n_slots : st->stage_cap;
    const size_t b = slot_bytes > st->stage_bytes ? slot_bytes : st->stage_bytes;
    vk_stage_release(be, st);
    enum geist_status s = GEIST_OK;
    /* Shared with the transfer queue, like the streaming slots. */
    st->wslot_creating = true;
    for (size_t i = 0; i < n && s == GEIST_OK; ++i) {
        s = vk_buffer_create(be, b, GEIST_BUFFER_WEIGHT, GEIST_MEMORY_DEVICE, &st->stage_slot[i]);
        st->stage_cap = i + (s == GEIST_OK);
    }
    st->wslot_creating = false;
    st->stage_bytes    = b;
    if (s != GEIST_OK) {
        vk_stage_release(be, st);
    }
    return s;
}

[[nodiscard]] static enum geist_status
vk_stage_weights(struct geist_backend *be, size_t n, const struct geist_weight *const w[static n]) {
    struct vk_state *st = be->state;
    vk_stage_unbind(st);
    if (n > st->stage_cap) {
        return GEIST_E_UNSUPPORTED;
    }
    struct geist_buffer *src[VK_STAGE_MAX];
    for (size_t i = 0; i < n; ++i) {
        src[i] = w[i] != nullptr ? vk_weight_lookup(st, w[i]->raw) : nullptr;
        if (src[i] == nullptr || (src[i]->memory_flags & GEIST_MEMORY_HOST) == 0 ||
            src[i]->buf == VK_NULL_HANDLE || src[i]->bytes > st->stage_bytes) {
            return GEIST_E_UNSUPPORTED;
        }
        for (size_t j = 0; j < i; ++j) {
            if (src[j] == src[i]) {
                return GEIST_E_UNSUPPORTED; /* one slot per weight */
            }
        }
    }
    if (st->xq_on && st->stage_xq) {
        /* Work recorded so far may carry the signal the copies wait for. */
        if (st->seq_signal_comp != 0) {
            vk_seq_cut(st);
        }
        /* The command buffer may still be pending from the last copies. */
        if (st->stage_ready != 0) {
            const VkSemaphoreWaitInfo wi = {.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                            .semaphoreCount = 1,
                                            .pSemaphores    = &st->tl_copy,
                                            .pValues        = &st->stage_ready};
            if (st->fn.WaitSemaphores(st->device, &wi, UINT64_MAX) != VK_SUCCESS) {
                return GEIST_E_BACKEND;
            }
        }
        const VkCommandBuffer          cb    = st->stage_cmd;
        const VkCommandBufferBeginInfo begin = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        if (st->fn.ResetCommandBuffer(cb, 0) != VK_SUCCESS ||
            st->fn.BeginCommandBuffer(cb, &begin) != VK_SUCCESS) {
            return GEIST_E_BACKEND;
        }
        for (size_t i = 0; i < n; ++i) {
            const VkBufferCopy region = {.srcOffset = src[i]->base_off,
                                         .dstOffset = st->stage_slot[i]->base_off,
                                         .size      = src[i]->bytes};
            st->fn.CmdCopyBuffer(cb, src[i]->buf, st->stage_slot[i]->buf, 1, &region);
        }
        if (st->fn.EndCommandBuffer(cb) != VK_SUCCESS) {
            return GEIST_E_BACKEND;
        }
        const uint64_t                      sig = st->tl_copy_val + 1;
        const VkPipelineStageFlags          wst = VK_PIPELINE_STAGE_TRANSFER_BIT;
        const VkTimelineSemaphoreSubmitInfo tl  = {
                .sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
                .waitSemaphoreValueCount   = 1,
                .pWaitSemaphoreValues      = &st->stage_free,
                .signalSemaphoreValueCount = 1,
                .pSignalSemaphoreValues    = &sig};
        const VkSubmitInfo info = {.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                   .pNext                = &tl,
                                   .waitSemaphoreCount   = 1,
                                   .pWaitSemaphores      = &st->tl_comp,
                                   .pWaitDstStageMask    = &wst,
                                   .commandBufferCount   = 1,
                                   .pCommandBuffers      = &cb,
                                   .signalSemaphoreCount = 1,
                                   .pSignalSemaphores    = &st->tl_copy};
        if (st->fn.QueueSubmit(st->xq, 1, &info, VK_NULL_HANDLE) != VK_SUCCESS) {
            return GEIST_E_BACKEND;
        }
        st->tl_copy_val    = sig;
        st->stage_ready    = sig;
        st->stage_unwaited = true;
    } else {
        /* In the batch: the hazard tracking orders each copy after the
         * slot's last reader and before its next. */
        for (size_t i = 0; i < n; ++i) {
            const enum geist_status s =
                    vk_buffer_copy(st->stage_slot[i], 0, src[i], 0, src[i]->bytes);
            if (s != GEIST_OK) {
                return s;
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        src[i]->staged   = st->stage_slot[i];
        st->stage_src[i] = src[i];
        st->stat_staged_bytes += src[i]->bytes;
    }
    st->stage_n = n;
    st->stat_staged += n;
    return GEIST_OK;
}

/* A GEMM is about to read a staged weight: the first since the copies went
 * to the transfer queue starts a submission that waits for them (the work
 * recorded before runs meanwhile), and every submission with such a reader
 * signals tl_comp; the last of them frees the slots for the next copies. */
static void vk_stage_read(struct vk_state *st) {
    if (!st->xq_on || !st->stage_xq) {
        return;
    }
    if (st->stage_unwaited) {
        vk_seq_cut(st);
        if (st->stage_ready > st->seq_wait_copy) {
            st->seq_wait_copy = st->stage_ready;
        }
        st->stage_unwaited = false;
    }
    if (st->seq_signal_comp == 0) {
        st->seq_signal_comp = ++st->tl_comp_val;
    }
    st->stage_free = st->seq_signal_comp;
}

/* The buffer linear_t binds for weight `wbuf` at m rows: wbuf itself, or,
 * for a weight spilled to host memory at m >= stream_m_min, the next of two
 * VRAM slots after a copy of it there (#78). In the batch, the sequence's
 * hazard tracking orders the copy before the GEMM and the next copy into a
 * slot after the GEMM that read it. With async streaming the copy runs on
 * the transfer queue instead (vk_xq_copy), the GEMM gets a submission of its
 * own that waits for it, and the weight streamed after this one last chunk
 * is copied into the other slot while the GEMM runs. */
[[nodiscard]] static enum geist_status vk_weight_bind(struct geist_backend *be,
                                                      struct geist_buffer  *wbuf,
                                                      size_t                m,
                                                      struct geist_buffer **out) {
    struct vk_state *st = be->state;
    *out                = wbuf;
    if (wbuf->staged != nullptr) {
        vk_stage_read(st);
        *out = wbuf->staged;
        return GEIST_OK;
    }
    if (wbuf->device_mem || m < st->stream_m_min) {
        return GEIST_OK;
    }
    /* A slot that already holds or receives this weight: the prefetch hit. */
    const int held = !st->xq_on                 ? -1
                     : st->wslot_src[0] == wbuf ? 0
                     : st->wslot_src[1] == wbuf ? 1
                                                : -1;
    if (held >= 0) {
        st->wslot_next = (uint32_t) held;
    }
    struct geist_buffer **slot = &st->wslot[st->wslot_next];
    if (*slot == nullptr || (*slot)->bytes < wbuf->bytes) {
        /* the old slot may be bound by a recorded dispatch, or be the
         * target of a copy on the transfer queue */
        vk_seq_flush(st);
        if (st->xq_on) {
            (void) st->fn.QueueWaitIdle(st->xq);
            st->wslot_src[st->wslot_next] = nullptr;
        }
        if (*slot != nullptr) {
            vk_buffer_destroy(be, *slot);
            *slot = nullptr;
        }
        st->wslot_creating = true;
        const enum geist_status cs =
                vk_buffer_create(be, wbuf->bytes, GEIST_BUFFER_WEIGHT, GEIST_MEMORY_DEVICE, slot);
        st->wslot_creating = false;
        if (cs != GEIST_OK) {
            fprintf(stderr,
                    "geist vulkan: no VRAM for a %zu MiB weight slot; spilled weights are read "
                    "over the bus (#78)\n",
                    wbuf->bytes >> 20);
            st->stream_m_min = SIZE_MAX;
            return GEIST_OK;
        }
    }
    const uint32_t k = st->wslot_next;
    if (st->xq_on) {
        enum geist_status s = GEIST_OK;
        if (held < 0) {
            s = vk_xq_copy(st, k, wbuf);
        } else {
            st->stat_prefetch_hits++;
        }
        if (s == GEIST_OK) {
            if (st->stream_prev != nullptr && st->stream_prev != wbuf) {
                st->stream_prev->stream_next = wbuf;
            }
            st->stream_prev = wbuf;
            /* The GEMM goes into a submission of its own that waits for the copy. */
            vk_seq_cut(st);
            if (st->wslot_ready[k] > st->seq_wait_copy) {
                st->seq_wait_copy = st->wslot_ready[k];
            }
            st->wslot_reader = (int) k;
            st->wslot_next   = k ^ 1u;
            /* Prefetch what came after this weight last time into the other slot. */
            const struct geist_buffer *p = wbuf->stream_next;
            if (p != nullptr && p != wbuf && st->wslot_src[k ^ 1u] != p &&
                st->wslot[k ^ 1u] != nullptr && st->wslot[k ^ 1u]->bytes >= p->bytes) {
                s = vk_xq_copy(st, k ^ 1u, p);
            }
        }
        if (s == GEIST_OK) {
            *out = *slot;
            return GEIST_OK;
        }
        /* The transfer queue failed: wait for it and stream in the batch from here. */
        (void) st->fn.QueueWaitIdle(st->xq);
        st->xq_on        = false;
        st->wslot_reader = -1;
        fprintf(stderr, "geist vulkan: async streaming off, copies stay in the batch (#78)\n");
    }
    const enum geist_status s = vk_buffer_copy(*slot, 0, wbuf, 0, wbuf->bytes);
    if (s != GEIST_OK) {
        return s;
    }
    st->wslot_next ^= 1u;
    st->stat_streamed++;
    st->stat_streamed_bytes += wbuf->bytes;
    *out = *slot;
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status vk_linear_t(struct geist_backend      *be,
                                                   const struct geist_tensor *t_x,
                                                   const struct geist_weight *w,
                                                   const struct geist_tensor *t_w,
                                                   size_t                     m,
                                                   struct geist_tensor       *t_y) {
    (void) t_w;
    struct vk_state       *st = be->state;
    const struct vk_dtype *ld = vk_linear_dtype((enum geist_dtype) w->dtype);
    if (ld == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const enum vk_pipe     mv = ld->mv, mm = ld->mm;
    struct geist_buffer   *wbuf = vk_weight_lookup(st, w->raw);
    VkDescriptorBufferInfo bi[3];
    uint32_t               xo, yo;
    if (wbuf == nullptr || m == 0 || vk_t_n(t_x) == 0 || vk_t_n(t_y) == 0 ||
        !vk_tensor_gpu(t_y, &bi[2], &yo)) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t n_in, n_out, m32, x_stride, y_stride;
    if (vk_ckd_u32((size_t) w->n_in, &n_in) || vk_ckd_u32((size_t) w->n_out, &n_out) ||
        vk_ckd_u32(m, &m32) ||
        vk_ckd_u32(t_y->ndim >= 2 ? (size_t) t_y->stride[t_y->ndim - 2] : n_out, &y_stride)) {
        return vk_too_wide(be, "linear_t");
    }
    if (t_x->buffer->device_mem) {
        /* BAR-resident activations: bind in place, no staging copy. */
        if (!vk_tensor_gpu(t_x, &bi[0], &xo)) {
            return GEIST_E_UNSUPPORTED;
        }
        if (vk_ckd_u32(t_x->ndim >= 2 ? (size_t) t_x->stride[t_x->ndim - 2] : n_in, &x_stride)) {
            return vk_too_wide(be, "linear_t");
        }
    } else {
        if (!vk_xring_stage(be, t_x, m, n_in, &xo)) {
            return GEIST_E_UNSUPPORTED;
        }
        bi[0]    = (VkDescriptorBufferInfo) {.buffer = st->xring->buf, .range = VK_WHOLE_SIZE};
        x_stride = n_in; /* ring copy is contiguous */
    }
    const enum geist_status bs = vk_weight_bind(be, wbuf, m, &wbuf);
    if (bs != GEIST_OK) {
        return bs;
    }
    bi[1] = (VkDescriptorBufferInfo) {.buffer = wbuf->buf, .range = VK_WHOLE_SIZE};
    const struct vk_push push = {.n_in           = n_in,
                                 .n_out          = n_out,
                                 .blocks_per_row = n_in / ld->block_elems,
                                 .rows           = m32,
                                 .x_offset       = xo,
                                 .y_offset       = yo,
                                 .x_stride       = x_stride,
                                 .y_stride       = y_stride};
    if (m > 1 && !st->gemm_sg32 &&
        vk_linear_rt(st, mm, m, n_in, n_out, xo, x_stride, 0) == VK_PIPE_COUNT) {
        /* The register-tiled GEMMs assume 32-lane subgroups (see
         * vk_linear_run). Elsewhere run the size-agnostic matvec once per
         * batch row: correct on any device. The last row's offsets bound
         * every row's. */
        uint32_t last;
        if (vk_ckd_u32((size_t) xo + (size_t) (m32 - 1u) * x_stride, &last) ||
            vk_ckd_u32((size_t) yo + (size_t) (m32 - 1u) * y_stride, &last)) {
            return vk_too_wide(be, "linear_t");
        }
        for (uint32_t r = 0; r < m32; ++r) {
            struct vk_push row             = push;
            row.rows                       = 1;
            row.x_offset                   = push.x_offset + r * push.x_stride;
            row.y_offset                   = push.y_offset + r * push.y_stride;
            const struct vk_access racc[3] = {
                    vk_acc((uint64_t) row.x_offset * 4u, (uint64_t) n_in * 4u, false),
                    vk_acc_all(false),
                    vk_acc((uint64_t) row.y_offset * 4u, (uint64_t) n_out * 4u, true)};
            const enum geist_status rs = vk_seq_dispatch_acc(
                    be, mv, bi, racc, &row, sizeof(row), vk_linear_gx(mv, n_out), 1, 1);
            if (rs != GEIST_OK) {
                return rs;
            }
        }
        vk_weight_done(st);
        return GEIST_OK;
    }
    /* Tensor-core path for conforming GEMMs (shaders assume w_offset == 0,
     * which holds for all registry uploads). */
    const struct vk_access acc[3] = {
            t_x->buffer->device_mem ? vk_acc_tensor(t_x, false)
                                    : vk_acc((uint64_t) xo * 4u, (uint64_t) m * n_in * 4u, false),
            vk_acc_all(false),
            vk_acc_tensor(t_y, true)};
    const enum geist_status gs = vk_gemm_dispatch(be, m == 1 ? mv : mm, bi, acc, &push);
    vk_weight_done(st);
    return gs;
}

/* ---- Grouped linear (#78 phase 3) ----------------------------------- */

struct vk_push_grouped {
    uint32_t n_in, n_out, blocks_per_row, pad, x_offset, y_offset, x_stride, y_stride;
    uint64_t addr[VK_GROUP_MAX];
};
static_assert(sizeof(struct vk_push_grouped) <= VK_PUSH_RANGE, "grouped push block");

/* The grouped matvec for a weight dtype, or its _sel variant (#162). */
static enum vk_pipe vk_grouped_pipe(uint16_t dtype, bool sel) {
    switch ((enum geist_dtype) dtype) {
    case GEIST_DTYPE_F32:
        return sel ? VK_PIPE_MATVEC_F32_SEL : VK_PIPE_MATVEC_F32_ID;
    case GEIST_DTYPE_Q4_K:
        return sel ? VK_PIPE_MATVEC_Q4K_SEL : VK_PIPE_MATVEC_Q4K_ID;
    case GEIST_DTYPE_Q5_K:
        return sel ? VK_PIPE_MATVEC_Q5K_SEL : VK_PIPE_MATVEC_Q5K_ID;
    case GEIST_DTYPE_Q6_K:
        return sel ? VK_PIPE_MATVEC_Q6K_SEL : VK_PIPE_MATVEC_Q6K_ID;
    case GEIST_DTYPE_Q8_0: /* #499 */
        return sel ? VK_PIPE_MATVEC_Q8_0_SEL : VK_PIPE_MATVEC_Q8_0_ID;
    case GEIST_DTYPE_Q5_0:
        return sel ? VK_PIPE_MATVEC_Q5_0_SEL : VK_PIPE_MATVEC_Q5_0_ID;
    case GEIST_DTYPE_MXFP4:
        return sel ? VK_PIPE_MATVEC_MXFP4_SEL : VK_PIPE_MATVEC_MXFP4_ID;
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_0:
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
    case GEIST_DTYPE_COUNT:
        break;
    }
    return VK_PIPE_COUNT;
}

/* The weight's copy is resident in VRAM and has a device address. */
static struct geist_buffer *vk_grouped_weight(struct vk_state *st, const struct geist_weight *w) {
    struct geist_buffer *b =
            w != nullptr && st->bda && vk_grouped_pipe(w->dtype, false) != VK_PIPE_COUNT
                    ? vk_weight_lookup(st, w->raw)
                    : nullptr;
    return b != nullptr && b->addr != 0 && b->device_mem ? b : nullptr;
}

/* What the grouped and _sel matvecs dispatch on: x and y on the device
 * (x in device memory unless any_x: #499's linear_t_ids reads it where it
 * lies), the weight geometry and the slots' row strides in 32 bits (xs = 0
 * when every slot reads one x row), x vec4-aligned for the quantized
 * kernels. */
struct vk_grouped_geom {
    uint32_t xo, yo, n_in, n_out, xs, ys, blocks_per_row, gx;
};

[[nodiscard]] static enum geist_status vk_grouped_geom(struct geist_backend      *be,
                                                       const char                *op,
                                                       const struct geist_weight *w0,
                                                       bool                       x_per_slot,
                                                       bool                       any_x,
                                                       const struct geist_tensor *t_x,
                                                       const struct geist_tensor *t_y,
                                                       VkDescriptorBufferInfo     bi[static 2],
                                                       struct vk_grouped_geom    *g) {
    const struct vk_dtype *ld = vk_linear_dtype((enum geist_dtype) w0->dtype);
    if (ld == nullptr || (!any_x && !t_x->buffer->device_mem) ||
        !vk_tensor_gpu(t_x, &bi[0], &g->xo) || !vk_tensor_gpu(t_y, &bi[1], &g->yo)) {
        return GEIST_E_UNSUPPORTED;
    }
    if (vk_ckd_u32((size_t) w0->n_in, &g->n_in) || vk_ckd_u32((size_t) w0->n_out, &g->n_out) ||
        vk_ckd_u32(t_x->ndim >= 2 ? (size_t) t_x->stride[t_x->ndim - 2] : g->n_in, &g->xs) ||
        vk_ckd_u32(t_y->ndim >= 2 ? (size_t) t_y->stride[t_y->ndim - 2] : g->n_out, &g->ys)) {
        return vk_too_wide(be, op);
    }
    if (!x_per_slot)
        g->xs = 0; /* every slot reads the one row */
    const bool f32 = w0->dtype == GEIST_DTYPE_F32;
    if (!f32 && (g->xo % 4u != 0 || g->xs % 4u != 0)) {
        return GEIST_E_UNSUPPORTED;
    }
    g->blocks_per_row = g->n_in / ld->block_elems;
    g->gx             = f32 ? g->n_out : (g->n_out + VK_MV_ROWS_PER_WG - 1u) / VK_MV_ROWS_PER_WG;
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status
vk_linear_t_grouped(struct geist_backend            *be,
                    size_t                           n,
                    const struct geist_weight *const w[static n],
                    const struct geist_tensor       *t_x,
                    struct geist_tensor             *t_y) {
    struct vk_state *st = be->state;
    if (n == 0) {
        return GEIST_OK;
    }
    const enum vk_pipe pipe = vk_grouped_pipe(w[0]->dtype, false);
    for (size_t j = 0; j < n; ++j) {
        if (w[j]->dtype != w[0]->dtype || w[j]->n_in != w[0]->n_in || w[j]->n_out != w[0]->n_out ||
            vk_grouped_weight(st, w[j]) == nullptr) {
            return GEIST_E_UNSUPPORTED;
        }
    }
    VkDescriptorBufferInfo  bi[2];
    struct vk_grouped_geom  g;
    const enum geist_status gs =
            vk_grouped_geom(be, "linear_t_grouped", w[0], true, false, t_x, t_y, bi, &g);
    if (gs != GEIST_OK) {
        return gs;
    }
    for (size_t j0 = 0; j0 < n; j0 += VK_GROUP_MAX) {
        const uint32_t         cnt  = (uint32_t) (n - j0 < VK_GROUP_MAX ? n - j0 : VK_GROUP_MAX);
        struct vk_push_grouped push = {.n_in           = g.n_in,
                                       .n_out          = g.n_out,
                                       .blocks_per_row = g.blocks_per_row,
                                       .x_offset       = g.xo + (uint32_t) j0 * g.xs,
                                       .y_offset       = g.yo + (uint32_t) j0 * g.ys,
                                       .x_stride       = g.xs,
                                       .y_stride       = g.ys};
        for (uint32_t k = 0; k < cnt; ++k) {
            const struct geist_buffer *b = vk_grouped_weight(st, w[j0 + k]);
            if (b == nullptr) { /* checked above; gcc cannot see that */
                return GEIST_E_UNSUPPORTED;
            }
            push.addr[k] = b->addr + b->base_off;
        }
        const struct vk_access  acc[2] = {vk_acc((uint64_t) push.x_offset * 4u,
                                                 ((uint64_t) (cnt - 1u) * g.xs + g.n_in) * 4u,
                                                 false),
                                          vk_acc((uint64_t) push.y_offset * 4u,
                                                 ((uint64_t) (cnt - 1u) * g.ys + g.n_out) * 4u,
                                                 true)};
        const enum geist_status s =
                vk_seq_dispatch_acc(be, pipe, bi, acc, &push, sizeof push, g.gx, cnt, 1);
        if (s != GEIST_OK) {
            return s;
        }
    }
    return GEIST_OK;
}

/* ---- One wait per MoE layer (#161) ---------------------------------- */

static void vk_submit(struct geist_backend *be) {
    vk_seq_cut(be->state); /* a roll; with the ring full a flush, just as correct */
}

constexpr int VK_URING_BYTES = 16 << 20; /* a 512-token chunk's partial sums: 4 MiB */

/* Reserves `bytes` of the upload ring, which the work in flight does not
 * read, for the caller to write at st->uring->mapped + the returned byte
 * offset; SIZE_MAX: no ring, too big. The ring is free again only after a
 * flush has waited, so a full ring, or a dispatch that would flush on
 * recording, flushes first. */
static size_t vk_uring_reserve(struct geist_backend *be, size_t bytes) {
    struct vk_state *st = be->state;
    if (bytes > VK_URING_BYTES) {
        return SIZE_MAX;
    }
    if (st->uring == nullptr &&
        vk_buffer_create(be, VK_URING_BYTES, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_HOST, &st->uring) !=
                GEIST_OK) {
        return SIZE_MAX;
    }
    if (st->uring_used + bytes > VK_URING_BYTES || st->seq_dispatches + 1u >= VK_SEQ_MAX_DISPATCH) {
        vk_seq_flush(st);
    }
    const size_t at = st->uring_used;
    st->uring_used += (bytes + 255u) & ~(size_t) 255u;
    return at;
}

struct vk_push_wsum {
    uint32_t d, y_offset, y_stride, o_offset, o_stride, start_off, rows_off, w_off, add_off;
};
static_assert(sizeof(struct vk_push_wsum) <= VK_PUSH_RANGE, "rows_wsum push block");

[[nodiscard]] static enum geist_status vk_rows_weighted_sum(struct geist_backend *be,
                                                            size_t                m,
                                                            size_t                d,
                                                            size_t                n,
                                                            const uint32_t start[static m + 1],
                                                            const uint32_t rows[static n],
                                                            const float    w[static n],
                                                            const float    add[static m * d],
                                                            const struct geist_tensor *t_y,
                                                            struct geist_tensor       *t_out) {
    struct vk_state       *st = be->state;
    VkDescriptorBufferInfo bi[3];
    uint32_t               yo, oo, ys, os, d32, m32;
    if (m == 0) {
        return GEIST_OK;
    }
    if (!vk_tensor_gpu(t_y, &bi[0], &yo) || !vk_tensor_gpu(t_out, &bi[2], &oo) ||
        vk_ckd_u32(d, &d32) || vk_ckd_u32(m, &m32) ||
        vk_ckd_u32(t_y->ndim >= 2 ? (size_t) t_y->stride[t_y->ndim - 2] : d, &ys) ||
        vk_ckd_u32(t_out->ndim >= 2 ? (size_t) t_out->stride[t_out->ndim - 2] : d, &os)) {
        return GEIST_E_UNSUPPORTED;
    }
    /* One ring region: start, rows, w, add — 32-bit words each. */
    const size_t words = (m + 1) + 2 * n + m * d;
    const size_t at    = vk_uring_reserve(be, words * sizeof(uint32_t));
    if (at == SIZE_MAX) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t *pack = (uint32_t *) ((uint8_t *) st->uring->mapped + at);
    memcpy(pack, start, (m + 1) * sizeof *pack);
    memcpy(pack + m + 1, rows, n * sizeof *pack);
    memcpy(pack + m + 1 + n, w, n * sizeof *pack);
    memcpy(pack + m + 1 + 2 * n, add, m * d * sizeof *pack);
    const uint32_t            w0   = (uint32_t) (at / 4u);
    const struct vk_push_wsum push = {.d         = d32,
                                      .y_offset  = yo,
                                      .y_stride  = ys,
                                      .o_offset  = oo,
                                      .o_stride  = os,
                                      .start_off = w0,
                                      .rows_off  = w0 + m32 + 1u,
                                      .w_off     = w0 + m32 + 1u + (uint32_t) n,
                                      .add_off   = w0 + m32 + 1u + 2u * (uint32_t) n};
    bi[1] = (VkDescriptorBufferInfo) {.buffer = st->uring->buf, .range = VK_WHOLE_SIZE};
    const struct vk_access acc[3] = {
            vk_acc_tensor(t_y, false),
            vk_acc((uint64_t) at, (uint64_t) words * 4u, false),
            vk_acc((uint64_t) oo * 4u, ((uint64_t) (m - 1) * os + d) * 4u, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_ROWS_WSUM_ADD, bi, acc, &push, sizeof push, (d32 + 255u) / 256u, m32, 1);
}

struct vk_push_gather {
    uint32_t d, x_offset, x_stride, o_offset, o_stride, idx_off;
};

[[nodiscard]] static enum geist_status vk_rows_gather(struct geist_backend      *be,
                                                      size_t                     n,
                                                      size_t                     d,
                                                      const uint32_t             src[static n],
                                                      const struct geist_tensor *t_x,
                                                      struct geist_tensor       *t_out) {
    struct vk_state       *st = be->state;
    VkDescriptorBufferInfo bi[3];
    uint32_t               xo, oo, xs, os, d32, n32;
    if (n == 0) {
        return GEIST_OK;
    }
    if (!vk_tensor_gpu(t_x, &bi[0], &xo) || !vk_tensor_gpu(t_out, &bi[2], &oo) ||
        vk_ckd_u32(d, &d32) || vk_ckd_u32(n, &n32) ||
        vk_ckd_u32(t_x->ndim >= 2 ? (size_t) t_x->stride[t_x->ndim - 2] : d, &xs) ||
        vk_ckd_u32(t_out->ndim >= 2 ? (size_t) t_out->stride[t_out->ndim - 2] : d, &os)) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t at = vk_uring_reserve(be, n * sizeof *src);
    if (at == SIZE_MAX) {
        return GEIST_E_UNSUPPORTED;
    }
    memcpy((uint8_t *) st->uring->mapped + at, src, n * sizeof *src);
    const struct vk_push_gather push = {.d        = d32,
                                        .x_offset = xo,
                                        .x_stride = xs,
                                        .o_offset = oo,
                                        .o_stride = os,
                                        .idx_off  = (uint32_t) (at / 4u)};
    bi[1] = (VkDescriptorBufferInfo) {.buffer = st->uring->buf, .range = VK_WHOLE_SIZE};
    const struct vk_access acc[3] = {
            vk_acc_tensor(t_x, false),
            vk_acc((uint64_t) at, (uint64_t) n * 4u, false),
            vk_acc((uint64_t) oo * 4u, ((uint64_t) (n - 1) * os + d) * 4u, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_ROWS_GATHER, bi, acc, &push, sizeof push, (d32 + 255u) / 256u, n32, 1);
}

/* ---- Routing on the device (#162, #499) ------------------------------ */

struct vk_push_topk {
    uint32_t n, k, norm, flag, ls, lo, io, wo, gate, hb, bo, hs, so, ng, tg;
    float    scale;
};
static_assert(sizeof(struct vk_push_topk) == (size_t) 16 * sizeof(uint32_t),
              "moe_topk.comp push block");

/* moe_topk.comp runs the router `a` names (#499: every gating, the router
 * and selection biases, the groups and the scale), for m rows of n <=
 * VK_MOE_TOPK_MAX_N logits; shared by the op and the probe. */
static bool vk_moe_route_ok(const struct geist_moe_route_args *a) {
    if (a == nullptr) {
        return true; /* the probe's plain softmax router */
    }
    /* the three gatings are 0..2; anything else came from outside the enum */
    if ((uint32_t) a->gating > (uint32_t) GEIST_MOE_ROUTE_SIGMOID || a->n == 0 ||
        a->n > VK_MOE_TOPK_MAX_N || a->k == 0 || a->k > a->n || !isfinite(a->w_scale)) {
        return false;
    }
    if (a->n_group > 1) {
        return a->n % a->n_group == 0 && a->n / a->n_group >= 2 && a->topk_group >= 1 &&
               a->topk_group <= a->n_group;
    }
    return true;
}

[[nodiscard]] static enum geist_status vk_moe_route(struct geist_backend              *be,
                                                    const struct geist_moe_route_args *a,
                                                    const struct geist_tensor         *t_lg,
                                                    struct geist_buffer               *ids,
                                                    size_t                             flag_offset,
                                                    struct geist_tensor               *t_w) {
    VkDescriptorBufferInfo bi[5];
    uint32_t               lo, wo, ls, n32, k32, m32, io, fo, bo = 0, so = 0, ng = 0, tg = 0;
    if (a == nullptr)
        return GEIST_E_INVALID_ARG;
    if (!vk_moe_route_ok(a))
        return GEIST_E_UNSUPPORTED;
    const size_t m = a->m, n = a->n, k = a->k;
    if (m == 0) {
        return GEIST_OK;
    }
    if (ids == nullptr || ids->buf == VK_NULL_HANDLE || ids->base_off % 4 != 0 ||
        (ids->base_off + flag_offset) % 4 != 0 || !vk_tensor_gpu(t_lg, &bi[0], &lo) ||
        !vk_tensor_gpu(t_w, &bi[2], &wo) || vk_ckd_u32(n, &n32) || vk_ckd_u32(k, &k32) ||
        vk_ckd_u32(m, &m32) ||
        vk_ckd_u32(t_lg->ndim >= 2 ? (size_t) t_lg->stride[t_lg->ndim - 2] : n, &ls) ||
        vk_ckd_u32(ids->base_off / 4, &io) || vk_ckd_u32((ids->base_off + flag_offset) / 4, &fo) ||
        (a->n_group > 1 && (vk_ckd_u32(a->n_group, &ng) || vk_ckd_u32(a->topk_group, &tg)))) {
        return GEIST_E_UNSUPPORTED;
    }
    /* An absent bias binds the logits again; the shader does not read it. */
    bi[3] = bi[0];
    bi[4] = bi[0];
    if ((a->bias != nullptr && (vk_t_n(a->bias) < n || !vk_tensor_gpu(a->bias, &bi[3], &bo))) ||
        (a->sel_bias != nullptr &&
         (vk_t_n(a->sel_bias) < n || !vk_tensor_gpu(a->sel_bias, &bi[4], &so)))) {
        return GEIST_E_UNSUPPORTED;
    }
    bi[1]               = (VkDescriptorBufferInfo) {.buffer = ids->buf, .range = VK_WHOLE_SIZE};
    struct vk_state *st = be->state;
    st->ids_gen++; /* new ids: linear_t_ids buckets them again */
    const struct vk_push_topk push   = {.n     = n32,
                                        .k     = k32,
                                        .norm  = a->norm ? 1u : 0u,
                                        .flag  = fo,
                                        .ls    = ls,
                                        .lo    = lo,
                                        .io    = io,
                                        .wo    = wo,
                                        .gate  = (uint32_t) a->gating,
                                        .hb    = a->bias != nullptr ? 1u : 0u,
                                        .bo    = bo,
                                        .hs    = a->sel_bias != nullptr ? 1u : 0u,
                                        .so    = so,
                                        .ng    = ng,
                                        .tg    = tg,
                                        .scale = a->w_scale};
    const struct vk_access    acc[5] = {
            vk_acc_tensor(t_lg, false),
            vk_acc((uint64_t) ids->base_off, (uint64_t) ids->bytes, true), /* ids and flag */
            vk_acc((uint64_t) wo * 4u, (uint64_t) m32 * k32 * 4u, true),
            a->bias != nullptr ? vk_acc_tensor(a->bias, false) : vk_acc(0, 0, false),
            a->sel_bias != nullptr ? vk_acc_tensor(a->sel_bias, false) : vk_acc(0, 0, false)};
    return vk_seq_dispatch_acc(be, VK_PIPE_MOE_TOPK, bi, acc, &push, sizeof push, m32, 1, 1);
}

constexpr int VK_SEL_TAB_MAX = 512; /* experts per layer linear_t_sel takes */

struct vk_push_sel {
    uint32_t n_in, n_out, blocks_per_row, x_div, x_offset, y_offset, x_stride, y_stride, ids_off,
            tab_off;
};
static_assert(sizeof(struct vk_push_sel) <= VK_PUSH_RANGE, "sel push block");

[[nodiscard]] static enum geist_status vk_linear_t_sel(struct geist_backend            *be,
                                                       size_t                           n,
                                                       const struct geist_weight *const w[static n],
                                                       size_t                           k,
                                                       bool                             x_per_slot,
                                                       const struct geist_buffer       *ids,
                                                       const struct geist_tensor       *t_x,
                                                       struct geist_tensor             *t_y) {
    struct vk_state           *st = be->state;
    const struct geist_weight *w0 = nullptr;
    for (size_t e = 0; e < n && w0 == nullptr; e++)
        w0 = w[e];
    if (k == 0 || w0 == nullptr) {
        return GEIST_OK; /* no expert here */
    }
    const enum vk_pipe pipe = vk_grouped_pipe(w0->dtype, true);
    if (pipe == VK_PIPE_COUNT || vk_linear_dtype((enum geist_dtype) w0->dtype) == nullptr ||
        n > VK_SEL_TAB_MAX || ids == nullptr || ids->buf == VK_NULL_HANDLE ||
        ids->base_off % 4 != 0) {
        return GEIST_E_UNSUPPORTED;
    }
    /* The array's address table: built and checked on its first call, then
     * reused (the contract: w and its weights stay as they are while their
     * copies here do). ponytail: a scan of the cached keys, a few hundred. */
    uint32_t tab_at = UINT32_MAX;
    for (uint32_t i = 0; i < st->n_sel_tabs; i++)
        if (st->sel_key[i] == w && st->sel_n[i] == n)
            tab_at = st->sel_off[i];
    if (tab_at == UINT32_MAX) {
        uint64_t tab[VK_SEL_TAB_MAX];
        for (size_t e = 0; e < n; e++) {
            tab[e] = 0;
            if (w[e] == nullptr)
                continue;
            const struct geist_buffer *b = vk_grouped_weight(st, w[e]);
            if (b == nullptr || w[e]->dtype != w0->dtype || w[e]->n_in != w0->n_in ||
                w[e]->n_out != w0->n_out) {
                return GEIST_E_UNSUPPORTED;
            }
            tab[e] = b->addr + b->base_off;
        }
        if (st->seltab == nullptr &&
            vk_buffer_create(
                    be, VK_SEL_TAB_BYTES, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_HOST, &st->seltab) !=
                    GEIST_OK) {
            return GEIST_E_UNSUPPORTED;
        }
        if (st->n_sel_tabs == VK_SEL_TABS || st->seltab_used + n * 8u > VK_SEL_TAB_BYTES) {
            st->n_sel_tabs  = 0; /* full: start over, after the work reading it */
            st->seltab_used = 0;
            vk_seq_flush(st);
        }
        tab_at = st->seltab_used;
        memcpy((uint8_t *) st->seltab->mapped + tab_at, tab, n * sizeof tab[0]);
        st->seltab_used += (uint32_t) (n * sizeof tab[0]);
        st->sel_key[st->n_sel_tabs] = w;
        st->sel_n[st->n_sel_tabs]   = (uint32_t) n;
        st->sel_off[st->n_sel_tabs] = tab_at;
        st->n_sel_tabs++;
    }
    VkDescriptorBufferInfo  bi[4];
    uint32_t                k32, io;
    struct vk_grouped_geom  g;
    const enum geist_status gs =
            vk_grouped_geom(be, "linear_t_sel", w0, x_per_slot, false, t_x, t_y, bi, &g);
    if (gs != GEIST_OK) {
        return gs;
    }
    if (vk_ckd_u32(k, &k32) || vk_ckd_u32(ids->base_off / 4, &io)) {
        return vk_too_wide(be, "linear_t_sel");
    }
    bi[2] = (VkDescriptorBufferInfo) {.buffer = st->seltab->buf, .range = VK_WHOLE_SIZE};
    bi[3] = (VkDescriptorBufferInfo) {.buffer = ids->buf, .range = VK_WHOLE_SIZE};
    const struct vk_push_sel push   = {.n_in           = g.n_in,
                                       .n_out          = g.n_out,
                                       .blocks_per_row = g.blocks_per_row,
                                       .x_div          = 1,
                                       .x_offset       = g.xo,
                                       .y_offset       = g.yo,
                                       .x_stride       = g.xs,
                                       .y_stride       = g.ys,
                                       .ids_off        = io,
                                       .tab_off        = tab_at / 8u};
    const struct vk_access   acc[4] = {
            vk_acc((uint64_t) g.xo * 4u, ((uint64_t) (k32 - 1u) * g.xs + g.n_in) * 4u, false),
            vk_acc((uint64_t) g.yo * 4u, ((uint64_t) (k32 - 1u) * g.ys + g.n_out) * 4u, true),
            vk_acc((uint64_t) tab_at, (uint64_t) n * 8u, false),
            vk_acc((uint64_t) io * 4u, (uint64_t) k32 * 4u, false)};
    return vk_seq_dispatch_acc(be, pipe, bi, acc, &push, sizeof push, g.gx, k32, 1);
}

static uint64_t vk_submit_mark(struct geist_backend *be) {
    return vk_seq_mark(be->state);
}

static void *vk_map_marked(struct geist_backend *be, uint64_t mark, struct geist_buffer *buf) {
    struct vk_state *st = be->state;
    vk_seq_wait_mark(st, mark);
    if (vk_seq_take_failure(st) != GEIST_OK) {
        return nullptr;
    }
    return buf->host_alias != nullptr ? buf->host_alias : buf->mapped;
}

/* ---- Mixture-of-experts on the device (#499) ------------------------ */

/* The routed experts' FFN on the device, as Metal's (#201, #471, #482):
 * moe_route above, linear_t_ids (the _sel matvecs for a decode step's few
 * rows, moe_map + the grouped GEMM for a chunk), glu and
 * moe_weighted_sum. */

constexpr uint32_t VK_SEL_IDS = 0x80000000u; /* sel_n of a linear_t_ids table */
/* From this many tokens linear_t_ids buckets the slots by expert and runs
 * the grouped GEMM (as Metal's moe_mm, #482); below, a matvec per slot. */
constexpr size_t VK_MOE_MM_MIN_M = 9;

/* The grouped GEMM for an expert dtype, or VK_PIPE_COUNT: on the tensor
 * cores at 32 lanes, as the dense tensor-core GEMMs; else (#249: no
 * cooperative matrices, or another subgroup size) the same tiles
 * multiplied in registers. */
static enum vk_pipe vk_moe_mm_pipe(const struct vk_state *st, uint16_t dtype) {
    enum vk_pipe p = VK_PIPE_COUNT, ps = VK_PIPE_COUNT;
    switch ((enum geist_dtype) dtype) {
    case GEIST_DTYPE_Q4_K:
        p  = VK_PIPE_MOE_MM_Q4K_CM;
        ps = VK_PIPE_MOE_MM_Q4K;
        break;
    case GEIST_DTYPE_Q5_K:
        p  = VK_PIPE_MOE_MM_Q5K_CM;
        ps = VK_PIPE_MOE_MM_Q5K;
        break;
    case GEIST_DTYPE_Q6_K:
        p  = VK_PIPE_MOE_MM_Q6K_CM;
        ps = VK_PIPE_MOE_MM_Q6K;
        break;
    case GEIST_DTYPE_Q8_0:
        p  = VK_PIPE_MOE_MM_Q8_0_CM;
        ps = VK_PIPE_MOE_MM_Q8_0;
        break;
    case GEIST_DTYPE_Q5_0:
        p  = VK_PIPE_MOE_MM_Q5_0_CM;
        ps = VK_PIPE_MOE_MM_Q5_0;
        break;
    case GEIST_DTYPE_MXFP4:
        p  = VK_PIPE_MOE_MM_MXFP4_CM;
        ps = VK_PIPE_MOE_MM_MXFP4;
        break;
    case GEIST_DTYPE_F32:
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_0:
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
    case GEIST_DTYPE_COUNT:
        break;
    }
    if (p != VK_PIPE_COUNT && st->subgroup_size == 32u && st->pipes[p] != VK_NULL_HANDLE) {
        return p;
    }
    return ps != VK_PIPE_COUNT && st->pipes[ps] != VK_NULL_HANDLE ? ps : VK_PIPE_COUNT;
}

/* linear_t_ids reaches an expert weight of w's dtype on this device: an id
 * matvec, and from VK_MOE_MM_MIN_M rows the grouped GEMM. */
static bool vk_ids_weight_ok(const struct vk_state *st, const struct geist_weight *w, size_t m) {
    const enum vk_pipe mv = w != nullptr ? vk_grouped_pipe(w->dtype, true) : VK_PIPE_COUNT;
    return mv != VK_PIPE_COUNT && st->pipes[mv] != VK_NULL_HANDLE &&
           vk_linear_dtype((enum geist_dtype) w->dtype) != nullptr &&
           (m < VK_MOE_MM_MIN_M || vk_moe_mm_pipe(st, w->dtype) != VK_PIPE_COUNT);
}

/* The address table of linear_t_ids' n experts (expert e's copy here holds
 * the bytes at w0->raw + e * w0->raw_nbytes), built on its first call and
 * then reused, in seltab with linear_t_sel's: its byte offset there, or
 * UINT32_MAX when an expert has no copy here. */
static uint32_t vk_ids_table(struct geist_backend *be, size_t n, const struct geist_weight *w0) {
    struct vk_state *st  = be->state;
    const uint32_t   tag = (uint32_t) n | VK_SEL_IDS;
    for (uint32_t i = 0; i < st->n_sel_tabs; i++)
        if (st->sel_key[i] == w0->raw && st->sel_n[i] == tag)
            return st->sel_off[i];
    uint64_t tab[VK_SEL_TAB_MAX];
    for (size_t e = 0; e < n; e++) {
        const struct geist_buffer *b =
                vk_weight_lookup(st, (const uint8_t *) w0->raw + e * w0->raw_nbytes);
        if (b == nullptr || b->addr == 0) {
            return UINT32_MAX;
        }
        tab[e] = b->addr + b->base_off;
    }
    if (st->seltab == nullptr &&
        vk_buffer_create(
                be, VK_SEL_TAB_BYTES, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_HOST, &st->seltab) !=
                GEIST_OK) {
        return UINT32_MAX;
    }
    if (st->n_sel_tabs == VK_SEL_TABS || st->seltab_used + n * 8u > VK_SEL_TAB_BYTES) {
        st->n_sel_tabs  = 0; /* full: start over, after the work reading it */
        st->seltab_used = 0;
        vk_seq_flush(st);
    }
    const uint32_t at = st->seltab_used;
    memcpy((uint8_t *) st->seltab->mapped + at, tab, n * sizeof tab[0]);
    st->seltab_used += (uint32_t) (n * sizeof tab[0]);
    st->sel_key[st->n_sel_tabs] = w0->raw;
    st->sel_n[st->n_sel_tabs]   = tag;
    st->sel_off[st->n_sel_tabs] = at;
    st->n_sel_tabs++;
    return at;
}

struct vk_push_map {
    uint32_t n, mk, io, mo, bn, tb, rk;
};

struct vk_push_moe_mm {
    uint32_t n_in, n_out, blocks_per_row, x_div, x_offset, y_offset, x_stride, y_stride, tab_off,
            mo, n, tb;
};
static_assert(sizeof(struct vk_push_moe_mm) == (size_t) 12 * sizeof(uint32_t),
              "moe_mm_body.glsl push block");

/* A chunk's experts as grouped GEMMs (#499): moe_map buckets the mk slots,
 * then one dispatch multiplies every expert's tiles. */
[[nodiscard]] static enum geist_status vk_ids_grouped(struct geist_backend         *be,
                                                      enum vk_pipe                  pipe,
                                                      size_t                        n,
                                                      size_t                        mk,
                                                      size_t                        x_rows,
                                                      uint32_t                      x_div,
                                                      uint32_t                      tab_at,
                                                      const struct geist_buffer    *ids,
                                                      const struct vk_grouped_geom *g,
                                                      const VkDescriptorBufferInfo  bxy[static 2]) {
    struct vk_state *st = be->state;
    /* map: [n + 1] offsets, [mk] sorted slots, [1 + tiles] the tile list,
     * [mk] the ranks */
    const size_t tiles = mk / VK_MOE_MM_BN + (n < mk ? n : mk);
    const size_t tb = n + 1 + mk, rk = tb + 1 + tiles, words = rk + mk;
    uint32_t     n32, mk32, tb32, rk32, tiles32, io, mo;
    if (vk_ckd_u32(n, &n32) || vk_ckd_u32(mk, &mk32) || vk_ckd_u32(tb, &tb32) ||
        vk_ckd_u32(rk, &rk32) || vk_ckd_u32(tiles, &tiles32) ||
        vk_ckd_u32(ids->base_off / 4, &io) || words > SIZE_MAX / 4) {
        return vk_too_wide(be, "linear_t_ids");
    }
    /* gate and up of a layer bucket the same ids as down: once */
    const bool same = st->moe_map != nullptr && st->moe_map_ids == ids->buf &&
                      st->moe_map_off == ids->base_off && st->moe_map_mk == mk &&
                      st->moe_map_n == n && st->moe_map_gen == st->ids_gen;
    if (st->moe_map == nullptr || st->moe_map->bytes < words * 4) {
        if (st->moe_map != nullptr) {
            vk_buffer_destroy(be, st->moe_map); /* flushes the work reading it */
            st->moe_map = nullptr;
        }
        const enum geist_status cs = vk_buffer_create(
                be, words * 4, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_DEVICE, &st->moe_map);
        if (cs != GEIST_OK) {
            return cs;
        }
    }
    if (st->moe_map->base_off % 4 != 0 || vk_ckd_u32(st->moe_map->base_off / 4, &mo)) {
        return GEIST_E_UNSUPPORTED;
    }
    const VkDescriptorBufferInfo bm[2] = {{.buffer = ids->buf, .range = VK_WHOLE_SIZE},
                                          {.buffer = st->moe_map->buf, .range = VK_WHOLE_SIZE}};
    const struct vk_push_map     pm    = {
            .n = n32, .mk = mk32, .io = io, .mo = mo, .bn = VK_MOE_MM_BN, .tb = tb32, .rk = rk32};
    const struct vk_access am[2] = {
            vk_acc((uint64_t) ids->base_off, (uint64_t) mk * 4u, false),
            vk_acc((uint64_t) st->moe_map->base_off, (uint64_t) words * 4u, true)};
    if (!same) {
        const enum geist_status s =
                vk_seq_dispatch_acc(be, VK_PIPE_MOE_MAP, bm, am, &pm, sizeof pm, 1, 1, 1);
        if (s != GEIST_OK) {
            st->moe_map_ids = VK_NULL_HANDLE;
            return s;
        }
        st->moe_map_ids = ids->buf;
        st->moe_map_off = ids->base_off;
        st->moe_map_mk  = mk;
        st->moe_map_n   = n;
        st->moe_map_gen = st->ids_gen;
    }
    const VkDescriptorBufferInfo bi[4]  = {bxy[0],
                                           bxy[1],
                                           {.buffer = st->seltab->buf, .range = VK_WHOLE_SIZE},
                                           {.buffer = st->moe_map->buf, .range = VK_WHOLE_SIZE}};
    const struct vk_push_moe_mm  push   = {.n_in           = g->n_in,
                                           .n_out          = g->n_out,
                                           .blocks_per_row = g->blocks_per_row,
                                           .x_div          = x_div,
                                           .x_offset       = g->xo,
                                           .y_offset       = g->yo,
                                           .x_stride       = g->xs,
                                           .y_stride       = g->ys,
                                           .tab_off        = tab_at / 8u,
                                           .mo             = mo,
                                           .n              = n32,
                                           .tb             = tb32};
    const struct vk_access       acc[4] = {
            vk_acc((uint64_t) g->xo * 4u, ((uint64_t) (x_rows - 1u) * g->xs + g->n_in) * 4u, false),
            vk_acc((uint64_t) g->yo * 4u, ((uint64_t) (mk - 1u) * g->ys + g->n_out) * 4u, true),
            vk_acc((uint64_t) tab_at, (uint64_t) n * 8u, false),
            vk_acc((uint64_t) st->moe_map->base_off, (uint64_t) words * 4u, false)};
    return vk_seq_dispatch_acc(be,
                               pipe,
                               bi,
                               acc,
                               &push,
                               sizeof push,
                               tiles32,
                               (g->n_out + VK_MOE_MM_ROWS - 1u) / VK_MOE_MM_ROWS,
                               1);
}

[[nodiscard]] static enum geist_status vk_linear_t_ids(struct geist_backend      *be,
                                                       size_t                     n,
                                                       size_t                     m,
                                                       size_t                     k,
                                                       bool                       x_per_slot,
                                                       const struct geist_weight *w0,
                                                       const struct geist_tensor *experts,
                                                       const struct geist_buffer *ids,
                                                       const struct geist_tensor *t_x,
                                                       struct geist_tensor       *t_y) {
    (void) experts; /* each expert's copy here is found by its bytes, w0->raw + e * raw_nbytes */
    struct vk_state *st = be->state;
    size_t           mk = 0;
    if (m == 0 || k == 0) {
        return GEIST_OK;
    }
    if (w0 == nullptr || !st->bda || !vk_ids_weight_ok(st, w0, 1) || n == 0 || n > VK_SEL_TAB_MAX ||
        ids == nullptr || ids->buf == VK_NULL_HANDLE || ids->base_off % 4 != 0 ||
        ckd_mul(&mk, m, k)) {
        return GEIST_E_UNSUPPORTED;
    }
    const uint32_t tab_at = vk_ids_table(be, n, w0);
    if (tab_at == UINT32_MAX) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo  bi[4];
    struct vk_grouped_geom  g;
    const enum geist_status gs =
            vk_grouped_geom(be, "linear_t_ids", w0, true, true, t_x, t_y, bi, &g);
    if (gs != GEIST_OK) {
        return gs;
    }
    uint32_t     mk32, k32, io;
    const size_t x_rows = x_per_slot ? mk : m;
    if (vk_ckd_u32(mk, &mk32) || vk_ckd_u32(k, &k32) || vk_ckd_u32(ids->base_off / 4, &io)) {
        return vk_too_wide(be, "linear_t_ids");
    }
    const uint32_t     x_div = x_per_slot ? 1u : k32;
    const enum vk_pipe mm    = vk_moe_mm_pipe(st, w0->dtype);
    if (m >= VK_MOE_MM_MIN_M && mm != VK_PIPE_COUNT && g.n_in % 32u == 0 && g.xo % 4u == 0 &&
        g.xs % 4u == 0) {
        return vk_ids_grouped(be, mm, n, mk, x_rows, x_div, tab_at, ids, &g, bi);
    }
    /* The slots are the dispatch's y, at most 65535 each: more (absorbed
     * MLA's heads x a prefill chunk, #504) go in runs of a multiple of k,
     * so a run's first slot starts an x row. */
    bi[2] = (VkDescriptorBufferInfo) {.buffer = st->seltab->buf, .range = VK_WHOLE_SIZE};
    bi[3] = (VkDescriptorBufferInfo) {.buffer = ids->buf, .range = VK_WHOLE_SIZE};
    const uint32_t     run = 65535u - 65535u % k32;
    const enum vk_pipe p   = vk_grouped_pipe(w0->dtype, true);
    for (uint32_t s0 = 0; s0 < mk32; s0 += run) {
        const uint32_t cnt  = mk32 - s0 < run ? mk32 - s0 : run;
        const uint64_t xo   = (uint64_t) g.xo + (uint64_t) (s0 / x_div) * g.xs;
        const uint64_t yo   = (uint64_t) g.yo + (uint64_t) s0 * g.ys;
        const uint32_t rows = (cnt - 1u) / x_div + 1u; /* x rows the run reads */
        if (xo > UINT32_MAX || yo > UINT32_MAX || io > UINT32_MAX - s0) {
            return vk_too_wide(be, "linear_t_ids");
        }
        const struct vk_push_sel push   = {.n_in           = g.n_in,
                                           .n_out          = g.n_out,
                                           .blocks_per_row = g.blocks_per_row,
                                           .x_div          = x_div,
                                           .x_offset       = (uint32_t) xo,
                                           .y_offset       = (uint32_t) yo,
                                           .x_stride       = g.xs,
                                           .y_stride       = g.ys,
                                           .ids_off        = io + s0,
                                           .tab_off        = tab_at / 8u};
        const struct vk_access   acc[4] = {
                vk_acc(xo * 4u, ((uint64_t) (rows - 1u) * g.xs + g.n_in) * 4u, false),
                vk_acc(yo * 4u, ((uint64_t) (cnt - 1u) * g.ys + g.n_out) * 4u, true),
                vk_acc((uint64_t) tab_at, (uint64_t) n * 8u, false),
                vk_acc((uint64_t) (io + s0) * 4u, (uint64_t) cnt * 4u, false)};
        const enum geist_status s =
                vk_seq_dispatch_acc(be, p, bi, acc, &push, sizeof push, g.gx, cnt, 1);
        if (s != GEIST_OK) {
            return s;
        }
    }
    return GEIST_OK;
}

/* An F32 operand of rows x cols on a device buffer: its element offset and
 * row stride (contiguous, or a strided [rows, cols] view). */
static bool vk_rows_view(const struct geist_tensor *t,
                         size_t                     rows,
                         size_t                     cols,
                         VkDescriptorBufferInfo    *bi,
                         uint32_t                  *off,
                         uint32_t                  *stride) {
    size_t r, c, rs;
    if (t == nullptr || !vk_t_geom(t, &r, &c, &rs) || !vk_tensor_gpu(t, bi, off)) {
        return false;
    }
    if (r == 1 && c == rows * cols) {
        return !vk_ckd_u32(cols, stride);
    }
    return r == rows && c == cols && !vk_ckd_u32(rs, stride);
}

struct vk_push_glu {
    uint32_t n, act, hx, hz, hi, xo, xs, zo, zs, yo, ys, xbo, zbo, io;
    float    alpha, limit;
};
static_assert(sizeof(struct vk_push_glu) == (size_t) 16 * sizeof(uint32_t),
              "moe_glu.comp push block");

[[nodiscard]] static enum geist_status vk_glu(struct geist_backend        *be,
                                              const struct geist_glu_args *a,
                                              const struct geist_tensor   *t_x,
                                              const struct geist_tensor   *t_z,
                                              struct geist_tensor         *t_y) {
    VkDescriptorBufferInfo bi[6];
    struct vk_push_glu     p = {0};
    size_t                 rows, cols, rs;
    uint32_t               rows32;
    if (a == nullptr || (a->act != GEIST_GLU_SILU && a->act != GEIST_GLU_SWIGLU_OAI) ||
        !vk_t_geom(t_x, &rows, &cols, &rs)) {
        return GEIST_E_UNSUPPORTED;
    }
    if (rows == 1 && t_x->ndim == 2) { /* a contiguous [rows, cols] */
        rows = (size_t) t_x->shape[0];
        cols = (size_t) t_x->shape[1];
    }
    if (!vk_rows_view(t_x, rows, cols, &bi[0], &p.xo, &p.xs) ||
        !vk_rows_view(t_z, rows, cols, &bi[1], &p.zo, &p.zs) ||
        !vk_rows_view(t_y, rows, cols, &bi[2], &p.yo, &p.ys) || vk_ckd_u32(cols, &p.n) ||
        vk_ckd_u32(rows, &rows32) || rows32 > 65535u) {
        return GEIST_E_UNSUPPORTED;
    }
    /* Absent operands bind x again; the shader does not read them. */
    bi[3]   = bi[0];
    bi[4]   = bi[0];
    bi[5]   = bi[0];
    p.act   = (uint32_t) a->act;
    p.alpha = a->alpha;
    p.limit = a->limit;
    if ((a->x_bias != nullptr && !vk_tensor_gpu(a->x_bias, &bi[3], &p.xbo)) ||
        (a->z_bias != nullptr && !vk_tensor_gpu(a->z_bias, &bi[4], &p.zbo))) {
        return GEIST_E_UNSUPPORTED;
    }
    p.hx = a->x_bias != nullptr ? 1u : 0u;
    p.hz = a->z_bias != nullptr ? 1u : 0u;
    if (a->ids != nullptr) {
        if (a->ids->buf == VK_NULL_HANDLE || a->ids->base_off % 4 != 0 ||
            vk_ckd_u32(a->ids->base_off / 4, &p.io)) {
            return GEIST_E_UNSUPPORTED;
        }
        bi[5] = (VkDescriptorBufferInfo) {.buffer = a->ids->buf, .range = VK_WHOLE_SIZE};
        p.hi  = 1u;
    }
    const struct vk_access acc[6] = {
            vk_acc_tensor(t_x, false),
            vk_acc_tensor(t_z, false),
            vk_acc_tensor(t_y, true),
            p.hx != 0u ? vk_acc_all(false) : vk_acc(0, 0, false),
            p.hz != 0u ? vk_acc_all(false) : vk_acc(0, 0, false),
            p.hi != 0u ? vk_acc((uint64_t) p.io * 4u, (uint64_t) rows32 * 4u, false)
                       : vk_acc(0, 0, false)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_MOE_GLU, bi, acc, &p, sizeof p, (p.n + 255u) / 256u, rows32, 1);
}

struct vk_push_moe_wsum {
    uint32_t d, k, yo, ys, wo, ao, as, oo, os, hb, bo, io;
};
static_assert(sizeof(struct vk_push_moe_wsum) == (size_t) 12 * sizeof(uint32_t),
              "moe_wsum.comp push block");

[[nodiscard]] static enum geist_status vk_moe_weighted_sum(struct geist_backend      *be,
                                                           size_t                     m,
                                                           size_t                     k,
                                                           size_t                     d,
                                                           const struct geist_tensor *t_w,
                                                           const struct geist_tensor *t_y,
                                                           const struct geist_tensor *t_add,
                                                           const struct geist_tensor *bias,
                                                           const struct geist_buffer *ids,
                                                           struct geist_tensor       *t_out) {
    VkDescriptorBufferInfo  bi[6];
    struct vk_push_moe_wsum p  = {0};
    size_t                  mk = 0;
    uint32_t                m32;
    if (m == 0) {
        return GEIST_OK;
    }
    if (k == 0 || ckd_mul(&mk, m, k) || !vk_rows_view(t_y, mk, d, &bi[0], &p.yo, &p.ys) ||
        !vk_tensor_gpu(t_w, &bi[1], &p.wo) || vk_t_n(t_w) < mk ||
        !vk_rows_view(t_add, m, d, &bi[2], &p.ao, &p.as) ||
        !vk_rows_view(t_out, m, d, &bi[3], &p.oo, &p.os) || vk_ckd_u32(d, &p.d) ||
        vk_ckd_u32(k, &p.k) || vk_ckd_u32(m, &m32) || m32 > 65535u) {
        return GEIST_E_UNSUPPORTED;
    }
    bi[4] = bi[0];
    bi[5] = bi[0];
    if (bias != nullptr && ids != nullptr) {
        if (!vk_tensor_gpu(bias, &bi[4], &p.bo) || ids->buf == VK_NULL_HANDLE ||
            ids->base_off % 4 != 0 || vk_ckd_u32(ids->base_off / 4, &p.io)) {
            return GEIST_E_UNSUPPORTED;
        }
        bi[5] = (VkDescriptorBufferInfo) {.buffer = ids->buf, .range = VK_WHOLE_SIZE};
        p.hb  = 1u;
    }
    const struct vk_access acc[6] = {
            vk_acc_tensor(t_y, false),
            vk_acc_tensor(t_w, false),
            vk_acc_tensor(t_add, false),
            vk_acc_tensor(t_out, true),
            p.hb != 0u ? vk_acc_all(false) : vk_acc(0, 0, false),
            p.hb != 0u ? vk_acc((uint64_t) p.io * 4u, (uint64_t) mk * 4u, false)
                       : vk_acc(0, 0, false)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_MOE_WSUM, bi, acc, &p, sizeof p, (p.d + 255u) / 256u, m32, 1);
}

struct vk_push_gate_up {
    uint32_t n_in, n_out, blocks_per_row, x_div, x_offset, y_offset, x_stride, y_stride, ids_off,
            tab_g, tab_u, act, hx, hz, xbo, zbo;
    float alpha, limit;
};
static_assert(sizeof(struct vk_push_gate_up) == (size_t) 18 * sizeof(uint32_t),
              "moe_gate_up_q4k_sel.comp push block");
static_assert(sizeof(struct vk_push_gate_up) <= VK_PUSH_RANGE, "gate_up push block");

/* fused->moe_ffn_ids for a decode step's rows (#505): gate, up and the GLU
 * as one _sel dispatch (moe_gate_up_q4k_sel: x read once for both weights,
 * no u round trip, no GLU dispatch), then down as linear_t_ids' _sel
 * matvec. From VK_MOE_MM_MIN_M rows (a chunk: linear_t_ids buckets the
 * slots and runs the grouped GEMMs), gate and up not both Q4_K of one
 * geometry, or anything the four calls would refuse: GEIST_E_UNSUPPORTED
 * before anything is recorded. */
[[nodiscard]] static enum geist_status vk_moe_ffn_ids(struct geist_backend            *be,
                                                      const struct geist_moe_ffn_args *a) {
    struct vk_state *st = be->state;
    if (a == nullptr || a->ids == nullptr || a->x == nullptr || a->g == nullptr ||
        a->y == nullptr || a->w0[0] == nullptr || a->w0[1] == nullptr || a->w0[2] == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    const struct geist_weight   *wg = a->w0[0], *wu = a->w0[1], *wd = a->w0[2];
    const struct geist_glu_args *glu = a->glu;
    const enum geist_glu_act     act = glu != nullptr ? glu->act : GEIST_GLU_SILU;
    size_t                       mk  = 0;
    if (a->m == 0 || a->k == 0) {
        return GEIST_OK;
    }
    if (a->m >= VK_MOE_MM_MIN_M || !st->bda || wg->dtype != GEIST_DTYPE_Q4_K ||
        wu->dtype != wg->dtype || wu->n_in != wg->n_in || wu->n_out != wg->n_out ||
        wu->raw_nbytes != wg->raw_nbytes ||
        (act != GEIST_GLU_SILU && act != GEIST_GLU_SWIGLU_OAI) ||
        st->pipes[VK_PIPE_MOE_GATE_UP_Q4K_SEL] == VK_NULL_HANDLE || !vk_ids_weight_ok(st, wg, 1) ||
        !vk_ids_weight_ok(st, wd, 1) || a->n == 0 || a->n > VK_SEL_TAB_MAX ||
        a->ids->buf == VK_NULL_HANDLE || a->ids->base_off % 4 != 0 || ckd_mul(&mk, a->m, a->k) ||
        mk > 65535u) {
        return GEIST_E_UNSUPPORTED;
    }
    /* down's geometry as linear_t_ids will check it: g in, y out */
    VkDescriptorBufferInfo  bi[6], bd[2];
    struct vk_grouped_geom  g, gd;
    const enum geist_status gs =
            vk_grouped_geom(be, "moe_ffn_ids", wg, true, true, a->x, a->g, bi, &g);
    if (gs != GEIST_OK) {
        return gs;
    }
    const enum geist_status ds =
            vk_grouped_geom(be, "moe_ffn_ids", wd, true, true, a->g, a->y, bd, &gd);
    if (ds != GEIST_OK) {
        return ds;
    }
    /* Room for the three tables first: an insert that starts the cache over
     * would drop the ones looked up before it. */
    if (st->n_sel_tabs + 3u > VK_SEL_TABS ||
        st->seltab_used + 3u * a->n * 8u > (size_t) VK_SEL_TAB_BYTES) {
        st->n_sel_tabs  = 0;
        st->seltab_used = 0;
        vk_seq_flush(st);
    }
    const uint32_t tg = vk_ids_table(be, a->n, wg), tu = vk_ids_table(be, a->n, wu),
                   td = vk_ids_table(be, a->n, wd);
    uint32_t       k32, io;
    if (tg == UINT32_MAX || tu == UINT32_MAX || td == UINT32_MAX) {
        return GEIST_E_UNSUPPORTED;
    }
    if (vk_ckd_u32(a->k, &k32) || vk_ckd_u32(a->ids->base_off / 4, &io)) {
        return vk_too_wide(be, "moe_ffn_ids");
    }
    struct vk_push_gate_up p = {.n_in           = g.n_in,
                                .n_out          = g.n_out,
                                .blocks_per_row = g.blocks_per_row,
                                .x_div          = k32,
                                .x_offset       = g.xo,
                                .y_offset       = g.yo,
                                .x_stride       = g.xs, /* x's rows: a token's is s / k */
                                .y_stride       = g.ys,
                                .ids_off        = io,
                                .tab_g          = tg / 8u,
                                .tab_u          = tu / 8u,
                                .act            = (uint32_t) act,
                                .alpha          = glu != nullptr ? glu->alpha : 0.0f,
                                .limit          = glu != nullptr ? glu->limit : 0.0f};
    bi[2] = (VkDescriptorBufferInfo) {.buffer = st->seltab->buf, .range = VK_WHOLE_SIZE};
    bi[3] = (VkDescriptorBufferInfo) {.buffer = a->ids->buf, .range = VK_WHOLE_SIZE};
    bi[4] = bi[0]; /* absent biases bind x again; the shader does not read them */
    bi[5] = bi[0];
    if (glu != nullptr &&
        ((glu->x_bias != nullptr && !vk_tensor_gpu(glu->x_bias, &bi[4], &p.xbo)) ||
         (glu->z_bias != nullptr && !vk_tensor_gpu(glu->z_bias, &bi[5], &p.zbo)))) {
        return GEIST_E_UNSUPPORTED;
    }
    p.hx                        = glu != nullptr && glu->x_bias != nullptr ? 1u : 0u;
    p.hz                        = glu != nullptr && glu->z_bias != nullptr ? 1u : 0u;
    const uint32_t         mk32 = (uint32_t) mk;
    const uint32_t         t0 = tg < tu ? tg : tu, t1 = tg < tu ? tu : tg; /* both tables */
    const struct vk_access acc[6] = {
            vk_acc((uint64_t) g.xo * 4u,
                   ((uint64_t) (a->m - 1u) * p.x_stride + g.n_in) * 4u,
                   false),
            vk_acc((uint64_t) g.yo * 4u, ((uint64_t) (mk32 - 1u) * g.ys + g.n_out) * 4u, true),
            vk_acc(t0, (uint64_t) (t1 - t0) + (uint64_t) a->n * 8u, false),
            vk_acc((uint64_t) io * 4u, (uint64_t) mk32 * 4u, false),
            p.hx != 0u ? vk_acc_all(false) : vk_acc(0, 0, false),
            p.hz != 0u ? vk_acc_all(false) : vk_acc(0, 0, false)};
    const enum geist_status s = vk_seq_dispatch_acc(
            be, VK_PIPE_MOE_GATE_UP_Q4K_SEL, bi, acc, &p, sizeof p, g.gx, mk32, 1);
    if (s != GEIST_OK) {
        return s;
    }
    return vk_linear_t_ids(be, a->n, a->m, a->k, true, wd, a->experts[2], a->ids, a->g, a->y);
}

/* GEIST_FUSED_MOE_DEVICE: the router (vk_moe_route_ok) and the three
 * expert weights' dtypes at q->m rows. Residency is the arch's: it asks
 * only for layers whose every expert it resolved here. */
static bool vk_moe_device_ok(const struct vk_state *st, const struct geist_fusion_query *q) {
    return q->m >= 1 && q->m <= VK_MAX_M && st->bda && vk_moe_route_ok(q->moe_route) &&
           vk_ids_weight_ok(st, q->gate_w, q->m) && vk_ids_weight_ok(st, q->up_w, q->m) &&
           vk_ids_weight_ok(st, q->down_w, q->m);
}

[[nodiscard]] static enum geist_status
vk_embedding_lookup_scaled(struct geist_backend      *be,
                           const struct geist_tensor *embed_table,
                           geist_token_t              token_id,
                           float                      scale,
                           struct geist_tensor       *out) {
    struct vk_state *st = be->state;
    if (embed_table == nullptr || out == nullptr || embed_table->ndim != 2 ||
        embed_table->buffer == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    const int64_t vocab = embed_table->shape[0];
    const int64_t d     = embed_table->shape[1];
    if (token_id < 0 || (int64_t) token_id >= vocab) {
        geist_backend_set_error(be,
                                GEIST_E_INVALID_ARG,
                                "vulkan embed_scaled: token %d out of range",
                                (int) token_id);
        return GEIST_E_INVALID_ARG;
    }
    const struct vk_dtype *ed = vk_dtype_of((enum geist_dtype) embed_table->dtype);
    if (ed == nullptr || ed->embed_code < 0) {
        return GEIST_E_UNSUPPORTED;
    }
    const uint32_t dtype_code = (uint32_t) ed->embed_code;
    /* Table bytes: the resolve-time VRAM copy of a tied table (the lm_head
     * resolves it at load), else a bindable host region (the arena). A
     * lookup-only table is never resolved: the arch gathers its rows on the
     * host instead (caps.weights_device_copy, #468), so nothing registers
     * or uploads a table here, inside the forward pass. */
    const uint8_t *host =
            embed_table->buffer->host_alias != nullptr
                    ? (const uint8_t *) embed_table->buffer->host_alias + embed_table->offset
                    : nullptr;
    struct geist_buffer   *wbuf = host != nullptr ? vk_weight_lookup(st, host) : nullptr;
    VkDescriptorBufferInfo bi[2];
    uint32_t               w_elem_off = 0;
    if (wbuf != nullptr) {
        bi[0] = (VkDescriptorBufferInfo) {.buffer = wbuf->buf, .range = VK_WHOLE_SIZE};
    } else {
        if (ed->layout == VK_LAYOUT_PAD216 || ed->layout == VK_LAYOUT_SOA) {
            /* The shader reads the repacked GPU layout; the arena holds the
             * file layout. */
            return GEIST_E_UNSUPPORTED;
        }
        if (embed_table->buffer->buf == VK_NULL_HANDLE ||
            (embed_table->buffer->base_off + embed_table->offset) % 4 != 0) {
            return GEIST_E_UNSUPPORTED;
        }
        bi[0] = (VkDescriptorBufferInfo) {.buffer = embed_table->buffer->buf,
                                          .range  = VK_WHOLE_SIZE};
        if (vk_ckd_u32(embed_table->buffer->base_off + embed_table->offset, &w_elem_off)) {
            return vk_too_wide(be, "embedding_lookup_scaled");
        }
    }
    uint32_t yo;
    if (vk_t_n(out) != (size_t) d || !vk_tensor_gpu(out, &bi[1], &yo)) {
        return GEIST_E_UNSUPPORTED;
    }
    /* Blocks per row (0 for the non-block dtypes: F32/F16/BF16). */
    struct {
        uint32_t n_in, token, dtype, bpr, w_byte, y;
        float    scale;
        uint32_t n_rows;
    } push = {0, 0, dtype_code, 0, w_elem_off, yo, scale, 0};
    static_assert(sizeof push == 8 * 4, "embed_lookup_scaled.comp push block");
    /* 0 <= token_id < vocab was checked above. */
    if (vk_ckd_u32((size_t) d, &push.n_in) || vk_ckd_u32((size_t) token_id, &push.token) ||
        vk_ckd_u32((size_t) vocab, &push.n_rows)) {
        return vk_too_wide(be, "embedding_lookup_scaled");
    }
    if (ed->layout != VK_LAYOUT_DENSE) {
        push.bpr = push.n_in / ed->block_elems;
    }
    const struct vk_access acc[2] = {vk_acc_all(false), vk_acc_tensor(out, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_EMBED, bi, acc, &push, sizeof(push), vk_groups(push.n_in), 1, 1);
}

/* Geometry the decode gate/up kernels run, shared by the probe and both
 * entries: Q4_K gate and up of one shape, whole 256-element blocks, sizes
 * that fit the push constants; the norm variant tiles 8 outputs per
 * workgroup. */
static bool vk_ffn_gate_up_geometry_ok(bool             with_norm,
                                       enum geist_dtype gate_dtype,
                                       enum geist_dtype up_dtype,
                                       int64_t          n_in,
                                       int64_t          n_out,
                                       int64_t          up_n_in,
                                       int64_t          up_n_out) {
    return gate_dtype == GEIST_DTYPE_Q4_K && up_dtype == GEIST_DTYPE_Q4_K && n_in > 0 &&
           n_out > 0 && n_in <= UINT32_MAX && n_out <= UINT32_MAX && n_in % 256 == 0 &&
           (!with_norm || n_out % VK_MV_ROWS_PER_WG == 0) && up_n_in == n_in && up_n_out == n_out;
}

/* Fused decode FFN front (m == 1, both weights Q4_K): one dispatch for
 * gelu(x.gate^T) * (x.up^T) — replaces two matvecs + gelu_mul. */
[[nodiscard]] static enum geist_status vk_ffn_gate_up(struct geist_backend      *be,
                                                      const struct geist_tensor *t_x,
                                                      const struct geist_tensor *gate_w,
                                                      const struct geist_tensor *up_w,
                                                      struct geist_tensor       *y) {
    struct vk_state *st = be->state;
    if (gate_w == nullptr || up_w == nullptr || t_x == nullptr || gate_w->ndim != 2 ||
        up_w->ndim != 2 || t_x->shape[0] != 1 ||
        !vk_ffn_gate_up_geometry_ok(false,
                                    gate_w->dtype,
                                    up_w->dtype,
                                    gate_w->shape[1],
                                    gate_w->shape[0],
                                    up_w->shape[1],
                                    up_w->shape[0])) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t n_out, n_in; /* in range per vk_ffn_gate_up_geometry_ok; checked all the same */
    if (vk_ckd_u32((size_t) gate_w->shape[0], &n_out) ||
        vk_ckd_u32((size_t) gate_w->shape[1], &n_in)) {
        return vk_too_wide(be, "ffn_gate_up");
    }
    struct geist_buffer   *gbuf = vk_weight_of(st, gate_w);
    struct geist_buffer   *ubuf = vk_weight_of(st, up_w);
    VkDescriptorBufferInfo bi[4];
    uint32_t               xo, yo;
    if (gbuf == nullptr || ubuf == nullptr || vk_t_n(y) < n_out || !vk_tensor_gpu(y, &bi[3], &yo)) {
        return GEIST_E_UNSUPPORTED;
    }
    if (t_x->buffer != nullptr && t_x->buffer->device_mem) {
        if (!vk_tensor_gpu(t_x, &bi[0], &xo)) {
            return GEIST_E_UNSUPPORTED;
        }
    } else {
        if (!vk_xring_stage(be, t_x, 1, n_in, &xo)) {
            return GEIST_E_UNSUPPORTED;
        }
        bi[0] = (VkDescriptorBufferInfo) {.buffer = st->xring->buf, .range = VK_WHOLE_SIZE};
    }
    bi[1] = (VkDescriptorBufferInfo) {.buffer = gbuf->buf, .range = VK_WHOLE_SIZE};
    bi[2] = (VkDescriptorBufferInfo) {.buffer = ubuf->buf, .range = VK_WHOLE_SIZE};
    const struct vk_push   push   = {.n_in           = n_in,
                                     .n_out          = n_out,
                                     .blocks_per_row = n_in / 256u,
                                     .rows           = 1,
                                     .x_offset       = xo,
                                     .y_offset       = yo,
                                     .x_stride       = n_in,
                                     .y_stride       = n_out};
    const struct vk_access acc[4] = {vk_acc_tensor(t_x, false),
                                     vk_acc_all(false),
                                     vk_acc_all(false),
                                     vk_acc_tensor(y, true)};
    return vk_seq_dispatch_acc(be,
                               VK_PIPE_FFN_GATE_UP,
                               bi,
                               acc,
                               &push,
                               sizeof(push),
                               (n_out + VK_FFN_GU_ROWS_PER_WG - 1u) / VK_FFN_GU_ROWS_PER_WG,
                               1,
                               1);
}

/* ffn_gate_up with the pre-FFN rmsnorm folded into the kernel's x loads
 * (each 32-thread workgroup recomputes the row's inverse RMS — ~1 us of
 * L2-hot reads vs a 9 us serial norm dispatch). Decode only, Q4_K. */
[[nodiscard]] static enum geist_status vk_ffn_norm_gate_up(struct geist_backend      *be,
                                                           const struct geist_tensor *t_x,
                                                           const struct geist_tensor *norm_w,
                                                           float                      eps,
                                                           const struct geist_tensor *gate_w,
                                                           const struct geist_tensor *up_w,
                                                           struct geist_tensor       *y) {
    struct vk_state *st = be->state;
    if (gate_w == nullptr || up_w == nullptr || t_x == nullptr || norm_w == nullptr ||
        gate_w->ndim != 2 || up_w->ndim != 2 || t_x->shape[0] != 1 ||
        !vk_ffn_gate_up_geometry_ok(true,
                                    gate_w->dtype,
                                    up_w->dtype,
                                    gate_w->shape[1],
                                    gate_w->shape[0],
                                    up_w->shape[1],
                                    up_w->shape[0])) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t n_out, n_in; /* in range per vk_ffn_gate_up_geometry_ok; checked all the same */
    if (vk_ckd_u32((size_t) gate_w->shape[0], &n_out) ||
        vk_ckd_u32((size_t) gate_w->shape[1], &n_in)) {
        return vk_too_wide(be, "ffn_norm_gate_up");
    }
    if (vk_t_n(norm_w) != n_in) {
        return GEIST_E_UNSUPPORTED;
    }
    struct geist_buffer   *gbuf = vk_weight_of(st, gate_w);
    struct geist_buffer   *ubuf = vk_weight_of(st, up_w);
    VkDescriptorBufferInfo bi[5];
    uint32_t               xo, nwo, yo;
    if (gbuf == nullptr || ubuf == nullptr || vk_t_n(y) < n_out || !vk_tensor_gpu(y, &bi[4], &yo) ||
        !vk_tensor_gpu(t_x, &bi[0], &xo) || !vk_tensor_gpu(norm_w, &bi[3], &nwo) ||
        (xo & 3u) != 0u || (nwo & 3u) != 0u) {
        return GEIST_E_UNSUPPORTED;
    }
    bi[1] = (VkDescriptorBufferInfo) {.buffer = gbuf->buf, .range = VK_WHOLE_SIZE};
    bi[2] = (VkDescriptorBufferInfo) {.buffer = ubuf->buf, .range = VK_WHOLE_SIZE};
    const struct {
        uint32_t n_in, n_out, blocks_per_row, x_offset, nw_offset, y_offset;
        float    eps;
    } push = {n_in, n_out, n_in / 256u, xo, nwo, yo, eps};
    static_assert(sizeof push == 7 * 4, "ffn_norm_gate_up_q4k.comp push block");
    const struct vk_access acc[5] = {vk_acc_tensor(t_x, false),
                                     vk_acc_all(false),
                                     vk_acc_all(false),
                                     vk_acc_tensor(norm_w, false),
                                     vk_acc_tensor(y, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_FFN_NORM_GU, bi, acc, &push, sizeof(push), n_out / VK_MV_ROWS_PER_WG, 1, 1);
}

/* Gemma-3n PLE block in THREE dispatches (replaces gate matvec +
 * gelu_mul + proj matvec + rmsnorm_add): the gate GEMV gets the gelu*ple
 * epilogue folded in; the proj tail keeps the multi-workgroup matvec +
 * rmsnorm_add pair: a single-workgroup proj+norm fusion is bandwidth-bound
 * (one SM streams the 1.5 MB proj weight; 68 us vs 19 us). Decode only
 * (rows == 1), F32 weights. */
[[nodiscard]] static enum geist_status vk_ple_block(struct geist_backend      *be,
                                                    const struct geist_tensor *x,
                                                    const struct geist_tensor *gate_w,
                                                    const struct geist_tensor *ple_in,
                                                    const struct geist_tensor *proj_w,
                                                    const struct geist_tensor *res,
                                                    const struct geist_tensor *norm_w,
                                                    float                      eps,
                                                    struct geist_tensor       *gate_scratch,
                                                    struct geist_tensor       *proj_scratch,
                                                    struct geist_tensor       *y) {
    struct vk_state *st = be->state;
    if (x == nullptr || gate_w == nullptr || proj_w == nullptr || x->ndim != 2 ||
        x->shape[0] != 1 || gate_w->dtype != GEIST_DTYPE_F32 || proj_w->dtype != GEIST_DTYPE_F32 ||
        gate_w->ndim != 2 || proj_w->ndim != 2) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t d_in, hpl, feat;
    if (vk_ckd_u32((size_t) gate_w->shape[1], &d_in) ||
        vk_ckd_u32((size_t) gate_w->shape[0], &hpl) ||
        vk_ckd_u32((size_t) proj_w->shape[0], &feat)) {
        return vk_too_wide(be, "ple_block");
    }
    if (x->shape[1] != gate_w->shape[1] || proj_w->shape[1] != gate_w->shape[0] ||
        vk_t_n(norm_w) != feat || vk_t_n(res) < feat || vk_t_n(y) < feat ||
        vk_t_n(gate_scratch) < hpl || vk_t_n(proj_scratch) < feat) {
        return GEIST_E_UNSUPPORTED;
    }
    struct geist_buffer   *gwbuf = vk_weight_of(st, gate_w);
    struct geist_buffer   *pwbuf = vk_weight_of(st, proj_w);
    VkDescriptorBufferInfo b_x, b_ple, b_gs, b_ps;
    uint32_t               xo, po, gso, pso;
    if (gwbuf == nullptr || pwbuf == nullptr || !vk_tensor_gpu(x, &b_x, &xo) ||
        !vk_tensor_gpu(ple_in, &b_ple, &po) || !vk_tensor_gpu(gate_scratch, &b_gs, &gso) ||
        !vk_tensor_gpu(proj_scratch, &b_ps, &pso)) {
        return GEIST_E_UNSUPPORTED;
    }
    {
        const VkDescriptorBufferInfo bi[4] = {
                b_x, {.buffer = gwbuf->buf, .range = VK_WHOLE_SIZE}, b_ple, b_gs};
        const struct {
            uint32_t n_in, x_offset, p_offset, y_offset;
        } push                        = {d_in, xo, po, gso};
        const struct vk_access acc[4] = {vk_acc_tensor(x, false),
                                         vk_acc_all(false),
                                         vk_acc_tensor(ple_in, false),
                                         vk_acc_tensor(gate_scratch, true)};
        enum geist_status      s =
                vk_seq_dispatch_acc(be, VK_PIPE_PLE_GATE, bi, acc, &push, sizeof(push), hpl, 1, 1);
        if (s != GEIST_OK) {
            return s;
        }
    }
    {
        const VkDescriptorBufferInfo bi[3] = {
                b_gs, {.buffer = pwbuf->buf, .range = VK_WHOLE_SIZE}, b_ps};
        const struct vk_push   push   = {.n_in     = hpl,
                                         .n_out    = feat,
                                         .rows     = 1,
                                         .x_offset = gso,
                                         .y_offset = pso,
                                         .x_stride = hpl,
                                         .y_stride = feat};
        const struct vk_access acc[3] = {vk_acc_tensor(gate_scratch, false),
                                         vk_acc_all(false),
                                         vk_acc_tensor(proj_scratch, true)};
        enum geist_status      s      = vk_seq_dispatch_acc(
                be, VK_PIPE_MATVEC_F32, bi, acc, &push, sizeof(push), feat, 1, 1);
        if (s != GEIST_OK) {
            return s;
        }
    }
    return vk_rmsnorm_add(be, res, proj_scratch, norm_w, eps, y);
}

/* Fused q/k/v prep: per-head norms + rope + F32 cache append in ONE
 * dispatch (which-axis on WorkGroupID.z). Falls back (UNSUPPORTED) when
 * the tensors don't share the expected pool/arena buffers. */
[[nodiscard]] static enum geist_status vk_attn_qkv_prep(struct geist_backend      *be,
                                                        struct geist_tensor       *q,
                                                        struct geist_tensor       *k,
                                                        struct geist_tensor       *v,
                                                        const struct geist_tensor *q_norm_w,
                                                        const struct geist_tensor *k_norm_w,
                                                        const struct geist_tensor *v_norm_w,
                                                        const struct geist_tensor *cos,
                                                        const struct geist_tensor *sin,
                                                        float                      eps,
                                                        size_t                     q_position,
                                                        struct geist_tensor       *k_cache,
                                                        struct geist_tensor       *v_cache) {
    if (q == nullptr || q->ndim != 3 || q_norm_w == nullptr || cos == nullptr || sin == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const bool has_kv = k != nullptr;
    const bool kv16   = has_kv && k_cache != nullptr && k_cache->dtype == GEIST_DTYPE_F16;
    if (has_kv &&
        (v == nullptr || k_norm_w == nullptr || v_norm_w == nullptr || k_cache == nullptr ||
         v_cache == nullptr ||
         (!kv16 && (k_cache->dtype != GEIST_DTYPE_F32 || v_cache->dtype != GEIST_DTYPE_F32)))) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t seq, qh, hd, qpos;
    if (vk_ckd_u32((size_t) q->shape[0], &seq) || vk_ckd_u32((size_t) q->shape[1], &qh) ||
        vk_ckd_u32((size_t) q->shape[2], &hd) || vk_ckd_u32(q_position, &qpos)) {
        return vk_too_wide(be, "attn_qkv_prep");
    }
    if (hd == 0u || (hd % 2u) != 0u || hd > VK_QKV_PREP_MAX_HEAD_DIM || vk_t_n(q) == 0) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo bi[6];
    uint32_t               qo, ko = 0, vo = 0, qwo, kwo = 0, vwo = 0, co, so, kco = 0, vco = 0;
    if (!vk_tensor_gpu(q, &bi[0], &qo) || !vk_tensor_gpu(q_norm_w, &bi[1], &qwo) ||
        !vk_tensor_gpu(cos, &bi[2], &co) || !vk_tensor_gpu(sin, &bi[3], &so)) {
        return GEIST_E_UNSUPPORTED;
    }
    uint32_t kvh = 1;
    if (has_kv) {
        VkDescriptorBufferInfo b_k, b_v, b_kw, b_vw;
        const bool             caches_ok = kv16 ? (vk_tensor_gpu_f16(k_cache, &bi[4], &kco) &&
                                                   vk_tensor_gpu_f16(v_cache, &bi[5], &vco))
                                                : (vk_tensor_gpu(k_cache, &bi[4], &kco) &&
                                                   vk_tensor_gpu(v_cache, &bi[5], &vco));
        if (vk_t_n(k) == 0 || vk_t_n(v) == 0 || !vk_tensor_gpu(k, &b_k, &ko) ||
            !vk_tensor_gpu(v, &b_v, &vo) || !vk_tensor_gpu(k_norm_w, &b_kw, &kwo) ||
            !vk_tensor_gpu(v_norm_w, &b_vw, &vwo) || !caches_ok) {
            return GEIST_E_UNSUPPORTED;
        }
        /* q/k/v + ones share the pool buffer; q/k gammas share the arena */
        if (b_k.buffer != bi[0].buffer || b_v.buffer != bi[0].buffer ||
            b_vw.buffer != bi[0].buffer || b_kw.buffer != bi[1].buffer) {
            return GEIST_E_UNSUPPORTED;
        }
        if (vk_ckd_u32((size_t) k->shape[1], &kvh)) {
            return vk_too_wide(be, "attn_qkv_prep");
        }
    } else {
        bi[4] = bi[0]; /* unused bindings — anything valid */
        bi[5] = bi[0];
    }
    const struct {
        uint32_t seq, qh, kvh, hd, q_position, has_kv;
        uint32_t qo, ko, vo, qwo, kwo, vwo, co, so, kco, vco;
        float    eps;
    } push = {seq,
              qh,
              kvh,
              hd,
              qpos,
              has_kv ? 1u : 0u,
              qo,
              ko,
              vo,
              qwo,
              kwo,
              vwo,
              co,
              so,
              kco,
              vco,
              eps};
    static_assert(sizeof push == 17 * 4, "qkv_prep_f{16,32}.comp push block");
    struct vk_access a0 = vk_acc_tensor(q, true);
    if (has_kv) {
        const struct vk_access ak = vk_acc_tensor(k, true);
        const struct vk_access av = vk_acc_tensor(v, true);
        a0.lo                     = a0.lo < ak.lo ? a0.lo : ak.lo;
        a0.lo                     = a0.lo < av.lo ? a0.lo : av.lo;
        a0.hi                     = a0.hi > ak.hi ? a0.hi : ak.hi;
        a0.hi                     = a0.hi > av.hi ? a0.hi : av.hi;
    }
    const struct vk_access acc[6] = {
            a0,
            vk_acc_all(false),
            vk_acc_tensor(cos, false),
            vk_acc_tensor(sin, false),
            has_kv ? (kv16 ? vk_acc_tensor16(k_cache, true) : vk_acc_tensor(k_cache, true))
                   : vk_acc(0, 0, false),
            has_kv ? (kv16 ? vk_acc_tensor16(v_cache, true) : vk_acc_tensor(v_cache, true))
                   : vk_acc(0, 0, false),
    };
    return vk_seq_dispatch_acc(be,
                               kv16 ? VK_PIPE_QKV_PREP_F16 : VK_PIPE_QKV_PREP,
                               bi,
                               acc,
                               &push,
                               sizeof(push),
                               seq,
                               qh,
                               3);
}

/* q [rows, heads, hd] (or k / v with kv_heads) as a dense F32 3D view on the
 * device: its element offset and the shape it was checked against. */
static bool vk_rope_append_3d(const struct geist_tensor *t,
                              size_t                     rows,
                              size_t                     heads,
                              size_t                     hd,
                              VkDescriptorBufferInfo    *bi,
                              uint32_t                  *off) {
    return t != nullptr && t->ndim == 3 && vk_t_n(t) != 0 && (size_t) t->shape[0] == rows &&
           (size_t) t->shape[1] == heads && (size_t) t->shape[2] == hd && t->stride[2] == 1 &&
           (size_t) t->stride[1] == hd && (size_t) t->stride[0] == heads * hd &&
           vk_tensor_gpu(t, bi, off);
}

/* The KV caches of attn_rope_append: dense 3D [>= qp + rows, kvh, hd], both
 * F16 or both F32. */
static bool vk_rope_append_cache(const struct geist_tensor *t,
                                 bool                       f16,
                                 size_t                     min_rows,
                                 size_t                     kvh,
                                 size_t                     hd,
                                 VkDescriptorBufferInfo    *bi,
                                 uint32_t                  *off) {
    const size_t n = f16 ? vk_t_n16(t) : vk_t_n(t);
    return n != 0 && t->ndim == 3 && (size_t) t->shape[0] >= min_rows &&
           (size_t) t->shape[1] == kvh && (size_t) t->shape[2] == hd && t->stride[2] == 1 &&
           (size_t) t->stride[1] == hd && (size_t) t->stride[0] == kvh * hd &&
           (f16 ? vk_tensor_gpu_f16(t, bi, off) : vk_tensor_gpu(t, bi, off));
}

/* Fused Llama / Qwen3 attention prep (fused->attn_rope_append, #514): the
 * q / k norms, both RoPEs, the q scale and the KV append in one dispatch
 * (rope_append_body.glsl), where they were up to seven. Plan-bound
 * (GEIST_FUSED_ATTN_ROPE_APPEND): a geometry the probe admits must run. */
[[nodiscard]] static enum geist_status vk_attn_rope_append(struct geist_backend      *be,
                                                           struct geist_tensor       *q,
                                                           struct geist_tensor       *k,
                                                           const struct geist_tensor *v,
                                                           const struct geist_tensor *q_norm_w,
                                                           const struct geist_tensor *k_norm_w,
                                                           const struct geist_tensor *cos,
                                                           const struct geist_tensor *sin,
                                                           float                      eps,
                                                           float                      q_scale,
                                                           size_t                     q_position,
                                                           struct geist_tensor       *k_cache,
                                                           struct geist_tensor       *v_cache) {
    if (q == nullptr || k == nullptr || v == nullptr || cos == nullptr || sin == nullptr ||
        k_cache == nullptr || v_cache == nullptr || q->ndim != 3 || k->ndim != 3 ||
        cos->ndim != 2 || sin->ndim != 2) {
        return GEIST_E_INVALID_ARG;
    }
    const size_t           rows = (size_t) q->shape[0], qh = (size_t) q->shape[1];
    const size_t           hd = (size_t) q->shape[2], kvh = (size_t) k->shape[1];
    const size_t           nrot = (size_t) cos->shape[1];
    const bool             f16  = k_cache->dtype == GEIST_DTYPE_F16;
    VkDescriptorBufferInfo bi[9];
    uint32_t               qo, ko, vo, qwo = 0, kwo = 0, co, so, kco, vco;
    size_t                 last_row;
    if (rows == 0 || qh == 0 || kvh == 0 || hd == 0 || hd > VK_ATTN_MAX_HEAD_DIM || nrot == 0 ||
        nrot % 2 != 0 || nrot > hd || ckd_add(&last_row, q_position, rows) ||
        !vk_rope_append_3d(q, rows, qh, hd, &bi[0], &qo) ||
        !vk_rope_append_3d(k, rows, kvh, hd, &bi[1], &ko) ||
        !vk_rope_append_3d(v, rows, kvh, hd, &bi[2], &vo) || (size_t) cos->shape[0] != rows ||
        (size_t) sin->shape[0] != rows || (size_t) sin->shape[1] != nrot ||
        (size_t) cos->stride[0] != nrot || (size_t) sin->stride[0] != nrot || cos->stride[1] != 1 ||
        sin->stride[1] != 1 || vk_t_n(cos) == 0 || vk_t_n(sin) == 0 ||
        !vk_tensor_gpu(cos, &bi[5], &co) || !vk_tensor_gpu(sin, &bi[6], &so) ||
        (q_norm_w != nullptr &&
         (vk_t_n(q_norm_w) != hd || !vk_tensor_gpu(q_norm_w, &bi[3], &qwo))) ||
        (k_norm_w != nullptr &&
         (vk_t_n(k_norm_w) != hd || !vk_tensor_gpu(k_norm_w, &bi[4], &kwo))) ||
        v_cache->dtype != k_cache->dtype ||
        !vk_rope_append_cache(k_cache, f16, last_row, kvh, hd, &bi[7], &kco) ||
        !vk_rope_append_cache(v_cache, f16, last_row, kvh, hd, &bi[8], &vco)) {
        return GEIST_E_UNSUPPORTED;
    }
    if (q_norm_w == nullptr) {
        bi[3] = bi[0]; /* qn = 0: the shader does not read it */
    }
    if (k_norm_w == nullptr) {
        bi[4] = bi[0];
    }
    struct {
        uint32_t rows, qh, kvh, hd, nrot, qo, ko, vo, qwo, kwo, co, so, kco, vco, qp, qn, kn, qsc;
        float    eps, qs;
    } push = {.qo  = qo,
              .ko  = ko,
              .vo  = vo,
              .qwo = qwo,
              .kwo = kwo,
              .co  = co,
              .so  = so,
              .kco = kco,
              .vco = vco,
              .qn  = q_norm_w != nullptr ? 1u : 0u,
              .kn  = k_norm_w != nullptr ? 1u : 0u,
              .qsc = q_scale != 1.0f ? 1u : 0u,
              .eps = eps,
              .qs  = q_scale};
    static_assert(sizeof push == (size_t) 20 * sizeof(uint32_t),
                  "rope_append_body.glsl push block");
    uint32_t cache_elems, groups_y; /* the shaders' uint32 indices must reach both */
    if (vk_ckd_u32(rows, &push.rows) || vk_ckd_u32(qh, &push.qh) || vk_ckd_u32(kvh, &push.kvh) ||
        vk_ckd_u32(hd, &push.hd) || vk_ckd_u32(nrot, &push.nrot) ||
        vk_ckd_u32(q_position, &push.qp) || vk_ckd_u32(last_row * kvh * hd, &cache_elems) ||
        vk_ckd_u32(qh + kvh, &groups_y)) {
        return vk_too_wide(be, "attn_rope_append");
    }
    const struct vk_access acc[9] = {
            vk_acc_tensor(q, true),
            vk_acc_tensor(k, true),
            vk_acc_tensor(v, false),
            q_norm_w != nullptr ? vk_acc_tensor(q_norm_w, false) : vk_acc(0, 0, false),
            k_norm_w != nullptr ? vk_acc_tensor(k_norm_w, false) : vk_acc(0, 0, false),
            vk_acc_tensor(cos, false),
            vk_acc_tensor(sin, false),
            f16 ? vk_acc_tensor16(k_cache, true) : vk_acc_tensor(k_cache, true),
            f16 ? vk_acc_tensor16(v_cache, true) : vk_acc_tensor(v_cache, true)};
    return vk_seq_dispatch_acc(be,
                               f16 ? VK_PIPE_ROPE_APPEND_F16 : VK_PIPE_ROPE_APPEND,
                               bi,
                               acc,
                               &push,
                               sizeof push,
                               push.rows,
                               groups_y,
                               1);
}

/* F32 -> F16 converting KV append (enables the F16 cache: GEIST_KV_AUTO
 * upgrades when this slot exists). */
[[nodiscard]] static enum geist_status vk_kv_append_f16(struct geist_backend      *be,
                                                        const struct geist_tensor *k_src,
                                                        const struct geist_tensor *v_src,
                                                        size_t                     q_position,
                                                        struct geist_tensor       *k_cache,
                                                        struct geist_tensor       *v_cache) {
    if (k_src == nullptr || v_src == nullptr || k_cache == nullptr || v_cache == nullptr ||
        k_src->ndim != 3) {
        return GEIST_E_INVALID_ARG;
    }
    const size_t           seq    = (size_t) k_src->shape[0];
    const size_t           kv_row = (size_t) (k_src->shape[1] * k_src->shape[2]);
    const size_t           n      = seq * kv_row;
    VkDescriptorBufferInfo bi[4];
    uint32_t               kso, vso, kdo, vdo;
    if (n == 0 || vk_t_n(k_src) == 0 || vk_t_n(v_src) == 0 || !vk_tensor_gpu(k_src, &bi[0], &kso) ||
        !vk_tensor_gpu(v_src, &bi[1], &vso) || !vk_tensor_gpu_f16(k_cache, &bi[2], &kdo) ||
        !vk_tensor_gpu_f16(v_cache, &bi[3], &vdo)) {
        geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "vulkan kv_append_f16: bad inputs");
        return GEIST_E_UNSUPPORTED;
    }
    /* The cache row this append starts at, in f16 elements past the views. */
    size_t   pos_elems;
    uint32_t push[5] = {0, kso, vso, 0, 0};
    if (ckd_mul(&pos_elems, q_position, kv_row) || vk_ckd_u32(n, &push[0]) ||
        vk_ckd_u32((size_t) kdo + pos_elems, &push[3]) ||
        vk_ckd_u32((size_t) vdo + pos_elems, &push[4])) {
        return vk_too_wide(be, "kv_append_f16");
    }
    const struct vk_access acc[4] = {
            vk_acc_tensor(k_src, false),
            vk_acc_tensor(v_src, false),
            vk_acc(k_cache->buffer->base_off + k_cache->offset + q_position * kv_row * 2,
                   n * 2,
                   true),
            vk_acc(v_cache->buffer->base_off + v_cache->offset + q_position * kv_row * 2,
                   n * 2,
                   true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_KV_APPEND_F16, bi, acc, push, sizeof(push), vk_groups(push[0]), 1, 1);
}

/* ---- The INT8 and INT4 KV caches on the device (#609) -------------------
 * kv_append_q8.comp writes them, attention_q8.comp reads them; both bind K
 * and V as words, so a head is a multiple of 8 wide (the packed V row a
 * whole number of words) and at most 512. */
static bool vk_kv_q8_geometry_ok(size_t hd, size_t qh, size_t kvh) {
    /* 512: the widest head the architecture's host loops, the twins, run */
    return hd != 0 && hd % 8u == 0 && hd <= 512u && kvh != 0 && qh != 0 && qh % kvh == 0;
}

/* Element count of a DENSE tensor of `dtype`, 0 on any mismatch. */
static size_t vk_q8_n(const struct geist_tensor *t, enum geist_dtype dtype) {
    size_t n = 0;
    return t != nullptr && t->dtype == dtype && t->layout == GEIST_LAYOUT_DENSE &&
                           t->buffer != nullptr && !geist_tensor_elems(t, &n)
                   ? n
                   : 0;
}

/* The V view of either cache: I8 rows, or U8 rows of head_dim / 2 (*nib). */
static bool vk_q8_v_ok(const struct geist_tensor *v, size_t n_elems, bool *nib) {
    *nib = v != nullptr && v->dtype == GEIST_DTYPE_U8;
    return vk_q8_n(v, *nib ? GEIST_DTYPE_U8 : GEIST_DTYPE_I8) == (*nib ? n_elems / 2 : n_elems);
}

/* kv_append_q8.comp's push block, field for field. */
struct vk_kv_append_q8_push {
    uint32_t n_rows, head_dim, flags, k_src_off, v_src_off, k_dst_off, v_dst_off, k_sc_off,
            v_sc_off;
    float k_den, v_den, rot_scale;
};
static_assert(sizeof(struct vk_kv_append_q8_push) == sizeof(uint32_t[12]),
              "kv_append_q8.comp push block");

[[nodiscard]] static enum geist_status vk_kv_append_q8(struct geist_backend                 *be,
                                                       const struct geist_kv_append_q8_args *a) {
    if (a == nullptr || a->k_src == nullptr || a->v_src == nullptr || a->k == nullptr ||
        a->v == nullptr || a->k_scale == nullptr || a->v_scale == nullptr || a->k_src->ndim != 3 ||
        a->k->ndim != 3) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan kv_append_q8: bad args");
        return GEIST_E_INVALID_ARG;
    }
    const size_t seq = (size_t) a->k_src->shape[0], kvh = (size_t) a->k_src->shape[1];
    const size_t hd = (size_t) a->k_src->shape[2], n_kv = (size_t) a->k->shape[0];
    if (!vk_kv_q8_geometry_ok(hd, kvh, kvh) || (a->rotate && (hd & (hd - 1)) != 0)) {
        geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "vulkan kv_append_q8: head_dim %zu", hd);
        return GEIST_E_UNSUPPORTED;
    }
    size_t rows, src_n, dst_n, end;
    bool   nib = false;
    if (ckd_mul(&rows, seq, kvh) || ckd_mul(&src_n, rows, hd) || ckd_mul(&dst_n, n_kv, kvh) ||
        ckd_mul(&dst_n, dst_n, hd) || ckd_add(&end, a->q_position, seq) || end > n_kv || seq == 0 ||
        vk_t_n(a->k_src) != src_n || vk_t_n(a->v_src) != src_n ||
        vk_q8_n(a->k, GEIST_DTYPE_I8) != dst_n || !vk_q8_v_ok(a->v, dst_n, &nib) ||
        vk_t_n(a->k_scale) != n_kv * kvh || vk_t_n(a->v_scale) != n_kv * kvh) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan kv_append_q8: bad views");
        return GEIST_E_INVALID_ARG;
    }
    VkDescriptorBufferInfo bi[6];
    uint32_t               off[6];
    if (!vk_tensor_gpu(a->k_src, &bi[0], &off[0]) || !vk_tensor_gpu(a->v_src, &bi[1], &off[1]) ||
        !vk_tensor_gpu(a->k, &bi[2], &off[2]) || !vk_tensor_gpu(a->v, &bi[3], &off[3]) ||
        !vk_tensor_gpu(a->k_scale, &bi[4], &off[4]) ||
        !vk_tensor_gpu(a->v_scale, &bi[5], &off[5])) {
        geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "vulkan kv_append_q8: host tensors");
        return GEIST_E_UNSUPPORTED;
    }
    /* The first row written, in rows (the scales), in K words and V words. */
    const size_t                row0    = a->q_position * kvh; /* < n_kv * kvh, checked above */
    const size_t                v_words = nib ? hd / 8u : hd / 4u;
    struct vk_kv_append_q8_push push    = {
            .flags     = (a->rotate ? 1u : 0u) | (nib ? 2u : 0u),
            .k_src_off = off[0],
            .v_src_off = off[1],
            .k_den     = a->k_den,
            .v_den     = a->v_den,
            .rot_scale = 1.0f / sqrtf((float) hd),
    };
    if (vk_ckd_u32(rows, &push.n_rows) || vk_ckd_u32(hd, &push.head_dim) ||
        vk_ckd_u32(off[2] + row0 * (hd / 4u), &push.k_dst_off) ||
        vk_ckd_u32(off[3] + row0 * v_words, &push.v_dst_off) ||
        vk_ckd_u32(off[4] + row0, &push.k_sc_off) || vk_ckd_u32(off[5] + row0, &push.v_sc_off)) {
        return vk_too_wide(be, "kv_append_q8");
    }
    const struct vk_access acc[6] = {
            vk_acc_tensor(a->k_src, false),
            vk_acc_tensor(a->v_src, false),
            vk_acc((uint64_t) push.k_dst_off * 4u, rows * hd, true),
            vk_acc((uint64_t) push.v_dst_off * 4u, rows * v_words * 4u, true),
            vk_acc((uint64_t) push.k_sc_off * 4u, rows * 4u, true),
            vk_acc((uint64_t) push.v_sc_off * 4u, rows * 4u, true)};
    return vk_seq_dispatch_acc(
            be, VK_PIPE_KV_APPEND_Q8, bi, acc, &push, sizeof(push), push.n_rows, 1, 1);
}

/* attention_q8.comp's push block, field for field. */
struct vk_attention_q8_push {
    uint32_t n_q, n_kv, n_q_heads, n_kv_heads, head_dim, q_offset_abs, sliding_window, flags,
            q_offset, k_offset, kc_offset, v_offset, vc_offset, out_offset;
};
static_assert(sizeof(struct vk_attention_q8_push) == sizeof(uint32_t[14]),
              "attention_q8.comp push block");

/* attn_part_q8.comp's push block: attn_part_f16.comp's, then the INT8 fields. */
struct vk_attn_part_q8_push {
    struct vk_attn_part_push part;
    uint32_t                 flags, kc_offset, vc_offset;
};
static_assert(sizeof(struct vk_attn_part_q8_push) == sizeof(uint32_t[16]),
              "attn_part_q8.comp push block");

/* One query row over the INT8 / INT4 cache as vk_attention serves it from
 * the F16 one (#613): partials per span of the context into the x-ring, then
 * attn_comb. `bi` and `acc` are attention_q8.comp's (Q, K, KC, V, VC, Out).
 * false: nothing was dispatched and the direct kernel serves the call. */
[[nodiscard]] static bool vk_attention_q8_decode(struct geist_backend              *be,
                                                 const struct vk_attention_q8_push *p,
                                                 const VkDescriptorBufferInfo       bi[static 6],
                                                 const struct vk_access             acc[static 6],
                                                 enum geist_status                 *status) {
    struct vk_state *stt = be->state;
    const uint32_t   qh = p->n_q_heads, kvh = p->n_kv_heads, hd = p->head_dim;
    if (kvh == 0u || qh < kvh /* the caller's geometry check; the analyzer's divisors */ ||
        p->n_kv <= 192u || hd > VK_ATTN_PART_MAX_HEAD_DIM || (p->q_offset & 3u) != 0u ||
        stt->pipes[VK_PIPE_ATTN_PART_Q8] == VK_NULL_HANDLE ||
        stt->pipes[VK_PIPE_ATTN_COMB] == VK_NULL_HANDLE) {
        return false;
    }
    /* keys [s_lo, s_end): the caller checked q_offset_abs < n_kv */
    const uint32_t s_end = p->q_offset_abs + 1u;
    const uint32_t s_lo  = p->sliding_window > 0u && p->q_offset_abs >= p->sliding_window
                                   ? s_end - p->sliding_window
                                   : 0u;
    const uint32_t grp   = qh / kvh;
    const uint32_t n_zb  = grp / VK_ATTN_PART_MAX_GROUP + (grp % VK_ATTN_PART_MAX_GROUP != 0u);
    uint32_t       tile, n_tiles, n_chunks;
    vk_attn_part_geometry(s_end - s_lo, kvh * n_zb, &tile, &n_tiles, &n_chunks);
    const size_t part_bytes = (size_t) qh * n_chunks * (hd + 2u) * 4u;
    if (stt->xring == nullptr &&
        vk_buffer_create(
                be, VK_XRING_CAP, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_DEVICE, &stt->xring) !=
                GEIST_OK) {
        return false;
    }
    if (part_bytes > stt->xring->bytes) {
        return false;
    }
    if (stt->xring_used + part_bytes > stt->xring->bytes) {
        vk_seq_flush(stt);
    }
    const struct vk_attn_part_q8_push push1 = {
            .part      = {qh,
                          kvh,
                          hd,
                          s_lo,
                          s_end,
                          tile,
                          n_tiles,
                          grp / n_zb + (grp % n_zb != 0u),
                          p->q_offset,
                          p->k_offset,
                          p->v_offset,
                          (uint32_t) (stt->xring_used / 4u) /* < VK_XRING_CAP / 4 */,
                          n_chunks},
            .flags     = p->flags,
            .kc_offset = p->kc_offset,
            .vc_offset = p->vc_offset,
    };
    const VkDescriptorBufferInfo ring    = {.buffer = stt->xring->buf, .range = VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo bi1[6]  = {bi[0], bi[1], bi[3], ring, bi[2], bi[4]};
    const struct vk_access       acc1[6] = {
            acc[0], acc[1], acc[3], vk_acc(stt->xring_used, part_bytes, true), acc[2], acc[4]};
    *status = vk_seq_dispatch_acc(
            be, VK_PIPE_ATTN_PART_Q8, bi1, acc1, &push1, sizeof(push1), n_chunks, kvh, n_zb);
    if (*status != GEIST_OK) {
        return true;
    }
    const struct vk_attn_comb_push push2   = {qh, hd, n_chunks, push1.part.p_offset, p->out_offset};
    const VkDescriptorBufferInfo   bi2[2]  = {ring, bi[5]};
    const struct vk_access         acc2[2] = {vk_acc(stt->xring_used, part_bytes, false), acc[5]};
    stt->xring_used                        = (stt->xring_used + part_bytes + 63u) & ~(size_t) 63u;
    const uint32_t hd4                     = hd / 4u;
    *status = vk_seq_dispatch_acc(be,
                                  VK_PIPE_ATTN_COMB,
                                  bi2,
                                  acc2,
                                  &push2,
                                  sizeof(push2),
                                  qh,
                                  hd4 / VK_ATTN_COMB_SLICES + (hd4 % VK_ATTN_COMB_SLICES != 0u),
                                  1);
    return true;
}

/* fused->attention_kv_int8 and attention_kv_int4: the V view says which. */
[[nodiscard]] static enum geist_status vk_attention_kv_q8(struct geist_backend                 *be,
                                                          const struct geist_attention_kv_args *a) {
    if (a == nullptr || a->q == nullptr || a->k == nullptr || a->v == nullptr ||
        a->k_scale == nullptr || a->v_scale == nullptr || a->out == nullptr || a->q->ndim != 3 ||
        a->k->ndim != 3) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan attention_kv_int8: bad args");
        return GEIST_E_INVALID_ARG;
    }
    const size_t n_q = (size_t) a->q->shape[0], qh = (size_t) a->q->shape[1];
    const size_t hd   = (size_t) a->q->shape[2];
    const size_t n_kv = (size_t) a->k->shape[0], kvh = (size_t) a->k->shape[1];
    if (!vk_kv_q8_geometry_ok(hd, qh, kvh)) {
        geist_backend_set_error(
                be, GEIST_E_UNSUPPORTED, "vulkan attention_kv_int8: head_dim %zu", hd);
        return GEIST_E_UNSUPPORTED;
    }
    size_t q_n, kv_n, end;
    bool   nib = false;
    if (ckd_mul(&q_n, n_q, qh) || ckd_mul(&q_n, q_n, hd) || ckd_mul(&kv_n, n_kv, kvh) ||
        ckd_mul(&kv_n, kv_n, hd) || ckd_add(&end, a->q_offset, n_q) || end > n_kv || n_q == 0 ||
        vk_t_n(a->q) != q_n || vk_t_n(a->out) != q_n || vk_q8_n(a->k, GEIST_DTYPE_I8) != kv_n ||
        !vk_q8_v_ok(a->v, kv_n, &nib) || vk_t_n(a->k_scale) != n_kv * kvh ||
        vk_t_n(a->v_scale) != n_kv * kvh) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "vulkan attention_kv_int8: bad views");
        return GEIST_E_INVALID_ARG;
    }
    VkDescriptorBufferInfo      bi[6];
    struct vk_attention_q8_push push = {.flags = nib ? 1u : 0u};
    if (!vk_tensor_gpu(a->q, &bi[0], &push.q_offset) ||
        !vk_tensor_gpu(a->k, &bi[1], &push.k_offset) ||
        !vk_tensor_gpu(a->k_scale, &bi[2], &push.kc_offset) ||
        !vk_tensor_gpu(a->v, &bi[3], &push.v_offset) ||
        !vk_tensor_gpu(a->v_scale, &bi[4], &push.vc_offset) ||
        !vk_tensor_gpu(a->out, &bi[5], &push.out_offset)) {
        geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "vulkan attention_kv_int8: host tensors");
        return GEIST_E_UNSUPPORTED;
    }
    if (vk_ckd_u32(n_q, &push.n_q) || vk_ckd_u32(n_kv, &push.n_kv) ||
        vk_ckd_u32(qh, &push.n_q_heads) || vk_ckd_u32(kvh, &push.n_kv_heads) ||
        vk_ckd_u32(hd, &push.head_dim) || vk_ckd_u32(a->q_offset, &push.q_offset_abs) ||
        vk_ckd_u32(a->sliding_window, &push.sliding_window)) {
        return vk_too_wide(be, "attention_kv_int8");
    }
    const struct vk_access acc[6] = {
            vk_acc_tensor(a->q, false),
            vk_acc((uint64_t) push.k_offset * 4u, kv_n, false),
            vk_acc_tensor(a->k_scale, false),
            vk_acc((uint64_t) push.v_offset * 4u, nib ? kv_n / 2 : kv_n, false),
            vk_acc_tensor(a->v_scale, false),
            vk_acc_tensor(a->out, true)};
    enum geist_status st;
    if (n_q == 1 && vk_attention_q8_decode(be, &push, bi, acc, &st)) {
        return st;
    }
    /* A batch of rows on tensor cores, as the F16 cache's (#613): the
     * multi-subgroup kernel is written for 32-lane subgroups. */
    const struct vk_state *stt     = be->state;
    const enum vk_pipe     mw_pipe = hd == 256   ? VK_PIPE_ATTENTION_Q8_MW_CM
                                     : hd == 512 ? VK_PIPE_ATTENTION_Q8_HD512_MW_CM
                                                 : VK_PIPE_COUNT;
    if (n_q > 1 && (push.q_offset & 3u) == 0u && mw_pipe != VK_PIPE_COUNT &&
        stt->subgroup_size == 32u && stt->pipes[mw_pipe] != VK_NULL_HANDLE) {
        return vk_seq_dispatch_acc(be,
                                   mw_pipe,
                                   bi,
                                   acc,
                                   &push,
                                   sizeof(push),
                                   (push.n_q + 15u) / 16u,
                                   push.n_q_heads,
                                   1);
    }
    /* A batch of rows: 16 to a workgroup, which reads a key and a value once
     * for all of them (#613). q is bound as vec4 there. */
    static_assert(2u * VK_ATTN_RT_MAX_HEAD_DIM == 512u, "vk_kv_q8_geometry_ok's widest head");
    if (n_q > 1 && (push.q_offset & 3u) == 0u) {
        return vk_seq_dispatch_acc(be,
                                   VK_PIPE_ATTENTION_Q8_RT,
                                   bi,
                                   acc,
                                   &push,
                                   sizeof(push),
                                   (push.n_q + VK_ATTN_RT_ROWS - 1u) / VK_ATTN_RT_ROWS,
                                   push.n_q_heads,
                                   (push.head_dim + 255u) / 256u);
    }
    return vk_seq_dispatch_acc(
            be, VK_PIPE_ATTENTION_Q8, bi, acc, &push, sizeof(push), push.n_q, push.n_q_heads, 1);
}

/* Gated-DeltaNet mixer on the device: causal conv + silu, then the delta-rule
 * recurrence with the gated per-head RMSNorm (layer_deltanet.c is the host
 * oracle). Two dispatches per call (conv, deltanet_delta_f32), or four where
 * the column-split scan runs (conv, q/k l2norm, deltanet_scan_f32, gated
 * RMSNorm; #467); both recurrent-state tensors advance exactly once per
 * input row. UNSUPPORTED (before anything was dispatched)
 * lets the architecture take its host path — which cannot see VRAM-resident
 * state, so the geometry limits below cover every published qwen35 variant. */
/* The geometry vk_deltanet_mix runs: the shaders cover d_k <= VK_DN_MAX_DK
 * (q/k staging), d_v <= VK_DN_MAX_DV (one thread per value column) and a conv
 * of 2..VK_DN_MAX_CONV_K taps, with every row index in uint32. The probe and
 * the op both ask this (#470). */
static bool
vk_deltanet_geometry_ok(size_t seq, size_t n_kh, size_t n_vh, size_t dk, size_t dv, size_t K) {
    if (seq == 0 || n_kh == 0 || n_vh == 0 || n_vh % n_kh != 0 || dk == 0 || dk > VK_DN_MAX_DK ||
        dv == 0 || dv > VK_DN_MAX_DV || K < 2 || K > VK_DN_MAX_CONV_K) {
        return false;
    }
    size_t keyd = 0, vald = 0, convd = 0;
    return !ckd_mul(&keyd, n_kh, dk) && !ckd_mul(&vald, n_vh, dv) && !ckd_mul(&convd, keyd, 2) &&
           !ckd_add(&convd, convd, vald) && convd <= UINT32_MAX / 4u &&
           seq <= UINT32_MAX / (convd + 1u);
}

/* deltanet_norm_f32.comp's push block, field for field. */
struct vk_dn_norm_push {
    uint32_t mode, seq, len, n_kh, n_vh, keyd, convd, qkv_off, z_off, nw_off;
    float    eps, qscale;
};
static_assert(sizeof(struct vk_dn_norm_push) == 12 * 4, "deltanet_norm_f32.comp push block");

[[nodiscard]] static enum geist_status vk_deltanet_mix(struct geist_backend                 *be,
                                                       const struct geist_deltanet_mix_args *a) {
    if (a == nullptr || a->qkv == nullptr || a->z == nullptr || a->beta == nullptr ||
        a->alpha == nullptr || a->conv_w == nullptr || a->ssm_a == nullptr ||
        a->dt_bias == nullptr || a->norm_w == nullptr || a->conv_state == nullptr ||
        a->delta_state == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t seq = a->seq, n_kh = a->n_k_heads, n_vh = a->n_v_heads;
    const size_t dk = a->head_k, dv = a->head_v, K = a->conv_kernel;
    if (!vk_deltanet_geometry_ok(seq, n_kh, n_vh, dk, dv, K)) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t keyd  = n_kh * dk;
    const size_t vald  = n_vh * dv;
    const size_t convd = 2 * keyd + vald;
    /* Row-major contiguous views only — the shaders index rows by convd/vald. */
    if (vk_t_n(a->qkv) != seq * convd || vk_t_n(a->z) < seq * vald ||
        vk_t_n(a->beta) < seq * n_vh || vk_t_n(a->alpha) < seq * n_vh ||
        vk_t_n(a->conv_w) != convd * K || vk_t_n(a->ssm_a) != n_vh || vk_t_n(a->dt_bias) != n_vh ||
        vk_t_n(a->norm_w) != dv || vk_t_n(a->conv_state) != (K - 1) * convd ||
        vk_t_n(a->delta_state) != n_vh * dk * dv) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo bqkv, bz, bb, ba, bw, bA, bdt, bnw, bcs, bs;
    uint32_t               oqkv, oz, ob, oa, ow, oA, odt, onw, ocs, os;
    if (!vk_tensor_gpu(a->qkv, &bqkv, &oqkv) || !vk_tensor_gpu(a->z, &bz, &oz) ||
        !vk_tensor_gpu(a->beta, &bb, &ob) || !vk_tensor_gpu(a->alpha, &ba, &oa) ||
        !vk_tensor_gpu(a->conv_w, &bw, &ow) || !vk_tensor_gpu(a->ssm_a, &bA, &oA) ||
        !vk_tensor_gpu(a->dt_bias, &bdt, &odt) || !vk_tensor_gpu(a->norm_w, &bnw, &onw) ||
        !vk_tensor_gpu(a->conv_state, &bcs, &ocs) || !vk_tensor_gpu(a->delta_state, &bs, &os)) {
        return GEIST_E_UNSUPPORTED;
    }
    /* Per-row state slots (#192), on the scan path only: rows_written is
     * set below once both shaders have taken them. */
    const struct vk_state *vs        = be->state;
    const bool             scan_path = vs->pipes[VK_PIPE_DN_SCAN] != VK_NULL_HANDLE &&
                                       dk <= VK_DN_SCAN_LANES * VK_DN_SCAN_ROWS && dk % 4u == 0u &&
                                       convd % 4u == 0u && oqkv % 4u == 0u;
    /* Only the scan path's separate norm (deltanet_norm_f32 mode 2) has the
     * sigmoid gate; deltanet_delta_f32 gates with silu. Nothing ran yet. */
    if (a->gate_sigmoid && !scan_path) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo brc = bcs, brs = bs;
    uint32_t               orc = 0, ors = 0, rslots = 0;
    if (scan_path && seq > 1 && a->rows_written != nullptr && a->row_conv_state != nullptr &&
        a->row_delta_state != nullptr && vk_t_n(a->row_conv_state) >= (seq - 1) * (K - 1) * convd &&
        vk_t_n(a->row_delta_state) >= (seq - 1) * n_vh * dk * dv &&
        vk_tensor_gpu(a->row_conv_state, &brc, &orc) &&
        vk_tensor_gpu(a->row_delta_state, &brs, &ors)) {
        rslots = (uint32_t) (seq - 1);
    } else {
        brc = bcs, brs = bs, orc = 0, ors = 0;
    }
    /* In range per vk_deltanet_geometry_ok; checked all the same. */
    uint32_t seq32, n_kh32, n_vh32, dk32, dv32, keyd32, convd32, K32;
    if (vk_ckd_u32(seq, &seq32) || vk_ckd_u32(n_kh, &n_kh32) || vk_ckd_u32(n_vh, &n_vh32) ||
        vk_ckd_u32(dk, &dk32) || vk_ckd_u32(dv, &dv32) || vk_ckd_u32(keyd, &keyd32) ||
        vk_ckd_u32(convd, &convd32) || vk_ckd_u32(K, &K32)) {
        return vk_too_wide(be, "deltanet_mix");
    }
    {
        const VkDescriptorBufferInfo bi[4]   = {bqkv, bw, bcs, brc};
        const uint32_t               push[8] = {seq32, convd32, K32, oqkv, ow, ocs, orc, rslots};
        const struct vk_access       acc[4]  = {
                vk_acc_tensor(a->qkv, true),
                vk_acc_tensor(a->conv_w, false),
                vk_acc_tensor(a->conv_state, true),
                vk_acc_tensor(rslots ? a->row_conv_state : a->conv_state, true)};
        const enum geist_status s = vk_seq_dispatch_acc(
                be,
                VK_PIPE_DN_CONV,
                bi,
                acc,
                push,
                sizeof(push),
                convd32 / VK_DN_CONV_WG + (convd32 % VK_DN_CONV_WG != 0u ? 1u : 0u),
                1,
                1);
        if (s != GEIST_OK) {
            return s;
        }
    }
    if (scan_path) {
        /* Fast path (#467): q/k l2norm, the column-split scan, then the
         * gated RMSNorm. The scan leaves o in qkv's v slots, which the conv
         * has already overwritten in place — qkv is scratch to the caller. */
        const uint32_t               gy       = seq32 < 65535u ? seq32 : 65535u;
        const float                  qsc      = 1.0f / sqrtf((float) dk);
        struct vk_dn_norm_push       np       = {.mode    = 0,
                                                 .seq     = seq32,
                                                 .len     = dk32,
                                                 .n_kh    = n_kh32,
                                                 .n_vh    = n_vh32,
                                                 .keyd    = keyd32,
                                                 .convd   = convd32,
                                                 .qkv_off = oqkv,
                                                 .z_off   = oz,
                                                 .nw_off  = onw,
                                                 .eps     = a->eps,
                                                 .qscale  = qsc};
        const VkDescriptorBufferInfo nbi[3]   = {bqkv, bz, bnw};
        const struct vk_access       nacc0[3] = {vk_acc_tensor(a->qkv, true),
                                                 vk_acc_tensor(a->z, false),
                                                 vk_acc_tensor(a->norm_w, false)};
        enum geist_status            s        = vk_seq_dispatch_acc(
                be, VK_PIPE_DN_NORM, nbi, nacc0, &np, sizeof(np), 2u * n_kh32, gy, 1);
        if (s != GEIST_OK) {
            return s;
        }
        const struct {
            uint32_t seq, n_kh, n_vh, dk, dv, keyd, convd;
            uint32_t qkv_off, beta_off, alpha_off, a_off, dtb_off, s_off, rs_off, rslots;
        } sp                                 = {seq32,
                                                n_kh32,
                                                n_vh32,
                                                dk32,
                                                dv32,
                                                keyd32,
                                                convd32,
                                                oqkv,
                                                ob,
                                                oa,
                                                oA,
                                                odt,
                                                os,
                                                ors,
                                                rslots};
        const VkDescriptorBufferInfo sbi[8]  = {bqkv, bb, ba, bA, bdt, bs, bqkv, brs};
        const struct vk_access       sacc[8] = {
                vk_acc_tensor(a->qkv, true),
                vk_acc_tensor(a->beta, false),
                vk_acc_tensor(a->alpha, false),
                vk_acc_tensor(a->ssm_a, false),
                vk_acc_tensor(a->dt_bias, false),
                vk_acc_tensor(a->delta_state, true),
                vk_acc_tensor(a->qkv, true),
                vk_acc_tensor(rslots ? a->row_delta_state : a->delta_state, true)};
        const uint32_t cols = VK_DN_SCAN_WG / VK_DN_SCAN_LANES;
        s                   = vk_seq_dispatch_acc(be,
                                                  VK_PIPE_DN_SCAN,
                                                  sbi,
                                                  sacc,
                                                  &sp,
                                                  sizeof(sp),
                                                  n_vh32,
                                                  dv32 / cols + (dv32 % cols != 0u ? 1u : 0u),
                                                  1);
        if (s != GEIST_OK) {
            return s;
        }
        np.mode                         = a->gate_sigmoid ? 2 : 1;
        np.len                          = dv32;
        const struct vk_access nacc1[3] = {vk_acc_tensor(a->qkv, false),
                                           vk_acc_tensor(a->z, true),
                                           vk_acc_tensor(a->norm_w, false)};
        s = vk_seq_dispatch_acc(be, VK_PIPE_DN_NORM, nbi, nacc1, &np, sizeof(np), n_vh32, gy, 1);
        if (s == GEIST_OK && rslots > 0) {
            *a->rows_written = true;
        }
        return s;
    }
    const VkDescriptorBufferInfo bi[8] = {bqkv, bz, bb, ba, bA, bdt, bnw, bs};
    const struct {
        uint32_t seq, n_kh, n_vh, dk, dv, keyd, convd;
        uint32_t qkv_off, z_off, beta_off, alpha_off, a_off, dtb_off, nw_off, s_off;
        float    eps, qscale;
    } push                        = {seq32,
                                     n_kh32,
                                     n_vh32,
                                     dk32,
                                     dv32,
                                     keyd32,
                                     convd32,
                                     oqkv,
                                     oz,
                                     ob,
                                     oa,
                                     oA,
                                     odt,
                                     onw,
                                     os,
                                     a->eps,
                                     1.0f / sqrtf((float) dk)};
    const struct vk_access acc[8] = {vk_acc_tensor(a->qkv, false),
                                     vk_acc_tensor(a->z, true),
                                     vk_acc_tensor(a->beta, false),
                                     vk_acc_tensor(a->alpha, false),
                                     vk_acc_tensor(a->ssm_a, false),
                                     vk_acc_tensor(a->dt_bias, false),
                                     vk_acc_tensor(a->norm_w, false),
                                     vk_acc_tensor(a->delta_state, true)};
    return vk_seq_dispatch_acc(be, VK_PIPE_DN_DELTA, bi, acc, &push, sizeof(push), n_vh32, 1, 1);
}

/* deltanet_mix_states (#26, batched decode): n sessions, one token each, in
 * four dispatches instead of four per session. Row b of qkv/z/beta/alpha is
 * session b's token; conv_states[b] / delta_states[b] are its own states,
 * bound one per slot (dn_conv_b, dn_scan_b). The q/k l2norm and the gated
 * RMSNorm are per row already, so deltanet_norm_f32 takes all n rows. Per
 * session the arithmetic and its order are vk_deltanet_mix's scan path at
 * seq = 1, so the outputs and states are bit-identical to one call per
 * session. UNSUPPORTED (nothing dispatched) where that path or the 14-binding
 * pipelines are missing, or the states do not share one offset. */
[[nodiscard]] static enum geist_status
vk_deltanet_mix_states(struct geist_backend                 *be,
                       size_t                                n,
                       const struct geist_deltanet_mix_args *a,
                       struct geist_tensor *const            conv_states[static n],
                       struct geist_tensor *const            delta_states[static n]) {
    constexpr int MAXS = VK_DN_MAX_STATES;
    if (a == nullptr || a->qkv == nullptr || a->z == nullptr || a->beta == nullptr ||
        a->alpha == nullptr || a->conv_w == nullptr || a->ssm_a == nullptr ||
        a->dt_bias == nullptr || a->norm_w == nullptr || n < 1 || n > MAXS || a->seq != n) {
        return GEIST_E_UNSUPPORTED;
    }
    const struct vk_state *vs   = be->state;
    const size_t           n_kh = a->n_k_heads, n_vh = a->n_v_heads;
    const size_t           dk = a->head_k, dv = a->head_v, K = a->conv_kernel;
    if (vs->pipes[VK_PIPE_DN_CONV_B] == VK_NULL_HANDLE ||
        vs->pipes[VK_PIPE_DN_SCAN_B] == VK_NULL_HANDLE ||
        !vk_deltanet_geometry_ok(n, n_kh, n_vh, dk, dv, K) ||
        dk > VK_DN_SCAN_LANES * VK_DN_SCAN_ROWS || dk % 4u != 0u) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t keyd  = n_kh * dk;
    const size_t vald  = n_vh * dv;
    const size_t convd = 2 * keyd + vald;
    if (convd % 4u != 0u || vk_t_n(a->qkv) != n * convd || vk_t_n(a->z) < n * vald ||
        vk_t_n(a->beta) < n * n_vh || vk_t_n(a->alpha) < n * n_vh ||
        vk_t_n(a->conv_w) != convd * K || vk_t_n(a->ssm_a) != n_vh || vk_t_n(a->dt_bias) != n_vh ||
        vk_t_n(a->norm_w) != dv) {
        return GEIST_E_UNSUPPORTED;
    }
    VkDescriptorBufferInfo bqkv, bz, bb, ba, bw, bA, bdt, bnw, bcs[MAXS], bs[MAXS];
    uint32_t               oqkv, oz, ob, oa, ow, oA, odt, onw, ocs = 0, os = 0;
    if (!vk_tensor_gpu(a->qkv, &bqkv, &oqkv) || !vk_tensor_gpu(a->z, &bz, &oz) ||
        !vk_tensor_gpu(a->beta, &bb, &ob) || !vk_tensor_gpu(a->alpha, &ba, &oa) ||
        !vk_tensor_gpu(a->conv_w, &bw, &ow) || !vk_tensor_gpu(a->ssm_a, &bA, &oA) ||
        !vk_tensor_gpu(a->dt_bias, &bdt, &odt) || !vk_tensor_gpu(a->norm_w, &bnw, &onw) ||
        oqkv % 4u != 0u) {
        return GEIST_E_UNSUPPORTED;
    }
    for (size_t b = 0; b < n; b++) {
        uint32_t oc = 0, o = 0;
        if (conv_states[b] == nullptr || delta_states[b] == nullptr ||
            vk_t_n(conv_states[b]) != (K - 1) * convd ||
            vk_t_n(delta_states[b]) != n_vh * dk * dv ||
            !vk_tensor_gpu(conv_states[b], &bcs[b], &oc) ||
            !vk_tensor_gpu(delta_states[b], &bs[b], &o) || (b > 0 && (oc != ocs || o != os))) {
            return GEIST_E_UNSUPPORTED;
        }
        ocs = oc, os = o;
    }
    /* slots past n repeat the last session's states; gy / gz never reach them */
    for (size_t b = n; b < MAXS; b++) {
        bcs[b] = bcs[n - 1], bs[b] = bs[n - 1];
    }
    uint32_t n32, n_kh32, n_vh32, dk32, dv32, keyd32, convd32, K32;
    if (vk_ckd_u32(n, &n32) || vk_ckd_u32(n_kh, &n_kh32) || vk_ckd_u32(n_vh, &n_vh32) ||
        vk_ckd_u32(dk, &dk32) || vk_ckd_u32(dv, &dv32) || vk_ckd_u32(keyd, &keyd32) ||
        vk_ckd_u32(convd, &convd32) || vk_ckd_u32(K, &K32)) {
        return vk_too_wide(be, "deltanet_mix_states");
    }
    {
        VkDescriptorBufferInfo bi[2 + MAXS]  = {bqkv, bw};
        struct vk_access       acc[2 + MAXS] = {vk_acc_tensor(a->qkv, true),
                                                vk_acc_tensor(a->conv_w, false)};
        for (size_t b = 0; b < MAXS; b++) {
            bi[2 + b]  = bcs[b];
            acc[2 + b] = vk_acc_tensor(conv_states[b < n ? b : n - 1], true);
        }
        const uint32_t          push[5] = {convd32, K32, oqkv, ow, ocs};
        const enum geist_status s       = vk_seq_dispatch_acc(
                be,
                VK_PIPE_DN_CONV_B,
                bi,
                acc,
                push,
                sizeof(push),
                convd32 / VK_DN_CONV_WG + (convd32 % VK_DN_CONV_WG != 0u ? 1u : 0u),
                n32,
                1);
        if (s != GEIST_OK) {
            return s;
        }
    }
    const float                  qsc      = 1.0f / sqrtf((float) dk);
    struct vk_dn_norm_push       np       = {.mode    = 0,
                                             .seq     = n32,
                                             .len     = dk32,
                                             .n_kh    = n_kh32,
                                             .n_vh    = n_vh32,
                                             .keyd    = keyd32,
                                             .convd   = convd32,
                                             .qkv_off = oqkv,
                                             .z_off   = oz,
                                             .nw_off  = onw,
                                             .eps     = a->eps,
                                             .qscale  = qsc};
    const VkDescriptorBufferInfo nbi[3]   = {bqkv, bz, bnw};
    const struct vk_access       nacc0[3] = {vk_acc_tensor(a->qkv, true),
                                             vk_acc_tensor(a->z, false),
                                             vk_acc_tensor(a->norm_w, false)};
    enum geist_status            s        = vk_seq_dispatch_acc(
            be, VK_PIPE_DN_NORM, nbi, nacc0, &np, sizeof(np), 2u * n_kh32, n32, 1);
    if (s != GEIST_OK) {
        return s;
    }
    {
        const struct {
            uint32_t n_kh, n_vh, dk, dv, keyd, convd;
            uint32_t qkv_off, beta_off, alpha_off, a_off, dtb_off, s_off;
        } sp = {n_kh32, n_vh32, dk32, dv32, keyd32, convd32, oqkv, ob, oa, oA, odt, os};
        VkDescriptorBufferInfo sbi[6 + MAXS]  = {bqkv, bb, ba, bA, bdt, bqkv};
        struct vk_access       sacc[6 + MAXS] = {vk_acc_tensor(a->qkv, false),
                                                 vk_acc_tensor(a->beta, false),
                                                 vk_acc_tensor(a->alpha, false),
                                                 vk_acc_tensor(a->ssm_a, false),
                                                 vk_acc_tensor(a->dt_bias, false),
                                                 vk_acc_tensor(a->qkv, true)};
        for (size_t b = 0; b < MAXS; b++) {
            sbi[6 + b]  = bs[b];
            sacc[6 + b] = vk_acc_tensor(delta_states[b < n ? b : n - 1], true);
        }
        const uint32_t cols = VK_DN_SCAN_WG / VK_DN_SCAN_LANES;
        s                   = vk_seq_dispatch_acc(be,
                                                  VK_PIPE_DN_SCAN_B,
                                                  sbi,
                                                  sacc,
                                                  &sp,
                                                  sizeof(sp),
                                                  n_vh32,
                                                  dv32 / cols + (dv32 % cols != 0u ? 1u : 0u),
                                                  n32);
        if (s != GEIST_OK) {
            return s;
        }
    }
    np.mode                         = a->gate_sigmoid ? 2 : 1;
    np.len                          = dv32;
    const struct vk_access nacc1[3] = {vk_acc_tensor(a->qkv, false),
                                       vk_acc_tensor(a->z, true),
                                       vk_acc_tensor(a->norm_w, false)};
    return vk_seq_dispatch_acc(be, VK_PIPE_DN_NORM, nbi, nacc1, &np, sizeof(np), n_vh32, n32, 1);
}

/* ====================================================================== */
/* Descriptor                                                              */
/* ====================================================================== */

static const struct geist_backend_vtbl vk_vtbl =
        GEIST_BACKEND_VTBL(vk_destroy,
                           vk_buffer_create_api,
                           vk_buffer_destroy,
                           vk_buffer_create_aliased,
                           vk_buffer_upload,
                           vk_buffer_download,
                           vk_buffer_map,
                           vk_buffer_unmap,
                           .create             = vk_create,
                           .buffer_create_view = vk_buffer_create_view,
                           .buffer_copy        = vk_buffer_copy,
                           .resolve_weight     = vk_resolve_weight,
                           .fast_host_bytes    = vk_fast_host_bytes);

/* Probe pairing for the fused table below: a yes means the bound entry
 * runs on the GPU and succeeds. Geometry comes from the same predicate the
 * entry checks (vk_ffn_gate_up_geometry_ok, vk_deltanet_geometry_ok); a
 * host-only op answers no. */
static bool vk_fused_supported(struct geist_backend *be, const struct geist_fusion_query *q) {
    if (q == nullptr || be == nullptr || be->state == nullptr) {
        return false;
    }
    struct vk_state *st = be->state;
    switch (q->op) {
    case GEIST_FUSED_ROWS_WEIGHTED_SUM:
    case GEIST_FUSED_ROWS_GATHER:
        return true; /* any m: the ring takes what fits, flushing when full */
    case GEIST_FUSED_LINEAR_GROUPED:
        return q->m == 1 && vk_grouped_weight(st, q->gate_w) != nullptr &&
               (q->up_w == nullptr || vk_grouped_weight(st, q->up_w) != nullptr) &&
               (q->down_w == nullptr || vk_grouped_weight(st, q->down_w) != nullptr);
    case GEIST_FUSED_GELU_TANH_MUL:
        return true;
    case GEIST_FUSED_SILU_MUL:
    case GEIST_FUSED_BITNET_ACT_QUANT:
        return true;
    case GEIST_FUSED_FFN_GATE_UP:
    case GEIST_FUSED_FFN_NORM_GATE_UP: {
        if (q->m != 1 || q->gate_w == nullptr || q->up_w == nullptr ||
            (size_t) q->gate_w->n_in != q->d_model ||
            !vk_ffn_gate_up_geometry_ok(q->op == GEIST_FUSED_FFN_NORM_GATE_UP,
                                        (enum geist_dtype) q->gate_w->dtype,
                                        (enum geist_dtype) q->up_w->dtype,
                                        q->gate_w->n_in,
                                        q->gate_w->n_out,
                                        q->up_w->n_in,
                                        q->up_w->n_out)) {
            return false;
        }
        /* Residency: both weights must be registered GPU buffers. */
        return q->gate_w->raw != nullptr && q->up_w->raw != nullptr &&
               vk_weight_lookup(st, (const uint8_t *) q->gate_w->raw) != nullptr &&
               vk_weight_lookup(st, (const uint8_t *) q->up_w->raw) != nullptr;
    }
    case GEIST_FUSED_RMSNORM_ADD:
        return true;
    case GEIST_FUSED_ARGMAX_F32:
        return true;
    case GEIST_FUSED_DELTANET_MIX:
        return vk_deltanet_geometry_ok(q->m,
                                       q->dn_n_k_heads,
                                       q->dn_n_v_heads,
                                       q->dn_head_k,
                                       q->dn_head_v,
                                       q->dn_conv_kernel);
    case GEIST_FUSED_HADAMARD_ROTATE:
        /* The shader covers block <= VK_HADAMARD_MAX_BLOCK; every other
         * geometry the host transform accepts runs on mapped memory. */
        return geist_hadamard_query_ok(q);
    case GEIST_FUSED_ATTN_QKV_PREP:
        return q->head_dim > 0 && (q->head_dim % 2u) == 0u &&
               q->head_dim <= VK_QKV_PREP_MAX_HEAD_DIM;
    case GEIST_FUSED_PLE_BLOCK:
        /* vk_ple_block is a decode-only (rows == 1) kernel over F32
         * gate/proj matrices. */
        return q->m == 1 && q->gate_w != nullptr && q->up_w != nullptr &&
               q->gate_w->dtype == GEIST_DTYPE_F32 && q->up_w->dtype == GEIST_DTYPE_F32;
    case GEIST_FUSED_EMBEDDING_LOOKUP_SCALED: {
        const struct vk_dtype *ed = vk_dtype_of((enum geist_dtype) q->table_dtype);
        return ed != nullptr && ed->embed_code >= 0;
    }
    case GEIST_FUSED_ATTN_ROPE_APPEND:
        /* vk_attn_rope_append: a head in one workgroup, its pairs by lane */
        return q->head_dim > 0 && q->head_dim % 2u == 0 && q->head_dim <= VK_ATTN_MAX_HEAD_DIM &&
               q->n_q_heads > 0 && q->n_kv_heads > 0;
    case GEIST_FUSED_ATTN_KV_INT8:
    case GEIST_FUSED_ATTN_KV_INT4:
        return vk_kv_q8_geometry_ok(q->head_dim, q->n_q_heads, q->n_kv_heads);
    case GEIST_FUSED_GELU_TANH_MUL_SCALED:
    case GEIST_FUSED_RMSNORM_ADD_NORM:
    case GEIST_FUSED_FFN_GATE_UP_SILU:
        break;
    case GEIST_FUSED_MOE_DEVICE:
        return vk_moe_device_ok(st, q);
    }
    return false;
}

/* ---- Fused-op entry points: a decline is a fallback (#474).            */
/* The arch takes the host path on GEIST_E_UNSUPPORTED; vk_fallback counts */
/* it per site and, under GEIST_VK_STRICT=1, turns it into an error.      */

static enum geist_status
vk_declined(struct geist_backend *be, enum geist_status s, enum vk_fb site) {
    return s == GEIST_E_UNSUPPORTED ? vk_fallback(be->state, site) : s;
}

[[nodiscard]] static enum geist_status vk_fb_linear_t(struct geist_backend      *be,
                                                      const struct geist_tensor *t_x,
                                                      const struct geist_weight *w,
                                                      const struct geist_tensor *t_w,
                                                      size_t                     m,
                                                      struct geist_tensor       *t_y) {
    return vk_declined(be, vk_linear_t(be, t_x, w, t_w, m, t_y), VK_FB_LINEAR_T);
}

[[nodiscard]] static enum geist_status
vk_fb_embedding_lookup_scaled(struct geist_backend      *be,
                              const struct geist_tensor *embed_table,
                              geist_token_t              token_id,
                              float                      scale,
                              struct geist_tensor       *out) {
    return vk_declined(
            be, vk_embedding_lookup_scaled(be, embed_table, token_id, scale, out), VK_FB_EMBED);
}

[[nodiscard]] static enum geist_status
vk_fb_argmax_f32(struct geist_backend *be, const struct geist_tensor *logits, int32_t *out_index) {
    return vk_declined(be, vk_argmax_f32(be, logits, out_index), VK_FB_ARGMAX);
}

[[nodiscard]] static enum geist_status vk_fb_kv_append_f16(struct geist_backend      *be,
                                                           const struct geist_tensor *k_src,
                                                           const struct geist_tensor *v_src,
                                                           size_t                     q_position,
                                                           struct geist_tensor       *k_cache,
                                                           struct geist_tensor       *v_cache) {
    return vk_declined(
            be, vk_kv_append_f16(be, k_src, v_src, q_position, k_cache, v_cache), VK_FB_KV_APPEND);
}

[[nodiscard]] static enum geist_status vk_fb_attn_qgate_split(struct geist_backend      *be,
                                                              const struct geist_tensor *joint,
                                                              size_t                     heads,
                                                              size_t                     head_dim,
                                                              struct geist_tensor       *q,
                                                              struct geist_tensor       *gate) {
    return vk_declined(be, vk_attn_qgate_split(be, joint, heads, head_dim, q, gate), VK_FB_QGATE);
}

static const struct geist_backend_primitives vk_prims =
        GEIST_BACKEND_PRIMS(vk_rmsnorm,
                            vk_add,
                            vk_mul,
                            vk_gelu_tanh,
                            vk_silu,
                            vk_rope_apply,
                            vk_attention,
                            .relu_squared = vk_relu_squared,
                            .scale_f32    = vk_scale_f32,
                            .add_bias     = vk_add_bias,
                            .layernorm    = vk_layernorm);

static const struct geist_backend_fused vk_fused = {
        .supported     = vk_fused_supported,
        .gelu_tanh_mul = vk_gelu_tanh_mul,
        /* Batched-submit paths: one flush per token (argmax). */
        .linear_t                = vk_fb_linear_t,
        .linear_t_grouped        = vk_linear_t_grouped,
        .submit                  = vk_submit,
        .rows_weighted_sum       = vk_rows_weighted_sum,
        .rows_gather             = vk_rows_gather,
        .moe_route               = vk_moe_route,
        .linear_t_ids            = vk_linear_t_ids,
        .moe_ffn_ids             = vk_moe_ffn_ids,
        .moe_weighted_sum        = vk_moe_weighted_sum,
        .glu                     = vk_glu,
        .linear_t_sel            = vk_linear_t_sel,
        .submit_mark             = vk_submit_mark,
        .map_marked              = vk_map_marked,
        .rmsnorm_add             = vk_rmsnorm_add,
        .embedding_lookup_scaled = vk_fb_embedding_lookup_scaled,
        .argmax_f32              = vk_fb_argmax_f32,
        .ffn_gate_up             = vk_ffn_gate_up,
        .ffn_norm_gate_up        = vk_ffn_norm_gate_up,
        .ple_block               = vk_ple_block,
        .attn_qkv_prep           = vk_attn_qkv_prep,
        .attn_rope_append        = vk_attn_rope_append,
        .kv_append_f16           = vk_fb_kv_append_f16,
        .kv_append_q8            = vk_kv_append_q8,
        .attention_kv_int8       = vk_attention_kv_q8,
        .attention_kv_int4       = vk_attention_kv_q8,
        .deltanet_mix            = vk_deltanet_mix,
        .deltanet_mix_states     = vk_deltanet_mix_states,
        .stage_reserve           = vk_stage_reserve_slots,
        .stage_weights           = vk_stage_weights,
        .attn_qgate_split        = vk_fb_attn_qgate_split,
        .sigmoid_mul             = vk_sigmoid_mul,
        .grouped_rmsnorm         = vk_grouped_rmsnorm,
        .hc_collapse             = vk_hc_collapse,
        .hc_scatter              = vk_hc_scatter,
        .silu_mul                = vk_silu_mul,
        .bitnet_act_quant        = vk_bitnet_act_quant,
        .hadamard_rotate         = vk_hadamard_rotate,
        .attention_sinks         = vk_attention_sinks,
};

const struct geist_backend_descriptor geist_backend_vulkan = GEIST_BACKEND_DESCRIPTOR(
        "vulkan",
        vk_vtbl,
        vk_prims,
        .memory_info = vk_memory_info,
        .fused       = &vk_fused,
        .caps        = {.kv_f16_attention           = true,
                        .kv_f16_by_default          = true,
                        .batched_submit             = true,
                        .weights_need_backend_arena = true,
                        .weights_device_copy        = true,
                        /* deepseek2's latent attention (#504): rmsnorm and
                         * scale_f32 on row views, linear_t_ids per head,
                         * attention at 192 and 576 */
                 .mla_device = true,
                 .max_m      = VK_MAX_M,
                 /* the DeltaNet mixer is sequential over tokens: its cost does not
                  * grow with the chunk, so GEIST_M_MAX above 64 is not capped for
                  * qwen35 hybrids. The default chunk stays 64: 128 makes the
                  * scratch pool spill out of a 256 MB BAR heap (#488) */
                 /* 128 where the scratch pool fits the BAR window (the PQ2_0
                  * tensor-core tile is 128 tokens wide); the arch lowers it to
                  * 64 when it does not (vtbl->fast_host_bytes) */
                 .preferred_m_max   = 128,
                 .dn_subchunk       = true,
                 .preferred_kv_mode = GEIST_KV_FP32});
