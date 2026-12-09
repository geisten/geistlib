/*
 * src/backends/metal/ops.c — op implementations, encode helpers, probe, and the descriptor.
 */
#include <geist_util.h>
#include "metal_internal.h"
#include "backend_tables.h"

#include "checked.h"
#include "hadamard.h"

/* Submission of one op. Inside a command sequence this thread owns, the op
 * encodes into the sequence's encoder and leaves the submit to the
 * sequence; otherwise it runs on its own command buffer, committed and
 * waited for before the op returns. The caller holds
 * metal_standalone_pool for the standalone buffer's autoreleased objects;
 * inside the sequence that takes neither a pool nor a lock.
 * `what` names the op in the backend error; nullptr sets none.
 * metal_op_begin/_end are always inlined, so the sequenced path is one
 * owner check and the encode; the standalone path waits for the GPU anyway. */

/* A standalone command buffer (*out_cmd) and its compute encoder; nullptr
 * when either fails. */
static inline struct metal_encoder_h *metal_standalone_begin(struct geist_backend   *be,
                                                             const char             *what,
                                                             struct metal_cmdbuf_h **out_cmd) {
    struct metal_state     *st  = be->state;
    struct metal_cmdbuf_h  *cmd = metal_msg_send_id0(st, st->command_queue, "commandBuffer");
    struct metal_encoder_h *enc =
            cmd != nullptr ? metal_msg_send_id0(st, cmd, "computeCommandEncoder") : nullptr;
    *out_cmd = cmd;
    if (enc == nullptr && what != nullptr) {
        geist_backend_set_error(be,
                                GEIST_E_BACKEND,
                                cmd == nullptr ? "metal %s: command buffer failed"
                                               : "metal %s: encoder failed",
                                what);
    }
    return enc;
}

/* Ends, commits and waits for a standalone command buffer. */
[[nodiscard]] static inline enum geist_status metal_standalone_end(struct geist_backend   *be,
                                                                   struct metal_cmdbuf_h  *cmd,
                                                                   struct metal_encoder_h *enc,
                                                                   const char             *what) {
    struct metal_state *st = be->state;
    metal_msg_send_void0(st, enc, "endEncoding");
    metal_msg_send_void0(st, cmd, "commit");
    metal_msg_send_void0(st, cmd, "waitUntilCompleted");
    void *err = metal_msg_send_id0(st, cmd, "error");
    if (err == nullptr) {
        return GEIST_OK;
    }
    if (what != nullptr) {
        const char *msg = metal_nserror_message(st, err);
        geist_backend_set_error(be,
                                GEIST_E_BACKEND,
                                "metal %s: command failed%s%s",
                                what,
                                msg != nullptr ? ": " : "",
                                msg != nullptr ? msg : "");
    }
    return GEIST_E_BACKEND;
}

/* The op's encoder: the sequence's (*out_cmd = nullptr) or a standalone
 * one; nullptr when there is none. */
[[gnu::always_inline]] static inline struct metal_encoder_h *
metal_op_begin(struct geist_backend *be, const char *what, struct metal_cmdbuf_h **out_cmd) {
    struct metal_state *st = be->state;
    if (!metal_seq_mine(st)) {
        return metal_standalone_begin(be, what, out_cmd);
    }
    *out_cmd = nullptr;
    if (st->sequence_compute_encoder == nullptr) {
        if (what != nullptr) {
            geist_backend_set_error(
                    be, GEIST_E_BACKEND, "metal %s: command sequence has no encoder", what);
        }
        return nullptr;
    }
    return metal_sequence_encoder(st);
}

/* Finishes metal_op_begin: the sequence now has work, or the standalone
 * buffer runs. */
[[nodiscard, gnu::always_inline]] static inline enum geist_status
metal_op_end(struct geist_backend   *be,
             struct metal_cmdbuf_h  *cmd,
             struct metal_encoder_h *enc,
             const char             *what) {
    if (cmd == nullptr) {
        ((struct metal_state *) be->state)->sequence_has_work = true;
        return GEIST_OK;
    }
    return metal_standalone_end(be, cmd, enc, what);
}

/* Below this many rows a quantized linear reads the weights once per row
 * through the matvec kernel instead of one pass of a tiled GEMM: a bounded
 * GEMM tile costs about as much as ten matvec rows (#578). */
constexpr unsigned METAL_MATVEC_MAX_ROWS = 9u;

/* Whether a one-row Q4_K matvec takes matvec_q4k_h (#196): K a multiple
 * of 512 but not of 1024, where the n4 kernel leaves half its block groups
 * idle on the last stride, and enough rows to fill the GPU at 8 rows per
 * threadgroup (at 256 rows the n4 kernel's 64 threadgroups won). */
static bool
metal_q4k_half_rows(const struct metal_pipeline_h *pipeline, uint32_t n_in, uint32_t n_out) {
    const uint32_t nb = n_in / (uint32_t) Q4_K_BLOCK_ELEMS;
    return pipeline != nullptr && nb % 4u == 2u && n_out >= 1024u;
}

/* GEIST_METAL_MV_M8=0: 2..8-row Q4_K/Q6_K linears (#316) and 2..7-row
 * Q4_0/Q4_1/Q8_0/Q5_K ones (#401) go one n4 matvec per row (the A/B
 * control). */
static bool metal_mv_m8_env(void) {
    static int on = -1;
    if (on < 0)
        on = geist_env_flag("GEIST_METAL_MV_M8", true);
    return on != 0;
}

/* matvec_q4k_m8 / matvec_q6k_m8 (#316): the n4 matvec's grid (64 threads,
 * 4 outputs per threadgroup), every activation row in one dispatch. */
static void metal_encode_mv_m8(struct metal_state            *st,
                               struct metal_encoder_h        *enc,
                               struct metal_pipeline_h       *pipeline,
                               const struct geist_tensor     *x,
                               const struct geist_tensor     *w,
                               const struct geist_tensor     *y,
                               const struct metal_q4k_params *params) {
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    metal_msg_send_dispatch(st,
                            enc,
                            (struct metal_size) {(params->n_out + 3u) / 4u, 1, 1},
                            (struct metal_size) {METAL_Q4K_N4_THREADS, 1, 1});
}

/* The tensor-API GEMM (#314, #590, metal_mm_tc_*) on pipe: 64 outputs x
 * metal_mm_tc_rows rows per threadgroup; the kernel bounds every edge, so
 * any rows >= 2 shape. The grid is (row tiles, output tiles). With the
 * fragment kernels a call of at most two row tiles (a prefill pass of 256
 * rows is two) is laid out (output tiles, row tiles) instead, which they
 * tell by the grid's width not being the row tiles: on the M6 that order
 * takes 3.5 % less time per GEMM at two row tiles and 60 % more at four
 * (benchmark/results/METAL_PREFILL_GEMM_M6_2026-11-24.md). */
static void metal_encode_mm_tc(struct metal_state            *st,
                               struct metal_encoder_h        *enc,
                               struct metal_pipeline_h       *pipe,
                               const struct geist_tensor     *x,
                               const struct geist_tensor     *w,
                               const struct geist_tensor     *y,
                               const struct metal_q4k_params *params) {
    metal_msg_send_set_pipeline(st, enc, pipe);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    metal_msg_send_set_threadgroup_memory(st, enc, metal_mm_tc_shmem(st->tensor_coop), 0u);
    const uint32_t          tile   = metal_mm_tc_rows(st->tensor_coop);
    const uint32_t          g_rows = (params->rows + tile - 1u) / tile;
    const uint32_t          g_outs = (params->n_out + 63u) / 64u;
    const bool              outs_x = !st->tensor_coop && g_rows <= 2u && g_rows != g_outs;
    const struct metal_size groups = {
            .width = outs_x ? g_outs : g_rows, .height = outs_x ? g_rows : g_outs, .depth = 1};
    const struct metal_size threads = {
            .width = metal_mm_tc_threads(st->tensor_coop), .height = 1u, .depth = 1u};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_MM_TC, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_q4k_linear(struct metal_state            *st,
                                    struct metal_encoder_h        *enc,
                                    const struct geist_tensor     *x,
                                    const struct geist_tensor     *w,
                                    const struct geist_tensor     *y,
                                    const struct metal_q4k_params *params,
                                    bool                           m_tile8) {
    /* A few rows (a ragged tail, a short appended turn) go row by row
     * through the matvec kernel: the m8 tile kernel costs as much as a full
     * 64-row GEMM for any row count (#578). */
    if (m_tile8 && params->rows <= METAL_MATVEC_MAX_ROWS && params->n_out >= 4u) {
        /* #316: 2..8 rows in one pass over the weights, bit-identical to
         * the n4 matvec per row; the K%1024 == 512 shapes (matvec_q4k_h)
         * keep going row by row. */
        if (params->rows >= 2u && params->rows <= 8u && metal_mv_m8_env() &&
            st->q4k_m8_pipeline != nullptr &&
            !metal_q4k_half_rows(st->q4k_h_pipeline, params->n_in, params->n_out)) {
            metal_encode_mv_m8(st, enc, st->q4k_m8_pipeline, x, w, y, params);
            metal_profile_add_dispatch(st,
                                       METAL_PROFILE_DISPATCH_Q4K_LINEAR_N4,
                                       (struct metal_size) {(params->n_out + 3u) / 4u, 1, 1});
            return;
        }
        for (uint32_t r = 0; r < params->rows; r++) {
            struct metal_q4k_params one = *params;
            one.rows                    = 1u;
            one.x_offset += r * params->x_row_stride;
            one.y_offset += r * params->y_row_stride;
            metal_encode_q4k_linear(st, enc, x, w, y, &one, false);
        }
        return;
    }
    if (m_tile8 && params->rows >= 8u && st->q4k_mm_tc_pipeline != nullptr) {
        metal_encode_mm_tc(st, enc, st->q4k_mm_tc_pipeline, x, w, y, params);
        return;
    }
    const bool m_tile16 = m_tile8 && params->rows >= METAL_Q4K_M16_TILE;
    /* The bounded kernel clamps its row and column indices and copies a
     * partial tile out through threadgroup memory, so any rows >= 8 shape
     * takes it, as the other formats' GEMMs do (#578). The partial-tile
     * epilogue stores float4s, so y rows must start 16-byte aligned. */
    /* The fast kernel covers a ragged last row tile itself (#35): it
     * clamps its activation row and writes a partial tile through
     * threadgroup memory, so only n_out has to fill whole 64-wide tiles. */
    const bool full_tiles = (params->rows % 32u) == 0u && (params->n_out % 64u) == 0u;
    const bool fast_tiles = (params->n_out % 64u) == 0u;
    const bool m_tile_sg =
            m_tile8 && st->q4k_mm_sg_pipeline != nullptr && params->rows >= 8u &&
            params->n_out >= 64u &&
            (full_tiles || ((params->y_offset % 4u) == 0u && (params->y_row_stride % 4u) == 0u));
    /* interior fast variant: no bounds checks, vectorized activation
     * staging (needs full tiles, n_in%32 and 8-float-aligned x rows). */
    const bool m_tile_sg_fast = m_tile_sg && fast_tiles && st->q4k_mm_sg_fast_pipeline != nullptr &&
                                (params->n_in % 32u) == 0u && (params->x_offset % 8u) == 0u &&
                                (params->x_row_stride % 8u) == 0u;
    const bool m_tile8_active = m_tile8 && !m_tile16;
    const bool n_tile4        = !m_tile8 && params->rows == 1u;
    const bool n_half =
            n_tile4 && metal_q4k_half_rows(st->q4k_h_pipeline, params->n_in, params->n_out);
    metal_msg_send_set_pipeline(st,
                                enc,
                                m_tile_sg_fast   ? st->q4k_mm_sg_fast_pipeline
                                : m_tile_sg      ? st->q4k_mm_sg_pipeline
                                : m_tile16       ? st->q4k_matmul_m16_pipeline
                                : m_tile8_active ? st->q4k_matmul_m8_pipeline
                                : n_half         ? st->q4k_h_pipeline
                                                 : st->q4k_n4_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    if (m_tile_sg) {
        metal_msg_send_set_threadgroup_memory(
                st, enc, m_tile_sg_fast && (params->rows % 32u) == 0u ? 6144u : 8192u, 0u);
    }

    const struct metal_size groups = {
            .width  = n_half      ? (params->n_out + 7u) / 8u
                      : n_tile4   ? (params->n_out + 3u) / 4u
                      : m_tile_sg ? (params->rows + 31u) / 32u
                                  : params->n_out,
            .height = m_tile_sg  ? (params->n_out + 63u) / 64u
                      : m_tile16 ? (params->rows + METAL_Q4K_M16_TILE - 1u) / METAL_Q4K_M16_TILE
                      : m_tile8_active ? (params->rows + METAL_Q4K_M_TILE - 1u) / METAL_Q4K_M_TILE
                                       : params->rows,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = m_tile_sg ? 32u
                      : n_tile4 ? METAL_Q4K_N4_THREADS
                                : METAL_Q4K_THREADS_PER_ROW,
            .height = m_tile_sg ? 4u : 1u,
            .depth  = 1,
    };
    const enum metal_profile_stage profile_stage =
            n_tile4 ? METAL_PROFILE_DISPATCH_Q4K_LINEAR_N4 : METAL_PROFILE_DISPATCH_Q4K_LINEAR_BASE;
    metal_profile_add_dispatch(st, profile_stage, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

/* matmul_q6k_mm_sg_fast, the Q4_K fast kernel's structure (32-wide K
 * steps, every thread dequantizes) on Q6_K blocks (#17), for any row count:
 * a ragged last row tile is clamped and copied out through threadgroup
 * memory (#35). matmul_q6k_sg_fast steps K by 8 with a quarter of the
 * threads dequantizing. GEIST_METAL_Q6K_MM_FAST=0 keeps the old kernels.
 * False when the shape does not fit; nothing is encoded then. */
static bool metal_encode_q6k_mm32(struct metal_state            *st,
                                  struct metal_encoder_h        *enc,
                                  const struct geist_tensor     *x,
                                  const struct geist_tensor     *w,
                                  const struct geist_tensor     *y,
                                  const struct metal_q4k_params *params) {
    static int mm_fast_env = -1;
    if (mm_fast_env < 0) {
        mm_fast_env = geist_env_flag("GEIST_METAL_Q6K_MM_FAST", true);
    }
    if (!mm_fast_env || st->q6k_mm32_pipeline == nullptr || (params->n_out % 64u) != 0u ||
        (params->n_in % 32u) != 0u || (params->x_offset % 8u) != 0u ||
        (params->x_row_stride % 8u) != 0u) {
        return false;
    }
    metal_msg_send_set_pipeline(st, enc, st->q6k_mm32_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    metal_msg_send_set_threadgroup_memory(st, enc, (params->rows % 32u) == 0u ? 6144u : 8192u, 0u);
    const struct metal_size groups = {
            .width = (params->rows + 31u) / 32u, .height = params->n_out / 64u, .depth = 1};
    const struct metal_size threads = {.width = 32u, .height = 4u, .depth = 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_Q6K_LINEAR_BASE, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    return true;
}

static void metal_encode_q6k_linear(struct metal_state            *st,
                                    struct metal_encoder_h        *enc,
                                    const struct geist_tensor     *x,
                                    const struct geist_tensor     *w,
                                    const struct geist_tensor     *y,
                                    const struct metal_q4k_params *params,
                                    bool                           m_tile8) {
    if (m_tile8 && params->rows > METAL_MATVEC_MAX_ROWS && st->q6k_mm_tc_pipeline != nullptr) {
        metal_encode_mm_tc(st, enc, st->q6k_mm_tc_pipeline, x, w, y, params);
        return;
    }
    if (m_tile8 && params->rows > METAL_MATVEC_MAX_ROWS &&
        metal_encode_q6k_mm32(st, enc, x, w, y, params)) {
        return;
    }
    /* As for Q4_K, whole 64-row tiles take the fast kernel and only a
     * ragged tail the bounded one (#578). */
    if (m_tile8 && params->rows > 64u && (params->rows % 64u) != 0u) {
        struct metal_q4k_params head = *params;
        struct metal_q4k_params tail = *params;
        head.rows                    = params->rows & ~63u;
        tail.rows                    = params->rows - head.rows;
        tail.x_offset += head.rows * params->x_row_stride;
        tail.y_offset += head.rows * params->y_row_stride;
        metal_encode_q6k_linear(st, enc, x, w, y, &head, true);
        metal_encode_q6k_linear(st, enc, x, w, y, &tail, true);
        return;
    }
    if (m_tile8 && params->rows > 1u && params->rows <= METAL_MATVEC_MAX_ROWS &&
        params->n_out >= 4u) {
        if (params->rows <= 8u && metal_mv_m8_env() && st->q6k_m8_pipeline != nullptr) {
            metal_encode_mv_m8(st, enc, st->q6k_m8_pipeline, x, w, y, params); /* #316 */
            metal_profile_add_dispatch(st,
                                       METAL_PROFILE_DISPATCH_Q6K_LINEAR_N4,
                                       (struct metal_size) {(params->n_out + 3u) / 4u, 1, 1});
            return;
        }
        for (uint32_t r = 0; r < params->rows; r++) {
            struct metal_q4k_params one = *params;
            one.rows                    = 1u;
            one.x_offset += r * params->x_row_stride;
            one.y_offset += r * params->y_row_stride;
            metal_encode_q6k_linear(st, enc, x, w, y, &one, false);
        }
        return;
    }
    /* rows==1 always takes the matvec kernel — the 64-row GEMM tile is a
     * waste for a single row, and n4 (llama mul_mv structure) wins at any
     * n_out that fills at least one threadgroup. */
    const bool single_row = params->rows == 1u;
    const bool n_tile4    = single_row && params->n_out >= 4u;
    const bool m_tile_sg  = m_tile8 && !n_tile4 && st->q6k_matmul_sg_pipeline != nullptr;
    /* interior fast variant: no bounds checks, vectorized activation
     * staging, direct simdgroup_store output. */
    const bool m_tile_sg_fast = m_tile_sg && st->q6k_matmul_sg_fast_pipeline != nullptr &&
                                (params->rows % 64u) == 0u && (params->n_out % 32u) == 0u &&
                                (params->x_offset % 8u) == 0u && (params->x_row_stride % 8u) == 0u;
    metal_msg_send_set_pipeline(st,
                                enc,
                                m_tile_sg_fast ? st->q6k_matmul_sg_fast_pipeline
                                : m_tile_sg    ? st->q6k_matmul_sg_pipeline
                                : n_tile4      ? st->q6k_n4_pipeline
                                               : st->q6k_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);

    /* The q6k sg kernels are 128-thread / 4-simdgroup with a 32-output x
     * 64-batch-row tile (b0=tg.y*64, o0=tg.x*32). */
    const struct metal_size groups = {
            .width  = m_tile_sg ? (params->n_out + 31u) / 32u
                      : n_tile4 ? (params->n_out + 3u) / 4u
                                : params->n_out,
            .height = m_tile_sg ? (params->rows + 63u) / 64u : params->rows,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = m_tile_sg ? 32u
                      : n_tile4 ? METAL_Q4K_N4_THREADS
                                : METAL_Q4K_THREADS_PER_ROW,
            .height = m_tile_sg ? 4u : 1,
            .depth  = 1,
    };
    const enum metal_profile_stage profile_stage =
            n_tile4 ? METAL_PROFILE_DISPATCH_Q6K_LINEAR_N4 : METAL_PROFILE_DISPATCH_Q6K_LINEAR_BASE;
    metal_profile_add_dispatch(st, profile_stage, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

/* The pipelines and grid geometry for one quant dtype; a new format is
 * one case here. */
struct metal_quant_pipes {
    struct metal_pipeline_h *n4;        /* decode GEMV (rows == 1) */
    struct metal_pipeline_h *mm;        /* bounded 64x32 simdgroup GEMM */
    struct metal_pipeline_h *mm_fast;   /* interior variant, nullable */
    struct metal_pipeline_h *tc;        /* tensor-API GEMM (#314), null unless tensor_mm */
    struct metal_pipeline_h *base;      /* naive single-row kernel, nullable */
    struct metal_pipeline_h *m8;        /* naive 8-row kernel, nullable */
    struct metal_pipeline_h *r2;        /* 2-row matvec (#401), nullable */
    struct metal_pipeline_h *r3;        /* 3-row matvec (#401), nullable */
    uint32_t                 n4_tile;   /* output rows one n4 threadgroup covers */
    bool                     gemm_only; /* no naive kernels: n4 for rows==1, GEMM above */
    bool                     mm_fast64; /* mm_fast tiles 64 activation rows, not 32 */
};

static struct metal_quant_pipes
metal_quant_pipes_for(const struct metal_state *st, enum geist_dtype dtype, uint32_t n_out) {
    switch (dtype) {
    case GEIST_DTYPE_PQ2_0: {
        /* 8 rows per simdgroup halve the activation traffic (a thread
         * reads 128 bytes of x per iteration against R*8 bytes of
         * weights) but halve the threadgroup count too, so it pays only
         * from tuning.pq2_n8_min_n_out output rows up (on 27B shapes: the
         * FFN and lm_head GEMVs gain, the 1024-row attn kv ones lose). */
        const bool n8 = n_out >= st->tuning.pq2_n8_min_n_out && st->pq2_n8_pipeline != nullptr;
        return (struct metal_quant_pipes) {.tc = st->pq2_mm_tc_pipeline,
                                           .n4 = n8 ? st->pq2_n8_pipeline : st->pq2_n4_pipeline,
                                           .mm = st->pq2_mm_pipeline,
                                           .mm_fast   = st->pq2_mm_fast_pipeline,
                                           .n4_tile   = n8 ? 16u : 8u,
                                           .gemm_only = true,
                                           .mm_fast64 = true};
    }
    case GEIST_DTYPE_Q4_0:
        return (struct metal_quant_pipes) {.tc      = st->q40_mm_tc_pipeline,
                                           .n4      = st->q40_n4_pipeline,
                                           .mm      = st->q40_mm_pipeline,
                                           .mm_fast = st->q40_mm_fast_pipeline,
                                           .base    = st->q40_pipeline,
                                           .m8      = st->q40_m8_pipeline,
                                           .r2      = st->q40_r2_pipeline,
                                           .r3      = st->q40_r3_pipeline,
                                           .n4_tile = 8u};
    case GEIST_DTYPE_Q8_0:
        return (struct metal_quant_pipes) {.tc      = st->q80_mm_tc_pipeline,
                                           .n4      = st->q80_n4_pipeline,
                                           .mm      = st->q80_mm_pipeline,
                                           .mm_fast = st->q80_mm_fast_pipeline,
                                           .base    = st->q80_pipeline,
                                           .m8      = st->q80_m8_pipeline,
                                           .r2      = st->q80_r2_pipeline,
                                           .r3      = st->q80_r3_pipeline,
                                           .n4_tile = 8u};
    case GEIST_DTYPE_Q4_1:
        return (struct metal_quant_pipes) {.tc      = st->q41_mm_tc_pipeline,
                                           .n4      = st->q41_n4_pipeline,
                                           .mm      = st->q41_mm_pipeline,
                                           .mm_fast = st->q41_mm_fast_pipeline,
                                           .base    = st->q41_pipeline,
                                           .m8      = st->q41_m8_pipeline,
                                           .r2      = st->q41_r2_pipeline,
                                           .r3      = st->q41_r3_pipeline,
                                           .n4_tile = 4u};
    case GEIST_DTYPE_IQ4_NL:
        return (struct metal_quant_pipes) {.tc        = st->iq4nl_mm_tc_pipeline,
                                           .n4        = st->iq4nl_n4_pipeline,
                                           .mm        = st->iq4nl_mm_pipeline,
                                           .n4_tile   = 8u,
                                           .gemm_only = true};
    case GEIST_DTYPE_Q5_0:
        /* #376: no tensor-API variant; the simdgroup GEMM serves M5/M6. */
        return (struct metal_quant_pipes) {.n4        = st->q50_n4_pipeline,
                                           .mm        = st->q50_mm_pipeline,
                                           .n4_tile   = 8u,
                                           .gemm_only = true};
    case GEIST_DTYPE_MXFP4:
        /* No tensor-API variant yet: the simdgroup GEMM serves M5/M6 too. */
        return (struct metal_quant_pipes) {.n4        = st->mx4_n4_pipeline,
                                           .mm        = st->mx4_mm_pipeline,
                                           .n4_tile   = 8u,
                                           .gemm_only = true};
    case GEIST_DTYPE_IQ4_XS:
        return (struct metal_quant_pipes) {.tc        = st->iq4xs_mm_tc_pipeline,
                                           .n4        = st->iq4xs_n4_pipeline,
                                           .mm        = st->iq4xs_mm_pipeline,
                                           .mm_fast   = st->iq4xs_mm_fast_pipeline,
                                           .n4_tile   = 4u,
                                           .gemm_only = true};
    case GEIST_DTYPE_Q3_K:
        return (struct metal_quant_pipes) {.tc        = st->q3k_mm_tc_pipeline,
                                           .n4        = st->q3k_n4_pipeline,
                                           .mm        = st->q3k_mm_pipeline,
                                           .n4_tile   = 4u,
                                           .gemm_only = true};
    case GEIST_DTYPE_I2_S:
        return (struct metal_quant_pipes) {.n4        = st->i2s_n4_pipeline,
                                           .mm        = st->i2s_mm_pipeline,
                                           .n4_tile   = 4u,
                                           .gemm_only = true};
    case GEIST_DTYPE_TQ2_0:
        return (struct metal_quant_pipes) {.n4        = st->tq2_n4_pipeline,
                                           .mm        = st->tq2_mm_pipeline,
                                           .n4_tile   = 4u,
                                           .gemm_only = true};
    case GEIST_DTYPE_IQ3_S:
        return (struct metal_quant_pipes) {.tc        = st->iq3s_mm_tc_pipeline,
                                           .n4        = st->iq3s_n4_pipeline,
                                           .mm        = st->iq3s_mm_pipeline,
                                           .n4_tile   = 4u,
                                           .gemm_only = true};
    case GEIST_DTYPE_F32:
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_K:
    case GEIST_DTYPE_Q5_K:
    case GEIST_DTYPE_Q6_K:
    case GEIST_DTYPE_IQ2_S:
    case GEIST_DTYPE_TQ1_0:
    case GEIST_DTYPE_BINARY:
    case GEIST_DTYPE_TERNARY:
    case GEIST_DTYPE_CUSTOM:
    case GEIST_DTYPE_COUNT:
        break;
    }
    /* Q5_K */
    return (struct metal_quant_pipes) {.tc      = st->q5k_mm_tc_pipeline,
                                       .n4      = st->q5k_n4_pipeline,
                                       .mm      = st->q5k_mm_pipeline,
                                       .mm_fast = st->q5k_mm_fast_pipeline,
                                       .base    = st->q5k_pipeline,
                                       .m8      = st->q5k_m8_pipeline,
                                       .r2      = st->q5k_r2_pipeline,
                                       .r3      = st->q5k_r3_pipeline,
                                       .n4_tile = 4u};
}

/* The fast PQ2_0 GEMM reads x as f16 (metal_qsg_mm_pq2_fast_source, #103)
 * from this grow-only private scratch of rows x n_in halves. It grows to the
 * widest call it sees -- on Bonsai 2 27B 320 x 17408 halves (11 MB) once the
 * first ffn_down has run -- so later chunks do not reallocate it (AGENT.md
 * §3); the old buffer stays alive while a command buffer still holds it. If
 * it cannot grow, the bounded GEMM takes the call (metal_pq2_xh_ready).
 * Serial-encoder ordering makes the reuse across GEMMs safe. */
/* Grow-only scratch: afterwards *buf holds at least n_bytes, or is nullptr
 * when it could not grow (status). A smaller buffer is released first. */
[[nodiscard]] static enum geist_status metal_scratch_reserve(struct geist_backend *be,
                                                             size_t                n_bytes,
                                                             unsigned int          memory_flags,
                                                             bool                  host_visible,
                                                             struct geist_buffer **buf) {
    if (*buf != nullptr ? (*buf)->bytes >= n_bytes : n_bytes == 0u) {
        return GEIST_OK;
    }
    metal_buffer_destroy_internal(be, *buf);
    *buf = nullptr;
    return metal_new_buffer(be, n_bytes, GEIST_BUFFER_SCRATCH, memory_flags, host_visible, buf);
}

/* Bytes a grow-only scratch holds; 0 when absent. */
static size_t metal_scratch_bytes(const struct geist_buffer *buf) {
    return buf != nullptr ? buf->bytes : 0u;
}

static void metal_pq2_xh_reserve(struct geist_backend *be, size_t rows, size_t n_in) {
    struct metal_state *st = be->state;
    size_t              cap;
    if (!ckd_mul(&cap, rows, n_in) && !ckd_mul(&cap, cap, sizeof(uint16_t))) {
        (void) metal_scratch_reserve(be, cap, 0, false, &st->pq2_xh_buffer);
    }
}

static bool metal_pq2_xh_ready(const struct metal_state      *st,
                               const struct metal_q4k_params *params) {
    return st->cvt_f16_pipeline != nullptr && st->pq2_xh_buffer != nullptr &&
           (size_t) params->rows * params->n_in * sizeof(uint16_t) <=
                   metal_scratch_bytes(st->pq2_xh_buffer);
}

static bool metal_pq2_m8_fits(const struct metal_state *st, const struct metal_q4k_params *params) {
    return params->rows >= 2u && params->rows <= 8u && st->pq2_m8_pipeline != nullptr &&
           st->cvt_kmaj_pipeline != nullptr && st->pq2_xh_buffer != nullptr &&
           (size_t) 8u * params->n_in * sizeof(uint16_t) <=
                   metal_scratch_bytes(st->pq2_xh_buffer) &&
           (params->n_in % 128u) == 0u && (params->x_offset % 4u) == 0u &&
           (params->x_row_stride % 4u) == 0u;
}

/* x (rows x n_in f32 at x_offset, x_row_stride) -> pq2_xh_buffer as a dense
 * rows x n_in f16 copy. The fast path's alignment (n_in % 32, offset and
 * stride % 8) makes every float4 whole. */
static void metal_encode_pq2_x_f16(struct metal_state            *st,
                                   struct metal_encoder_h        *enc,
                                   const struct geist_tensor     *x,
                                   const struct metal_q4k_params *params) {
    const struct {
        uint32_t n4, xo4, xs4;
    } cp = {params->n_in / 4u, params->x_offset / 4u, params->x_row_stride / 4u};
    metal_msg_send_set_pipeline(st, enc, st->cvt_f16_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, st->pq2_xh_buffer->buffer, st->pq2_xh_buffer->base_off, 1);
    metal_msg_send_set_bytes(st, enc, &cp, sizeof cp, 2);
    const struct metal_size groups  = {(cp.n4 + 255u) / 256u, params->rows, 1};
    const struct metal_size threads = {256u, 1u, 1u};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_PQ2_X_F16, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_generic_quant(struct metal_state            *st,
                                       struct metal_encoder_h        *enc,
                                       const struct geist_tensor     *x,
                                       const struct geist_tensor     *w,
                                       const struct geist_tensor     *y,
                                       const struct metal_q4k_params *params,
                                       enum geist_dtype               dtype) {
    /* PQ2_0 at 2..8 rows (speculative verify, #105): matmul_pq2_m8 reads
     * 8 f16 rows of x, so the scratch holds 8 (metal_pq2_m8_fits). */
    if (dtype == GEIST_DTYPE_PQ2_0 && metal_pq2_m8_fits(st, params)) {
        struct metal_q4k_params xh = *params;
        const struct {
            uint32_t n, xo, xs, rows;
        } kp = {params->n_in, params->x_offset, params->x_row_stride, params->rows};
        metal_msg_send_set_pipeline(st, enc, st->cvt_kmaj_pipeline);
        metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
        metal_msg_send_set_buffer(
                st, enc, st->pq2_xh_buffer->buffer, st->pq2_xh_buffer->base_off, 1);
        metal_msg_send_set_bytes(st, enc, &kp, sizeof kp, 2);
        const struct metal_size cg = {(params->n_in + 255u) / 256u, 1u, 1u};
        const struct metal_size ct = {256u, 1u, 1u};
        metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_PQ2_X_F16, cg);
        metal_msg_send_dispatch(st, enc, cg, ct);
        xh.x_offset     = 0u;
        xh.x_row_stride = params->n_in;
        metal_msg_send_set_pipeline(st, enc, st->pq2_m8_pipeline);
        metal_msg_send_set_buffer(
                st, enc, st->pq2_xh_buffer->buffer, st->pq2_xh_buffer->base_off, 0);
        metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
        metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
        metal_msg_send_set_bytes(st, enc, &xh, sizeof xh, 3);
        metal_msg_send_set_threadgroup_memory(st, enc, 64u + 4u * 128u * 4u, 0u);
        const struct metal_size groups  = {(params->n_out + 15u) / 16u, 1u, 1u};
        const struct metal_size threads = {32u, 4u, 1u};
        metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_PQ2_M8, groups);
        metal_msg_send_dispatch(st, enc, groups, threads);
        return;
    }
    const struct metal_quant_pipes p = metal_quant_pipes_for(st, dtype, params->n_out);
    /* 2..7 rows (a speculative verify, a short ragged tail) of a format with
     * naive kernels: the 2- and 3-row matvecs (#401) in chunks of 3, 2 + 2
     * for four; without them (or GEIST_METAL_MV_M8=0, or x rows not
     * float4-aligned) one n4 matvec per row. The naive linear_* kernels
     * took these rows before: a 2-row verify of the Q4_0 27B cost five
     * decode steps. Eight rows and more keep the GEMM. */
    if (!p.gemm_only && params->rows >= 2u && params->rows < 8u && params->n_out >= 4u &&
        p.n4 != nullptr) {
        const bool chunks = p.r2 != nullptr && p.r3 != nullptr && metal_mv_m8_env() &&
                            (params->x_offset % 4u) == 0u && (params->x_row_stride % 4u) == 0u;
        for (uint32_t r = 0, c = 1; r < params->rows; r += c) {
            const uint32_t left          = params->rows - r;
            c                            = !chunks ? 1u : (left == 2u || left == 4u) ? 2u : 3u;
            struct metal_q4k_params part = *params;
            part.rows                    = c;
            part.x_offset += r * params->x_row_stride;
            part.y_offset += r * params->y_row_stride;
            if (c == 1u) {
                metal_encode_generic_quant(st, enc, x, w, y, &part, dtype);
                continue;
            }
            metal_msg_send_set_pipeline(st, enc, c == 2u ? p.r2 : p.r3);
            metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
            metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
            metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
            metal_msg_send_set_bytes(st, enc, &part, sizeof part, 3);
            const struct metal_size groups = {(params->n_out + 7u) / 8u, 1u, 1u};
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_Q4K_LINEAR_N4, groups);
            metal_msg_send_dispatch(
                    st, enc, groups, (struct metal_size) {METAL_Q4K_N4_THREADS, 1u, 1u});
        }
        return;
    }
    if (params->rows >= 8u && p.tc != nullptr) {
        metal_encode_mm_tc(st, enc, p.tc, x, w, y, params);
        return;
    }
    /* rows==1 -> simdgroup GEMV (llama mul_mv structure); rows>=8 -> 64x32
     * simdgroup GEMM (bounds-checked, arbitrary rows/n_out); the naive
     * kernels remain the fallback for tiny shapes. gemm_only formats have no naive
     * kernels, so their GEMM takes every rows>=2 shape. */
    const bool n_tile4 = params->rows == 1u && params->n_out >= 4u && p.n4 != nullptr;
    /* gemm_only: every shape the n4 GEMV does not take, including
     * rows == 1 with n_out < 4. The GEMM is bounds-checked, so a tiny
     * shape is slow, not wrong -- and there is no naive kernel below it
     * to fall back to. */
    const bool m_tile_sg =
            (p.gemm_only ? !n_tile4 : (params->rows >= 8u && params->n_out >= 64u)) &&
            p.mm != nullptr;
    /* interior fast variant: no bounds checks, vectorized activation
     * staging (needs full tiles, n_in%32 and 8-float-aligned x rows). */
    const bool m_tile_sg_fast = m_tile_sg && p.mm_fast != nullptr && (params->rows >= 8u) &&
                                (params->n_out % 64u) == 0u && (params->n_in % 32u) == 0u &&
                                (params->x_offset % 8u) == 0u &&
                                (params->x_row_stride % 8u) == 0u &&
                                (!p.mm_fast64 || metal_pq2_xh_ready(st, params));
    const bool tiled          = !n_tile4 && !m_tile_sg && params->rows >= 8u;
    /* The naive kernels, for the formats that have them. A gemm_only
     * format has none, but m_tile_sg above takes every shape its GEMV
     * does not, so base stays null only when a pipeline failed to
     * build -- and then there is nothing to encode. */
    struct metal_pipeline_h *const base = tiled ? p.m8 : p.base;
    struct metal_pipeline_h *const pipe = n_tile4          ? p.n4
                                          : m_tile_sg_fast ? p.mm_fast
                                          : m_tile_sg      ? p.mm
                                                           : base;
    if (pipe == nullptr) {
        return;
    }
    /* PQ2_0's fast GEMM reads x as f16: one conversion into pq2_xh_buffer
     * first, then the GEMM's x is that dense copy. */
    const bool              fast64 = m_tile_sg_fast && p.mm_fast64;
    struct metal_q4k_params xh     = *params;
    if (fast64) {
        metal_encode_pq2_x_f16(st, enc, x, params);
        xh.x_offset     = 0u;
        xh.x_row_stride = params->n_in;
    }
    metal_msg_send_set_pipeline(st, enc, pipe);
    if (fast64) {
        metal_msg_send_set_buffer(
                st, enc, st->pq2_xh_buffer->buffer, st->pq2_xh_buffer->base_off, 0);
    } else {
        metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    }
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, fast64 ? &xh : params, sizeof(*params), 3);
    const uint32_t tile_rows = fast64 ? 64u : 32u;
    if (m_tile_sg) {
        metal_msg_send_set_threadgroup_memory(
                st,
                enc,
                fast64 ? ((params->rows % 64u) == 0u ? 10240u : 16384u)
                : m_tile_sg_fast && (params->rows % 32u) == 0u ? 6144u
                                                               : 8192u,
                0u);
    }
    if (n_tile4 && dtype == GEIST_DTYPE_PQ2_0) {
        /* matvec_pq2_n{4,8}'s 256-entry half4 code table */
        metal_msg_send_set_threadgroup_memory(st, enc, 256u * 8u, 0u);
    }
    const struct metal_size groups = {
            .width  = n_tile4     ? (params->n_out + p.n4_tile - 1u) / p.n4_tile
                      : m_tile_sg ? (params->rows + tile_rows - 1u) / tile_rows
                                  : params->n_out,
            .height = n_tile4     ? params->rows
                      : m_tile_sg ? (params->n_out + 63u) / 64u
                      : tiled     ? (params->rows + 7u) / 8u
                                  : params->rows,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = n_tile4     ? METAL_Q4K_N4_THREADS
                      : m_tile_sg ? 32u
                                  : METAL_Q4K_THREADS_PER_ROW,
            .height = m_tile_sg ? 4u : 1u,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st,
                               n_tile4          ? METAL_PROFILE_DISPATCH_Q4K_LINEAR_N4
                               : m_tile_sg_fast ? METAL_PROFILE_DISPATCH_Q4K_LINEAR_MM_FAST
                                                : METAL_PROFILE_DISPATCH_Q4K_LINEAR_BASE,
                               groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

/* The dtype -> encoder table of metal_quant_linear. Everything before the
 * encoder (validation, params, command buffer) is shared; Q4_K and Q6_K
 * keep their own kernel choice and row splitting (matrix = the m-row GEMM
 * family, else the one-row matvec), the other formats share one encoder
 * indexed by dtype (metal_quant_pipes_for). */
static void metal_encode_quant_linear(struct metal_state            *st,
                                      struct metal_encoder_h        *enc,
                                      const struct geist_tensor     *x,
                                      const struct geist_tensor     *w,
                                      const struct geist_tensor     *y,
                                      const struct metal_q4k_params *params,
                                      enum geist_dtype               dtype,
                                      bool                           matrix) {
    switch (dtype) {
    case GEIST_DTYPE_Q4_K:
        metal_encode_q4k_linear(st, enc, x, w, y, params, matrix);
        return;
    case GEIST_DTYPE_Q6_K:
        metal_encode_q6k_linear(st, enc, x, w, y, params, matrix);
        return;
    case GEIST_DTYPE_F32:
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_0:
    case GEIST_DTYPE_Q4_1:
    case GEIST_DTYPE_Q8_0:
    case GEIST_DTYPE_Q3_K:
    case GEIST_DTYPE_Q5_K:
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
    metal_encode_generic_quant(st, enc, x, w, y, params, dtype);
    return;
}

/* From this row width a single-row norm takes the width below instead of
 * the 256 threads of a prefill row. */
static constexpr uint32_t METAL_WIDE_ROWS_MIN_COLS = 1024u;

/* One row per threadgroup: at decode (rows == 1) that leaves the whole GPU
 * running a single threadgroup, latency-bound. The norm kernels keep up to
 * four elements per thread in registers, so a row of cols >= 1024 takes
 * cols/4 threads (rounded up to a simdgroup, at most 1024): every load in
 * flight at once, and as few simdgroups as that allows to meet at the
 * barrier and in the partial sum. A chain of 1536-wide decode norms on the
 * M1 Max: 8.0 us each at 1024 threads, 5.6 at 384; cols 1024/2048/3072 take
 * 256/512/768 threads, each the fastest of 256..1024 measured (#17).
 * Prefill already fills the machine with rows, so it keeps 256. The simd
 * kernels take their stride from threads_per_threadgroup. */
static uint32_t metal_rows_threads(uint32_t rows, uint32_t cols) {
    if (rows != 1u || cols < METAL_WIDE_ROWS_MIN_COLS) {
        return METAL_ELEM_THREADS;
    }
    const uint32_t quarter = (cols / 4u + 31u) / 32u * 32u;
    return quarter < 1024u ? quarter : 1024u;
}

static void metal_encode_rmsnorm_rows(struct metal_state             *st,
                                      struct metal_encoder_h         *enc,
                                      const struct geist_tensor      *x,
                                      const struct geist_tensor      *w,
                                      const struct geist_tensor      *y,
                                      const struct metal_rows_params *params) {

    metal_msg_send_set_pipeline(st, enc, st->rmsnorm_rows_simd_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    const struct metal_size groups = {
            .width  = params->rows,
            .height = 1,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = metal_rows_threads(params->rows, params->cols),
            .height = 1,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_RMSNORM_ROWS, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_rmsnorm_add_rows(struct metal_state                  *st,
                                          struct metal_encoder_h              *enc,
                                          const struct geist_tensor           *res,
                                          const struct geist_tensor           *x,
                                          const struct geist_tensor           *w,
                                          const struct geist_tensor           *y,
                                          const struct metal_post_norm_params *params) {

    metal_msg_send_set_pipeline(st, enc, st->rmsnorm_add_rows_simd_pipeline);
    metal_msg_send_set_buffer(st, enc, res->buffer->buffer, res->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 4);
    const struct metal_size groups = {
            .width  = params->rows,
            .height = 1,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = metal_rows_threads(params->rows, params->cols),
            .height = 1,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_RMSNORM_ADD_ROWS, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_rmsnorm_add_norm_rows(struct metal_state                   *st,
                                               struct metal_encoder_h               *enc,
                                               const struct geist_tensor            *res,
                                               const struct geist_tensor            *x,
                                               const struct geist_tensor            *w,
                                               const struct geist_tensor            *z_w,
                                               const struct geist_tensor            *y,
                                               const struct geist_tensor            *z,
                                               const struct metal_post_norm2_params *params) {
    /* Without w the kernel never reads buffer 2; x stands in. */
    const struct geist_tensor *wb = w != nullptr ? w : x;
    metal_msg_send_set_pipeline(st, enc, st->rmsnorm_add_norm_rows_simd_pipeline);
    metal_msg_send_set_buffer(st, enc, res->buffer->buffer, res->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, wb->buffer->buffer, wb->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, z_w->buffer->buffer, z_w->buffer->base_off, 3);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 4);
    metal_msg_send_set_buffer(st, enc, z->buffer->buffer, z->buffer->base_off, 5);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 6);
    const struct metal_size groups = {
            .width  = params->rows,
            .height = 1,
            .depth  = 1,
    };
    /* The thread count of rmsnorm_rows / rmsnorm_add_rows at this shape:
     * the same partial sums in the same order. */
    const struct metal_size threads = {
            .width  = metal_rows_threads(params->rows, params->cols),
            .height = 1,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ADD_NORM_ROWS, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

/* a (op) b per element: add_rows, mul_rows, gelu_mul_rows and
 * silu_mul_rows share the bindings and the grid. */
static void metal_encode_binary_rows(struct metal_state                    *st,
                                     struct metal_encoder_h                *enc,
                                     struct metal_pipeline_h               *pipeline,
                                     enum metal_profile_stage               stage,
                                     const struct geist_tensor             *a,
                                     const struct geist_tensor             *b,
                                     const struct geist_tensor             *y,
                                     const struct metal_binary_rows_params *params) {
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, a->buffer->buffer, a->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, b->buffer->buffer, b->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    const struct metal_size groups = {
            .width  = (params->rows * params->cols + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st, stage, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_qgate_split(struct metal_state              *st,
                                     struct metal_encoder_h          *enc,
                                     const struct geist_tensor       *joint,
                                     const struct geist_tensor       *q,
                                     const struct geist_tensor       *gate,
                                     const struct metal_qgate_params *params) {
    metal_msg_send_set_pipeline(st, enc, st->qgate_split_pipeline);
    metal_msg_send_set_buffer(st, enc, joint->buffer->buffer, joint->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, gate->buffer->buffer, gate->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    const size_t            total  = (size_t) params->rows * params->heads * params->head_dim;
    const struct metal_size groups = {(total + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS, 1, 1};
    const struct metal_size threads = {METAL_ELEM_THREADS, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_QGATE_SPLIT, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_sigmoid_mul(struct metal_state                    *st,
                                     struct metal_encoder_h                *enc,
                                     const struct geist_tensor             *x,
                                     const struct geist_tensor             *gate,
                                     const struct geist_tensor             *y,
                                     const struct metal_binary_rows_params *params) {
    metal_msg_send_set_pipeline(st, enc, st->sigmoid_mul_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, gate->buffer->buffer, gate->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    const size_t            total  = (size_t) params->rows * params->cols;
    const struct metal_size groups = {(total + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS, 1, 1};
    const struct metal_size threads = {METAL_ELEM_THREADS, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_SIGMOID_MUL, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

/* One-input elementwise rows (scale_rows, gelu_rows, silu_rows,
 * relu2_rows): same buffers and params, the pipeline picks the function. */
static void metal_encode_unary_rows(struct metal_state                   *st,
                                    struct metal_encoder_h               *enc,
                                    struct metal_pipeline_h              *pipeline,
                                    enum metal_profile_stage              stage,
                                    const struct geist_tensor            *x,
                                    const struct geist_tensor            *y,
                                    const struct metal_scale_rows_params *params) {
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 1);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 2);
    const struct metal_size groups = {
            .width  = (params->rows * params->cols + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    const struct metal_size threads = {METAL_ELEM_THREADS, 1, 1};
    metal_profile_add_dispatch(st, stage, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_embed_lookup_scaled(struct metal_state              *st,
                                             struct metal_encoder_h          *enc,
                                             const struct geist_tensor       *embed_table,
                                             const struct geist_tensor       *out,
                                             const struct metal_embed_params *params) {

    metal_msg_send_set_pipeline(st, enc, st->embed_lookup_scaled_pipeline);
    metal_msg_send_set_buffer(
            st, enc, embed_table->buffer->buffer, embed_table->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, out->buffer->buffer, out->buffer->base_off, 1);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 2);
    const struct metal_size groups = {
            .width  = (params->n + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_EMBED, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_rope_rows(struct metal_state             *st,
                                   struct metal_encoder_h         *enc,
                                   struct geist_tensor            *x,
                                   const struct geist_tensor      *cos,
                                   const struct geist_tensor      *sin,
                                   const struct metal_rope_params *params) {

    metal_msg_send_set_pipeline(st, enc, st->rope_rows_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, cos->buffer->buffer, cos->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, sin->buffer->buffer, sin->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    /* One thread per rotated pair: the table row is as wide as the rotated
     * block, so half comes from the stride, not from head_dim (#432). */
    const size_t            half   = (size_t) params->rope_row_stride / 2u;
    const size_t            total  = (size_t) params->rows * (size_t) params->heads * half;
    const struct metal_size groups = {
            .width  = (total + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ROPE_ROWS, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_attention_rows(struct metal_state                  *st,
                                        struct metal_encoder_h              *enc,
                                        const struct geist_tensor           *q,
                                        const struct geist_tensor           *k_cache,
                                        const struct geist_tensor           *v_cache,
                                        const struct geist_tensor           *y,
                                        const struct metal_attention_params *params) {

    struct metal_pipeline_h *pipeline = k_cache->dtype == GEIST_DTYPE_F16
                                                ? st->attention_rows_f16_pipeline
                                                : st->attention_rows_pipeline;
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, k_cache->buffer->buffer, k_cache->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, v_cache->buffer->buffer, v_cache->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 4);
    const struct metal_size groups = {
            .width  = params->rows,
            .height = params->q_heads,
            .depth  = 1,
    };
    const struct metal_size threads = {
            .width  = METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    /* Books the SCALAR stage: this two-pass kernel is the O(kv) fallback
     * the head_dim-512 full-attention layers take (flash gate is <=256). */
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ATTENTION_QNORM_ROWS, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

static void metal_encode_f32_matmul(struct metal_state            *st,
                                    struct metal_encoder_h        *enc,
                                    const struct geist_tensor     *x,
                                    const struct geist_tensor     *w,
                                    const struct geist_tensor     *y,
                                    const struct metal_f32_params *params) {
    /* F16/BF16 weights (#564) take the same two kernels with the weight
     * converted on load; the 64x32 GEMM stays F32-only. */
    struct metal_pipeline_h *base_pipe = st->f32_matmul_pipeline,
                            *sg_pipe   = st->f32_matmul_sg_pipeline;
    if (w->dtype == GEIST_DTYPE_F16) {
        base_pipe = st->f16w_matmul_pipeline;
        sg_pipe   = st->f16w_matmul_sg_pipeline;
    } else if (w->dtype == GEIST_DTYPE_BF16) {
        base_pipe = st->bf16w_matmul_pipeline;
        sg_pipe   = st->bf16w_matmul_sg_pipeline;
    }
    /* Multi-row (prefill): full-tile shapes take the 64x32 4-simdgroup GEMM
     * (mm_sg structure, f32 staging = bit-identical to the 8x8 kernel);
     * others the 8x8 simdgroup GEMM. Single-row keeps the reduction kernel. */
    if (params->rows == 1u && w->dtype == GEIST_DTYPE_F32 &&
        st->f32_matvec_rows_pipeline != nullptr &&
        ((params->n_in | params->x_offset | params->w_offset) % 4u) == 0u) {
        /* Decode: a simdgroup per output row (#196). */
        metal_msg_send_set_pipeline(st, enc, st->f32_matvec_rows_pipeline);
        metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
        metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
        metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
        metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
        const struct metal_size rgroups  = {(params->n_out + 3u) / 4u, 1, 1};
        const struct metal_size rthreads = {128, 1, 1};
        metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_F32_MATMUL, rgroups);
        metal_msg_send_dispatch(st, enc, rgroups, rthreads);
        return;
    }
    /* A few rows of a narrow matrix (DeltaNet beta/alpha: 48 outputs) would
     * leave the 8x8 GEMM n_out/8 threadgroups; the reduction kernel spreads
     * every output over a threadgroup instead (#192). */
    const bool narrow_few = params->rows <= 8u && params->n_out < 1024u;
    const bool use_sg     = params->rows > 1u && sg_pipe != nullptr && !narrow_few;
    const bool use_mm     = use_sg && w->dtype == GEIST_DTYPE_F32 &&
                            st->f32_matmul_mm_pipeline != nullptr && params->rows >= 8u &&
                            (params->n_out % 64u) == 0u && (params->n_in % 32u) == 0u &&
                            (params->x_offset % 8u) == 0u && (params->x_row_stride % 8u) == 0u &&
                            (params->w_offset % 4u) == 0u;
    metal_msg_send_set_pipeline(st,
                                enc,
                                use_mm   ? st->f32_matmul_mm_pipeline
                                : use_sg ? sg_pipe
                                         : base_pipe);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, params, sizeof(*params), 3);
    if (use_mm) {
        /* sa 64x32 f32 + sb 32x32 f32 */
        metal_msg_send_set_threadgroup_memory(st, enc, 12288u, 0u);
    }
    const struct metal_size groups = {
            .width  = use_mm   ? (params->rows + 31u) / 32u
                      : use_sg ? (params->n_out + 7u) / 8u
                               : params->n_out,
            .height = use_mm   ? params->n_out / 64u
                      : use_sg ? (params->rows + 7u) / 8u
                               : params->rows,
            .depth  = 1,
    };
    const struct metal_size threads = {
            /* rows == 1 (decode): n_out threadgroups is all the parallelism
             * there is, so widen them; multi-row shapes take the sg/mm
             * kernels anyway. */
            .width  = use_sg ? 32u
                      : ((params->rows == 1u || narrow_few) &&
                         params->n_in >= METAL_WIDE_ROWS_MIN_COLS)
                              ? 1024u
                              : METAL_ELEM_THREADS,
            .height = use_mm ? 4u : 1,
            .depth  = 1,
    };
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_F32_MATMUL, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

/* A dense, contiguous F16 or BF16 [rows, cols] matrix inside its buffer;
 * the offset comes back in elements. */
static bool metal_tensor_is_half_matrix(const struct geist_tensor *t,
                                        size_t                    *out_rows,
                                        size_t                    *out_cols,
                                        size_t                    *out_offset_elems) {
    if (t == nullptr || t->buffer == nullptr ||
        (t->dtype != GEIST_DTYPE_F16 && t->dtype != GEIST_DTYPE_BF16) || t->ndim != 2 ||
        t->shape[0] <= 0 || t->shape[1] <= 0 || t->offset % sizeof(uint16_t) != 0) {
        return false;
    }
    /* Resolved weights arrive as BLOCK_QUANTIZED views without strides; a
     * DENSE view must be contiguous. */
    if (t->layout == GEIST_LAYOUT_DENSE && (t->stride[0] != t->shape[1] || t->stride[1] != 1)) {
        return false;
    }
    const size_t rows = (size_t) t->shape[0];
    const size_t cols = (size_t) t->shape[1];
    if (rows > SIZE_MAX / cols) {
        return false;
    }
    const size_t elems = rows * cols;
    if (t->offset > t->buffer->bytes || elems > (t->buffer->bytes - t->offset) / sizeof(uint16_t)) {
        return false;
    }
    *out_rows         = rows;
    *out_cols         = cols;
    *out_offset_elems = t->offset / sizeof(uint16_t);
    return true;
}

[[nodiscard]] static enum geist_status metal_f32_linear(struct geist_backend      *be,
                                                        const struct geist_tensor *x,
                                                        const struct geist_tensor *w,
                                                        struct geist_tensor       *y,
                                                        bool                       matrix) {

    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }

    size_t rows         = 1;
    size_t n_in         = 0;
    size_t x_offset     = 0;
    size_t x_row_stride = 0;
    size_t y_rows       = 1;
    size_t y_cols       = 0;
    size_t y_offset     = 0;
    size_t y_row_stride = 0;
    size_t w_rows       = 0;
    size_t w_cols       = 0;
    size_t w_offset     = 0;
    size_t w_row_stride = 0;

    bool ok = false;
    if (matrix) {
        ok = metal_tensor_is_f32_matrix(x, &rows, &n_in, &x_offset, &x_row_stride) &&
             metal_tensor_is_f32_matrix(y, &y_rows, &y_cols, &y_offset, &y_row_stride);
    } else {
        ok           = metal_tensor_is_f32_vector(x, &n_in, &x_offset) &&
                       metal_tensor_is_f32_vector(y, &y_cols, &y_offset);
        x_row_stride = n_in;
        y_row_stride = y_cols;
    }
    if (w != nullptr && (w->dtype == GEIST_DTYPE_F16 || w->dtype == GEIST_DTYPE_BF16)) {
        /* Dense half-precision weights (#564): w_offset in elements, like
         * the F32 path's. */
        ok = ok && metal_tensor_is_half_matrix(w, &w_rows, &w_cols, &w_offset) && w_cols == n_in &&
             y_cols == w_rows && y_rows == rows;
    } else {
        ok = ok && metal_tensor_is_f32_matrix(w, &w_rows, &w_cols, &w_offset, &w_row_stride) &&
             w_row_stride == w_cols && w_cols == n_in && y_cols == w_rows && y_rows == rows;
    }
    if (!ok) {
        geist_backend_set_error(
                be,
                GEIST_E_UNSUPPORTED,
                matrix ? "metal F32 matmul: expected x F32 [rows,n], w F32 [out,n], y F32 "
                         "[rows,out]"
                       : "metal F32 matvec: expected x F32 [n], w F32 [out,n], y F32 [out]");
        return GEIST_E_UNSUPPORTED;
    }
    if (rows > UINT32_MAX || n_in > UINT32_MAX || w_rows > UINT32_MAX || x_offset > UINT32_MAX ||
        w_offset > UINT32_MAX || y_offset > UINT32_MAX || x_row_stride > UINT32_MAX ||
        y_row_stride > UINT32_MAX) {
        return GEIST_E_INVALID_ARG;
    }
    if (x->buffer->owner != be->state || w->buffer->owner != be->state ||
        y->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }

    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }

    struct metal_state           *st     = be->state;
    const struct metal_f32_params params = {
            .n_in         = (uint32_t) n_in,
            .n_out        = (uint32_t) w_rows,
            .rows         = (uint32_t) rows,
            .x_offset     = (uint32_t) x_offset,
            .w_offset     = (uint32_t) w_offset,
            .y_offset     = (uint32_t) y_offset,
            .x_row_stride = (uint32_t) x_row_stride,
            .y_row_stride = (uint32_t) y_row_stride,
    };

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "F32 linear", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_f32_matmul(st, enc, x, w, y, &params);
    return metal_op_end(be, cmd, enc, "F32 linear");
}

/* An F32 rows view (metal_tensor_is_f32_rows) or vector
 * (metal_tensor_is_f32_vector: one row) of an op's operand. `fits` says
 * whether its geometry fits the kernels' uint32 params and its buffer is
 * this backend's: an op reports UNSUPPORTED for any shape that does not
 * match first and INVALID_ARG for !fits only after that. */
struct metal_rows {
    size_t rows, cols, off, stride;
    bool   fits;
};

/* Records in r->fits whether r fits uint32 params and t is this backend's.
 * Returns true, so it chains after the shape check. */
static bool
metal_rows_fit(const struct geist_backend *be, const struct geist_tensor *t, struct metal_rows *r) {
    r->fits = r->rows <= UINT32_MAX && r->cols <= UINT32_MAX && r->off <= UINT32_MAX &&
              r->stride <= UINT32_MAX && t->buffer->owner == be->state;
    return true;
}

static bool
metal_rows_of(const struct geist_backend *be, const struct geist_tensor *t, struct metal_rows *r) {
    return metal_tensor_is_f32_rows(t, &r->rows, &r->cols, &r->off, &r->stride) &&
           metal_rows_fit(be, t, r);
}

static bool
metal_vec_of(const struct geist_backend *be, const struct geist_tensor *t, struct metal_rows *r) {
    r->rows   = 1;
    r->stride = 0;
    return metal_tensor_is_f32_vector(t, &r->cols, &r->off) && metal_rows_fit(be, t, r);
}

[[nodiscard]] static enum geist_status metal_rmsnorm(struct geist_backend      *be,
                                                     const struct geist_tensor *x,
                                                     const struct geist_tensor *w,
                                                     float                      eps,
                                                     struct geist_tensor       *y) {

    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_rows xr, yr, wr;
    if (!metal_rows_of(be, x, &xr) || !metal_rows_of(be, y, &yr) || !metal_vec_of(be, w, &wr) ||
        yr.rows != xr.rows || yr.cols != xr.cols || wr.cols != xr.cols) {
        return GEIST_E_UNSUPPORTED;
    }
    if (!xr.fits || !yr.fits || !wr.fits) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state            *st     = be->state;
    const struct metal_rows_params params = {
            .rows         = (uint32_t) xr.rows,
            .cols         = (uint32_t) xr.cols,
            .x_offset     = (uint32_t) xr.off,
            .w_offset     = (uint32_t) wr.off,
            .y_offset     = (uint32_t) yr.off,
            .x_row_stride = (uint32_t) xr.stride,
            .y_row_stride = (uint32_t) yr.stride,
            .eps          = eps,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_rmsnorm_rows(st, enc, x, w, y, &params);
    return metal_op_end(be, cmd, enc, nullptr);
}

/* prims->layernorm (#523): one threadgroup per row, METAL_ELEM_THREADS wide
 * at any row count -- the kernel has no single-row register path, so the
 * wide decode dispatch of metal_rows_threads buys it nothing. */
[[nodiscard]] static enum geist_status metal_layernorm(struct geist_backend      *be,
                                                       const struct geist_tensor *x,
                                                       const struct geist_tensor *w,
                                                       const struct geist_tensor *b,
                                                       float                      eps,
                                                       struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_rows xr, yr, wr, br;
    if (!metal_rows_of(be, x, &xr) || !metal_rows_of(be, y, &yr) || !metal_vec_of(be, w, &wr) ||
        !metal_vec_of(be, b, &br) || yr.rows != xr.rows || yr.cols != xr.cols ||
        wr.cols != xr.cols || br.cols != xr.cols) {
        return GEIST_E_UNSUPPORTED;
    }
    if (!xr.fits || !yr.fits || !wr.fits || !br.fits) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state                 *st     = be->state;
    const struct metal_layernorm_params params = {
            .rows         = (uint32_t) xr.rows,
            .cols         = (uint32_t) xr.cols,
            .x_offset     = (uint32_t) xr.off,
            .w_offset     = (uint32_t) wr.off,
            .b_offset     = (uint32_t) br.off,
            .y_offset     = (uint32_t) yr.off,
            .x_row_stride = (uint32_t) xr.stride,
            .y_row_stride = (uint32_t) yr.stride,
            .eps          = eps,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, st->layernorm_rows_simd_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, b->buffer->buffer, b->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, &params, sizeof(params), 4);
    const struct metal_size groups  = {.width = params.rows, .height = 1, .depth = 1};
    const struct metal_size threads = {.width = METAL_ELEM_THREADS, .height = 1, .depth = 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_RMSNORM_ROWS, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    return metal_op_end(be, cmd, enc, nullptr);
}

[[nodiscard]] static enum geist_status metal_rmsnorm_add(struct geist_backend      *be,
                                                         const struct geist_tensor *res,
                                                         const struct geist_tensor *x,
                                                         const struct geist_tensor *w,
                                                         float                      eps,
                                                         struct geist_tensor       *y) {

    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_rows xr, rr, yr, wr;
    if (!metal_rows_of(be, x, &xr) || !metal_rows_of(be, res, &rr) || !metal_rows_of(be, y, &yr) ||
        !metal_vec_of(be, w, &wr) || rr.rows != xr.rows || rr.cols != xr.cols ||
        yr.rows != xr.rows || yr.cols != xr.cols || wr.cols != xr.cols) {
        return GEIST_E_UNSUPPORTED;
    }
    if (!xr.fits || !rr.fits || !yr.fits || !wr.fits) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state                 *st     = be->state;
    const struct metal_post_norm_params params = {
            .rows                = (uint32_t) xr.rows,
            .cols                = (uint32_t) xr.cols,
            .residual_offset     = (uint32_t) rr.off,
            .x_offset            = (uint32_t) xr.off,
            .w_offset            = (uint32_t) wr.off,
            .y_offset            = (uint32_t) yr.off,
            .residual_row_stride = (uint32_t) rr.stride,
            .x_row_stride        = (uint32_t) xr.stride,
            .y_row_stride        = (uint32_t) yr.stride,
            .eps                 = eps,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_rmsnorm_add_rows(st, enc, res, x, w, y, &params);
    return metal_op_end(be, cmd, enc, nullptr);
}

/* Fused-table rmsnorm_add_norm (geist_backend.h): rmsnorm_add (or add),
 * scale and rmsnorm in one dispatch (#17). */
[[nodiscard]] static enum geist_status metal_rmsnorm_add_norm(struct geist_backend      *be,
                                                              float                      eps,
                                                              float                      scale,
                                                              const struct geist_tensor *res,
                                                              const struct geist_tensor *x,
                                                              const struct geist_tensor *w,
                                                              const struct geist_tensor *z_w,
                                                              struct geist_tensor       *y,
                                                              struct geist_tensor       *z) {

    if (be == nullptr || be->state == nullptr || res == nullptr || x == nullptr || z_w == nullptr ||
        y == nullptr || z == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_rows xr, rr, yr, zr, zwr, wr = {.fits = true};
    if (!metal_rows_of(be, x, &xr) || !metal_rows_of(be, res, &rr) || !metal_rows_of(be, y, &yr) ||
        !metal_rows_of(be, z, &zr) || !metal_vec_of(be, z_w, &zwr) ||
        (w != nullptr && (!metal_vec_of(be, w, &wr) || wr.cols != xr.cols)) || rr.rows != xr.rows ||
        rr.cols != xr.cols || yr.rows != xr.rows || yr.cols != xr.cols || zr.rows != xr.rows ||
        zr.cols != xr.cols || zwr.cols != xr.cols) {
        return GEIST_E_UNSUPPORTED;
    }
    if (!xr.fits || !rr.fits || !yr.fits || !zr.fits || !zwr.fits || !wr.fits) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state                  *st     = be->state;
    const struct metal_post_norm2_params params = {
            .rows                = (uint32_t) xr.rows,
            .cols                = (uint32_t) xr.cols,
            .residual_offset     = (uint32_t) rr.off,
            .x_offset            = (uint32_t) xr.off,
            .w_offset            = (uint32_t) wr.off,
            .zw_offset           = (uint32_t) zwr.off,
            .y_offset            = (uint32_t) yr.off,
            .z_offset            = (uint32_t) zr.off,
            .residual_row_stride = (uint32_t) rr.stride,
            .x_row_stride        = (uint32_t) xr.stride,
            .y_row_stride        = (uint32_t) yr.stride,
            .z_row_stride        = (uint32_t) zr.stride,
            .has_w               = w != nullptr ? 1u : 0u,
            .eps                 = eps,
            .scale               = scale,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_rmsnorm_add_norm_rows(st, enc, res, x, w, z_w, y, z, &params);
    return metal_op_end(be, cmd, enc, nullptr);
}

/* The pipeline is passed as the address of its state field: it is read
 * only after metal_ensure(be, METAL_TAB_QUANT) built it. row_b: b is one
 * row (metal_vec_of, stride 0) every row of a reads (prims->add_bias, #492). */
[[nodiscard, gnu::always_inline]] static inline enum geist_status
metal_binary_rows(struct geist_backend           *be,
                  struct metal_pipeline_h *const *pipeline,
                  enum metal_profile_stage        stage,
                  const struct geist_tensor      *a,
                  const struct geist_tensor      *b,
                  struct geist_tensor            *y,
                  bool                            row_b) {

    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_rows ar, br, yr;
    if (!metal_rows_of(be, a, &ar) ||
        !(row_b ? metal_vec_of(be, b, &br) : metal_rows_of(be, b, &br)) ||
        !metal_rows_of(be, y, &yr) || (!row_b && br.rows != ar.rows) || yr.rows != ar.rows ||
        br.cols != ar.cols || yr.cols != ar.cols) {
        return GEIST_E_UNSUPPORTED;
    }
    if (!ar.fits || !br.fits || !yr.fits) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state                   *st     = be->state;
    const struct metal_binary_rows_params params = {
            .rows         = (uint32_t) ar.rows,
            .cols         = (uint32_t) ar.cols,
            .a_offset     = (uint32_t) ar.off,
            .b_offset     = (uint32_t) br.off,
            .y_offset     = (uint32_t) yr.off,
            .a_row_stride = (uint32_t) ar.stride,
            .b_row_stride = (uint32_t) br.stride,
            .y_row_stride = (uint32_t) yr.stride,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_binary_rows(st, enc, *pipeline, stage, a, b, y, &params);
    return metal_op_end(be, cmd, enc, nullptr);
}

[[nodiscard]] static enum geist_status metal_add(struct geist_backend      *be,
                                                 const struct geist_tensor *a,
                                                 const struct geist_tensor *b,
                                                 struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_binary_rows(
            be, &st->add_rows_pipeline, METAL_PROFILE_DISPATCH_ADD_ROWS, a, b, y, false);
}

[[nodiscard]] static enum geist_status metal_add_bias(struct geist_backend      *be,
                                                      const struct geist_tensor *x,
                                                      const struct geist_tensor *b,
                                                      struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_binary_rows(
            be, &st->add_rows_pipeline, METAL_PROFILE_DISPATCH_ADD_ROWS, x, b, y, true);
}

[[nodiscard]] static enum geist_status metal_mul(struct geist_backend      *be,
                                                 const struct geist_tensor *a,
                                                 const struct geist_tensor *b,
                                                 struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_binary_rows(
            be, &st->mul_rows_pipeline, METAL_PROFILE_DISPATCH_MUL_ROWS, a, b, y, false);
}

[[nodiscard]] static enum geist_status metal_attn_qgate_split(struct geist_backend      *be,
                                                              const struct geist_tensor *joint,
                                                              size_t                     heads,
                                                              size_t                     head_dim,
                                                              struct geist_tensor       *q,
                                                              struct geist_tensor       *gate) {
    if (be == nullptr || be->state == nullptr || heads == 0 || head_dim == 0) {
        return GEIST_E_INVALID_ARG;
    }
    size_t rows = 0, cols = 0, jo = 0, js = 0;
    size_t qr = 0, qc = 0, qo = 0, qs = 0;
    size_t gr = 0, gc = 0, go = 0, gs = 0;
    if (!metal_tensor_is_f32_matrix(joint, &rows, &cols, &jo, &js) ||
        !metal_tensor_is_f32_matrix(q, &qr, &qc, &qo, &qs) ||
        !metal_tensor_is_f32_matrix(gate, &gr, &gc, &go, &gs) || cols != heads * 2u * head_dim ||
        qr != rows || gr != rows || qc != heads * head_dim || gc != heads * head_dim) {
        return GEIST_E_UNSUPPORTED;
    }
    if (rows > UINT32_MAX || heads > UINT32_MAX || head_dim > UINT32_MAX || jo > UINT32_MAX ||
        qo > UINT32_MAX || go > UINT32_MAX || js > UINT32_MAX || qs > UINT32_MAX ||
        gs > UINT32_MAX || joint->buffer->owner != be->state || q->buffer->owner != be->state ||
        gate->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK)
        return s;
    struct metal_state                             *st     = be->state;
    const struct metal_qgate_params                 params = {.rows         = (uint32_t) rows,
                                                              .heads        = (uint32_t) heads,
                                                              .head_dim     = (uint32_t) head_dim,
                                                              .joint_offset = (uint32_t) jo,
                                                              .q_offset     = (uint32_t) qo,
                                                              .gate_offset  = (uint32_t) go,
                                                              .joint_row_stride = (uint32_t) js,
                                                              .q_row_stride     = (uint32_t) qs,
                                                              .gate_row_stride  = (uint32_t) gs};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool   = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_qgate_split(st, enc, joint, q, gate, &params);
    return metal_op_end(be, cmd, enc, nullptr);
}

struct metal_hadamard_params {
    uint32_t width, block, hd, nk, rep, inv, sgn, xo, xs, yo, ys, so;
};

static void metal_encode_hadamard(struct metal_state                 *st,
                                  struct metal_encoder_h             *enc,
                                  const struct geist_hadamard_args   *a,
                                  const struct metal_hadamard_params *p,
                                  size_t                              rows) {
    const bool four = p->block >= 128u && p->block <= 4096u && st->hadamard4_pipeline != nullptr;
    metal_msg_send_set_pipeline(st, enc, four ? st->hadamard4_pipeline : st->hadamard_pipeline);
    metal_msg_send_set_buffer(st, enc, a->x->buffer->buffer, a->x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, a->y->buffer->buffer, a->y->buffer->base_off, 1);
    /* No signs: bind x again as a dummy; p->sgn == 0 keeps it unread. */
    const struct geist_tensor *sg = a->signs != nullptr ? a->signs : a->x;
    metal_msg_send_set_buffer(st, enc, sg->buffer->buffer, sg->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, p, sizeof(*p), 3);
    metal_msg_send_set_threadgroup_memory(st, enc, p->block * sizeof(float), 0u);
    const struct metal_size groups = {p->width / p->block, rows, 1};
    /* Blocks of 128..4096 (Bonsai's 1024) take hadamard_rows4: block/4
     * threads with four elements each, shuffles below stride 32 and
     * registers for the top two strides, 3 shared-memory stages instead of
     * 10 at 1024. Bit-identical to hadamard_rows and 3.3x faster on 320
     * rows of 5120 (0.254 -> 0.077 ms, M1 Max, #77). hadamard_rows keeps
     * one thread per element pair and stage, up to 1024, for the rest. */
    const struct metal_size threads = {
            four ? p->block / 4u : (p->block < 1024u ? p->block : 1024u), 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_HADAMARD, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
}

/* The geometry metal_hadamard_rotate runs: the shared contract
 * (hadamard.h) within the kernel's block range. Threadgroup memory holds
 * one block; 4096 floats is 16 KB, and setThreadgroupMemoryLength wants a
 * multiple of 16 bytes, so four floats is the floor. The probe and the
 * kernel both ask this, so they cannot drift apart. */
static bool metal_hadamard_geometry_ok(
        size_t width, size_t block, size_t perm_hd, size_t perm_nk, size_t perm_rep, bool inverse) {
    return block >= 4 && block <= 4096 && width <= UINT32_MAX &&
           geist_hadamard_geometry_ok(width, block, perm_hd, perm_nk, perm_rep, inverse);
}

/* fused->hadamard_rotate. Same contract as the CPU slot (hadamard.h). */
[[nodiscard]] static enum geist_status metal_hadamard_rotate(struct geist_backend             *be,
                                                             const struct geist_hadamard_args *a) {
    if (be == nullptr || be->state == nullptr || a == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t rows = 0, cols = 0, xo = 0, xs = 0, yr = 0, yc = 0, yo = 0, ys = 0;
    size_t sr = 0, sc = 0, so = 0, ss = 0;
    if (!metal_tensor_is_f32_rows(a->x, &rows, &cols, &xo, &xs) ||
        !metal_tensor_is_f32_rows(a->y, &yr, &yc, &yo, &ys) || yr != rows || yc != cols ||
        (a->signs != nullptr &&
         (!metal_tensor_is_f32_rows(a->signs, &sr, &sc, &so, &ss) || sr != 1 || sc != cols))) {
        return GEIST_E_INVALID_ARG;
    }
    const bool perm = a->perm_rep > 1;
    if (!metal_hadamard_geometry_ok(
                cols, a->block, a->perm_hd, a->perm_nk, a->perm_rep, a->inverse) ||
        (perm && a->x->buffer == a->y->buffer)) {
        return GEIST_E_INVALID_ARG;
    }
    if (rows > UINT32_MAX || cols > UINT32_MAX || xo > UINT32_MAX || xs > UINT32_MAX ||
        yo > UINT32_MAX || ys > UINT32_MAX || so > UINT32_MAX || a->x->buffer->owner != be->state ||
        a->y->buffer->owner != be->state ||
        (a->signs != nullptr && a->signs->buffer->owner != be->state)) {
        return GEIST_E_INVALID_ARG;
    }
    if (rows == 0) {
        return GEIST_OK;
    }
    /* Same aliasing contract as the host path (hadamard.c): y may alias x
     * only exactly. A threadgroup stages a whole block before it writes,
     * so a shifted y races against the blocks its neighbours have not
     * read yet -- buffer identity alone does not catch that. */
    if (a->x->buffer->buffer == a->y->buffer->buffer) {
        const size_t xb   = a->x->buffer->base_off + xo * sizeof(float);
        const size_t yb   = a->y->buffer->base_off + yo * sizeof(float);
        const size_t xn   = ((rows - 1) * xs + cols) * sizeof(float);
        const size_t yn   = ((rows - 1) * ys + cols) * sizeof(float);
        const bool   same = xb == yb && xs == ys;
        if (!same && xb < yb + yn && yb < xb + xn) {
            return GEIST_E_INVALID_ARG;
        }
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_HADAMARD);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state                *st = be->state;
    const struct metal_hadamard_params p  = {
            .width = (uint32_t) cols,
            .block = (uint32_t) a->block,
            .hd    = (uint32_t) (perm ? a->perm_hd : 0),
            .nk    = (uint32_t) (perm ? a->perm_nk : 0),
            .rep   = (uint32_t) (perm ? a->perm_rep : 0),
            .inv   = a->inverse ? 1u : 0u,
            .sgn   = a->signs != nullptr ? 1u : 0u,
            .xo    = (uint32_t) xo,
            .xs    = (uint32_t) xs,
            .yo    = (uint32_t) yo,
            .ys    = (uint32_t) ys,
            .so    = (uint32_t) so,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_hadamard(st, enc, a, &p, rows);
    return metal_op_end(be, cmd, enc, nullptr);
}

[[nodiscard]] static enum geist_status metal_sigmoid_mul(struct geist_backend      *be,
                                                         const struct geist_tensor *x,
                                                         const struct geist_tensor *gate,
                                                         struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_rows xr, gr, yr;
    if (!metal_rows_of(be, x, &xr) || !metal_rows_of(be, gate, &gr) || !metal_rows_of(be, y, &yr) ||
        gr.rows != xr.rows || yr.rows != xr.rows || gr.cols != xr.cols || yr.cols != xr.cols) {
        return GEIST_E_UNSUPPORTED;
    }
    if (!xr.fits || !gr.fits || !yr.fits) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK)
        return s;
    struct metal_state                   *st     = be->state;
    const struct metal_binary_rows_params params = {
            .rows         = (uint32_t) xr.rows,
            .cols         = (uint32_t) xr.cols,
            .a_offset     = (uint32_t) xr.off,
            .b_offset     = (uint32_t) gr.off,
            .y_offset     = (uint32_t) yr.off,
            .a_row_stride = (uint32_t) xr.stride,
            .b_row_stride = (uint32_t) gr.stride,
            .y_row_stride = (uint32_t) yr.stride,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_sigmoid_mul(st, enc, x, gate, y, &params);
    return metal_op_end(be, cmd, enc, nullptr);
}

/* The pipeline is passed as the address of its state field, as in
 * metal_binary_rows. scale reaches scale_rows only; the others ignore it. */
[[nodiscard, gnu::always_inline]] static inline enum geist_status
metal_unary_rows(struct geist_backend           *be,
                 struct metal_pipeline_h *const *pipeline,
                 enum metal_profile_stage        stage,
                 const struct geist_tensor      *x,
                 float                           scale,
                 struct geist_tensor            *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_rows xr, yr;
    if (!metal_rows_of(be, x, &xr) || !metal_rows_of(be, y, &yr) || yr.rows != xr.rows ||
        yr.cols != xr.cols) {
        return GEIST_E_UNSUPPORTED;
    }
    if (!xr.fits || !yr.fits) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state                  *st     = be->state;
    const struct metal_scale_rows_params params = {
            .rows         = (uint32_t) xr.rows,
            .cols         = (uint32_t) xr.cols,
            .x_offset     = (uint32_t) xr.off,
            .y_offset     = (uint32_t) yr.off,
            .x_row_stride = (uint32_t) xr.stride,
            .y_row_stride = (uint32_t) yr.stride,
            .scale        = scale,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_unary_rows(st, enc, *pipeline, stage, x, y, &params);
    return metal_op_end(be, cmd, enc, nullptr);
}

[[nodiscard]] static enum geist_status metal_scale_f32(struct geist_backend      *be,
                                                       const struct geist_tensor *x,
                                                       float                      scale,
                                                       struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_unary_rows(
            be, &st->scale_rows_pipeline, METAL_PROFILE_DISPATCH_SCALE_ROWS, x, scale, y);
}

[[nodiscard]] static enum geist_status
metal_gelu_tanh(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_unary_rows(
            be, &st->gelu_rows_pipeline, METAL_PROFILE_DISPATCH_GELU_ROWS, x, 0.0f, y);
}

[[nodiscard]] static enum geist_status
metal_silu(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_unary_rows(
            be, &st->silu_rows_pipeline, METAL_PROFILE_DISPATCH_GELU_ROWS, x, 0.0f, y);
}

[[nodiscard]] static enum geist_status
metal_relu_squared(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_unary_rows(
            be, &st->relu2_rows_pipeline, METAL_PROFILE_DISPATCH_GELU_ROWS, x, 0.0f, y);
}

[[nodiscard]] static enum geist_status metal_gelu_tanh_mul(struct geist_backend      *be,
                                                           const struct geist_tensor *x,
                                                           const struct geist_tensor *z,
                                                           struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_binary_rows(
            be, &st->gelu_mul_rows_pipeline, METAL_PROFILE_DISPATCH_GELU_MUL_ROWS, x, z, y, false);
}

[[nodiscard]] static enum geist_status metal_silu_mul(struct geist_backend      *be,
                                                      const struct geist_tensor *x,
                                                      const struct geist_tensor *z,
                                                      struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    return metal_binary_rows(
            be, &st->silu_mul_rows_pipeline, METAL_PROFILE_DISPATCH_GELU_MUL_ROWS, x, z, y, false);
}

/* Shared table-geometry check for the embed lookups: row_bytes /
 * blocks_per_row per dtype, UNSUPPORTED for anything else. */
[[nodiscard]] static enum geist_status
metal_embed_table_geometry(struct geist_backend      *be,
                           const struct geist_tensor *embed_table,
                           size_t                     d_model,
                           size_t                    *out_row_bytes,
                           size_t                    *out_blocks_per_row) {
    size_t row_bytes      = 0;
    size_t blocks_per_row = 0;
    if (embed_table->layout == GEIST_LAYOUT_DENSE && embed_table->dtype == GEIST_DTYPE_F32) {
        if (d_model > SIZE_MAX / sizeof(float)) {
            return GEIST_E_INVALID_ARG;
        }
        row_bytes = d_model * sizeof(float);
    } else if (embed_table->layout == GEIST_LAYOUT_DENSE &&
               (embed_table->dtype == GEIST_DTYPE_F16 || embed_table->dtype == GEIST_DTYPE_BF16)) {
        if (d_model > SIZE_MAX / sizeof(uint16_t)) {
            return GEIST_E_INVALID_ARG;
        }
        row_bytes = d_model * sizeof(uint16_t);
    } else if (embed_table->layout == GEIST_LAYOUT_BLOCK_QUANTIZED &&
               (embed_table->dtype == GEIST_DTYPE_Q4_0 || embed_table->dtype == GEIST_DTYPE_Q8_0 ||
                embed_table->dtype == GEIST_DTYPE_PQ2_0 || embed_table->dtype == GEIST_DTYPE_Q4_K ||
                embed_table->dtype == GEIST_DTYPE_Q5_K || embed_table->dtype == GEIST_DTYPE_Q6_K)) {
        /* embed_lookup_scaled dispatches on the raw enum value, so every
         * dtype its ternary chain names is pinned here: renumbering the
         * enum is a build error instead of wrong embedding rows. */
        static_assert(GEIST_DTYPE_F32 == 0, "embed shader hardcodes F32 as 0");
        static_assert(GEIST_DTYPE_F16 == 1, "embed shader hardcodes F16 as 1");
        static_assert(GEIST_DTYPE_BF16 == 2, "embed shader hardcodes BF16 as 2");
        static_assert(GEIST_DTYPE_Q4_0 == 5, "embed shader hardcodes Q4_0 as 5");
        static_assert(GEIST_DTYPE_Q8_0 == 7, "embed shader hardcodes Q8_0 as 7");
        static_assert(GEIST_DTYPE_Q4_K == 9, "embed shader hardcodes Q4_K as 9");
        static_assert(GEIST_DTYPE_Q5_K == 10, "embed shader hardcodes Q5_K as 10");
        static_assert(GEIST_DTYPE_PQ2_0 == 22, "embed shader hardcodes PQ2_0 as 22");
        const enum geist_dtype dtype = (enum geist_dtype) embed_table->dtype;
        if (d_model % metal_quant_block_elems(dtype) != 0 ||
            quant_raw_bytes(dtype, d_model, &row_bytes)) {
            return GEIST_E_INVALID_ARG;
        }
        blocks_per_row = d_model / metal_quant_block_elems(dtype);
    } else {
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "metal embedding_lookup_scaled: unsupported table dtype/layout");
        return GEIST_E_UNSUPPORTED;
    }
    *out_row_bytes      = row_bytes;
    *out_blocks_per_row = blocks_per_row;
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status
metal_embedding_lookup_scaled(struct geist_backend      *be,
                              const struct geist_tensor *embed_table,
                              geist_token_t              token_id,
                              float                      scale,
                              struct geist_tensor       *out) {

    if (be == nullptr || be->state == nullptr || embed_table == nullptr || out == nullptr) {
        return GEIST_E_INVALID_ARG;
    }

    size_t out_n      = 0;
    size_t out_offset = 0;
    if (!metal_tensor_is_f32_vector(out, &out_n, &out_offset) || embed_table->buffer == nullptr ||
        embed_table->ndim != 2 || embed_table->shape[0] <= 0 || embed_table->shape[1] <= 0) {
        return GEIST_E_INVALID_ARG;
    }
    const size_t vocab   = (size_t) embed_table->shape[0];
    const size_t d_model = (size_t) embed_table->shape[1];
    if (token_id < 0 || (size_t) token_id >= vocab || out_n != d_model) {
        return GEIST_E_INVALID_ARG;
    }

    size_t row_bytes      = 0;
    size_t blocks_per_row = 0;
    {
        const enum geist_status gs =
                metal_embed_table_geometry(be, embed_table, d_model, &row_bytes, &blocks_per_row);
        if (gs != GEIST_OK) {
            return gs;
        }
    }

    if (row_bytes == 0 || vocab > SIZE_MAX / row_bytes ||
        embed_table->offset > embed_table->buffer->bytes ||
        vocab * row_bytes > embed_table->buffer->bytes - embed_table->offset ||
        out->offset > out->buffer->bytes ||
        d_model > (out->buffer->bytes - out->offset) / sizeof(float) || d_model > UINT32_MAX ||
        blocks_per_row > UINT32_MAX || embed_table->offset > UINT32_MAX ||
        out_offset > UINT32_MAX || (size_t) token_id > UINT32_MAX) {
        return GEIST_E_INVALID_ARG;
    }
    if (embed_table->buffer->owner != be->state || out->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }

    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }

    struct metal_state             *st     = be->state;
    const struct metal_embed_params params = {
            .n              = (uint32_t) d_model,
            .dtype          = (uint32_t) embed_table->dtype,
            .blocks_per_row = (uint32_t) blocks_per_row,
            .w_byte_offset  = (uint32_t) embed_table->offset,
            .y_offset       = (uint32_t) out_offset,
            .token_id       = (uint32_t) token_id,
            .scale          = scale,
    };

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "embedding_lookup_scaled", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_embed_lookup_scaled(st, enc, embed_table, out, &params);
    return metal_op_end(be, cmd, enc, "embedding_lookup_scaled");
}

/* Batched twin: one dispatch embeds a whole prefill chunk.
 * ids travel via setBytes (constant buffer), so the row count is bounded
 * by the 4 KB setBytes budget. */
constexpr int METAL_EMBED_ROWS_MAX = 1024;

[[nodiscard]] static enum geist_status
metal_embedding_lookup_scaled_rows(struct geist_backend      *be,
                                   size_t                     n_rows,
                                   const struct geist_tensor *embed_table,
                                   const geist_token_t        ids[static n_rows],
                                   float                      scale,
                                   struct geist_tensor       *out) {
    if (be == nullptr || be->state == nullptr || embed_table == nullptr || ids == nullptr ||
        out == nullptr || n_rows == 0) {
        return GEIST_E_INVALID_ARG;
    }
    if (n_rows > METAL_EMBED_ROWS_MAX) {
        return GEIST_E_UNSUPPORTED; /* caller falls back to the per-token loop */
    }
    size_t rows = 0, cols = 0, o_off = 0, o_stride = 0;
    if (!metal_tensor_is_f32_matrix(out, &rows, &cols, &o_off, &o_stride) ||
        embed_table->buffer == nullptr || embed_table->ndim != 2 || embed_table->shape[0] <= 0 ||
        embed_table->shape[1] <= 0) {
        return GEIST_E_INVALID_ARG;
    }
    const size_t vocab   = (size_t) embed_table->shape[0];
    const size_t d_model = (size_t) embed_table->shape[1];
    if (rows != n_rows || cols != d_model || o_stride != d_model) {
        return GEIST_E_INVALID_ARG;
    }
    size_t row_bytes = 0, blocks_per_row = 0;
    {
        const enum geist_status gs =
                metal_embed_table_geometry(be, embed_table, d_model, &row_bytes, &blocks_per_row);
        if (gs != GEIST_OK) {
            return gs;
        }
    }
    if (row_bytes == 0 || vocab > SIZE_MAX / row_bytes ||
        embed_table->offset > embed_table->buffer->bytes ||
        vocab * row_bytes > embed_table->buffer->bytes - embed_table->offset ||
        out->offset > out->buffer->bytes ||
        n_rows * d_model > (out->buffer->bytes - out->offset) / sizeof(float) ||
        d_model > UINT32_MAX || blocks_per_row > UINT32_MAX || embed_table->offset > UINT32_MAX ||
        o_off > UINT32_MAX) {
        return GEIST_E_INVALID_ARG;
    }
    if (embed_table->buffer->owner != be->state || out->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    uint32_t ids_u32[METAL_EMBED_ROWS_MAX];
    for (size_t i = 0; i < n_rows; i++) {
        if (ids[i] < 0 || (size_t) ids[i] >= vocab) {
            return GEIST_E_INVALID_ARG;
        }
        ids_u32[i] = (uint32_t) ids[i];
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state             *st     = be->state;
    const struct metal_embed_params params = {
            .n              = (uint32_t) d_model,
            .dtype          = (uint32_t) embed_table->dtype,
            .blocks_per_row = (uint32_t) blocks_per_row,
            .w_byte_offset  = (uint32_t) embed_table->offset,
            .y_offset       = (uint32_t) o_off,
            .token_id       = (uint32_t) n_rows, /* row count in the batch kernel */
            .scale          = scale,
    };
    if (!metal_seq_mine(st)) {
        return GEIST_E_UNSUPPORTED; /* prefill runs sequenced; loop covers the rest */
    }
    struct metal_encoder_h *enc = metal_sequence_encoder(st);
    if (enc == nullptr) {
        geist_backend_set_error(
                be, GEIST_E_BACKEND, "metal embedding_lookup_scaled_rows: no encoder");
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, st->embed_lookup_scaled_rows_pipeline);
    metal_msg_send_set_buffer(
            st, enc, embed_table->buffer->buffer, embed_table->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, out->buffer->buffer, out->buffer->base_off, 1);
    metal_msg_send_set_bytes(st, enc, &params, sizeof params, 2);
    metal_msg_send_set_bytes(st, enc, ids_u32, n_rows * sizeof(uint32_t), 3);
    const struct metal_size groups = {
            .width  = ((uint32_t) d_model + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS,
            .height = (uint32_t) n_rows,
            .depth  = 1,
    };
    const struct metal_size threads = {.width = METAL_ELEM_THREADS, .height = 1, .depth = 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_EMBED, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    st->sequence_has_work = true;
    return GEIST_OK;
}

/* embedding_lookup_scaled of the token in slot `slot` of the uint32 buffer
 * `ids`, read by the kernel (#590): the batched kernel with one row, its
 * ids bound to that slot instead of to bytes of the host. The same
 * per-element math as the single-token kernel; an id outside the table
 * (argmax_f32_ids over the vocabulary writes none) reads row 0. */
[[nodiscard]] static enum geist_status
metal_embedding_lookup_scaled_ids(struct geist_backend      *be,
                                  const struct geist_tensor *embed_table,
                                  struct geist_buffer       *ids,
                                  size_t                     slot,
                                  float                      scale,
                                  struct geist_tensor       *out) {
    if (be == nullptr || be->state == nullptr || embed_table == nullptr || ids == nullptr ||
        out == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st    = be->state;
    size_t              out_n = 0, out_offset = 0, row_bytes = 0, blocks_per_row = 0;
    if (!metal_tensor_is_f32_vector(out, &out_n, &out_offset) || embed_table->buffer == nullptr ||
        embed_table->ndim != 2 || embed_table->shape[0] <= 0 ||
        (size_t) embed_table->shape[1] != out_n || embed_table->buffer->owner != st ||
        out->buffer->owner != st || ids->owner != st || slot >= ids->bytes / sizeof(uint32_t) ||
        !metal_seq_mine(st)) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t      vocab = (size_t) embed_table->shape[0];
    enum geist_status s =
            metal_embed_table_geometry(be, embed_table, out_n, &row_bytes, &blocks_per_row);
    if (s == GEIST_OK) {
        s = metal_ensure(be, METAL_TAB_QUANT);
    }
    if (s != GEIST_OK) {
        return s;
    }
    if (row_bytes == 0 || vocab > SIZE_MAX / row_bytes ||
        embed_table->offset > embed_table->buffer->bytes ||
        vocab * row_bytes > embed_table->buffer->bytes - embed_table->offset ||
        out->offset > out->buffer->bytes ||
        out_n > (out->buffer->bytes - out->offset) / sizeof(float) || out_n > UINT32_MAX ||
        vocab > UINT32_MAX || blocks_per_row > UINT32_MAX || embed_table->offset > UINT32_MAX ||
        out_offset > UINT32_MAX) {
        return GEIST_E_INVALID_ARG;
    }
    const struct metal_embed_params params = {
            .n              = (uint32_t) out_n,
            .dtype          = (uint32_t) embed_table->dtype,
            .blocks_per_row = (uint32_t) blocks_per_row,
            .w_byte_offset  = (uint32_t) embed_table->offset,
            .y_offset       = (uint32_t) out_offset,
            .scale          = scale,
            .vocab          = (uint32_t) vocab,
    };
    struct metal_encoder_h *enc = metal_sequence_encoder(st);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, st->embed_lookup_scaled_ids_pipeline);
    metal_msg_send_set_buffer(
            st, enc, embed_table->buffer->buffer, embed_table->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, out->buffer->buffer, out->buffer->base_off, 1);
    metal_msg_send_set_bytes(st, enc, &params, sizeof params, 2);
    metal_msg_send_set_buffer(st, enc, ids->buffer, ids->base_off + slot * sizeof(uint32_t), 3);
    const struct metal_size groups = {
            .width  = ((uint32_t) out_n + METAL_ELEM_THREADS - 1u) / METAL_ELEM_THREADS,
            .height = 1,
            .depth  = 1,
    };
    const struct metal_size threads = {.width = METAL_ELEM_THREADS, .height = 1, .depth = 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_EMBED, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    st->sequence_has_work = true;
    return GEIST_OK;
}

/* Bounded, grow-only activation data + per-128 FP32 scales and sums.
 * Block modes read original PQ2; staged modes reuse one prepared pair. */
[[nodiscard]] static bool
metal_pq2_lowp_reserve(struct geist_backend *be, size_t rows, size_t ni, size_t n_out) {
    struct metal_state *st = be->state;
    if (st->pq2_lowp_mode == 5u)
        return true;
    size_t elems, data, meta, bytes;
    if (st->pq2_lowp_mode >= 7u) {
        size_t count;
        if (ckd_add(&count, rows, n_out) || ckd_mul(&data, count, ni) || data > UINT32_MAX ||
            ckd_mul(&meta, count, 4u) || ckd_add(&bytes, data, meta))
            return false;
    } else {
        if (ckd_mul(&elems, rows, ni) || elems > UINT32_MAX ||
            ckd_mul(&data, elems, st->pq2_lowp_mode == 4u ? 2u : 1u) ||
            ckd_mul(&meta, elems / 128u, 8u) || ckd_add(&bytes, data, meta))
            return false;
    }
    return metal_scratch_reserve(be, bytes, 0, false, &st->pq2_lowp_x) == GEIST_OK;
}

static void metal_encode_pq2_lowp(struct metal_state            *st,
                                  struct metal_encoder_h        *enc,
                                  const struct geist_tensor     *x,
                                  const struct geist_tensor     *w,
                                  const struct geist_tensor     *y,
                                  const struct metal_q4k_params *p) {
    if (st->pq2_lowp_mode != 5u) {
        metal_msg_send_set_pipeline(st, enc, st->pq2_lowp_x_pipeline);
        if (st->pq2_lowp_mode >= 7u)
            metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 3);
        metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
        metal_msg_send_set_buffer(st, enc, st->pq2_lowp_x->buffer, st->pq2_lowp_x->base_off, 1);
        metal_msg_send_set_bytes(st, enc, p, sizeof *p, 2);
        const size_t qrows = st->pq2_lowp_mode >= 7u ? (size_t) p->rows + p->n_out : p->rows;
        const struct metal_size qg = {
                st->pq2_lowp_mode >= 7u ? (qrows + 7u) / 8u : (qrows * p->blocks_per_row + 7u) / 8u,
                1,
                1};
        metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_PQ2_LOWP_X, qg);
        metal_msg_send_dispatch(st, enc, qg, (struct metal_size) {256, 1, 1});
        st->pq2_lowp_quant_dispatches++;
    }
    const uint32_t slot =
            (st->pq2_lowp_simdgroups == 4 ? 0u : 3u) + (st->pq2_lowp_tile == 32   ? 0u
                                                        : st->pq2_lowp_tile == 64 ? 1u
                                                                                  : 2u);
    metal_msg_send_set_pipeline(st, enc, st->pq2_lowp_mm_pipeline[slot]);
    if (st->pq2_lowp_mode == 5u)
        metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    else
        metal_msg_send_set_buffer(st, enc, st->pq2_lowp_x->buffer, st->pq2_lowp_x->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, p, sizeof *p, 3);
    if (st->pq2_lowp_mode <= 4u)
        metal_msg_send_set_threadgroup_memory(
                st, enc, 8448u + (st->pq2_lowp_shared_acc ? st->pq2_lowp_tile * 64u * 4u : 0u), 0);
    const struct metal_size groups = {
            (p->rows + st->pq2_lowp_tile - 1u) / st->pq2_lowp_tile, (p->n_out + 63u) / 64u, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_MM_TC, groups);
    metal_msg_send_dispatch(
            st, enc, groups, (struct metal_size) {st->pq2_lowp_simdgroups * 32u, 1, 1});
    st->pq2_lowp_mm_dispatches++;
}

/* Every quantized linear (metal_dtype_is_quant): matrix runs the m-row
 * GEMM on 2D views, else the one-row matvec on 1D views. */
[[nodiscard]] static enum geist_status metal_quant_linear(struct geist_backend      *be,
                                                          const struct geist_tensor *x,
                                                          const struct geist_tensor *w,
                                                          struct geist_tensor       *y,
                                                          enum geist_dtype           dtype,
                                                          bool                       matrix,
                                                          bool                       allow_lowp) {
    if (be == nullptr || be->state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t rows = 1, n_in = 0, x_offset = 0, x_row_stride = 0;
    size_t y_rows = 1, y_cols = 0, y_offset = 0, y_row_stride = 0;
    size_t n_out = 0, w_cols = 0, w_offset = 0;
    bool   ok;
    if (matrix) {
        ok = metal_tensor_is_f32_matrix(x, &rows, &n_in, &x_offset, &x_row_stride) &&
             metal_tensor_is_f32_matrix(y, &y_rows, &y_cols, &y_offset, &y_row_stride) &&
             y_rows == rows;
    } else {
        ok           = metal_tensor_is_f32_vector(x, &n_in, &x_offset) &&
                       metal_tensor_is_f32_vector(y, &y_cols, &y_offset);
        x_row_stride = n_in;
        y_row_stride = y_cols;
    }
    const bool w_ok = metal_tensor_is_quant_matrix(w, dtype, &n_out, &w_cols, &w_offset);
    if (!ok || !w_ok || w_cols != n_in || y_cols != n_out) {
        geist_backend_set_error(
                be,
                GEIST_E_UNSUPPORTED,
                "metal quant linear shape: io=%d w=%d rows=%zu n=%zu/%zu out=%zu/%zu",
                ok,
                w_ok,
                rows,
                n_in,
                w_cols,
                y_cols,
                n_out);
        return GEIST_E_UNSUPPORTED;
    }
    if (rows > UINT32_MAX || n_in > UINT32_MAX || n_out > UINT32_MAX || x_offset > UINT32_MAX ||
        y_offset > UINT32_MAX || w_offset > UINT32_MAX || x_row_stride > UINT32_MAX ||
        y_row_stride > UINT32_MAX || x->buffer->owner != be->state ||
        w->buffer->owner != be->state || y->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st = be->state;
    /* Native pipeline setup and shared scratch growth must hold the same
     * sequence lock as their dispatch, including standalone fused calls. */
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    bool lowp = allow_lowp && matrix && dtype == GEIST_DTYPE_PQ2_0 && st->pq2_lowp_mode != 0 &&
                st->tensor_mm && rows >= 64u && rows <= INT_MAX && n_in <= INT_MAX &&
                n_out <= INT_MAX;
    if (lowp && st->pq2_lowp_mode == 7u && n_in > 65536u)
        lowp = false;
    if (lowp) {
        const enum geist_status ready = metal_ensure(be, METAL_TAB_PQ2_LOWP);
        lowp = ready == GEIST_OK && st->pq2_lowp_mode != 0 && st->pq2_lowp_x_pipeline != nullptr &&
               metal_pq2_lowp_reserve(be, rows, n_in, n_out);
    }

    /* Short batches prefer pq2_m8, including exactly eight rows. Larger
     * tensor GEMMs read f32 directly and never bind pq2_xh_buffer: avoid
     * allocating/growing an unused f16 copy on M5/M6. Test the compiled
     * pipeline, not tensor_mm, so a failed Metal 4 compile retains the
     * simdgroup fallback's scratch. */
    if (!lowp && dtype == GEIST_DTYPE_PQ2_0 && rows >= 2u && rows <= 8u) {
        metal_pq2_xh_reserve(be, 8u, n_in);
    } else if (!lowp && dtype == GEIST_DTYPE_PQ2_0 && rows > 8u &&
               st->pq2_mm_tc_pipeline == nullptr && n_out % 64u == 0u && n_in % 32u == 0u) {
        metal_pq2_xh_reserve(be, rows, n_in);
    }
    const struct metal_q4k_params params = {
            .n_in           = (uint32_t) n_in,
            .n_out          = (uint32_t) n_out,
            .rows           = (uint32_t) rows,
            .blocks_per_row = (uint32_t) (n_in / metal_quant_block_elems(dtype)),
            .x_offset       = (uint32_t) x_offset,
            .w_byte_offset  = (uint32_t) w_offset,
            .y_offset       = (uint32_t) y_offset,
            .x_row_stride   = (uint32_t) x_row_stride,
            .y_row_stride   = (uint32_t) y_row_stride,
    };

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "quant linear", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    if (lowp)
        metal_encode_pq2_lowp(st, enc, x, w, y, &params);
    else
        metal_encode_quant_linear(st, enc, x, w, y, &params, dtype, matrix);
    return metal_op_end(be, cmd, enc, "quant linear");
}

[[nodiscard]] static enum geist_status metal_rope_apply(struct geist_backend      *be,
                                                        struct geist_tensor       *x,
                                                        const struct geist_tensor *cos,
                                                        const struct geist_tensor *sin) {

    if (be == nullptr || be->state == nullptr || x == nullptr || cos == nullptr || sin == nullptr) {
        return GEIST_E_INVALID_ARG;
    }

    size_t rows = 0, heads = 0, head_dim = 0, x_offset = 0;
    size_t cos_rows = 0, cos_cols = 0, cos_offset = 0, cos_stride = 0;
    size_t sin_rows = 0, sin_cols = 0, sin_offset = 0, sin_stride = 0;
    if (!metal_tensor_is_f32_3d(x, &rows, &heads, &head_dim, &x_offset) ||
        !metal_tensor_is_f32_matrix(cos, &cos_rows, &cos_cols, &cos_offset, &cos_stride) ||
        !metal_tensor_is_f32_matrix(sin, &sin_rows, &sin_cols, &sin_offset, &sin_stride)) {
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "metal rope_apply: tensors must be F32 DENSE x[seq,heads,dim]");
        return GEIST_E_UNSUPPORTED;
    }
    /* A cos/sin row is as wide as the ROTATED block, which may be narrower
     * than the head (qwen35 rotates 64 of 256 — #432). */
    if (head_dim == 0 || (head_dim % 2u) != 0 || cos_rows != rows || sin_rows != rows ||
        cos_cols == 0 || (cos_cols % 2u) != 0 || cos_cols > head_dim || sin_cols != cos_cols ||
        cos_stride != cos_cols || sin_stride != cos_cols) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "metal rope_apply: shape mismatch");
        return GEIST_E_INVALID_ARG;
    }
    if (rows > UINT32_MAX || heads > UINT32_MAX || head_dim > UINT32_MAX || x_offset > UINT32_MAX ||
        cos_offset > UINT32_MAX || sin_offset > UINT32_MAX || rows > UINT32_MAX / heads ||
        rows * heads > UINT32_MAX / (cos_cols / 2u) || x->buffer->owner != be->state ||
        cos->buffer->owner != be->state || sin->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }

    enum geist_status s = metal_ensure(be, METAL_TAB_ATTENTION);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state            *st     = be->state;
    const struct metal_rope_params params = {
            .rows            = (uint32_t) rows,
            .heads           = (uint32_t) heads,
            .head_dim        = (uint32_t) head_dim,
            .x_offset        = (uint32_t) x_offset,
            .cos_offset      = (uint32_t) cos_offset,
            .sin_offset      = (uint32_t) sin_offset,
            .x_row_stride    = (uint32_t) (heads * head_dim),
            .rope_row_stride = (uint32_t) cos_stride,
            .rope_row_offset = 0,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "rope_apply", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_rope_rows(st, enc, x, cos, sin, &params);
    return metal_op_end(be, cmd, enc, "rope_apply");
}

/* The prefill flash kernel for a head_dim, or nullptr when none is
 * instantiated (head_dim not a multiple of 32, above 256 not of 64, or
 * above 512) or the attention tables are not built. */
static struct metal_pipeline_h *metal_flash_pipeline(const struct metal_state *st,
                                                     size_t                    head_dim) {
    if (head_dim == 0u || head_dim % 32u != 0u || head_dim / 32u > METAL_FLASH_SLOTS) {
        return nullptr;
    }
    return st->attention_flash_pipeline[head_dim / 32u - 1u];
}

/* The f32-KV flash (prefill) path below converts the live K/V rows into
 * this f16 staging on every call. #64 kept it: per call it cost 1-5 % of
 * the old flash kernel at a 320-row chunk, while a flash kernel reading the
 * F32 cache directly measured 11-14 % slower on Bonsai 2 27B (decode
 * reads the F32 cache directly). Against the 4-5x faster kernel of #91 the
 * F32-KV call is 0-12 % slower than the F16-KV one (Bonsai and Gemma 4 E2B
 * shapes, 1k-8k rows), the staging's share. It is sized for every row of the cache k
 * views (the session's context), so a growing KV length never reallocates
 * it mid-session (AGENT.md §3). A larger cache on this backend (another
 * session or model) grows it once more. */
[[nodiscard]] static enum geist_status metal_attn_kvf16_reserve(struct geist_backend      *be,
                                                                struct metal_state        *st,
                                                                const struct geist_tensor *k,
                                                                size_t                     k_off) {
    const size_t      cap = (k->buffer->bytes / sizeof(float) - k_off) * sizeof(uint16_t);
    enum geist_status s   = metal_scratch_reserve(be, cap, 0, true, &st->attn_kf16_buffer);
    if (s == GEIST_OK) {
        s = metal_scratch_reserve(be, cap, 0, true, &st->attn_vf16_buffer);
    }
    if (s != GEIST_OK) {
        metal_buffer_destroy_internal(be, st->attn_kf16_buffer);
        metal_buffer_destroy_internal(be, st->attn_vf16_buffer);
        st->attn_kf16_buffer = nullptr;
        st->attn_vf16_buffer = nullptr;
    }
    return s;
}

/* rows>1 fast path: on an F32 cache, convert K/V to persistent f16
 * staging first (one kv_append_rows_f16 dispatch); then the prefill flash
 * kernel for the head_dim instead of the scalar kernel. Serial-encoder ordering makes the
 * staging reuse across layers safe. */
[[nodiscard]] static enum geist_status metal_attention_flash_kv(struct geist_backend      *be,
                                                                struct metal_state        *st,
                                                                const struct geist_tensor *q,
                                                                const struct geist_tensor *k,
                                                                const struct geist_tensor *value,
                                                                struct geist_tensor       *out,
                                                                size_t                     q_rows,
                                                                size_t                     k_rows,
                                                                size_t                     q_heads,
                                                                size_t                     k_heads,
                                                                size_t                     head_dim,
                                                                size_t                     q_offset,
                                                                size_t sliding_window,
                                                                size_t q_off,
                                                                size_t k_off,
                                                                size_t v_off,
                                                                size_t out_off,
                                                                bool   kv_native_f16,
                                                                const struct geist_tensor *sinks) {

    const size_t kv_out = k_heads * head_dim;
    const size_t elems  = k_rows * kv_out;
    if (!kv_native_f16) {
        const enum geist_status rs = metal_attn_kvf16_reserve(be, st, k, k_off);
        if (rs != GEIST_OK) {
            return rs;
        }
    }
    struct {
        uint32_t elems, kv_out, k_offset, v_offset, k_cache_offset, v_cache_offset, q_position;
    } ap = {(uint32_t) elems, (uint32_t) kv_out, (uint32_t) k_off, (uint32_t) v_off, 0u, 0u, 0u};
    struct {
        uint32_t rows, kv_len, qh, kvh, hd, qpos, sw, qo, kco, vco, yo, so, hs;
    } fp = {(uint32_t) q_rows,
            (uint32_t) k_rows,
            (uint32_t) q_heads,
            (uint32_t) k_heads,
            (uint32_t) head_dim,
            (uint32_t) q_offset,
            (uint32_t) sliding_window,
            (uint32_t) q_off,
            kv_native_f16 ? (uint32_t) k_off : 0u,
            kv_native_f16 ? (uint32_t) v_off : 0u,
            (uint32_t) out_off,
            sinks != nullptr ? (uint32_t) (sinks->offset / sizeof(float)) : 0u,
            sinks != nullptr ? 1u : 0u};
    struct metal_buffer_h *kf16 = kv_native_f16 ? k->buffer->buffer : st->attn_kf16_buffer->buffer;
    struct metal_buffer_h *vf16 =
            kv_native_f16 ? value->buffer->buffer : st->attn_vf16_buffer->buffer;

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    if (!kv_native_f16) {
        metal_msg_send_set_pipeline(st, enc, st->kv_append_rows_f16_pipeline);
        metal_msg_send_set_buffer(st, enc, k->buffer->buffer, k->buffer->base_off, 0);
        metal_msg_send_set_buffer(st, enc, value->buffer->buffer, value->buffer->base_off, 1);
        metal_msg_send_set_buffer(
                st, enc, st->attn_kf16_buffer->buffer, st->attn_kf16_buffer->base_off, 2);
        metal_msg_send_set_buffer(
                st, enc, st->attn_vf16_buffer->buffer, st->attn_vf16_buffer->base_off, 3);
        metal_msg_send_set_bytes(st, enc, &ap, sizeof(ap), 4);
        const struct metal_size cgroups  = {(elems + 255u) / 256u, 1, 1};
        const struct metal_size cthreads = {256, 1, 1};
        metal_msg_send_dispatch(st, enc, cgroups, cthreads);
    }

    /* On the matrix units (#314) Q rows per threadgroup, 32 or 16 at
     * head_dim 512 and 576 (absorbed MLA, #487), 8 simdgroups; else 16 rows and 4 simdgroups up to
     * head_dim 256, 8 above (the Gemma global layers, head_dim 512). */
    if (st->tensor_mm) {
        (void) metal_ensure(be, METAL_TAB_TENSOR); /* not fatal: drops tensor_mm */
    }
    struct metal_pipeline_h *tc = st->tensor_mm && head_dim % 64u == 0u && head_dim / 64u <= 9u
                                          ? st->attention_flash_tc_pipeline[head_dim / 64u - 1u]
                                          : nullptr;
    const size_t             tc_rows = head_dim >= 512u ? 16u : 32u;
    metal_msg_send_set_pipeline(st, enc, tc != nullptr ? tc : metal_flash_pipeline(st, head_dim));
    metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, kf16, 0, 1);
    metal_msg_send_set_buffer(st, enc, vf16, 0, 2);
    metal_msg_send_set_buffer(st, enc, out->buffer->buffer, out->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, &fp, sizeof(fp), 4);
    /* The sink logits (#487); unread without them, so q stands in. */
    if (sinks != nullptr) {
        metal_msg_send_set_buffer(st, enc, sinks->buffer->buffer, sinks->buffer->base_off, 5);
    } else {
        metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 5);
    }
    const size_t            frows    = tc != nullptr ? tc_rows : 16u;
    const struct metal_size fgroups  = {(q_rows + frows - 1u) / frows, q_heads, 1};
    const struct metal_size fthreads = {tc != nullptr || head_dim > 256u ? 256u : 128u, 1, 1};
    metal_profile_add_dispatch(st,
                               tc != nullptr ? METAL_PROFILE_DISPATCH_ATTENTION_TC
                                             : METAL_PROFILE_DISPATCH_ATTENTION_ROWS,
                               fgroups);
    metal_msg_send_dispatch(st, enc, fgroups, fthreads);

    return metal_op_end(be, cmd, enc, "flash attention");
}

/* A split-KV decode kernel for head_dim, in slot head_dim/32 - 1: the
 * block kernels (decv) take any multiple of 32, the quad kernels (decq)
 * multiples of 128; nullptr where none is built. */
static struct metal_pipeline_h *
metal_dec_pipeline(const struct metal_state *st, size_t head_dim, bool f16, bool quad) {
    if (head_dim == 0u || head_dim % (quad ? 128u : 32u) != 0u ||
        head_dim / 32u > METAL_FLASH_SLOTS) {
        return nullptr;
    }
    struct metal_pipeline_h *const *slots =
            quad ? (f16 ? st->attention_decq_f16_pipeline : st->attention_decq_f32kv_pipeline)
                 : (f16 ? st->attention_decv_f16_pipeline : st->attention_decv_f32kv_pipeline);
    return slots[head_dim / 32u - 1u];
}

constexpr int METAL_DECQ_MAX_GROUPS = 256;

/* rows==1 (decode) fast path: the split-KV decode kernel — the scalar
 * kernel uses one threadgroup per head (8 tgs on a 32-core GPU) and its
 * cost grows linearly with kv_len. An F32 cache is read by the _f32kv
 * variant, which rounds each element to half as it loads it: the same
 * result as staging the cache to f16 first, without converting every live
 * row on every token (#64). */
[[nodiscard]] static enum geist_status metal_attention_dec_kv(struct geist_backend      *be,
                                                              struct metal_state        *st,
                                                              const struct geist_tensor *q,
                                                              const struct geist_tensor *k,
                                                              const struct geist_tensor *value,
                                                              struct geist_tensor       *out,
                                                              size_t                     k_rows,
                                                              size_t                     q_heads,
                                                              size_t                     k_heads,
                                                              size_t                     head_dim,
                                                              size_t                     q_offset,
                                                              size_t sliding_window,
                                                              size_t q_off,
                                                              size_t k_off,
                                                              size_t v_off,
                                                              size_t out_off,
                                                              bool   kv_native_f16,
                                                              const struct geist_tensor *sinks) {

    uint32_t window = (uint32_t) q_offset + 1u;
    if ((uint32_t) k_rows < window) {
        window = (uint32_t) k_rows;
    }
    if (sliding_window > 0u && (uint32_t) sliding_window < window) {
        window = (uint32_t) sliding_window;
    }
    /* The 32-key-block kernel where one is built for this head_dim and the
     * offsets keep its float4/half4 loads aligned: one split per block it
     * touches, up to 32. The per-key kernels otherwise, 16 splits at most. */
    struct metal_pipeline_h *block_pipeline =
            metal_dec_pipeline(st, head_dim, kv_native_f16, false);
    struct metal_pipeline_h *quad_pipeline = metal_dec_pipeline(st, head_dim, kv_native_f16, true);

    if ((q_off | k_off | v_off) % 4u != 0u) {
        block_pipeline = nullptr;
    }
    /* The per-key kernels below stop at 512: the scalar kernel takes a
     * wider head the block kernel cannot. */
    if (block_pipeline == nullptr && head_dim > 512u) {
        return GEIST_E_UNSUPPORTED;
    }
    if (block_pipeline == nullptr) {
        quad_pipeline = nullptr;
    }
    uint32_t nsplit = window / 32u;
    if (block_pipeline != nullptr) {
        const uint32_t hi = (uint32_t) q_offset < (uint32_t) k_rows ? (uint32_t) q_offset
                                                                    : (uint32_t) k_rows - 1u;
        nsplit            = hi / 32u - (hi + 1u - window) / 32u + 1u;
    }
    if (nsplit < 1u) {
        nsplit = 1u;
    }
    if (nsplit > (block_pipeline != nullptr ? 32u : 16u)) {
        nsplit = block_pipeline != nullptr ? 32u : 16u;
    }
    /* attention_decq's four simdgroups per block pay off while the grid is
     * small and each block's latency is the time (Gemma 4: 8 heads, 4-32
     * splits). From about 384 threadgroups on (Llama 3.2 3B or Bonsai at
     * 512 keys) its 4x the simdgroups queue up and attention_decv's
     * single-simdgroup blocks are faster (M1 Max, #196). */
    if ((size_t) nsplit * q_heads > METAL_DECQ_MAX_GROUPS) {
        quad_pipeline = nullptr;
    }
    const size_t partial_bytes = q_heads * 32u * (head_dim + 2u) * sizeof(float);
    if (metal_scratch_reserve(
                be, partial_bytes, GEIST_MEMORY_DEVICE, false, &st->attn_dec_partials_buffer) !=
        GEIST_OK) {
        return GEIST_E_BACKEND;
    }
    struct {
        uint32_t rows, kv_len, qh, kvh, hd, qpos, sw, qo, kco, vco, yo;
    } fp = {1u,
            (uint32_t) k_rows,
            (uint32_t) q_heads,
            (uint32_t) k_heads,
            (uint32_t) head_dim,
            (uint32_t) q_offset,
            (uint32_t) sliding_window,
            (uint32_t) q_off,
            (uint32_t) k_off,
            (uint32_t) v_off,
            (uint32_t) out_off};
    /* The F16 cache binds at offset 0, as before; the F32 one at its
     * base, as the staging kernel bound it. */
    const size_t k_base = kv_native_f16 ? 0u : k->buffer->base_off;
    const size_t v_base = kv_native_f16 ? 0u : value->buffer->base_off;

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    const struct metal_size threads256 = {256, 1, 1};

    /* head_dim <= 256: 8-chunk lane unroll; 256 < hd <= 512 (gemma-3n
     * full-attention layers): the 16-chunk dec512 variant. */
    const bool               wide = head_dim > 256u;
    struct metal_pipeline_h *pipeline =
            quad_pipeline != nullptr ? quad_pipeline
            : block_pipeline != nullptr
                    ? block_pipeline
                    : (kv_native_f16 ? (wide ? st->attention_dec512_f16_pipeline
                                             : st->attention_dec_f16_pipeline)
                                     : (wide ? st->attention_dec512_f32kv_pipeline
                                             : st->attention_dec_f32kv_pipeline));
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, k->buffer->buffer, k_base, 1);
    metal_msg_send_set_buffer(st, enc, value->buffer->buffer, v_base, 2);
    metal_msg_send_set_buffer(st,
                              enc,
                              st->attn_dec_partials_buffer->buffer,
                              st->attn_dec_partials_buffer->base_off,
                              3);
    metal_msg_send_set_bytes(st, enc, &fp, sizeof(fp), 4);
    metal_msg_send_set_bytes(st, enc, &nsplit, sizeof(nsplit), 5);
    const struct metal_size dgroups   = {nsplit, q_heads, 1};
    const struct metal_size threads32 = {32, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ATTENTION_ROWS, dgroups);
    const struct metal_size threads128 = {128, 1, 1};
    metal_msg_send_dispatch(st,
                            enc,
                            dgroups,
                            quad_pipeline != nullptr    ? threads128
                            : block_pipeline != nullptr ? threads32
                                                        : threads256);

    const uint32_t cb[6] = {(uint32_t) q_heads,
                            (uint32_t) head_dim,
                            nsplit,
                            (uint32_t) out_off,
                            sinks != nullptr ? (uint32_t) (sinks->offset / sizeof(float)) : 0u,
                            sinks != nullptr ? 1u : 0u};
    metal_msg_send_set_pipeline(st, enc, st->attention_dec_combine_pipeline);
    metal_msg_send_set_buffer(st,
                              enc,
                              st->attn_dec_partials_buffer->buffer,
                              st->attn_dec_partials_buffer->base_off,
                              0);
    metal_msg_send_set_buffer(st, enc, out->buffer->buffer, out->buffer->base_off, 1);
    metal_msg_send_set_bytes(st, enc, cb, sizeof(cb), 2);
    /* The sink logits (#487) join the softmax here; q stands in without. */
    if (sinks != nullptr) {
        metal_msg_send_set_buffer(st, enc, sinks->buffer->buffer, sinks->buffer->base_off, 3);
    } else {
        metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 3);
    }
    const struct metal_size ggroups   = {(head_dim + 63u) / 64u, q_heads, 1};
    const struct metal_size threads64 = {64, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ATTENTION_ROWS, ggroups);
    metal_msg_send_dispatch(st, enc, ggroups, threads64);

    return metal_op_end(be, cmd, enc, "decode attention");
}

/* Fused two-weight matvec (vtbl slot linear_t_pair): same structure as
 * ffn_gate_up but with a raw two-output epilogue — one activation pass
 * feeds both weights (used for the k/v projections, which share shape).
 * rows==1 + Q4_K + equal shapes only. */
[[nodiscard]] static enum geist_status metal_linear_t_pair(struct geist_backend      *be,
                                                           const struct geist_tensor *x,
                                                           const struct geist_weight *w0,
                                                           const struct geist_tensor *t_w0,
                                                           const struct geist_weight *w1,
                                                           const struct geist_tensor *t_w1,
                                                           size_t                     m,
                                                           struct geist_tensor       *y0,
                                                           struct geist_tensor       *y1) {

    if (be == nullptr || be->state == nullptr || x == nullptr || w0 == nullptr || t_w0 == nullptr ||
        w1 == nullptr || t_w1 == nullptr || y0 == nullptr || y1 == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    if (m != 1u || w0->dtype != GEIST_DTYPE_Q4_K || w1->dtype != GEIST_DTYPE_Q4_K) {
        return GEIST_E_UNSUPPORTED;
    }
    size_t rows = 0, d_in = 0, x_off = 0, x_stride = 0;
    size_t a_out = 0, a_in = 0, a_woff = 0;
    size_t b_out = 0, b_in = 0, b_woff = 0;
    size_t y0_rows = 0, y0_cols = 0, y0_off = 0, y0_stride = 0;
    size_t y1_rows = 0, y1_cols = 0, y1_off = 0, y1_stride = 0;
    if (!metal_tensor_is_f32_rows(x, &rows, &d_in, &x_off, &x_stride) ||
        !metal_tensor_is_quant_matrix(t_w0, GEIST_DTYPE_Q4_K, &a_out, &a_in, &a_woff) ||
        !metal_tensor_is_quant_matrix(t_w1, GEIST_DTYPE_Q4_K, &b_out, &b_in, &b_woff) ||
        !metal_tensor_is_f32_rows(y0, &y0_rows, &y0_cols, &y0_off, &y0_stride) ||
        !metal_tensor_is_f32_rows(y1, &y1_rows, &y1_cols, &y1_off, &y1_stride) || rows != 1u ||
        a_in != d_in || b_in != d_in || b_out != a_out || (d_in % 256u) != 0u || y0_rows != rows ||
        y1_rows != rows || y0_cols != a_out || y1_cols != a_out || y0_stride != y1_stride) {
        return GEIST_E_UNSUPPORTED;
    }
    if (d_in > UINT32_MAX || a_out > UINT32_MAX || x_off > UINT32_MAX || a_woff > UINT32_MAX ||
        b_woff > UINT32_MAX || y0_off > UINT32_MAX || y1_off > UINT32_MAX ||
        x->buffer->owner != be->state || t_w0->buffer->owner != be->state ||
        t_w1->buffer->owner != be->state || y0->buffer->owner != be->state ||
        y1->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st = be->state;
    if (st->q4k_pair_n4_pipeline == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const struct metal_q4k_gate_up_params params = {
            .n_in               = (uint32_t) d_in,
            .n_out              = (uint32_t) a_out,
            .rows               = (uint32_t) rows,
            .blocks_per_row     = (uint32_t) (d_in / 256u),
            .x_offset           = (uint32_t) x_off,
            .gate_w_byte_offset = (uint32_t) a_woff,
            .up_w_byte_offset   = (uint32_t) b_woff,
            .gate_y_offset      = (uint32_t) y0_off,
            .up_y_offset        = (uint32_t) y1_off,
            .x_row_stride       = (uint32_t) x_stride,
            .y_row_stride       = (uint32_t) y0_stride,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, st->q4k_pair_n4_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, t_w0->buffer->buffer, t_w0->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, t_w1->buffer->buffer, t_w1->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, y0->buffer->buffer, y0->buffer->base_off, 3);
    metal_msg_send_set_buffer(st, enc, y1->buffer->buffer, y1->buffer->base_off, 4);
    metal_msg_send_set_bytes(st, enc, &params, sizeof(params), 5);
    const struct metal_size groups  = {(uint32_t) ((a_out + 3u) / 4u), (uint32_t) rows, 1};
    const struct metal_size threads = {METAL_Q4K_N4_THREADS, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_Q4K_QK_BASE, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    return metal_op_end(be, cmd, enc, nullptr);
}

/* A weight the fused decode matvecs take (#17): Q4_K, Q6_K or Q8_0, with
 * its shape, byte offset, blocks per row and the output rows one
 * threadgroup of its matvec kernel covers. False for anything else. */
struct metal_mv_weight {
    enum geist_dtype dtype;
    size_t           n_out;
    size_t           n_in;
    size_t           offset;
    uint32_t         blocks_per_row;
    uint32_t         tg_rows;
};

static bool metal_mv_weight_of(const struct geist_tensor *t, struct metal_mv_weight *out) {
    if (t == nullptr) {
        return false;
    }
    size_t block = 0;
    bool   ok    = false;
    switch ((enum geist_dtype) t->dtype) {
    case GEIST_DTYPE_Q4_K:
        ok = metal_tensor_is_quant_matrix(
                t, GEIST_DTYPE_Q4_K, &out->n_out, &out->n_in, &out->offset);
        block        = Q4_K_BLOCK_ELEMS;
        out->tg_rows = 4u;
        break;
    case GEIST_DTYPE_Q6_K:
        ok = metal_tensor_is_quant_matrix(
                t, GEIST_DTYPE_Q6_K, &out->n_out, &out->n_in, &out->offset);
        block        = Q6_K_BLOCK_ELEMS;
        out->tg_rows = 4u;
        break;
    case GEIST_DTYPE_Q8_0:
        ok = metal_tensor_is_quant_matrix(
                t, GEIST_DTYPE_Q8_0, &out->n_out, &out->n_in, &out->offset);
        block        = 32u;
        out->tg_rows = 8u;
        break;
    case GEIST_DTYPE_F32:
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_0:
    case GEIST_DTYPE_Q4_1:
    case GEIST_DTYPE_Q3_K:
    case GEIST_DTYPE_Q5_K:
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
    if (!ok || out->n_in > UINT32_MAX || out->n_out > UINT32_MAX || out->offset > UINT32_MAX) {
        return false;
    }
    out->dtype          = (enum geist_dtype) t->dtype;
    out->blocks_per_row = (uint32_t) (out->n_in / block);
    return true;
}

/* Fused FFN gate+up matvec (vtbl slots ffn_gate_up and ffn_gate_up_silu):
 * llama mul_mv structure, both weights against one activation pass,
 * act(g)*u written directly, act gelu or silu. rows==1 (decode), Q4_K or
 * Q8_0; prefill keeps the GEMMs. */
[[nodiscard]] static enum geist_status metal_gate_up(struct geist_backend      *be,
                                                     const struct geist_tensor *x,
                                                     const struct geist_tensor *gate_w,
                                                     const struct geist_tensor *up_w,
                                                     struct geist_tensor       *y,
                                                     bool                       silu) {

    if (be == nullptr || be->state == nullptr || x == nullptr || gate_w == nullptr ||
        up_w == nullptr || y == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t                 rows = 0, d_in = 0, x_off = 0, x_stride = 0;
    size_t                 y_rows = 0, y_cols = 0, y_off = 0, y_stride = 0;
    struct metal_mv_weight g = {0}, u = {0};
    if (!metal_tensor_is_f32_rows(x, &rows, &d_in, &x_off, &x_stride) ||
        !metal_mv_weight_of(gate_w, &g) || !metal_mv_weight_of(up_w, &u) ||
        !metal_tensor_is_f32_rows(y, &y_rows, &y_cols, &y_off, &y_stride) ||
        rows != 1u || /* decode only: matvec-structured kernel */
        g.dtype != u.dtype || g.dtype == GEIST_DTYPE_Q6_K || g.n_in != d_in || u.n_in != d_in ||
        u.n_out != g.n_out || y_rows != rows || y_cols != g.n_out) {
        return GEIST_E_UNSUPPORTED;
    }
    if (d_in > UINT32_MAX || x_off > UINT32_MAX || y_off > UINT32_MAX ||
        x->buffer->owner != be->state || gate_w->buffer->owner != be->state ||
        up_w->buffer->owner != be->state || y->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st  = be->state;
    const bool          q4k = g.dtype == GEIST_DTYPE_Q4_K;
    /* The half-simdgroup layout wherever linear_t takes matvec_q4k_h, so
     * the SwiGLU kernel stays bit-identical to two linear_t and silu_mul. */
    struct metal_pipeline_h *const h_pipeline =
            silu ? st->q4k_gate_up_silu_h_pipeline : st->q4k_gate_up_h_pipeline;
    const bool half_rows = q4k && (!silu || st->q4k_h_pipeline != nullptr) &&
                           metal_q4k_half_rows(h_pipeline, (uint32_t) d_in, (uint32_t) g.n_out);
    struct metal_pipeline_h *const pipeline =
            half_rows ? h_pipeline
            : q4k     ? (silu ? st->q4k_gate_up_silu_n4_pipeline : st->q4k_gate_up_n4_pipeline)
                      : (silu ? st->q80_gate_up_silu_n4_pipeline : st->q80_gate_up_n4_pipeline);
    const uint32_t tg_rows = half_rows ? 8u : g.tg_rows;
    if (pipeline == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const struct metal_q4k_gate_up_params params = {
            .n_in               = (uint32_t) d_in,
            .n_out              = (uint32_t) g.n_out,
            .rows               = (uint32_t) rows,
            .blocks_per_row     = g.blocks_per_row,
            .x_offset           = (uint32_t) x_off,
            .gate_w_byte_offset = (uint32_t) g.offset,
            .up_w_byte_offset   = (uint32_t) u.offset,
            .gate_y_offset      = (uint32_t) y_off,
            .up_y_offset        = (uint32_t) y_off, /* unused by the epilogue kernel */
            .x_row_stride       = (uint32_t) x_stride,
            .y_row_stride       = (uint32_t) y_stride,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, gate_w->buffer->buffer, gate_w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, up_w->buffer->buffer, up_w->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 3);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 4);
    metal_msg_send_set_bytes(st, enc, &params, sizeof(params), 5);
    const struct metal_size groups = {
            (uint32_t) ((g.n_out + tg_rows - 1u) / tg_rows), (uint32_t) rows, 1};
    const struct metal_size threads = {METAL_Q4K_N4_THREADS, 1, 1};
    metal_profile_add_dispatch(st,
                               q4k ? METAL_PROFILE_DISPATCH_Q4K_GATE_UP_N4
                                   : METAL_PROFILE_DISPATCH_Q80_GATE_UP,
                               groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    return metal_op_end(be, cmd, enc, nullptr);
}

[[nodiscard]] static enum geist_status metal_ffn_gate_up(struct geist_backend      *be,
                                                         const struct geist_tensor *x,
                                                         const struct geist_tensor *gate_w,
                                                         const struct geist_tensor *up_w,
                                                         struct geist_tensor       *y) {
    return metal_gate_up(be, x, gate_w, up_w, y, false);
}

[[nodiscard]] static enum geist_status metal_ffn_gate_up_silu(struct geist_backend      *be,
                                                              const struct geist_tensor *x,
                                                              const struct geist_tensor *gate_w,
                                                              const struct geist_tensor *up_w,
                                                              struct geist_tensor       *y) {
    return metal_gate_up(be, x, gate_w, up_w, y, true);
}

/* The mv3 kernel for a q/k/v dtype triple; nullptr where none is built. */
static struct metal_pipeline_h *metal_mv3_pipeline(const struct metal_state *st,
                                                   enum geist_dtype          a,
                                                   enum geist_dtype          b,
                                                   enum geist_dtype          c,
                                                   bool                      a_half) {
    if (a == GEIST_DTYPE_Q4_K && b == GEIST_DTYPE_Q4_K && c == GEIST_DTYPE_Q4_K) {
        return a_half ? st->mv3_q4k_h_q4k_q4k_pipeline : st->mv3_q4k_q4k_q4k_pipeline;
    }
    if (a == GEIST_DTYPE_Q4_K && b == GEIST_DTYPE_Q4_K && c == GEIST_DTYPE_Q6_K) {
        return a_half ? st->mv3_q4k_h_q4k_q6k_pipeline : st->mv3_q4k_q4k_q6k_pipeline;
    }
    if (a == GEIST_DTYPE_Q8_0 && b == GEIST_DTYPE_Q8_0 && c == GEIST_DTYPE_Q8_0) {
        return st->mv3_q80_q80_q80_pipeline;
    }
    return nullptr;
}

/* Fused three-weight decode linear (vtbl slot linear_t_triple, #17): q, k
 * and v of a decode step in one dispatch. The grid is the three matvecs'
 * threadgroups side by side and each runs its own weight's matvec body, so
 * the weights may differ in dtype and shape (Gemma 4 E2B: q, k Q4_K, v
 * Q6_K) and every output keeps the matvec kernel's bits. m == 1 and the
 * dtype triples metal_mv3_pipeline knows; GEIST_E_UNSUPPORTED otherwise,
 * before anything is encoded. */
[[nodiscard]] static enum geist_status metal_linear_t_triple(struct geist_backend      *be,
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
    if (be == nullptr || be->state == nullptr || x == nullptr || w0 == nullptr || w1 == nullptr ||
        w2 == nullptr || y0 == nullptr || y1 == nullptr || y2 == nullptr || m != 1u) {
        return GEIST_E_UNSUPPORTED;
    }
    const struct geist_tensor *const tw[3] = {t_w0, t_w1, t_w2};
    const struct geist_weight *const ww[3] = {w0, w1, w2};
    struct geist_tensor *const       ty[3] = {y0, y1, y2};
    size_t                           rows = 0, d_in = 0, x_off = 0, x_stride = 0;
    if (!metal_tensor_is_f32_rows(x, &rows, &d_in, &x_off, &x_stride) || rows != 1u ||
        x_off > UINT32_MAX || x->buffer->owner != be->state) {
        return GEIST_E_UNSUPPORTED;
    }
    struct metal_mv_weight  mw[3];
    struct metal_q4k_params p[3];
    uint32_t                groups[3];
    for (size_t i = 0; i < 3; i++) {
        size_t y_rows = 0, y_cols = 0, y_off = 0, y_stride = 0;
        if (!metal_mv_weight_of(tw[i], &mw[i]) || (uint16_t) mw[i].dtype != ww[i]->dtype ||
            mw[i].n_in != d_in || mw[i].n_out < 4u ||
            !metal_tensor_is_f32_rows(ty[i], &y_rows, &y_cols, &y_off, &y_stride) || y_rows != 1u ||
            y_cols != mw[i].n_out || y_off > UINT32_MAX || tw[i]->buffer->owner != be->state ||
            ty[i]->buffer->owner != be->state) {
            return GEIST_E_UNSUPPORTED;
        }
        p[i] = (struct metal_q4k_params) {
                .n_in           = (uint32_t) d_in,
                .n_out          = (uint32_t) mw[i].n_out,
                .rows           = 1u,
                .blocks_per_row = mw[i].blocks_per_row,
                .x_offset       = (uint32_t) x_off,
                .w_byte_offset  = (uint32_t) mw[i].offset,
                .y_offset       = (uint32_t) y_off,
                .x_row_stride   = (uint32_t) d_in,
                .y_row_stride   = (uint32_t) mw[i].n_out,
        };
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st = be->state;
    /* The first weight (q) in matvec_q4k_h's layout where linear_t would
     * take that kernel, 8 rows per threadgroup (#196). */
    const bool a_half = mw[0].dtype == GEIST_DTYPE_Q4_K &&
                        metal_q4k_half_rows(st->q4k_h_pipeline, (uint32_t) d_in, p[0].n_out);
    /* k and v run the n4 layout only: where linear_t would take
     * matvec_q4k_h for them, decline, so the triple never differs from
     * three linear_t. */
    for (size_t i = 1; i < 3; i++) {
        if (mw[i].dtype == GEIST_DTYPE_Q4_K &&
            metal_q4k_half_rows(st->q4k_h_pipeline, (uint32_t) d_in, p[i].n_out)) {
            return GEIST_E_UNSUPPORTED;
        }
    }
    for (size_t i = 0; i < 3; i++) {
        const uint32_t tg_rows = i == 0 && a_half ? 8u : mw[i].tg_rows;
        groups[i]              = (uint32_t) ((mw[i].n_out + tg_rows - 1u) / tg_rows);
    }
    struct metal_pipeline_h *const pipeline =
            metal_mv3_pipeline(st, mw[0].dtype, mw[1].dtype, mw[2].dtype, a_half);
    if (pipeline == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    /* struct T3 in metal_mv3_head */
    const struct {
        uint32_t                g1, g2;
        struct metal_q4k_params p0, p1, p2;
    } t3 = {groups[0], groups[0] + groups[1], p[0], p[1], p[2]};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    for (size_t i = 0; i < 3; i++) {
        metal_msg_send_set_buffer(
                st, enc, tw[i]->buffer->buffer, tw[i]->buffer->base_off, 1u + (uint32_t) i);
        metal_msg_send_set_buffer(
                st, enc, ty[i]->buffer->buffer, ty[i]->buffer->base_off, 4u + (uint32_t) i);
    }
    metal_msg_send_set_bytes(st, enc, &t3, sizeof(t3), 7);
    const struct metal_size grid    = {t3.g2 + groups[2], 1, 1};
    const struct metal_size threads = {METAL_Q4K_N4_THREADS, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_QKV3, grid);
    metal_msg_send_dispatch(st, enc, grid, threads);
    return metal_op_end(be, cmd, enc, nullptr);
}

/* Fused gemma attention q/k/v prep (vtbl slot): q_norm_rope_rows for q,
 * kv_norm_append_rows{,_f16} for k+v (norm + RoPE + cache append in one
 * dispatch): two dispatches for up to six decomposed ops. */
[[nodiscard]] static enum geist_status metal_attn_qkv_prep(struct geist_backend      *be,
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

    if (be == nullptr || be->state == nullptr || q == nullptr || q_norm_w == nullptr ||
        cos == nullptr || sin == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    const bool has_kv = k != nullptr;
    if (has_kv && (v == nullptr || k_norm_w == nullptr || v_norm_w == nullptr ||
                   k_cache == nullptr || v_cache == nullptr)) {
        return GEIST_E_INVALID_ARG;
    }
    size_t rows = 0, q_heads = 0, hd = 0, q_off = 0;
    size_t c_rows = 0, c_cols = 0, c_off = 0, c_stride = 0;
    size_t s_rows = 0, s_cols = 0, s_off = 0, s_stride = 0;
    size_t qw_n = 0, qw_off = 0;
    if (!metal_tensor_is_f32_3d(q, &rows, &q_heads, &hd, &q_off) ||
        !metal_tensor_is_f32_matrix(cos, &c_rows, &c_cols, &c_off, &c_stride) ||
        !metal_tensor_is_f32_matrix(sin, &s_rows, &s_cols, &s_off, &s_stride) ||
        !metal_tensor_is_f32_vector(q_norm_w, &qw_n, &qw_off) || hd == 0 || (hd % 2u) != 0 ||
        qw_n != hd || c_rows != rows || s_rows != rows || c_cols != hd || s_cols != hd ||
        c_stride != hd || s_stride != hd) {
        return GEIST_E_UNSUPPORTED;
    }
    size_t k_rows = 0, kv_heads = 0, k_hd = 0, k_off = 0;
    size_t v_rows = 0, v_heads = 0, v_hd = 0, v_off = 0;
    size_t kc_rows = 0, kc_heads = 0, kc_hd = 0, kc_off = 0;
    size_t vc_rows = 0, vc_heads = 0, vc_hd = 0, vc_off = 0;
    size_t kw_n = 0, kw_off = 0, vw_n = 0, vw_off = 0;
    bool   cache_f16 = false;
    if (has_kv) {
        if (!metal_tensor_is_f32_3d(k, &k_rows, &kv_heads, &k_hd, &k_off) ||
            !metal_tensor_is_f32_3d(v, &v_rows, &v_heads, &v_hd, &v_off) ||
            !metal_tensor_is_f32_vector(k_norm_w, &kw_n, &kw_off) ||
            !metal_tensor_is_f32_vector(v_norm_w, &vw_n, &vw_off) || k_rows != rows ||
            v_rows != rows || v_heads != kv_heads || k_hd != hd || v_hd != hd || kw_n != hd ||
            vw_n != hd) {
            return GEIST_E_UNSUPPORTED;
        }
        const bool cache_f32 =
                metal_tensor_is_f32_3d(k_cache, &kc_rows, &kc_heads, &kc_hd, &kc_off) &&
                metal_tensor_is_f32_3d(v_cache, &vc_rows, &vc_heads, &vc_hd, &vc_off);
        cache_f16 = !cache_f32 &&
                    metal_tensor_is_f16_3d(k_cache, &kc_rows, &kc_heads, &kc_hd, &kc_off) &&
                    metal_tensor_is_f16_3d(v_cache, &vc_rows, &vc_heads, &vc_hd, &vc_off);
        if ((!cache_f32 && !cache_f16) || kc_heads != kv_heads || vc_heads != kv_heads ||
            kc_hd != hd || vc_hd != hd || kc_rows < q_position + rows ||
            vc_rows < q_position + rows) {
            return GEIST_E_UNSUPPORTED;
        }
    }
    if (rows > UINT32_MAX || q_heads > UINT32_MAX || hd > UINT32_MAX || q_off > UINT32_MAX ||
        c_off > UINT32_MAX || s_off > UINT32_MAX || qw_off > UINT32_MAX ||
        q_position > UINT32_MAX || q->buffer->owner != be->state ||
        cos->buffer->owner != be->state || sin->buffer->owner != be->state ||
        q_norm_w->buffer->owner != be->state ||
        (has_kv && (k_off > UINT32_MAX || v_off > UINT32_MAX || kc_off > UINT32_MAX ||
                    vc_off > UINT32_MAX || kw_off > UINT32_MAX || vw_off > UINT32_MAX ||
                    k->buffer->owner != be->state || v->buffer->owner != be->state ||
                    k_norm_w->buffer->owner != be->state || v_norm_w->buffer->owner != be->state ||
                    k_cache->buffer->owner != be->state || v_cache->buffer->owner != be->state))) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_ATTENTION);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state      *st = be->state;
    struct metal_pipeline_h *kv_pipeline =
            cache_f16 ? st->kv_norm_append_rows_f16_pipeline : st->kv_norm_append_rows_pipeline;
    if (st->q_norm_rope_rows_pipeline == nullptr || (has_kv && kv_pipeline == nullptr)) {
        return GEIST_E_UNSUPPORTED;
    }
    struct {
        uint32_t rows, heads, hd, xo, wo, co, so, xs, rs, ro;
        float    eps;
    } nr = {(uint32_t) rows,
            (uint32_t) q_heads,
            (uint32_t) hd,
            (uint32_t) q_off,
            (uint32_t) qw_off,
            (uint32_t) c_off,
            (uint32_t) s_off,
            (uint32_t) (q_heads * hd),
            (uint32_t) hd,
            0u,
            eps};
    struct {
        uint32_t rows, heads, hd, xo, wo, co, so, cao, xs, rs, ro, qp;
        float    eps;
    } kp = {(uint32_t) rows,
            (uint32_t) kv_heads,
            (uint32_t) hd,
            (uint32_t) k_off,
            (uint32_t) kw_off,
            (uint32_t) c_off,
            (uint32_t) s_off,
            (uint32_t) kc_off,
            (uint32_t) (kv_heads * hd),
            (uint32_t) hd,
            0u,
            (uint32_t) q_position,
            eps};
    struct {
        uint32_t rows, heads, hd, xo, wo, cao, xs, qp;
        float    eps;
    } vp = {(uint32_t) rows,
            (uint32_t) kv_heads,
            (uint32_t) hd,
            (uint32_t) v_off,
            (uint32_t) vw_off,
            (uint32_t) vc_off,
            (uint32_t) (kv_heads * hd),
            (uint32_t) q_position,
            eps};

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    const struct metal_size threads256 = {256, 1, 1};
    metal_msg_send_set_pipeline(st, enc, st->q_norm_rope_rows_pipeline);
    metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, q_norm_w->buffer->buffer, q_norm_w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, cos->buffer->buffer, cos->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, sin->buffer->buffer, sin->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, &nr, sizeof(nr), 4);
    const struct metal_size qgroups = {(uint32_t) rows, (uint32_t) q_heads, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_Q_NORM_ROPE, qgroups);
    metal_msg_send_dispatch(st, enc, qgroups, threads256);

    if (has_kv) {
        metal_msg_send_set_pipeline(st, enc, kv_pipeline);
        metal_msg_send_set_buffer(st, enc, k->buffer->buffer, k->buffer->base_off, 0);
        metal_msg_send_set_buffer(st, enc, v->buffer->buffer, v->buffer->base_off, 1);
        metal_msg_send_set_buffer(st, enc, k_norm_w->buffer->buffer, k_norm_w->buffer->base_off, 2);
        metal_msg_send_set_buffer(st, enc, v_norm_w->buffer->buffer, v_norm_w->buffer->base_off, 3);
        metal_msg_send_set_buffer(st, enc, cos->buffer->buffer, cos->buffer->base_off, 4);
        metal_msg_send_set_buffer(st, enc, sin->buffer->buffer, sin->buffer->base_off, 5);
        metal_msg_send_set_buffer(st, enc, k_cache->buffer->buffer, k_cache->buffer->base_off, 6);
        metal_msg_send_set_buffer(st, enc, v_cache->buffer->buffer, v_cache->buffer->base_off, 7);
        metal_msg_send_set_bytes(st, enc, &kp, sizeof(kp), 8);
        metal_msg_send_set_bytes(st, enc, &vp, sizeof(vp), 9);
        const struct metal_size kvgroups = {(uint32_t) rows, (uint32_t) kv_heads, 1};
        metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_KV_NORM_APPEND, kvgroups);
        metal_msg_send_dispatch(st, enc, kvgroups, threads256);
    }

    return metal_op_end(be, cmd, enc, nullptr);
}

/* Fused Llama / Qwen3 attention prep (vtbl slot attn_rope_append, #17):
 * rope_append_rows{,_f16}, one dispatch for what were the q/k norms, the
 * two RoPEs, the q scale and the KV append. */
[[nodiscard]] static enum geist_status metal_attn_rope_append(struct geist_backend      *be,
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
    if (be == nullptr || be->state == nullptr || q == nullptr || k == nullptr || v == nullptr ||
        cos == nullptr || sin == nullptr || k_cache == nullptr || v_cache == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t rows = 0, q_heads = 0, hd = 0, q_off = 0;
    size_t k_rows = 0, kv_heads = 0, k_hd = 0, k_off = 0;
    size_t v_rows = 0, v_heads = 0, v_hd = 0, v_off = 0;
    size_t c_rows = 0, n_rot = 0, c_off = 0, c_stride = 0;
    size_t s_rows = 0, s_cols = 0, s_off = 0, s_stride = 0;
    size_t qw_n = 0, qw_off = 0, kw_n = 0, kw_off = 0;
    size_t kc_rows = 0, kc_heads = 0, kc_hd = 0, kc_off = 0;
    size_t vc_rows = 0, vc_heads = 0, vc_hd = 0, vc_off = 0;
    if (!metal_tensor_is_f32_3d(q, &rows, &q_heads, &hd, &q_off) ||
        !metal_tensor_is_f32_3d(k, &k_rows, &kv_heads, &k_hd, &k_off) ||
        !metal_tensor_is_f32_3d(v, &v_rows, &v_heads, &v_hd, &v_off) ||
        !metal_tensor_is_f32_matrix(cos, &c_rows, &n_rot, &c_off, &c_stride) ||
        !metal_tensor_is_f32_matrix(sin, &s_rows, &s_cols, &s_off, &s_stride) ||
        (q_norm_w != nullptr && !metal_tensor_is_f32_vector(q_norm_w, &qw_n, &qw_off)) ||
        (k_norm_w != nullptr && !metal_tensor_is_f32_vector(k_norm_w, &kw_n, &kw_off)) || hd == 0 ||
        hd > 512u || n_rot == 0 || (n_rot % 2u) != 0 || n_rot > hd || k_rows != rows ||
        v_rows != rows || v_heads != kv_heads || k_hd != hd || v_hd != hd || c_rows != rows ||
        s_rows != rows || s_cols != n_rot || c_stride != n_rot || s_stride != n_rot ||
        (q_norm_w != nullptr && qw_n != hd) || (k_norm_w != nullptr && kw_n != hd)) {
        return GEIST_E_UNSUPPORTED;
    }
    const bool cache_f32 = metal_tensor_is_f32_3d(k_cache, &kc_rows, &kc_heads, &kc_hd, &kc_off) &&
                           metal_tensor_is_f32_3d(v_cache, &vc_rows, &vc_heads, &vc_hd, &vc_off);
    const bool cache_f16 = !cache_f32 &&
                           metal_tensor_is_f16_3d(k_cache, &kc_rows, &kc_heads, &kc_hd, &kc_off) &&
                           metal_tensor_is_f16_3d(v_cache, &vc_rows, &vc_heads, &vc_hd, &vc_off);
    if ((!cache_f32 && !cache_f16) || kc_heads != kv_heads || vc_heads != kv_heads || kc_hd != hd ||
        vc_hd != hd || kc_rows < q_position + rows || vc_rows < q_position + rows) {
        return GEIST_E_UNSUPPORTED;
    }
    if (rows > UINT32_MAX || q_heads + kv_heads > UINT32_MAX || q_off > UINT32_MAX ||
        k_off > UINT32_MAX || v_off > UINT32_MAX || c_off > UINT32_MAX || s_off > UINT32_MAX ||
        qw_off > UINT32_MAX || kw_off > UINT32_MAX || kc_off > UINT32_MAX || vc_off > UINT32_MAX ||
        q_position > UINT32_MAX || q->buffer->owner != be->state || k->buffer->owner != be->state ||
        v->buffer->owner != be->state || cos->buffer->owner != be->state ||
        sin->buffer->owner != be->state || k_cache->buffer->owner != be->state ||
        v_cache->buffer->owner != be->state ||
        (q_norm_w != nullptr && q_norm_w->buffer->owner != be->state) ||
        (k_norm_w != nullptr && k_norm_w->buffer->owner != be->state)) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_ATTENTION);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state            *st = be->state;
    struct metal_pipeline_h *const pipeline =
            cache_f16 ? st->rope_append_rows_f16_pipeline : st->rope_append_rows_pipeline;
    if (pipeline == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    /* struct RA in metal_rope_append_source */
    const struct {
        uint32_t rows, qh, kvh, hd, nrot, qo, ko, vo, qwo, kwo, co, so, kco, vco, qp, qn, kn, qsc;
        float    eps, qs;
    } ra = {(uint32_t) rows,
            (uint32_t) q_heads,
            (uint32_t) kv_heads,
            (uint32_t) hd,
            (uint32_t) n_rot,
            (uint32_t) q_off,
            (uint32_t) k_off,
            (uint32_t) v_off,
            (uint32_t) qw_off,
            (uint32_t) kw_off,
            (uint32_t) c_off,
            (uint32_t) s_off,
            (uint32_t) kc_off,
            (uint32_t) vc_off,
            (uint32_t) q_position,
            q_norm_w != nullptr,
            k_norm_w != nullptr,
            q_scale != 1.0f,
            eps,
            q_scale};
    /* Unused weight slots bind q: the kernel reads them only under qn/kn. */
    const struct geist_tensor *qw = q_norm_w != nullptr ? q_norm_w : q;
    const struct geist_tensor *kw = k_norm_w != nullptr ? k_norm_w : q;

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, pipeline);
    metal_msg_send_set_buffer(st, enc, q->buffer->buffer, q->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, k->buffer->buffer, k->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, v->buffer->buffer, v->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, qw->buffer->buffer, qw->buffer->base_off, 3);
    metal_msg_send_set_buffer(st, enc, kw->buffer->buffer, kw->buffer->base_off, 4);
    metal_msg_send_set_buffer(st, enc, cos->buffer->buffer, cos->buffer->base_off, 5);
    metal_msg_send_set_buffer(st, enc, sin->buffer->buffer, sin->buffer->base_off, 6);
    metal_msg_send_set_buffer(st, enc, k_cache->buffer->buffer, k_cache->buffer->base_off, 7);
    metal_msg_send_set_buffer(st, enc, v_cache->buffer->buffer, v_cache->buffer->base_off, 8);
    metal_msg_send_set_bytes(st, enc, &ra, sizeof(ra), 9);
    const struct metal_size groups  = {(uint32_t) rows, (uint32_t) (q_heads + kv_heads), 1};
    const struct metal_size threads = {256, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ROPE_APPEND, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    return metal_op_end(be, cmd, enc, nullptr);
}

/* Fused gemma-3n PLE block (vtbl slot), decode fast path: two dispatches
 * (ple_gate_f32: gate GEMV + gelu*ple; ple_proj_norm_f32: proj GEMV +
 * rmsnorm + residual add) replace four decomposed ops. rows==1 and F32
 * weights only — the kernels are naive GEMVs; prefill keeps the mm_sg
 * GEMM path via the decomposed fallback. */
[[nodiscard]] static enum geist_status metal_ple_block(struct geist_backend      *be,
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

    if (be == nullptr || be->state == nullptr || x == nullptr || gate_w == nullptr ||
        ple_in == nullptr || proj_w == nullptr || res == nullptr || gate_scratch == nullptr ||
        proj_scratch == nullptr || y == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t rows = 0, d_in = 0, x_off = 0, x_stride = 0;
    size_t g_rows = 0, g_cols = 0, g_off = 0, g_stride = 0;
    size_t p_rows = 0, p_cols = 0, p_off = 0, p_stride = 0;
    size_t r_rows = 0, r_cols = 0, r_off = 0, r_stride = 0;
    size_t y_rows = 0, y_cols = 0, y_off = 0, y_stride = 0;
    size_t ps_rows = 0, ps_cols = 0, ps_off = 0, ps_stride = 0;
    size_t hpl = 0, gw_in = 0, gw_off = 0, gw_stride = 0;
    size_t d_model = 0, pw_in = 0, pw_off = 0, pw_stride = 0;
    size_t nw_n = 0, nw_off = 0;
    if (!metal_tensor_is_f32_rows(x, &rows, &d_in, &x_off, &x_stride) ||
        !metal_tensor_is_f32_matrix(gate_w, &hpl, &gw_in, &gw_off, &gw_stride) ||
        !metal_tensor_is_f32_rows(ple_in, &p_rows, &p_cols, &p_off, &p_stride) ||
        !metal_tensor_is_f32_matrix(proj_w, &d_model, &pw_in, &pw_off, &pw_stride) ||
        gw_stride != gw_in || pw_stride != pw_in || /* kernels assume dense */
        !metal_tensor_is_f32_rows(res, &r_rows, &r_cols, &r_off, &r_stride) ||
        (norm_w != nullptr && !metal_tensor_is_f32_vector(norm_w, &nw_n, &nw_off)) ||
        !metal_tensor_is_f32_rows(gate_scratch, &g_rows, &g_cols, &g_off, &g_stride) ||
        !metal_tensor_is_f32_rows(proj_scratch, &ps_rows, &ps_cols, &ps_off, &ps_stride) ||
        !metal_tensor_is_f32_rows(y, &y_rows, &y_cols, &y_off, &y_stride) ||
        rows != 1u || /* decode only: naive GEMV kernels */
        gw_in != d_in || p_rows != rows || p_cols != hpl || g_rows != rows || g_cols != hpl ||
        pw_in != hpl || r_rows != rows || r_cols != d_model || ps_rows != rows ||
        ps_cols != d_model || y_rows != rows || y_cols != d_model ||
        (norm_w != nullptr && nw_n != d_model)) {
        return GEIST_E_UNSUPPORTED;
    }
    if (d_in > UINT32_MAX || hpl > UINT32_MAX || d_model > UINT32_MAX || x_off > UINT32_MAX ||
        gw_off > UINT32_MAX || p_off > UINT32_MAX || g_off > UINT32_MAX || pw_off > UINT32_MAX ||
        r_off > UINT32_MAX || nw_off > UINT32_MAX || y_off > UINT32_MAX ||
        x->buffer->owner != be->state || gate_w->buffer->owner != be->state ||
        ple_in->buffer->owner != be->state || proj_w->buffer->owner != be->state ||
        res->buffer->owner != be->state ||
        (norm_w != nullptr && norm_w->buffer->owner != be->state) ||
        gate_scratch->buffer->owner != be->state || y->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st = be->state;
    if (st->f32_ple_gate_pipeline == nullptr || st->f32_ple_proj_norm_pipeline == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    struct {
        uint32_t ni, no, rows, xo, wo, po, yo, xs, ps, ys;
    } gp                                                 = {(uint32_t) d_in,
                                                            (uint32_t) hpl,
                                                            (uint32_t) rows,
                                                            (uint32_t) x_off,
                                                            (uint32_t) gw_off,
                                                            (uint32_t) p_off,
                                                            (uint32_t) g_off,
                                                            (uint32_t) x_stride,
                                                            (uint32_t) p_stride,
                                                            (uint32_t) g_stride};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    const struct metal_size threads256 = {256, 1, 1};
    /* A simdgroup per gate row (#196) where the rows are float4-aligned. */
    const bool gate_sg =
            st->f32_ple_gate_sg_pipeline != nullptr && ((d_in | x_off | gw_off) % 4u) == 0u;
    metal_msg_send_set_pipeline(
            st, enc, gate_sg ? st->f32_ple_gate_sg_pipeline : st->f32_ple_gate_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, gate_w->buffer->buffer, gate_w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, ple_in->buffer->buffer, ple_in->buffer->base_off, 2);
    metal_msg_send_set_buffer(
            st, enc, gate_scratch->buffer->buffer, gate_scratch->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, &gp, sizeof(gp), 4);
    const struct metal_size ggroups = {
            gate_sg ? ((uint32_t) hpl + 3u) / 4u : (uint32_t) hpl, (uint32_t) rows, 1};
    const struct metal_size threads128 = {128, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_F32_PLE_GATE, ggroups);
    metal_msg_send_dispatch(st, enc, ggroups, gate_sg ? threads128 : threads256);

    s = metal_op_end(be, cmd, enc, nullptr);
    if (s != GEIST_OK) {
        return s;
    }

    /* Proj side: the fused ple_proj_norm_f32 kernel is a single-threadgroup
     * GEMV and far too slow; route through the fast f32 matvec + fused
     * rmsnorm_add instead. */
    struct geist_tensor gate_1d = *gate_scratch;
    if (gate_1d.ndim == 2 && gate_1d.shape[0] == 1) {
        gate_1d.ndim      = 1;
        gate_1d.shape[0]  = gate_1d.shape[1];
        gate_1d.stride[0] = 1;
        gate_1d.shape[1]  = 0;
        gate_1d.stride[1] = 0;
    }
    struct geist_tensor proj_1d = *proj_scratch;
    if (proj_1d.ndim == 2 && proj_1d.shape[0] == 1) {
        proj_1d.ndim      = 1;
        proj_1d.shape[0]  = proj_1d.shape[1];
        proj_1d.stride[0] = 1;
        proj_1d.shape[1]  = 0;
        proj_1d.stride[1] = 0;
    }
    s = metal_f32_linear(be, &gate_1d, proj_w, &proj_1d, false);
    if (s != GEIST_OK || norm_w == nullptr) { /* without norm_w the arch finishes */
        return s;
    }
    return metal_rmsnorm_add(be, res, proj_scratch, norm_w, eps, y);
}

/* The two argmax passes over n logits at element x_off of `logits`, the
 * index written as a uint32 at byte `out_off` of `out`. */
static void metal_encode_argmax(struct metal_state        *st,
                                struct metal_encoder_h    *enc,
                                const struct geist_buffer *logits,
                                size_t                     x_off,
                                size_t                     n,
                                struct metal_buffer_h     *out,
                                size_t                     out_off) {
    const size_t per_group = 256u * 8u;
    const size_t ng        = n / per_group >= METAL_ARGMAX_PARTS ? METAL_ARGMAX_PARTS
                             : n / per_group == 0                ? 1u
                                                                 : n / per_group;
    struct {
        uint32_t n, xo, ng;
    } ap = {(uint32_t) n, (uint32_t) x_off, (uint32_t) ng};
    metal_msg_send_set_pipeline(st, enc, st->argmax_part_pipeline);
    metal_msg_send_set_buffer(st, enc, logits->buffer, logits->base_off, 0);
    metal_msg_send_set_buffer(st, enc, st->argmax_part_buffer, 0, 1);
    metal_msg_send_set_bytes(st, enc, &ap, sizeof(ap), 2);
    const struct metal_size groups  = {ng, 1, 1};
    const struct metal_size one     = {1, 1, 1};
    const struct metal_size threads = {256, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ARGMAX, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    metal_msg_send_set_pipeline(st, enc, st->argmax_merge_pipeline);
    metal_msg_send_set_buffer(st, enc, st->argmax_part_buffer, 0, 0);
    metal_msg_send_set_buffer(st, enc, out, out_off, 1);
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_ARGMAX, one);
    metal_msg_send_dispatch(st, enc, one, threads);
}

/* Device greedy argmax (vtbl slot) over the [1, n] logits row on the GPU;
 * the host flush then reads a 4-byte token instead of mapping the whole
 * 1 MB logits row. Tie-break = lowest index, matching geist_sampler_argmax.
 * Two passes (#196): up to METAL_ARGMAX_PARTS threadgroups of 256 threads,
 * at least 8 logits per thread, then one threadgroup merges their pairs. */
[[nodiscard]] static enum geist_status
metal_argmax_f32(struct geist_backend *be, const struct geist_tensor *logits, int32_t *out_index) {

    if (be == nullptr || be->state == nullptr || logits == nullptr || out_index == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t rows = 0, n = 0, x_off = 0, x_stride = 0;
    if (!metal_tensor_is_f32_rows(logits, &rows, &n, &x_off, &x_stride) || rows != 1u || n == 0 ||
        n > UINT32_MAX || x_off > UINT32_MAX || logits->buffer->owner != be->state) {
        return GEIST_E_UNSUPPORTED;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_ARGMAX);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state                             *st   = be->state;
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_argmax(st, enc, logits->buffer, x_off, n, st->argmax_result_buffer, 0);
    if (cmd == nullptr) {
        st->sequence_has_work = true;
        /* The 4-byte result read is the token's only host sync point. */
        metal_flush_if_referenced(st, st->argmax_result_buffer, 0, SIZE_MAX);
    } else if (metal_standalone_end(be, cmd, enc, nullptr) != GEIST_OK) {
        return GEIST_E_BACKEND;
    }
    *out_index = (int32_t) ((const uint32_t *) st->argmax_result_mapped)[0];
    return GEIST_OK;
}

/* argmax_f32 into slot `slot` of the uint32 buffer `ids`, in the open
 * sequence and without the flush (#590): the index stays on the GPU for
 * embedding_lookup_scaled_ids, and the host reads it once the sequence has
 * run. */
[[nodiscard]] static enum geist_status metal_argmax_f32_ids(struct geist_backend      *be,
                                                            const struct geist_tensor *logits,
                                                            struct geist_buffer       *ids,
                                                            size_t                     slot) {
    if (be == nullptr || be->state == nullptr || logits == nullptr || ids == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st   = be->state;
    size_t              rows = 0, n = 0, x_off = 0, x_stride = 0;
    if (!metal_tensor_is_f32_rows(logits, &rows, &n, &x_off, &x_stride) || rows != 1u || n == 0 ||
        n > UINT32_MAX || x_off > UINT32_MAX || logits->buffer->owner != st || ids->owner != st ||
        slot >= ids->bytes / sizeof(uint32_t) || !metal_seq_mine(st)) {
        return GEIST_E_UNSUPPORTED;
    }
    const enum geist_status s = metal_ensure(be, METAL_TAB_ARGMAX);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_encoder_h *enc = metal_sequence_encoder(st);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_argmax(st,
                        enc,
                        logits->buffer,
                        x_off,
                        n,
                        ids->buffer,
                        ids->base_off + slot * sizeof(uint32_t));
    st->sequence_has_work = true;
    return GEIST_OK;
}

/* Fused f32→f16 KV append (vtbl slot): convert seq rows of scratch K/V and
 * store them at row q_position of the f16 caches — the kernel the f32-KV
 * flash paths use for their staging, aimed at the cache instead. */
[[nodiscard]] static enum geist_status metal_kv_append_f16(struct geist_backend      *be,
                                                           const struct geist_tensor *k_src,
                                                           const struct geist_tensor *v_src,
                                                           size_t                     q_position,
                                                           struct geist_tensor       *k_cache,
                                                           struct geist_tensor       *v_cache) {

    if (be == nullptr || be->state == nullptr || k_src == nullptr || v_src == nullptr ||
        k_cache == nullptr || v_cache == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t s_rows = 0, s_heads = 0, s_hd = 0, k_off = 0;
    size_t vs_rows = 0, vs_heads = 0, vs_hd = 0, v_off = 0;
    size_t kc_rows = 0, kc_heads = 0, kc_hd = 0, kc_off = 0;
    size_t vc_rows = 0, vc_heads = 0, vc_hd = 0, vc_off = 0;
    if (!metal_tensor_is_f32_3d(k_src, &s_rows, &s_heads, &s_hd, &k_off) ||
        !metal_tensor_is_f32_3d(v_src, &vs_rows, &vs_heads, &vs_hd, &v_off) ||
        !metal_tensor_is_f16_3d(k_cache, &kc_rows, &kc_heads, &kc_hd, &kc_off) ||
        !metal_tensor_is_f16_3d(v_cache, &vc_rows, &vc_heads, &vc_hd, &vc_off) ||
        vs_rows != s_rows || vs_heads != s_heads || vs_hd != s_hd || kc_heads != s_heads ||
        kc_hd != s_hd || vc_heads != s_heads || vc_hd != s_hd || kc_rows < q_position + s_rows ||
        vc_rows < q_position + s_rows) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t kv_out = s_heads * s_hd;
    const size_t elems  = s_rows * kv_out;
    if (elems == 0 || elems > UINT32_MAX || k_off > UINT32_MAX || v_off > UINT32_MAX ||
        kc_off > UINT32_MAX || vc_off > UINT32_MAX || q_position > UINT32_MAX ||
        k_src->buffer->owner != be->state || v_src->buffer->owner != be->state ||
        k_cache->buffer->owner != be->state || v_cache->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_ATTENTION);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st = be->state;
    if (st->kv_append_rows_f16_pipeline == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    struct {
        uint32_t elems, kv_out, k_offset, v_offset, k_cache_offset, v_cache_offset, q_position;
    } ap = {(uint32_t) elems,
            (uint32_t) kv_out,
            (uint32_t) k_off,
            (uint32_t) v_off,
            (uint32_t) kc_off,
            (uint32_t) vc_off,
            (uint32_t) q_position};

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(st, enc, st->kv_append_rows_f16_pipeline);
    metal_msg_send_set_buffer(st, enc, k_src->buffer->buffer, k_src->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, v_src->buffer->buffer, v_src->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, k_cache->buffer->buffer, k_cache->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, v_cache->buffer->buffer, v_cache->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, &ap, sizeof(ap), 4);
    const struct metal_size groups  = {(elems + 255u) / 256u, 1, 1};
    const struct metal_size threads = {256, 1, 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_KV_APPEND_ROWS, groups);
    metal_msg_send_dispatch(st, enc, groups, threads);
    return metal_op_end(be, cmd, enc, nullptr);
}

[[nodiscard]] static enum geist_status metal_attention(struct geist_backend      *be,
                                                       const struct geist_tensor *q,
                                                       const struct geist_tensor *k,
                                                       const struct geist_tensor *value,
                                                       size_t                     q_offset,
                                                       size_t                     sliding_window,
                                                       struct geist_tensor       *out) {

    if (be == nullptr || be->state == nullptr || q == nullptr || k == nullptr || value == nullptr ||
        out == nullptr) {
        return GEIST_E_INVALID_ARG;
    }

    size_t q_rows = 0, q_heads = 0, head_dim = 0, q_off = 0;
    size_t k_rows = 0, k_heads = 0, k_head_dim = 0, k_off = 0;
    size_t v_rows = 0, v_heads = 0, v_head_dim = 0, v_off = 0;
    size_t out_rows = 0, out_heads = 0, out_head_dim = 0, out_off = 0;
    if (!metal_tensor_is_f32_3d(q, &q_rows, &q_heads, &head_dim, &q_off) ||
        !metal_tensor_is_f32_3d(out, &out_rows, &out_heads, &out_head_dim, &out_off)) {
        geist_backend_set_error(
                be, GEIST_E_UNSUPPORTED, "metal attention: q/out tensors must be F32 DENSE 3D");
        return GEIST_E_UNSUPPORTED;
    }
    const bool kv_is_f32 = metal_tensor_is_f32_3d(k, &k_rows, &k_heads, &k_head_dim, &k_off) &&
                           metal_tensor_is_f32_3d(value, &v_rows, &v_heads, &v_head_dim, &v_off);
    const bool kv_is_f16 = !kv_is_f32 &&
                           metal_tensor_is_f16_3d(k, &k_rows, &k_heads, &k_head_dim, &k_off) &&
                           metal_tensor_is_f16_3d(value, &v_rows, &v_heads, &v_head_dim, &v_off);
    if (!kv_is_f32 && !kv_is_f16) {
        geist_backend_set_error(be,
                                GEIST_E_UNSUPPORTED,
                                "metal attention: K/V cache must be matching F32 or F16 DENSE 3D");
        return GEIST_E_UNSUPPORTED;
    }
    if (q_rows != out_rows || q_heads != out_heads || head_dim != out_head_dim ||
        k_rows != v_rows || k_heads != v_heads || head_dim != k_head_dim ||
        head_dim != v_head_dim || k_heads == 0 || q_heads % k_heads != 0) {
        geist_backend_set_error(be, GEIST_E_INVALID_ARG, "metal attention: shape mismatch");
        return GEIST_E_INVALID_ARG;
    }
    if (head_dim > METAL_ATTN_HEAD_DIM_MAX) {
        geist_backend_set_error(
                be, GEIST_E_UNSUPPORTED, "metal attention: head_dim exceeds shader limit");
        return GEIST_E_UNSUPPORTED;
    }
    if (q_rows > UINT32_MAX || k_rows > UINT32_MAX || q_heads > UINT32_MAX ||
        k_heads > UINT32_MAX || head_dim > UINT32_MAX || q_offset > UINT32_MAX ||
        sliding_window > UINT32_MAX || q_off > UINT32_MAX || k_off > UINT32_MAX ||
        v_off > UINT32_MAX || out_off > UINT32_MAX || q_offset > SIZE_MAX - q_rows ||
        q_offset + q_rows > UINT32_MAX || q->buffer->owner != be->state ||
        k->buffer->owner != be->state || value->buffer->owner != be->state ||
        out->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }

    enum geist_status s = metal_ensure(be, METAL_TAB_ATTENTION);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st = be->state;
    /* Past 512 (#376) only the 32-key-block kernel is built. */
    if (q_rows == 1u &&
        (head_dim <= 256u || (head_dim <= 512u && st->attention_dec512_f16_pipeline != nullptr) ||
         metal_dec_pipeline(st, head_dim, kv_is_f16, false) != nullptr) &&
        k_rows >= 32u && st->attention_dec_f16_pipeline != nullptr &&
        st->attention_dec_combine_pipeline != nullptr) {
        s = metal_attention_dec_kv(be,
                                   st,
                                   q,
                                   k,
                                   value,
                                   out,
                                   k_rows,
                                   q_heads,
                                   k_heads,
                                   head_dim,
                                   q_offset,
                                   sliding_window,
                                   q_off,
                                   k_off,
                                   v_off,
                                   out_off,
                                   kv_is_f16,
                                   nullptr);
        if (s == GEIST_OK) {
            return GEIST_OK;
        }
        /* fall through to the scalar kernel on failure */
    }
    /* Any q_rows > 1: the flash kernels clamp the query rows of a ragged
     * last tile and write only the valid ones (#35). They read whole
     * 64-key blocks, so a cache of fewer rows takes the scalar kernel. */
    if (q_rows > 1u && k_rows >= 64u && metal_flash_pipeline(st, head_dim) != nullptr &&
        st->kv_append_rows_f16_pipeline != nullptr) {
        s = metal_attention_flash_kv(be,
                                     st,
                                     q,
                                     k,
                                     value,
                                     out,
                                     q_rows,
                                     k_rows,
                                     q_heads,
                                     k_heads,
                                     head_dim,
                                     q_offset,
                                     sliding_window,
                                     q_off,
                                     k_off,
                                     v_off,
                                     out_off,
                                     kv_is_f16,
                                     nullptr);
        if (s == GEIST_OK) {
            return GEIST_OK;
        }
        /* fall through to the scalar kernel on failure */
    }
    const struct metal_attention_params params = {
            .rows           = (uint32_t) q_rows,
            .kv_len         = (uint32_t) k_rows,
            .q_heads        = (uint32_t) q_heads,
            .kv_heads       = (uint32_t) k_heads,
            .head_dim       = (uint32_t) head_dim,
            .q_position     = (uint32_t) q_offset,
            .sliding_window = (uint32_t) sliding_window,
            .q_offset       = (uint32_t) q_off,
            .k_cache_offset = (uint32_t) k_off,
            .v_cache_offset = (uint32_t) v_off,
            .y_offset       = (uint32_t) out_off,
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);

    struct metal_cmdbuf_h  *cmd = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "attention", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_encode_attention_rows(st, enc, q, k, value, out, &params);
    return metal_op_end(be, cmd, enc, "attention");
}

/* fused->attention_sinks (#243): the flash / split-KV kernels with the sink
 * in their softmax (#487), else one simdgroup per (query row, head). */
[[nodiscard]] static enum geist_status
metal_attention_sinks(struct geist_backend *be, const struct geist_attention_sinks_args *a) {
    if (be == nullptr || be->state == nullptr || a == nullptr || a->q == nullptr ||
        a->k == nullptr || a->v == nullptr || a->sinks == nullptr || a->out == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    size_t     q_rows = 0, q_heads = 0, hd = 0, q_off = 0, o_rows = 0, o_heads = 0, o_hd = 0;
    size_t     o_off = 0, k_rows = 0, k_heads = 0, k_hd = 0, k_off = 0, v_rows = 0, v_heads = 0;
    size_t     v_hd = 0, v_off = 0;
    const bool f32 = metal_tensor_is_f32_3d(a->k, &k_rows, &k_heads, &k_hd, &k_off) &&
                     metal_tensor_is_f32_3d(a->v, &v_rows, &v_heads, &v_hd, &v_off);
    const bool f16 = !f32 && metal_tensor_is_f16_3d(a->k, &k_rows, &k_heads, &k_hd, &k_off) &&
                     metal_tensor_is_f16_3d(a->v, &v_rows, &v_heads, &v_hd, &v_off);
    const struct geist_tensor *sk = a->sinks;
    if (!metal_tensor_is_f32_3d(a->q, &q_rows, &q_heads, &hd, &q_off) ||
        !metal_tensor_is_f32_3d(a->out, &o_rows, &o_heads, &o_hd, &o_off) || (!f32 && !f16) ||
        sk->buffer == nullptr || sk->dtype != GEIST_DTYPE_F32 || sk->ndim != 1 ||
        (size_t) sk->shape[0] != q_heads || sk->offset % sizeof(float) != 0 || hd > 256u) {
        return GEIST_E_UNSUPPORTED;
    }
    if (o_rows != q_rows || o_heads != q_heads || o_hd != hd || k_hd != hd || v_hd != hd ||
        k_rows != v_rows || k_heads != v_heads || k_heads == 0 || q_heads % k_heads != 0 ||
        a->q_offset + q_rows > k_rows || k_rows > UINT32_MAX || q_rows > UINT32_MAX ||
        q_heads > UINT32_MAX || a->q_offset > UINT32_MAX || a->sliding_window > UINT32_MAX ||
        q_off > UINT32_MAX || k_off > UINT32_MAX || v_off > UINT32_MAX || o_off > UINT32_MAX ||
        a->q->buffer->owner != be->state || a->k->buffer->owner != be->state ||
        a->v->buffer->owner != be->state || a->out->buffer->owner != be->state ||
        sk->buffer->owner != be->state) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status s = metal_ensure(be, METAL_TAB_ATTENTION);
    if (s != GEIST_OK) {
        return s;
    }
    struct metal_state *st = be->state;
    /* #487: the kernels plain attention takes, the sink folded into their
     * softmax (the split-KV combine at decode, the flash epilogue in a
     * prefill, which also skips the key blocks before the window). The
     * one-simdgroup kernel below stays for short caches. */
    if (q_rows == 1u && k_rows >= 32u && st->attention_dec_f16_pipeline != nullptr &&
        st->attention_dec_combine_pipeline != nullptr) {
        s = metal_attention_dec_kv(be,
                                   st,
                                   a->q,
                                   a->k,
                                   a->v,
                                   a->out,
                                   k_rows,
                                   q_heads,
                                   k_heads,
                                   hd,
                                   a->q_offset,
                                   a->sliding_window,
                                   q_off,
                                   k_off,
                                   v_off,
                                   o_off,
                                   f16,
                                   sk);
        if (s == GEIST_OK) {
            return GEIST_OK;
        }
    }
    if (q_rows > 1u && k_rows >= 64u && metal_flash_pipeline(st, hd) != nullptr &&
        st->kv_append_rows_f16_pipeline != nullptr) {
        s = metal_attention_flash_kv(be,
                                     st,
                                     a->q,
                                     a->k,
                                     a->v,
                                     a->out,
                                     q_rows,
                                     k_rows,
                                     q_heads,
                                     k_heads,
                                     hd,
                                     a->q_offset,
                                     a->sliding_window,
                                     q_off,
                                     k_off,
                                     v_off,
                                     o_off,
                                     f16,
                                     sk);
        if (s == GEIST_OK) {
            return GEIST_OK;
        }
    }
    const struct metal_attention_sinks_params p = {
            .rows           = (uint32_t) q_rows,
            .kv_len         = (uint32_t) k_rows,
            .q_heads        = (uint32_t) q_heads,
            .kv_heads       = (uint32_t) k_heads,
            .head_dim       = (uint32_t) hd,
            .q_position     = (uint32_t) a->q_offset,
            .sliding_window = (uint32_t) a->sliding_window,
            .q_offset       = (uint32_t) q_off,
            .k_offset       = (uint32_t) k_off,
            .v_offset       = (uint32_t) v_off,
            .y_offset       = (uint32_t) o_off,
            .sinks_offset   = (uint32_t) ((size_t) sk->offset / sizeof(float)),
    };
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "attention_sinks", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    metal_msg_send_set_pipeline(
            st, enc, f16 ? st->attention_sinks_f16_pipeline : st->attention_sinks_f32_pipeline);
    metal_msg_send_set_buffer(st, enc, a->q->buffer->buffer, a->q->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, a->k->buffer->buffer, a->k->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, a->v->buffer->buffer, a->v->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, sk->buffer->buffer, sk->buffer->base_off, 3);
    metal_msg_send_set_buffer(st, enc, a->out->buffer->buffer, a->out->buffer->base_off, 4);
    metal_msg_send_set_bytes(st, enc, &p, sizeof p, 5);
    const struct metal_size groups  = {.width = q_rows, .height = q_heads, .depth = 1};
    const struct metal_size threads = {.width = 32, .height = 1, .depth = 1};
    metal_msg_send_dispatch(st, enc, groups, threads);
    return metal_op_end(be, cmd, enc, "attention_sinks");
}

/* The one dtype -> linear op switch: matrix runs the m-row GEMM, else the
 * one-row matvec on 1D views. */
[[nodiscard]] static enum geist_status metal_linear_dtype(struct geist_backend      *be,
                                                          const struct geist_tensor *x,
                                                          const struct geist_tensor *w,
                                                          struct geist_tensor       *y,
                                                          enum geist_dtype           dtype,
                                                          bool                       matrix,
                                                          bool                       allow_lowp) {
    if (metal_dtype_is_quant(dtype)) {
        return metal_quant_linear(be, x, w, y, dtype, matrix, allow_lowp);
    }
    if (metal_dtype_is_float(dtype)) {
        return metal_f32_linear(be, x, w, y, matrix);
    }
    return GEIST_E_UNSUPPORTED;
}

static void metal_linear_mN(size_t                     m,
                            const float               *x,
                            const struct geist_weight *w,
                            struct geist_backend      *be,
                            float                     *y) {
    struct metal_state  *st    = be->state;
    const size_t         n_in  = (size_t) w->n_in;
    const size_t         n_out = (size_t) w->n_out;
    size_t               xo    = 0;
    size_t               wo    = 0;
    size_t               yo    = 0;
    struct geist_buffer *bx    = metal_buf_reg_find(st, x, &xo);
    struct geist_buffer *bw    = metal_buf_reg_find(st, w->raw, &wo);
    struct geist_buffer *by    = metal_buf_reg_find(st, y, &yo);
    if (bx == nullptr || bw == nullptr || by == nullptr) {
        /* One of the pointers is plain host memory (the engine passes heap
         * scratch for small helper projections, e.g. single-row views).
         * Compute on host — same math as cpu_scalar (dequant row, double
         * accumulator), so token parity with the CPU backends holds. The
         * inputs may be GPU-pending, so drain the batch first. */
        metal_batch_flush(st);
        float *row = heap_alloc_array_aligned(float, n_in);
        if (row == nullptr) {
            memset(y, 0, m * n_out * sizeof(float));
            return;
        }
        for (size_t j = 0; j < n_out; j++) {
            /* An undecodable dtype reads as a zero row. */
            (void) quant_dequant_row(
                    (enum geist_dtype) w->dtype, n_in * n_out, j * n_in, n_in, w->raw, row);
            for (size_t i = 0; i < m; i++) {
                double acc = 0.0;
                for (size_t k = 0; k < n_in; k++) {
                    acc += (double) x[i * n_in + k] * (double) row[k];
                }
                y[i * n_out + j] = (float) acc;
            }
        }
        safe_free((void **) &row);
        return;
    }
    struct geist_tensor tx = {
            .buffer = bx,
            .offset = xo,
            .dtype  = GEIST_DTYPE_F32,
            .layout = GEIST_LAYOUT_DENSE,
            .ndim   = 2,
            .shape  = {(int64_t) m, (int64_t) n_in},
            .stride = {(int64_t) n_in, 1},
    };
    struct geist_tensor ty = {
            .buffer = by,
            .offset = yo,
            .dtype  = GEIST_DTYPE_F32,
            .layout = GEIST_LAYOUT_DENSE,
            .ndim   = 2,
            .shape  = {(int64_t) m, (int64_t) n_out},
            .stride = {(int64_t) n_out, 1},
    };
    struct geist_tensor tw = {
            .buffer = bw,
            .offset = wo,
            .dtype  = (enum geist_dtype) w->dtype,
            .layout = GEIST_LAYOUT_BLOCK_QUANTIZED,
            .ndim   = 2,
            .shape  = {(int64_t) n_out, (int64_t) n_in},
            .stride = {0, 0},
    };
    if (metal_dtype_is_float(tw.dtype)) {
        tw.layout    = GEIST_LAYOUT_DENSE;
        tw.stride[0] = (int64_t) n_in;
        tw.stride[1] = 1;
    }
    const enum geist_status s =
            metal_linear_dtype(be, &tx, &tw, &ty, tw.dtype, true, (w->flags & GEIST_W_EXACT) == 0);
    if (s != GEIST_OK) {
        fprintf(stderr,
                "geist metal: linear dispatch failed "
                "(status=%d dtype=%u m=%zu %zux%zu xo=%zu wo=%zu yo=%zu): %s\n",
                (int) s,
                (unsigned) w->dtype,
                m,
                n_out,
                n_in,
                xo,
                wo,
                yo,
                geist_backend_errmsg(be));
        memset(y, 0, m * n_out * sizeof(float));
    }
}

static void
metal_linear_m1(const float *x, const struct geist_weight *w, struct geist_backend *be, float *y) {
    metal_linear_mN(1, x, w, be, y);
}

/* Tensor-based linear (optional vtbl slot): dispatch the GEMM from
 * the engine's existing tensor views — no host pointers, so the op encodes
 * onto the open batch when one is active. UNSUPPORTED falls back to the
 * resolved host-pointer kernels. */
[[nodiscard]] static enum geist_status metal_linear_t(struct geist_backend      *be,
                                                      const struct geist_tensor *x,
                                                      const struct geist_weight *w,
                                                      const struct geist_tensor *t_w,
                                                      size_t                     m,
                                                      struct geist_tensor       *y) {

    if (w == nullptr || t_w == nullptr || x == nullptr || y == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    /* m == 1 (decode) routes to the matvec ops — the GEMM tile kernels are
     * an order of magnitude slower for a single row than the llama-style
     * mul_mv kernels. The engine passes [1, n] 2D views; rebuild them 1D. */
    if (m == 1) {
        struct geist_tensor x1 = *x;
        struct geist_tensor y1 = *y;
        if (x1.ndim == 2 && x1.shape[0] == 1) {
            x1.ndim      = 1;
            x1.shape[0]  = x1.shape[1];
            x1.stride[0] = x1.stride[1];
            x1.shape[1]  = 0;
            x1.stride[1] = 0;
        }
        if (y1.ndim == 2 && y1.shape[0] == 1) {
            y1.ndim      = 1;
            y1.shape[0]  = y1.shape[1];
            y1.stride[0] = y1.stride[1];
            y1.shape[1]  = 0;
            y1.stride[1] = 0;
        }
        return metal_linear_dtype(be,
                                  &x1,
                                  t_w,
                                  &y1,
                                  (enum geist_dtype) w->dtype,
                                  false,
                                  (w->flags & GEIST_W_EXACT) == 0);
    }
    return metal_linear_dtype(
            be, x, t_w, y, (enum geist_dtype) w->dtype, true, (w->flags & GEIST_W_EXACT) == 0);
}

[[nodiscard]] static enum geist_status metal_selected_prepare(const struct geist_weight *w,
                                                              struct geist_backend      *be) {
    const enum geist_status s = metal_ensure(be, METAL_TAB_QUANT);
    if (s != GEIST_OK)
        return s;
    const struct metal_state *st    = be->state;
    const enum geist_dtype    dtype = (enum geist_dtype) w->dtype;
    if (metal_dtype_is_float(dtype))
        return GEIST_OK;
    if (dtype == GEIST_DTYPE_Q4_K)
        return st->q4k_n4_pipeline != nullptr ? GEIST_OK : GEIST_E_UNSUPPORTED;
    if (dtype == GEIST_DTYPE_Q6_K)
        return (w->linear_rows_tile > 1 ? st->q6k_n4_pipeline : st->q6k_pipeline) != nullptr
                       ? GEIST_OK
                       : GEIST_E_UNSUPPORTED;
    const struct metal_quant_pipes p = metal_quant_pipes_for(st, dtype, (uint32_t) w->n_out);
    return (w->linear_rows_tile > 1 ? p.n4 : p.base) != nullptr ? GEIST_OK : GEIST_E_UNSUPPORTED;
}

/* Encode the original dense kernel on aligned, bounded row tiles. In
 * particular PQ2's n8/n4 choice uses the ORIGINAL output shape. */
[[nodiscard]] static enum geist_status metal_selected_rows(size_t              n_tiles,
                                                           const geist_token_t ids[static n_tiles],
                                                           const struct geist_tensor *x,
                                                           const struct geist_weight *w,
                                                           const struct geist_tensor *t_w,
                                                           struct geist_tensor       *y,
                                                           struct geist_backend      *be) {
    if (be == nullptr || be->state == nullptr || w == nullptr || x == nullptr || y == nullptr ||
        t_w == nullptr || x->buffer == nullptr || y->buffer == nullptr || t_w->buffer == nullptr ||
        w->n_in <= 0 || w->n_out <= 0 || n_tiles == 0)
        return GEIST_E_INVALID_ARG;
    struct metal_state *st   = be->state;
    const size_t        tile = w->linear_rows_tile;
    size_t              nx, xo, yr, yc, y_off, ys;
    if (!metal_tensor_is_f32_vector(x, &nx, &xo) ||
        !metal_tensor_is_f32_matrix(y, &yr, &yc, &y_off, &ys) || nx != (size_t) w->n_in ||
        yr != n_tiles || yc != tile || ys != tile || xo > UINT32_MAX || t_w->ndim != 2 ||
        t_w->dtype != w->dtype || t_w->shape[0] != w->n_out || t_w->shape[1] != w->n_in)
        return GEIST_E_INVALID_ARG;
    size_t stride, out_n, out_bytes, x_bytes;
    if (tile == 0 || quant_raw_bytes((enum geist_dtype) w->dtype, (size_t) w->n_in, &stride) ||
        ckd_mul(&out_n, n_tiles, tile) || ckd_mul(&out_bytes, out_n, sizeof(float)) ||
        ckd_mul(&x_bytes, (size_t) w->n_in, sizeof(float)) || x->offset > x->buffer->bytes ||
        x_bytes > x->buffer->bytes - x->offset || y->offset > y->buffer->bytes ||
        out_bytes > y->buffer->bytes - y->offset || t_w->offset > t_w->buffer->bytes ||
        w->raw_nbytes > t_w->buffer->bytes - t_w->offset || x->offset % sizeof(float) != 0 ||
        y->offset % sizeof(float) != 0 || x->buffer->owner != st || y->buffer->owner != st ||
        t_w->buffer->owner != st || out_n > UINT32_MAX || w->n_in <= 0)
        return GEIST_E_INVALID_ARG;
    /* Validate every tile/offset before encoding any GPU work. */
    for (size_t i = 0; i < n_tiles; i++) {
        size_t wo, yo, bytes;
        if (ids[i] < 0 || (size_t) ids[i] >= (size_t) w->n_out || (size_t) ids[i] % tile != 0 ||
            ckd_mul(&wo, (size_t) ids[i], stride) || ckd_add(&wo, wo, t_w->offset) ||
            ckd_mul(&yo, i, tile) || ckd_mul(&yo, yo, sizeof(float)) ||
            ckd_add(&yo, yo, y->offset) || wo > UINT32_MAX || yo / sizeof(float) > UINT32_MAX ||
            ckd_mul(&bytes,
                    (size_t) w->n_out - (size_t) ids[i] < tile ? (size_t) w->n_out - (size_t) ids[i]
                                                               : tile,
                    stride) ||
            wo > t_w->buffer->bytes || bytes > t_w->buffer->bytes - wo)
            return GEIST_E_INVALID_ARG;
    }
    /* Fail closed before encoding: an encoder whose pipeline is missing
     * dispatches nothing and would leave the previous query's values in y. */
    const enum geist_status s = metal_selected_prepare(w, be);
    if (s != GEIST_OK)
        return s;
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, nullptr, &cmd);
    if (enc == nullptr)
        return GEIST_E_BACKEND;
    const enum geist_dtype         dtype = (enum geist_dtype) w->dtype;
    const struct metal_quant_pipes pipes = metal_quant_pipes_for(st, dtype, (uint32_t) w->n_out);
    for (size_t i = 0; i < n_tiles; i++) {
        const size_t n  = (size_t) w->n_out - (size_t) ids[i] < tile
                                  ? (size_t) w->n_out - (size_t) ids[i]
                                  : tile;
        const size_t wo = t_w->offset + (size_t) ids[i] * stride;
        const size_t yo = y->offset / sizeof(float) + i * tile;
        if (metal_dtype_is_float(dtype)) {
            const struct metal_f32_params params = {
                    .n_in         = (uint32_t) w->n_in,
                    .n_out        = (uint32_t) n,
                    .rows         = 1,
                    .x_offset     = (uint32_t) (x->offset / sizeof(float)),
                    .w_offset     = (uint32_t) (wo / (dtype == GEIST_DTYPE_F32 ? sizeof(float)
                                                                               : sizeof(uint16_t))),
                    .y_offset     = (uint32_t) yo,
                    .x_row_stride = (uint32_t) w->n_in,
                    .y_row_stride = (uint32_t) n,
            };
            metal_encode_f32_matmul(st, enc, x, t_w, y, &params);
        } else {
            const struct metal_q4k_params params = {
                    .n_in  = (uint32_t) w->n_in,
                    .n_out = (uint32_t) n,
                    .rows  = 1,
                    .blocks_per_row =
                            (uint32_t) ((size_t) w->n_in / metal_quant_block_elems(dtype)),
                    .x_offset      = (uint32_t) (x->offset / sizeof(float)),
                    .w_byte_offset = (uint32_t) wo,
                    .y_offset      = (uint32_t) yo,
                    .x_row_stride  = (uint32_t) w->n_in,
                    .y_row_stride  = (uint32_t) n,
            };
            if (dtype == GEIST_DTYPE_Q4_K) {
                metal_encode_q4k_linear(st, enc, x, t_w, y, &params, false);
            } else if (dtype == GEIST_DTYPE_Q6_K && tile == 4) {
                /* The tail must retain n4 even when fewer than four valid
                 * rows remain. The shader bounds-checks individual lanes. */
                metal_msg_send_set_pipeline(st, enc, st->q6k_n4_pipeline);
                metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
                metal_msg_send_set_buffer(st, enc, t_w->buffer->buffer, t_w->buffer->base_off, 1);
                metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
                metal_msg_send_set_bytes(st, enc, &params, sizeof params, 3);
                const struct metal_size groups  = {.width = 1, .height = 1, .depth = 1};
                const struct metal_size threads = {
                        .width = METAL_Q4K_N4_THREADS, .height = 1, .depth = 1};
                metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_Q4K_LINEAR_N4, groups);
                metal_msg_send_dispatch(st, enc, groups, threads);
            } else if (dtype == GEIST_DTYPE_Q6_K) {
                metal_encode_q6k_linear(st, enc, x, t_w, y, &params, false);
            } else if (tile > 1) {
                metal_msg_send_set_pipeline(st, enc, pipes.n4);
                metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
                metal_msg_send_set_buffer(st, enc, t_w->buffer->buffer, t_w->buffer->base_off, 1);
                metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
                metal_msg_send_set_bytes(st, enc, &params, sizeof params, 3);
                if (dtype == GEIST_DTYPE_PQ2_0)
                    metal_msg_send_set_threadgroup_memory(st, enc, 256u * 8u, 0u);
                const struct metal_size groups  = {.width  = ((uint32_t) n + pipes.n4_tile - 1u) /
                                                             pipes.n4_tile,
                                                   .height = 1,
                                                   .depth  = 1};
                const struct metal_size threads = {
                        .width = METAL_Q4K_N4_THREADS, .height = 1, .depth = 1};
                metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_Q4K_LINEAR_N4, groups);
                metal_msg_send_dispatch(st, enc, groups, threads);
            } else {
                metal_encode_generic_quant(st, enc, x, t_w, y, &params, dtype);
            }
        }
    }
    return metal_op_end(be, cmd, enc, nullptr);
}

[[nodiscard]] static enum geist_status metal_resolve_weight(struct geist_backend *be,
                                                            struct geist_weight  *w) {
    if (be == nullptr || be->state == nullptr || w == nullptr || w->raw == nullptr ||
        w->n_in <= 0 || w->n_out <= 0 || w->raw_nbytes == 0u) {
        return GEIST_E_INVALID_ARG;
    }
    /* The kernels installed below index `raw` by shape, so a source shorter
     * than the shape reads past its end. Same contract as the CPU
     * resolvers. */
    if (!quant_weight_extent_ok(w)) {
        return GEIST_E_FORMAT;
    }
    /* The apply window just closed; fold the blob into the crossovers
     * before the first kernel choice reads them. */
    metal_tuning_resolve(be, be->state);
    switch ((enum geist_dtype) w->dtype) {
    case GEIST_DTYPE_Q4_0:
    case GEIST_DTYPE_Q4_1:
    case GEIST_DTYPE_Q8_0:
    case GEIST_DTYPE_Q4_K:
    case GEIST_DTYPE_Q5_K:
    case GEIST_DTYPE_Q6_K:
    case GEIST_DTYPE_IQ4_NL:
    case GEIST_DTYPE_MXFP4:
    case GEIST_DTYPE_IQ4_XS:
    case GEIST_DTYPE_Q3_K:
    case GEIST_DTYPE_IQ3_S:
    case GEIST_DTYPE_PQ2_0:
    case GEIST_DTYPE_TQ2_0:
    case GEIST_DTYPE_I2_S:
    case GEIST_DTYPE_Q5_0:
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_F32:
        w->linear_m1                   = metal_linear_m1;
        w->linear_mN                   = metal_linear_mN;
        const struct metal_state *st   = be->state;
        size_t                    tile = 0;
        if (metal_dtype_is_float((enum geist_dtype) w->dtype)) {
            tile = 1;
        } else if (w->dtype == GEIST_DTYPE_Q4_K) {
            tile = 4;
        } else if (w->dtype == GEIST_DTYPE_Q6_K) {
            tile = w->n_out >= 4 ? 4 : 1;
        } else {
            const struct metal_quant_pipes p =
                    metal_quant_pipes_for(st, (enum geist_dtype) w->dtype, (uint32_t) w->n_out);
            if (w->n_out >= 4) {
                tile = w->dtype == GEIST_DTYPE_PQ2_0 &&
                                       (uint32_t) w->n_out >= st->tuning.pq2_n8_min_n_out
                               ? 16
                               : p.n4_tile;
            } else if (!p.gemm_only) {
                tile = 1;
            }
        }
        if (tile != 0 && w->dtype != GEIST_DTYPE_I2_S) {
            w->linear_rows         = metal_selected_rows;
            w->linear_rows_tile    = tile;
            w->linear_rows_prepare = metal_selected_prepare;
        }
        return GEIST_OK;
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_IQ2_S:
    case GEIST_DTYPE_TQ1_0:
    case GEIST_DTYPE_BINARY:
    case GEIST_DTYPE_TERNARY:
    case GEIST_DTYPE_CUSTOM:
    case GEIST_DTYPE_COUNT:
        break;
    }
    /* Callers fall back per weight (linear_m1 stays null). */
    return GEIST_E_UNSUPPORTED;
}

/* Rows up to which DeltaNet runs the decode kernels (dn_dec_v_rows for
 * more than one) rather than the 64-row chunked kernels, which pad every
 * call to 64 rows (#192). */
constexpr int METAL_DN_DECODE_ROWS = 8;

/* Whether `pipe` can run `threads` threads per threadgroup. The limit
 * depends on the compiled kernel's register use; a dispatch over it is
 * dropped without an error (#266: dn_dec_v_rows sits at exactly 512, the
 * 4 x 128 threads that head_v 128 needs). */
static bool
metal_pipeline_fits(struct metal_state *st, struct metal_pipeline_h *pipe, unsigned long threads) {
    return metal_msg_send_ulong0(st, pipe, "maxTotalThreadsPerThreadgroup") >= threads;
}

/* Grows st->dn_scratch (device-private, shared by the chunked prefill and
 * the column-split verify) to at least `bytes`; false if allocation failed. */
static bool metal_dn_scratch_reserve(struct metal_state *st, size_t bytes) {
    if (st->dn_scratch_bytes >= bytes) {
        return true;
    }
    metal_residency_forget(st, st->dn_scratch);
    metal_msg_send_void0(st, st->dn_scratch, "release");
    st->dn_scratch       = metal_msg_send_id_size_uint(st,
                                                       st->device,
                                                       "newBufferWithLength:options:",
                                                       bytes,
                                                       METAL_RESOURCE_STORAGE_MODE_PRIVATE);
    st->dn_scratch_bytes = st->dn_scratch != nullptr ? bytes : 0;
    return st->dn_scratch != nullptr;
}

[[nodiscard]] static enum geist_status
metal_deltanet_mix(struct geist_backend *be, const struct geist_deltanet_mix_args *args) {
    if (be == nullptr || be->state == nullptr || args == nullptr || args->qkv == nullptr ||
        args->z == nullptr || args->beta == nullptr || args->alpha == nullptr ||
        args->conv_w == nullptr || args->ssm_a == nullptr || args->dt_bias == nullptr ||
        args->norm_w == nullptr || args->conv_state == nullptr || args->delta_state == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    if (args->gate_sigmoid) {
        return GEIST_E_UNSUPPORTED; /* its kernels gate with silu (qwen4exp: host path) */
    }
    if (args->seq == 0 || args->n_k_heads == 0 || args->n_v_heads == 0 ||
        args->n_v_heads % args->n_k_heads != 0 || args->head_k == 0 || args->head_k > 256 ||
        args->head_v == 0 || args->head_v > 256 || args->conv_kernel < 2) {
        return GEIST_E_UNSUPPORTED;
    }

    const size_t key_dim   = args->n_k_heads * args->head_k;
    const size_t value_dim = args->n_v_heads * args->head_v;
    const size_t conv_dim  = 2u * key_dim + value_dim;
    size_t       q_rows = 0, q_cols = 0, q_off = 0, q_stride = 0;
    size_t       z_rows = 0, z_cols = 0, z_off = 0, z_stride = 0;
    size_t       b_rows = 0, b_cols = 0, b_off = 0, b_stride = 0;
    size_t       a_rows = 0, a_cols = 0, a_off = 0, a_stride = 0;
    size_t       cw_rows = 0, cw_cols = 0, cw_off = 0, cw_stride = 0;
    size_t       cs_rows = 0, cs_cols = 0, cs_off = 0, cs_stride = 0;
    size_t       aw_n = 0, aw_off = 0, dt_n = 0, dt_off = 0, nw_n = 0, nw_off = 0;
    size_t       s0 = 0, s1 = 0, s2 = 0, s_off = 0;
    if (!metal_tensor_is_f32_matrix(args->qkv, &q_rows, &q_cols, &q_off, &q_stride) ||
        !metal_tensor_is_f32_matrix(args->z, &z_rows, &z_cols, &z_off, &z_stride) ||
        !metal_tensor_is_f32_matrix(args->beta, &b_rows, &b_cols, &b_off, &b_stride) ||
        !metal_tensor_is_f32_matrix(args->alpha, &a_rows, &a_cols, &a_off, &a_stride) ||
        !metal_tensor_is_f32_matrix(args->conv_w, &cw_rows, &cw_cols, &cw_off, &cw_stride) ||
        !metal_tensor_is_f32_matrix(args->conv_state, &cs_rows, &cs_cols, &cs_off, &cs_stride) ||
        !metal_tensor_is_f32_vector(args->ssm_a, &aw_n, &aw_off) ||
        !metal_tensor_is_f32_vector(args->dt_bias, &dt_n, &dt_off) ||
        !metal_tensor_is_f32_vector(args->norm_w, &nw_n, &nw_off) ||
        !metal_tensor_is_f32_3d(args->delta_state, &s0, &s1, &s2, &s_off) || q_rows != args->seq ||
        q_cols != conv_dim || q_stride != conv_dim || z_rows != args->seq || z_cols != value_dim ||
        z_stride != value_dim || b_rows != args->seq || b_cols != args->n_v_heads ||
        b_stride != args->n_v_heads || a_rows != args->seq || a_cols != args->n_v_heads ||
        a_stride != args->n_v_heads || cw_rows != conv_dim || cw_cols != args->conv_kernel ||
        cw_stride != args->conv_kernel || cs_rows != args->conv_kernel - 1u ||
        cs_cols != conv_dim || cs_stride != conv_dim || aw_n != args->n_v_heads ||
        dt_n != args->n_v_heads || nw_n != args->head_v || s0 != args->n_v_heads ||
        s1 != args->head_k || s2 != args->head_v) {
        return GEIST_E_UNSUPPORTED;
    }
    struct metal_state        *st    = be->state;
    const struct geist_tensor *all[] = {args->qkv,
                                        args->z,
                                        args->beta,
                                        args->alpha,
                                        args->conv_w,
                                        args->ssm_a,
                                        args->dt_bias,
                                        args->norm_w,
                                        args->conv_state,
                                        args->delta_state};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        if (all[i]->buffer == nullptr || all[i]->buffer->owner != st) {
            return GEIST_E_INVALID_ARG;
        }
    }
    const size_t offsets[] = {
            q_off, z_off, b_off, a_off, cw_off, aw_off, dt_off, nw_off, cs_off, s_off};
    for (size_t i = 0; i < sizeof offsets / sizeof offsets[0]; i++) {
        if (offsets[i] > UINT32_MAX) {
            return GEIST_E_INVALID_ARG;
        }
    }
    if (args->seq > UINT32_MAX || args->n_k_heads > UINT32_MAX || args->n_v_heads > UINT32_MAX ||
        args->head_k > UINT32_MAX || args->head_v > UINT32_MAX || args->conv_kernel > UINT32_MAX) {
        return GEIST_E_INVALID_ARG;
    }
    enum geist_status status = metal_ensure(be, METAL_TAB_DELTANET);
    if (status != GEIST_OK) {
        return status;
    }
    /* The new state into other buffers (#590): the decode kernels' _o
     * twins, one row. Anything else is refused before a state changes. The
     * views are the state's, at its offsets. */
    const bool out_state = args->conv_state_out != nullptr || args->delta_state_out != nullptr;
    if (out_state) {
        size_t o_rows = 0, o_cols = 0, o_off = 0, o_stride = 0, o0 = 0, o1 = 0, o2 = 0, os_off = 0;
        if (args->conv_state_out == nullptr || args->delta_state_out == nullptr || args->seq != 1 ||
            st->dn_dec_qk_o_pipeline == nullptr || st->dn_dec_v_o_pipeline == nullptr ||
            args->head_k > 128u ||
            !metal_pipeline_fits(st, st->dn_dec_v_o_pipeline, 4u * args->head_v) ||
            !metal_tensor_is_f32_matrix(
                    args->conv_state_out, &o_rows, &o_cols, &o_off, &o_stride) ||
            !metal_tensor_is_f32_3d(args->delta_state_out, &o0, &o1, &o2, &os_off) ||
            o_rows != cs_rows || o_cols != cs_cols || o_off != cs_off || o0 != s0 || o1 != s1 ||
            o2 != s2 || os_off != s_off || args->conv_state_out->buffer->owner != st ||
            args->delta_state_out->buffer->owner != st) {
            return GEIST_E_UNSUPPORTED;
        }
    }
    struct metal_deltanet_params params = {.seq                = (uint32_t) args->seq,
                                           .n_k_heads          = (uint32_t) args->n_k_heads,
                                           .n_v_heads          = (uint32_t) args->n_v_heads,
                                           .head_k             = (uint32_t) args->head_k,
                                           .head_v             = (uint32_t) args->head_v,
                                           .conv_kernel        = (uint32_t) args->conv_kernel,
                                           .qkv_offset         = (uint32_t) q_off,
                                           .z_offset           = (uint32_t) z_off,
                                           .beta_offset        = (uint32_t) b_off,
                                           .alpha_offset       = (uint32_t) a_off,
                                           .conv_w_offset      = (uint32_t) cw_off,
                                           .ssm_a_offset       = (uint32_t) aw_off,
                                           .dt_bias_offset     = (uint32_t) dt_off,
                                           .norm_w_offset      = (uint32_t) nw_off,
                                           .conv_state_offset  = (uint32_t) cs_off,
                                           .delta_state_offset = (uint32_t) s_off,
                                           .eps                = args->eps};

    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, "DeltaNet", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    /* seq>1 runs the chunked delta rule on simdgroup matrices (dnf_*, #99;
     * the recipe of the CPU's dn_run_prefill_chunked): seven dispatches per
     * piece of up to DNF_CALL tokens, the chunk length fixed at 64 inside
     * (the O(C^2) chunk cost's optimum, #322) whatever m the surrounding
     * GEMMs run at. The serial per-token mixer stays for shapes outside
     * the tiling and as the fallback when scratch allocation fails; decode
     * has its own two kernels. State buffers thread through Metal's
     * hazard tracking; scratch is reused per piece. DNF_DVB is dnf_state's
     * value-column block (the shader's DNF_DVB). */
    constexpr int DNF_CALL = 512;
    constexpr int DNF_DVB  = 16;
    bool fast = !out_state && args->seq > METAL_DN_DECODE_ROWS && args->conv_kernel == 4u &&
                args->head_k % 32u == 0 && args->head_k <= 128u && args->head_v % 32u == 0 &&
                args->head_v <= 256u && st->dnf_out_pipeline != nullptr;
    if (fast) {
        const size_t lp = ((args->seq < DNF_CALL ? args->seq : DNF_CALL) + 63u) & ~(size_t) 63u;
        const size_t scr_bytes =
                (lp * conv_dim + 2u * lp * args->n_v_heads + (args->conv_kernel - 1u) * conv_dim +
                 args->n_v_heads * lp * (1u + args->head_k + 2u * args->head_v)) *
                sizeof(float);
        if (scr_bytes > (size_t) 1u << 31) { /* the kernels index it with uint */
            fast = false;
        } else {
            fast = metal_dn_scratch_reserve(st, scr_bytes);
        }
    }
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        metal_msg_send_set_buffer(st, enc, all[i]->buffer->buffer, all[i]->buffer->base_off, i);
    }
    if (fast) {
        const uint32_t          cd     = (uint32_t) conv_dim;
        const uint32_t          vd     = (uint32_t) value_dim;
        const uint32_t          nvh    = params.n_v_heads;
        const struct metal_size t128   = {128, 1, 1};
        const struct metal_size t256   = {256, 1, 1};
        const struct metal_size g_flat = {((params.conv_kernel - 1u) * cd + 255u) / 256u, 1, 1};
        const struct metal_size g_st   = {params.head_v / DNF_DVB, nvh, 1};
        metal_msg_send_set_buffer(st, enc, st->dn_scratch, 0, 10);
        for (uint32_t off = 0; off < params.seq; off += DNF_CALL) {
            struct metal_deltanet_params sub = params;
            sub.seq = (params.seq - off < DNF_CALL) ? params.seq - off : DNF_CALL;
            sub.qkv_offset += off * cd;
            sub.z_offset += off * vd;
            sub.beta_offset += off * nvh;
            sub.alpha_offset += off * nvh;
            const uint32_t          n_ch   = (sub.seq + 63u) / 64u;
            const struct metal_size g_tok  = {n_ch * 64u, 1, 1};
            const struct metal_size g_conv = {(cd + 255u) / 256u, n_ch * 4u, 1};
            const struct metal_size g_ch   = {n_ch, nvh, 1};
            metal_msg_send_set_bytes(st, enc, &sub, sizeof sub, 11);
            metal_msg_send_set_pipeline(st, enc, st->dnf_cst_copy_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DN_PREP, g_flat);
            metal_msg_send_dispatch(st, enc, g_flat, t256);
            metal_msg_send_set_pipeline(st, enc, st->dnf_conv_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DN_PREP, g_conv);
            metal_msg_send_dispatch(st, enc, g_conv, t256);
            metal_msg_send_set_pipeline(st, enc, st->dnf_norm_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DN_PREP, g_tok);
            metal_msg_send_dispatch(st, enc, g_tok, t256);
            metal_msg_send_set_pipeline(st, enc, st->dnf_roll_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DN_PREP, g_flat);
            metal_msg_send_dispatch(st, enc, g_flat, t256);
            metal_msg_send_set_pipeline(st, enc, st->dnf_chunk_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DN_CHUNK, g_ch);
            metal_msg_send_dispatch(st, enc, g_ch, t128);
            metal_msg_send_set_pipeline(st, enc, st->dnf_state_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DN_STATE, g_st);
            metal_msg_send_dispatch(st, enc, g_st, t128);
            metal_msg_send_set_pipeline(st, enc, st->dnf_out_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DN_OUT, g_ch);
            metal_msg_send_dispatch(st, enc, g_ch, t128);
        }
    } else if (out_state) {
        /* dn_dec_qk_o + dn_dec_v_o: the single-row branch below with the
         * state written to the out views. Buffers 11 and 12 are the unused
         * row slots, bound as there. */
        const struct geist_buffer *so = args->delta_state_out->buffer;
        const struct geist_buffer *co = args->conv_state_out->buffer;
        metal_msg_send_set_buffer(st,
                                  enc,
                                  args->delta_state->buffer->buffer,
                                  args->delta_state->buffer->base_off,
                                  11);
        metal_msg_send_set_buffer(
                st, enc, args->conv_state->buffer->buffer, args->conv_state->buffer->base_off, 12);
        metal_msg_send_set_buffer(st, enc, co->buffer, co->base_off, 13);
        metal_msg_send_set_buffer(st, enc, so->buffer, so->base_off, 14);
        metal_msg_send_set_bytes(st, enc, &params, sizeof params, 10);
        const struct metal_size gk = {args->n_k_heads, 1, 1};
        const struct metal_size tk = {256, 1, 1};
        metal_msg_send_set_pipeline(st, enc, st->dn_dec_qk_o_pipeline);
        metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gk);
        metal_msg_send_dispatch(st, enc, gk, tk);
        metal_msg_send_set_pipeline(st, enc, st->dn_dec_v_o_pipeline);
        const struct metal_size gv = {args->n_v_heads, 1, 1};
        const struct metal_size tv = {4u * args->head_v, 1, 1};
        metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gv);
        metal_msg_send_dispatch(st, enc, gv, tv);
    } else if (args->seq <= METAL_DN_DECODE_ROWS && st->dn_dec_v_pipeline != nullptr &&
               (args->seq == 1 || st->dn_dec_v_rows_pipeline != nullptr) && args->head_k <= 128u &&
               metal_pipeline_fits(st,
                                   args->seq == 1 ? st->dn_dec_v_pipeline
                                                  : st->dn_dec_v_rows_pipeline,
                                   4u * args->head_v)) {
        /* Decode: q/k prep per k-head (once per row), then the state update
         * spread over v-heads x 4 row groups; a few rows (speculative
         * verify, #192) run their state updates in one dn_dec_v_rows, S
         * read and written once, instead of a padded 64-row chunk. */
        /* Per-row state slots for a speculative rollback (#192). */
        size_t     rcs_n = 0, rcs_off = 0, rs_n = 0, rs_off = 0;
        const bool rows =
                params.seq > 1u && args->rows_written != nullptr &&
                args->row_conv_state != nullptr && args->row_delta_state != nullptr &&
                metal_tensor_is_f32_vector(args->row_conv_state, &rcs_n, &rcs_off) &&
                metal_tensor_is_f32_vector(args->row_delta_state, &rs_n, &rs_off) &&
                args->row_conv_state->buffer->owner == st &&
                args->row_delta_state->buffer->owner == st &&
                rcs_n >= (params.seq - 1u) * (args->conv_kernel - 1u) * conv_dim &&
                rs_n >= (params.seq - 1u) * args->n_v_heads * args->head_k * args->head_v &&
                rcs_off <= UINT32_MAX && rs_off <= UINT32_MAX;
        if (rows) {
            params.row_cs_offset = (uint32_t) rcs_off;
            params.row_s_offset  = (uint32_t) rs_off;
            params.row_slots     = params.seq - 1u;
        }
        /* every declared buffer is bound; unused without slots */
        const struct geist_tensor *rs_t = rows ? args->row_delta_state : args->delta_state;
        const struct geist_tensor *rc_t = rows ? args->row_conv_state : args->conv_state;
        metal_msg_send_set_buffer(st, enc, rs_t->buffer->buffer, rs_t->buffer->base_off, 11);
        metal_msg_send_set_buffer(st, enc, rc_t->buffer->buffer, rc_t->buffer->base_off, 12);
        const struct metal_size gk = {args->n_k_heads, 1, 1};
        const struct metal_size tk = {256, 1, 1};
        metal_msg_send_set_pipeline(st, enc, st->dn_dec_qk_pipeline);
        for (uint32_t r = 0; r < params.seq; r++) {
            struct metal_deltanet_params row = params;
            row.seq                          = 1u;
            row.row                          = r;
            row.qkv_offset += r * (uint32_t) conv_dim;
            metal_msg_send_set_bytes(st, enc, &row, sizeof row, 10);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gk);
            metal_msg_send_dispatch(st, enc, gk, tk);
        }
        metal_msg_send_set_bytes(st, enc, &params, sizeof params, 10);
        /* Column-split rows (#469): v state update by column, then the norm. */
        const bool cs = params.seq > 1u && args->conv_kernel == 4u &&
                        st->dn_dec_v_cs_pipeline != nullptr &&
                        st->dn_dec_vnorm_pipeline != nullptr &&
                        metal_pipeline_fits(st, st->dn_dec_v_cs_pipeline, 128u) &&
                        metal_pipeline_fits(st, st->dn_dec_vnorm_pipeline, args->head_v) &&
                        metal_dn_scratch_reserve(st, params.seq * value_dim * sizeof(float));
        if (cs) {
            const struct metal_size gc = {(args->head_v + 15u) / 16u, args->n_v_heads, 1};
            const struct metal_size tc = {128, 1, 1};
            const struct metal_size gn = {args->n_v_heads, params.seq, 1};
            const struct metal_size tn = {args->head_v, 1, 1};
            metal_msg_send_set_buffer(st, enc, st->dn_scratch, 0, 13);
            metal_msg_send_set_pipeline(st, enc, st->dn_dec_v_cs_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gc);
            metal_msg_send_dispatch(st, enc, gc, tc);
            metal_msg_send_set_pipeline(st, enc, st->dn_dec_vnorm_pipeline);
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gn);
            metal_msg_send_dispatch(st, enc, gn, tn);
        } else {
            metal_msg_send_set_pipeline(
                    st, enc, params.seq == 1u ? st->dn_dec_v_pipeline : st->dn_dec_v_rows_pipeline);
            const struct metal_size gv = {args->n_v_heads, 1, 1};
            const struct metal_size tv = {4u * (uint32_t) args->head_v, 1, 1};
            metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gv);
            metal_msg_send_dispatch(st, enc, gv, tv);
        }
        if (rows) {
            *args->rows_written = true;
        }
    } else {
        metal_msg_send_set_pipeline(st, enc, st->deltanet_mix_pipeline);
        metal_msg_send_set_bytes(st, enc, &params, sizeof params, 10);
        const struct metal_size groups  = {args->n_k_heads, 1, 1};
        const struct metal_size threads = {256, 1, 1};
        metal_profile_add_dispatch(st,
                                   args->seq == 1 ? METAL_PROFILE_DISPATCH_DELTANET_DECODE
                                                  : METAL_PROFILE_DISPATCH_DELTANET_PREFILL,
                                   groups);
        metal_msg_send_dispatch(st, enc, groups, threads);
    }
    return metal_op_end(be, cmd, enc, "DeltaNet");
}

/* deltanet_mix_states (#26, batched decode): n sessions, one row each, in
 * two dispatches (dn_dec_qk_b, dn_dec_v_b) instead of 2n; row b reads and
 * advances its own session's states, bound at buffers 13 + b and 21 + b. */
[[nodiscard]] static enum geist_status
metal_deltanet_mix_states(struct geist_backend                 *be,
                          size_t                                n,
                          const struct geist_deltanet_mix_args *args,
                          struct geist_tensor *const            conv_states[static n],
                          struct geist_tensor *const            delta_states[static n]) {
    constexpr int MAX_STATES = 8;
    if (be == nullptr || be->state == nullptr || args == nullptr || args->qkv == nullptr ||
        args->z == nullptr || args->beta == nullptr || args->alpha == nullptr ||
        args->conv_w == nullptr || args->ssm_a == nullptr || args->dt_bias == nullptr ||
        args->norm_w == nullptr) {
        return GEIST_E_INVALID_ARG;
    }
    struct metal_state *st = be->state;
    if (args->gate_sigmoid || n < 1 || n > MAX_STATES || args->seq != n || args->n_k_heads == 0 ||
        args->n_v_heads == 0 || args->n_v_heads % args->n_k_heads != 0 || args->head_k == 0 ||
        args->head_k > 128 || args->head_v == 0 || args->head_v > 256 || args->conv_kernel < 2 ||
        st->dn_dec_qk_b_pipeline == nullptr || st->dn_dec_v_b_pipeline == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    const size_t key_dim   = args->n_k_heads * args->head_k;
    const size_t value_dim = args->n_v_heads * args->head_v;
    const size_t conv_dim  = 2u * key_dim + value_dim;
    size_t       q_rows = 0, q_cols = 0, q_off = 0, q_stride = 0;
    size_t       z_rows = 0, z_cols = 0, z_off = 0, z_stride = 0;
    size_t       b_rows = 0, b_cols = 0, b_off = 0, b_stride = 0;
    size_t       a_rows = 0, a_cols = 0, a_off = 0, a_stride = 0;
    size_t       cw_rows = 0, cw_cols = 0, cw_off = 0, cw_stride = 0;
    size_t       aw_n = 0, aw_off = 0, dt_n = 0, dt_off = 0, nw_n = 0, nw_off = 0;
    if (!metal_tensor_is_f32_matrix(args->qkv, &q_rows, &q_cols, &q_off, &q_stride) ||
        !metal_tensor_is_f32_matrix(args->z, &z_rows, &z_cols, &z_off, &z_stride) ||
        !metal_tensor_is_f32_matrix(args->beta, &b_rows, &b_cols, &b_off, &b_stride) ||
        !metal_tensor_is_f32_matrix(args->alpha, &a_rows, &a_cols, &a_off, &a_stride) ||
        !metal_tensor_is_f32_matrix(args->conv_w, &cw_rows, &cw_cols, &cw_off, &cw_stride) ||
        !metal_tensor_is_f32_vector(args->ssm_a, &aw_n, &aw_off) ||
        !metal_tensor_is_f32_vector(args->dt_bias, &dt_n, &dt_off) ||
        !metal_tensor_is_f32_vector(args->norm_w, &nw_n, &nw_off) || q_rows != n ||
        q_cols != conv_dim || q_stride != conv_dim || z_rows != n || z_cols != value_dim ||
        z_stride != value_dim || b_rows != n || b_cols != args->n_v_heads ||
        b_stride != args->n_v_heads || a_rows != n || a_cols != args->n_v_heads ||
        a_stride != args->n_v_heads || cw_rows != conv_dim || cw_cols != args->conv_kernel ||
        cw_stride != args->conv_kernel || aw_n != args->n_v_heads || dt_n != args->n_v_heads ||
        nw_n != args->head_v) {
        return GEIST_E_UNSUPPORTED;
    }
    /* Every session's states: the deltanet_mix geometry, one offset for all. */
    size_t cs_off0 = 0, s_off0 = 0;
    for (size_t t = 0; t < n; t++) {
        size_t cs_rows = 0, cs_cols = 0, cs_off = 0, cs_stride = 0, s0 = 0, s1 = 0, s2 = 0,
               s_off = 0;
        if (conv_states[t] == nullptr || delta_states[t] == nullptr ||
            !metal_tensor_is_f32_matrix(conv_states[t], &cs_rows, &cs_cols, &cs_off, &cs_stride) ||
            !metal_tensor_is_f32_3d(delta_states[t], &s0, &s1, &s2, &s_off) ||
            cs_rows != args->conv_kernel - 1u || cs_cols != conv_dim || cs_stride != conv_dim ||
            s0 != args->n_v_heads || s1 != args->head_k || s2 != args->head_v) {
            return GEIST_E_UNSUPPORTED;
        }
        if (t == 0) {
            cs_off0 = cs_off, s_off0 = s_off;
        } else if (cs_off != cs_off0 || s_off != s_off0) {
            return GEIST_E_UNSUPPORTED;
        }
        if (conv_states[t]->buffer == nullptr || conv_states[t]->buffer->owner != st ||
            delta_states[t]->buffer == nullptr || delta_states[t]->buffer->owner != st) {
            return GEIST_E_INVALID_ARG;
        }
    }
    const struct geist_tensor *all[] = {args->qkv,
                                        args->z,
                                        args->beta,
                                        args->alpha,
                                        args->conv_w,
                                        args->ssm_a,
                                        args->dt_bias,
                                        args->norm_w};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        if (all[i]->buffer == nullptr || all[i]->buffer->owner != st) {
            return GEIST_E_INVALID_ARG;
        }
    }
    const size_t offsets[] = {
            q_off, z_off, b_off, a_off, cw_off, aw_off, dt_off, nw_off, cs_off0, s_off0};
    for (size_t i = 0; i < sizeof offsets / sizeof offsets[0]; i++) {
        if (offsets[i] > UINT32_MAX) {
            return GEIST_E_INVALID_ARG;
        }
    }
    enum geist_status status = metal_ensure(be, METAL_TAB_DELTANET);
    if (status != GEIST_OK) {
        return status;
    }
    if (st->dn_dec_qk_b_pipeline == nullptr || st->dn_dec_v_b_pipeline == nullptr ||
        !metal_pipeline_fits(st, st->dn_dec_v_b_pipeline, 4u * args->head_v)) {
        return GEIST_E_UNSUPPORTED;
    }
    struct metal_deltanet_params params = {.seq                = (uint32_t) n,
                                           .n_k_heads          = (uint32_t) args->n_k_heads,
                                           .n_v_heads          = (uint32_t) args->n_v_heads,
                                           .head_k             = (uint32_t) args->head_k,
                                           .head_v             = (uint32_t) args->head_v,
                                           .conv_kernel        = (uint32_t) args->conv_kernel,
                                           .qkv_offset         = (uint32_t) q_off,
                                           .z_offset           = (uint32_t) z_off,
                                           .beta_offset        = (uint32_t) b_off,
                                           .alpha_offset       = (uint32_t) a_off,
                                           .conv_w_offset      = (uint32_t) cw_off,
                                           .ssm_a_offset       = (uint32_t) aw_off,
                                           .dt_bias_offset     = (uint32_t) dt_off,
                                           .norm_w_offset      = (uint32_t) nw_off,
                                           .conv_state_offset  = (uint32_t) cs_off0,
                                           .delta_state_offset = (uint32_t) s_off0,
                                           .eps                = args->eps};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "DeltaNet states", &cmd);
    if (enc == nullptr) {
        return GEIST_E_BACKEND;
    }
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        metal_msg_send_set_buffer(st, enc, all[i]->buffer->buffer, all[i]->buffer->base_off, i);
    }
    for (size_t t = 0; t < MAX_STATES; t++) { /* unused slots repeat the last session */
        const size_t u = t < n ? t : n - 1;
        metal_msg_send_set_buffer(
                st, enc, conv_states[u]->buffer->buffer, conv_states[u]->buffer->base_off, 13 + t);
        metal_msg_send_set_buffer(st,
                                  enc,
                                  delta_states[u]->buffer->buffer,
                                  delta_states[u]->buffer->base_off,
                                  21 + t);
    }
    metal_msg_send_set_bytes(st, enc, &params, sizeof params, 10);
    const struct metal_size gk = {args->n_k_heads, n, 1};
    const struct metal_size tk = {256, 1, 1};
    metal_msg_send_set_pipeline(st, enc, st->dn_dec_qk_b_pipeline);
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gk);
    metal_msg_send_dispatch(st, enc, gk, tk);
    const struct metal_size gv = {args->n_v_heads, n, 1};
    const struct metal_size tv = {4u * (uint32_t) args->head_v, 1, 1};
    metal_msg_send_set_pipeline(st, enc, st->dn_dec_v_b_pipeline);
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_DELTANET_DECODE, gv);
    metal_msg_send_dispatch(st, enc, gv, tv);
    return metal_op_end(be, cmd, enc, "DeltaNet states");
}

/* Backend vtbl. */
static const struct geist_backend_vtbl metal_vtbl =
        GEIST_BACKEND_VTBL(metal_destroy,
                           metal_buffer_create,
                           metal_buffer_destroy,
                           metal_buffer_create_aliased,
                           metal_buffer_upload,
                           metal_buffer_download,
                           metal_buffer_map,
                           metal_buffer_unmap,
                           .create                = metal_create,
                           .buffer_copy           = metal_buffer_copy,
                           .resolve_weight        = metal_resolve_weight,
                           .parallel_region_begin = metal_parallel_region_begin,
                           .parallel_region_end   = metal_parallel_region_end);

/* ---- Mixture-of-experts decode on the device (#201) -------------------- */

/* The shaders' parameter blocks (metal_moe_source). */
struct metal_moe_route_params {
    uint32_t n, k, norm, flag, ls, lo, io, wo, gate, hb, bo;
};
struct metal_moe_route_g_params {
    uint32_t n, k, norm, flag, ls, lo, io, wo, gate, hb, bo, hs, so, ng, tg;
    float    scale;
};
struct metal_moe_ids_params {
    uint32_t estride, per_slot, k, io;
};
/* moe_map's MM, moe_mm_<T>'s MQ (#482) and moe_mm_glu_<T>'s MQG (#486). */
struct metal_moe_map_params {
    uint32_t n, nk, io, tb;
};
struct metal_moe_mm_params {
    uint32_t n, k, ps, es, tb;
};
struct metal_moe_glu_mm_params {
    uint32_t n, k, es, tb, wu, act, hx, hz, xbo, zbo;
    float    alpha, limit;
};
struct metal_moe_glu_params {
    uint32_t n, act, hx, hz, hi, xo, zo, yo, xbo, zbo, io;
    float    alpha, limit;
};
struct metal_moe_sum_params {
    uint32_t d, k, yo, wo, ao, oo, hb, bo, io;
};

/* An optional F32 bias of at least `n` floats: its float offset, or false
 * when it is not one (nullptr is fine: *has false). */
static bool metal_bias_of(const struct geist_tensor *b, size_t n, bool *has, size_t *off) {
    *has = false;
    *off = 0;
    if (b == nullptr)
        return true;
    size_t r = 0, c = 0, o = 0, st = 0, len = 0;
    if (metal_tensor_is_f32_matrix(b, &r, &c, &o, &st)) {
        if (st != c || ckd_mul(&len, r, c))
            return false;
    } else if (!metal_tensor_is_f32_vector(b, &len, &o)) {
        return false;
    }
    *has = true;
    *off = o;
    return len >= n && o <= UINT32_MAX;
}

/* Whether moe_topk_g, not moe_topk, runs router `a`: DeepSeek's options
 * (#376). */
static bool metal_route_general(const struct geist_moe_route_args *a) {
    return a->gating == GEIST_MOE_ROUTE_SIGMOID || a->sel_bias != nullptr || a->n_group > 1 ||
           (a->w_scale != 0.0f && a->w_scale != 1.0f);
}

/* The routers metal_moe_route runs: its gatings, and moe_topk_g's limits
 * (threadgroup arrays of 512 experts, 256 groups of at least two). */
static bool metal_route_ok(const struct geist_moe_route_args *a) {
    if (a->gating != GEIST_MOE_ROUTE_SOFTMAX && a->gating != GEIST_MOE_ROUTE_SOFTMAX_WEIGHT &&
        a->gating != GEIST_MOE_ROUTE_SIGMOID)
        return false;
    if (!metal_route_general(a))
        return true;
    return a->n <= 512 && a->k <= a->n &&
           (a->n_group <= 1 || (a->n % a->n_group == 0 && a->n / a->n_group >= 2 &&
                                a->topk_group >= 1 && a->topk_group <= a->n_group));
}

[[nodiscard]] static enum geist_status metal_moe_route(struct geist_backend              *be,
                                                       const struct geist_moe_route_args *a,
                                                       const struct geist_tensor         *logits,
                                                       struct geist_buffer               *ids,
                                                       size_t               flag_offset,
                                                       struct geist_tensor *w) {
    if (be == nullptr || be->state == nullptr || a == nullptr || logits == nullptr ||
        ids == nullptr || w == nullptr)
        return GEIST_E_INVALID_ARG;
    const size_t m = a->m, n = a->n, k = a->k;
    if (!metal_route_ok(a))
        return GEIST_E_UNSUPPORTED;
    size_t lr = 0, lc = 0, lo = 0, ls = 0, wn = 0, wo = 0, nk = 0, need = 0, bo = 0, so = 0;
    bool   hb = false, hs = false;
    if (!metal_bias_of(a->bias, n, &hb, &bo) || !metal_bias_of(a->sel_bias, n, &hs, &so) ||
        !metal_tensor_is_f32_matrix(logits, &lr, &lc, &lo, &ls) ||
        !metal_tensor_is_f32_vector(w, &wn, &wo) || m == 0 || k == 0 || k > n || lr < m || lc < n ||
        ckd_mul(&nk, m, k) || wn < nk || ids->owner != be->state || flag_offset % 4u != 0u ||
        ckd_mul(&need, nk, sizeof(uint32_t)) || need > ids->bytes ||
        flag_offset > ids->bytes - sizeof(uint32_t) || ls > UINT32_MAX || lo > UINT32_MAX ||
        wo > UINT32_MAX || n > UINT32_MAX || k > UINT32_MAX || m > UINT32_MAX)
        return GEIST_E_INVALID_ARG;
    enum geist_status s = metal_ensure(be, METAL_TAB_MOE);
    if (s != GEIST_OK)
        return s;
    struct metal_state                 *st = be->state;
    const struct metal_moe_route_params q  = {
            .n    = (uint32_t) n,
            .k    = (uint32_t) k,
            .norm = a->norm ? 1u : 0u,
            .flag = (uint32_t) (flag_offset / 4u),
            .ls   = (uint32_t) ls,
            .lo   = (uint32_t) lo,
            .wo   = (uint32_t) wo,
            .gate = a->gating == GEIST_MOE_ROUTE_SOFTMAX_WEIGHT ? 1u : 0u,
            .hb   = hb ? 1u : 0u,
            .bo   = (uint32_t) bo};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, "MoE route", &cmd);
    if (enc == nullptr)
        return GEIST_E_BACKEND;
    const bool general = metal_route_general(a);
    metal_msg_send_set_pipeline(st, enc, general ? st->moe_topk_g_pipeline : st->moe_topk_pipeline);
    metal_msg_send_set_buffer(st, enc, logits->buffer->buffer, logits->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, ids->buffer, ids->base_off, 1);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 2);
    if (general) {
        const struct metal_moe_route_g_params g = {
                .n     = q.n,
                .k     = q.k,
                .norm  = q.norm,
                .flag  = q.flag,
                .ls    = q.ls,
                .lo    = q.lo,
                .wo    = q.wo,
                .gate  = a->gating == GEIST_MOE_ROUTE_SIGMOID          ? 2u
                         : a->gating == GEIST_MOE_ROUTE_SOFTMAX_WEIGHT ? 1u
                                                                       : 0u,
                .hb    = q.hb,
                .bo    = q.bo,
                .hs    = hs ? 1u : 0u,
                .so    = (uint32_t) so,
                .ng    = a->n_group > 1 ? (uint32_t) a->n_group : 0u,
                .tg    = (uint32_t) a->topk_group,
                .scale = a->w_scale};
        metal_msg_send_set_bytes(st, enc, &g, sizeof g, 3);
    } else {
        metal_msg_send_set_bytes(st, enc, &q, sizeof q, 3);
    }
    /* No bias: the logits stand in for the unread bindings. */
    const struct geist_tensor *bt = hb ? a->bias : logits, *sbt = hs ? a->sel_bias : logits;
    metal_msg_send_set_buffer(st, enc, bt->buffer->buffer, bt->buffer->base_off, 4);
    if (general)
        metal_msg_send_set_buffer(st, enc, sbt->buffer->buffer, sbt->buffer->base_off, 5);
    metal_msg_send_dispatch(st,
                            enc,
                            (struct metal_size) {.width = m, .height = 1, .depth = 1},
                            (struct metal_size) {.width = 32, .height = 1, .depth = 1});
    return metal_op_end(be, cmd, enc, "MoE route");
}

/* The id-indexed matvec for a dtype: its pipeline and the rows one
 * threadgroup of 64 threads covers. */
static bool metal_moe_ids_pipe(const struct metal_state *st,
                               enum geist_dtype          dtype,
                               struct metal_pipeline_h **pipe,
                               uint32_t                 *rows_per_group,
                               uint32_t                 *block) {
    switch (dtype) {
    case GEIST_DTYPE_Q4_K:
        *pipe = st->moe_mv_q4k_pipeline, *rows_per_group = 4u, *block = 256u;
        return true;
    case GEIST_DTYPE_Q6_K:
        *pipe = st->moe_mv_q6k_pipeline, *rows_per_group = 4u, *block = 256u;
        return true;
    case GEIST_DTYPE_Q8_0:
        *pipe = st->moe_mv_q80_pipeline, *rows_per_group = 8u, *block = 32u;
        return true;
    case GEIST_DTYPE_F32:
        *pipe = st->moe_mv_f32_pipeline, *rows_per_group = 2u, *block = 1u;
        return true;
    case GEIST_DTYPE_MXFP4:
        *pipe = st->moe_mv_mx4_pipeline, *rows_per_group = 8u, *block = 32u;
        return true;
    case GEIST_DTYPE_Q5_0:
        *pipe = st->moe_mv_q50_pipeline, *rows_per_group = 8u, *block = 32u;
        return true;
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_0:
    case GEIST_DTYPE_Q4_1:
    case GEIST_DTYPE_Q3_K:
    case GEIST_DTYPE_Q5_K:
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
    return false;
}

/* #482: from this many rows (tokens) a call's experts run as grouped GEMMs
 * (moe_map + moe_mm_<T>); fewer -- a decode step, a batched decode's rows
 * (TRANSFORMER_DECODE_BATCH_CAP, 8) -- keep the id-indexed matvec. */
static constexpr size_t METAL_MOE_MM_MIN_ROWS = 9u;
/* moe_map keeps one count per expert in threadgroup memory. */
static constexpr size_t METAL_MOE_MAP_MAX_EXPERTS = 4096u;

/* The grouped expert GEMM for a dtype (#482): its tensor-API form where
 * the device has the matrix units (tensor_mm), else the simdgroup one;
 * nullptr: none. */
static struct metal_pipeline_h *metal_moe_mm_pipe(const struct metal_state *st,
                                                  enum geist_dtype          dtype) {
    const bool tc = st->tensor_mm;
    switch (dtype) {
    case GEIST_DTYPE_Q4_K:
        return tc && st->moe_mm_tc_q4k_pipeline != nullptr ? st->moe_mm_tc_q4k_pipeline
                                                           : st->moe_mm_q4k_pipeline;
    case GEIST_DTYPE_Q6_K:
        return tc && st->moe_mm_tc_q6k_pipeline != nullptr ? st->moe_mm_tc_q6k_pipeline
                                                           : st->moe_mm_q6k_pipeline;
    case GEIST_DTYPE_Q8_0:
        return tc && st->moe_mm_tc_q80_pipeline != nullptr ? st->moe_mm_tc_q80_pipeline
                                                           : st->moe_mm_q80_pipeline;
    case GEIST_DTYPE_MXFP4:
        return tc && st->moe_mm_tc_mx4_pipeline != nullptr ? st->moe_mm_tc_mx4_pipeline
                                                           : st->moe_mm_mx4_pipeline;
    case GEIST_DTYPE_Q5_0:
        return tc && st->moe_mm_tc_q50_pipeline != nullptr ? st->moe_mm_tc_q50_pipeline
                                                           : st->moe_mm_q50_pipeline;
    case GEIST_DTYPE_F32:
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_0:
    case GEIST_DTYPE_Q4_1:
    case GEIST_DTYPE_Q3_K:
    case GEIST_DTYPE_Q5_K:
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
    return nullptr;
}

/* Whether m rows of a dtype's expert linear take the grouped GEMM: its
 * pipeline, the bucketing's, n_in in whole 32-wide K steps. */
static bool
metal_moe_mm_takes(const struct metal_state *st, enum geist_dtype dtype, size_t m, size_t n_in) {
    return m >= METAL_MOE_MM_MIN_ROWS && metal_moe_mm_pipe(st, dtype) != nullptr &&
           st->moe_map_pipeline != nullptr && n_in % 32u == 0u;
}

/* The experts tensor's byte offset, checked against its dtype's layout. */
static bool metal_moe_experts_offset(const struct geist_tensor *t,
                                     enum geist_dtype           dtype,
                                     size_t                     rows,
                                     size_t                     cols,
                                     size_t                    *off_bytes) {
    if (dtype == GEIST_DTYPE_F32) {
        size_t     r = 0, c = 0, o = 0, st = 0;
        const bool ok = metal_tensor_is_f32_matrix(t, &r, &c, &o, &st) && st == c;
        *off_bytes    = o * sizeof(float);
        return ok && r == rows && c == cols;
    }
    if (dtype == GEIST_DTYPE_MXFP4 || dtype == GEIST_DTYPE_Q5_0) { /* GEMM-only: no mv_weight */
        size_t r = 0, c = 0;
        return metal_tensor_is_quant_matrix(t, dtype, &r, &c, off_bytes) && r == rows &&
               c == cols && *off_bytes <= UINT32_MAX;
    }
    struct metal_mv_weight mw;
    if (!metal_mv_weight_of(t, &mw) || mw.dtype != dtype) {
        return false;
    }
    *off_bytes = mw.offset;
    return mw.n_out == rows && mw.n_in == cols;
}

/* The bucketing of m * k = nk slots of n experts (#482, #486): moe_map's
 * words in moe_map_buffer -- n + 1 expert offsets, nk sorted slots, the
 * tile count and the tiles -- and the tiles' bound, the grids' width:
 * sum_e ceil(c_e / 32) <= floor(nk / 32) + (the experts with rows). A tile
 * packs its row tile above bit 16, so an expert's rows (at most nk) stay
 * under 2^21. false: too many experts or slots for that. */
static bool metal_moe_map_size(size_t n, size_t nk, size_t *words, size_t *tiles) {
    *tiles = nk / 32u + (n < nk ? n : nk);
    *words = n + 2u + nk + *tiles;
    return n <= METAL_MOE_MAP_MAX_EXPERTS && nk < ((size_t) 1 << 21);
}

/* Records moe_map: the slots of ids by expert into map, then the tiles
 * that have rows (one threadgroup, as many simdgroups as the pipeline
 * runs, up to 32). */
[[nodiscard]] static bool metal_moe_encode_map(struct metal_state        *st,
                                               struct metal_encoder_h    *enc,
                                               size_t                     n,
                                               size_t                     nk,
                                               const struct geist_buffer *ids,
                                               const struct geist_buffer *map) {
    unsigned long threads =
            metal_msg_send_ulong0(st, st->moe_map_pipeline, "maxTotalThreadsPerThreadgroup");
    threads = (threads < 1024u ? threads : 1024u) & ~31ul;
    if (threads == 0u)
        return false;
    const struct metal_moe_map_params mq = {
            .n = (uint32_t) n, .nk = (uint32_t) nk, .tb = (uint32_t) (n + 1u + nk)};
    metal_msg_send_set_pipeline(st, enc, st->moe_map_pipeline);
    metal_msg_send_set_buffer(st, enc, ids->buffer, ids->base_off, 0);
    metal_msg_send_set_buffer(st, enc, map->buffer, map->base_off, 1);
    metal_msg_send_set_bytes(st, enc, &mq, sizeof mq, 2);
    metal_msg_send_set_threadgroup_memory(
            st, enc, (n * sizeof(uint32_t) + 15u) & ~(size_t) 15u, 0u);
    metal_msg_send_dispatch(st,
                            enc,
                            (struct metal_size) {.width = 1, .height = 1, .depth = 1},
                            (struct metal_size) {.width = threads, .height = 1, .depth = 1});
    return true;
}

/* Records moe_mm_<dtype> over map's tiles (moe_map's of the same n and m *
 * k slots): y's slot rows = their experts' weights (experts, laid out as
 * w0) times x's rows, one per slot or per token; p is the linear's checked
 * geometry. */
static void metal_moe_encode_mm(struct metal_state            *st,
                                struct metal_encoder_h        *enc,
                                size_t                         n,
                                size_t                         m,
                                size_t                         k,
                                bool                           x_per_slot,
                                const struct geist_weight     *w0,
                                const struct metal_q4k_params *p,
                                const struct geist_buffer     *map,
                                const struct geist_tensor     *x,
                                const struct geist_tensor     *experts,
                                struct geist_tensor           *y) {
    size_t words = 0, tiles = 0;
    (void) metal_moe_map_size(n, m * k, &words, &tiles); /* the caller checked it */
    const struct metal_moe_mm_params q = {.n  = (uint32_t) n,
                                          .k  = (uint32_t) k,
                                          .ps = x_per_slot ? 1u : 0u,
                                          .es = (uint32_t) w0->raw_nbytes,
                                          .tb = (uint32_t) (n + 1u + m * k)};
    metal_msg_send_set_pipeline(st, enc, metal_moe_mm_pipe(st, (enum geist_dtype) w0->dtype));
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, experts->buffer->buffer, experts->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, p, sizeof *p, 3);
    metal_msg_send_set_buffer(st, enc, map->buffer, map->base_off, 4);
    metal_msg_send_set_bytes(st, enc, &q, sizeof q, 5);
    metal_msg_send_set_threadgroup_memory(st, enc, 8192u, 0u);
    const struct metal_size groups = {.width = tiles, .height = (p->n_out + 63u) / 64u, .depth = 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_MOE_MM, groups);
    metal_msg_send_dispatch(
            st, enc, groups, (struct metal_size) {.width = 32u, .height = 4u, .depth = 1});
}

/* metal_linear_t_ids's grouped form (#482): moe_map buckets the m * k
 * slots of ids by expert into moe_map_buffer, then moe_mm_<dtype> runs
 * the tiles that have rows; p is the linear's checked geometry (rows
 * unused). */
[[nodiscard]] static enum geist_status metal_moe_mm(struct geist_backend          *be,
                                                    size_t                         n,
                                                    size_t                         m,
                                                    size_t                         k,
                                                    bool                           x_per_slot,
                                                    const struct geist_weight     *w0,
                                                    const struct metal_q4k_params *p,
                                                    const struct geist_buffer     *ids,
                                                    const struct geist_tensor     *x,
                                                    const struct geist_tensor     *experts,
                                                    struct geist_tensor           *y) {
    struct metal_state                             *st   = be->state;
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "MoE grouped GEMM", &cmd);
    if (enc == nullptr)
        return GEIST_E_BACKEND;
    if (!metal_moe_encode_map(st, enc, n, m * k, ids, st->moe_map_buffer)) {
        (void) metal_op_end(be, cmd, enc, "MoE grouped GEMM");
        return GEIST_E_BACKEND;
    }
    metal_moe_encode_mm(st, enc, n, m, k, x_per_slot, w0, p, st->moe_map_buffer, x, experts, y);
    return metal_op_end(be, cmd, enc, "MoE grouped GEMM");
}

/* linear_t_ids's arguments checked, as the kernels' parameter block p
 * (rows unused); block: the dtype's id-indexed matvec block. */
[[nodiscard]] static enum geist_status metal_moe_ids_geometry(const struct metal_state  *st,
                                                              size_t                     n,
                                                              size_t                     m,
                                                              size_t                     k,
                                                              uint32_t                   block,
                                                              bool                       x_per_slot,
                                                              const struct geist_weight *w0,
                                                              const struct geist_tensor *experts,
                                                              const struct geist_buffer *ids,
                                                              const struct geist_tensor *x,
                                                              const struct geist_tensor *y,
                                                              struct metal_q4k_params   *p) {
    const enum geist_dtype dtype = (enum geist_dtype) w0->dtype;
    const size_t           ni = (size_t) w0->n_in, no = (size_t) w0->n_out;
    size_t xr = 0, xc = 0, xo = 0, xs = 0, yr = 0, yc = 0, yo = 0, ys = 0, nk = 0, rows = 0, wo = 0,
           need = 0;
    /* x and y may be row views with a stride (absorbed MLA's per-head
     * slices of q and of the attention output, #376). */
    if (ckd_mul(&nk, m, k) || ckd_mul(&rows, n, no) ||
        !metal_tensor_is_f32_rows(x, &xr, &xc, &xo, &xs) ||
        !metal_tensor_is_f32_rows(y, &yr, &yc, &yo, &ys) || xr < (x_per_slot ? nk : m) ||
        xc != ni || yr < nk || yc != no || block == 0u || ni % block != 0u ||
        !metal_moe_experts_offset(experts, dtype, rows, ni, &wo) || ids->owner != st ||
        ckd_mul(&need, nk, sizeof(uint32_t)) || need > ids->bytes || w0->raw_nbytes > UINT32_MAX ||
        ni > UINT32_MAX || no > UINT32_MAX || xo > UINT32_MAX || yo > UINT32_MAX ||
        wo > UINT32_MAX || xs > UINT32_MAX || ys > UINT32_MAX || nk > UINT32_MAX || k == 0)
        return GEIST_E_INVALID_ARG;
    *p = (struct metal_q4k_params) {
            .n_in           = (uint32_t) ni,
            .n_out          = (uint32_t) no,
            .rows           = 1,
            .blocks_per_row = (uint32_t) (ni / block),
            .x_offset       = (uint32_t) xo,
            .w_byte_offset  = (uint32_t) wo,
            .y_offset       = (uint32_t) yo,
            .x_row_stride   = (uint32_t) xs,
            .y_row_stride   = (uint32_t) ys,
    };
    return GEIST_OK;
}

/* Whether the grouped GEMMs take an expert linear of geometry p over m *
 * k slots of n experts: x rows 8-float aligned, and the bucketing's words
 * reserved in moe_map_buffer. */
static bool metal_moe_grouped_ready(
        struct geist_backend *be, size_t n, size_t m, size_t k, const struct metal_q4k_params *p) {
    struct metal_state *st    = be->state;
    size_t              words = 0, tiles = 0, bytes = 0;
    return p->x_offset % 8u == 0u && p->x_row_stride % 8u == 0u &&
           metal_moe_map_size(n, m * k, &words, &tiles) &&
           !ckd_mul(&bytes, words, sizeof(uint32_t)) &&
           metal_scratch_reserve(be, bytes, 0, false, &st->moe_map_buffer) == GEIST_OK;
}

[[nodiscard]] static enum geist_status metal_linear_t_ids(struct geist_backend      *be,
                                                          size_t                     n,
                                                          size_t                     m,
                                                          size_t                     k,
                                                          bool                       x_per_slot,
                                                          const struct geist_weight *w0,
                                                          const struct geist_tensor *experts,
                                                          const struct geist_buffer *ids,
                                                          const struct geist_tensor *x,
                                                          struct geist_tensor       *y) {
    if (be == nullptr || be->state == nullptr || w0 == nullptr || experts == nullptr ||
        ids == nullptr || x == nullptr || y == nullptr)
        return GEIST_E_INVALID_ARG;
    struct metal_state    *st    = be->state;
    const enum geist_dtype dtype = (enum geist_dtype) w0->dtype;
    enum geist_status      s     = metal_ensure(be, METAL_TAB_MOE);
    if (s != GEIST_OK)
        return s;
    if (m >= METAL_MOE_MM_MIN_ROWS && st->tensor_mm)
        (void) metal_ensure(be, METAL_TAB_TENSOR); /* not fatal: drops tensor_mm */
    struct metal_pipeline_h *pipe = nullptr;
    uint32_t                 rpg = 0, block = 0;
    if (!metal_moe_ids_pipe(st, dtype, &pipe, &rpg, &block) || pipe == nullptr)
        return GEIST_E_UNSUPPORTED;
    struct metal_q4k_params p;
    s = metal_moe_ids_geometry(st, n, m, k, block, x_per_slot, w0, experts, ids, x, y, &p);
    if (s != GEIST_OK)
        return s;
    /* #482: a chunk's rows bucketed by expert on the device, then each
     * expert's rows as GEMM tiles (moe_map + moe_mm_<T>). */
    if (metal_moe_mm_takes(st, dtype, m, p.n_in) && metal_moe_grouped_ready(be, n, m, k, &p))
        return metal_moe_mm(be, n, m, k, x_per_slot, w0, &p, ids, x, experts, y);
    const size_t                                    nk = m * k, no = p.n_out;
    const struct metal_moe_ids_params               q    = {.estride  = (uint32_t) w0->raw_nbytes,
                                                            .per_slot = x_per_slot ? 1u : 0u,
                                                            .k        = (uint32_t) k};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "MoE expert matvec", &cmd);
    if (enc == nullptr)
        return GEIST_E_BACKEND;
    metal_msg_send_set_pipeline(st, enc, pipe);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, experts->buffer->buffer, experts->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, &p, sizeof p, 3);
    metal_msg_send_set_buffer(st, enc, ids->buffer, ids->base_off, 4);
    metal_msg_send_set_bytes(st, enc, &q, sizeof q, 5);
    metal_msg_send_dispatch(
            st,
            enc,
            (struct metal_size) {.width = (no + rpg - 1u) / rpg, .height = nk, .depth = 1},
            (struct metal_size) {.width = METAL_Q4K_N4_THREADS, .height = 1, .depth = 1});
    return metal_op_end(be, cmd, enc, "MoE expert matvec");
}

[[nodiscard]] static enum geist_status metal_moe_weighted_sum(struct geist_backend      *be,
                                                              size_t                     m,
                                                              size_t                     k,
                                                              size_t                     d,
                                                              const struct geist_tensor *w,
                                                              const struct geist_tensor *y,
                                                              const struct geist_tensor *add,
                                                              const struct geist_tensor *bias,
                                                              const struct geist_buffer *ids,
                                                              struct geist_tensor       *out) {
    if (be == nullptr || be->state == nullptr || w == nullptr || y == nullptr || add == nullptr ||
        out == nullptr)
        return GEIST_E_INVALID_ARG;
    size_t wn = 0, wo = 0, yr = 0, yc = 0, yo = 0, ys = 0, ar = 0, ac = 0, ao = 0, as = 0, orr = 0,
           oc = 0, oo = 0, os = 0, nk = 0, bo = 0, need = 0;
    bool   hb = false;
    /* The bias rows ids[s] name are below the experts there are, which only
     * the caller knows: here one row at least, d wide. */
    if (ckd_mul(&nk, m, k) || !metal_bias_of(bias, d, &hb, &bo) ||
        (hb && (ids == nullptr || ids->owner != be->state || ckd_mul(&need, nk, sizeof(uint32_t)) ||
                need > ids->bytes)))
        return GEIST_E_INVALID_ARG;
    if (!metal_tensor_is_f32_vector(w, &wn, &wo) ||
        !metal_tensor_is_f32_matrix(y, &yr, &yc, &yo, &ys) ||
        !metal_tensor_is_f32_matrix(add, &ar, &ac, &ao, &as) ||
        !metal_tensor_is_f32_matrix(out, &orr, &oc, &oo, &os) || wn < nk || yr < nk || yc != d ||
        ys != d || ar < m || ac != d || as != d || orr < m || oc != d || os != d || m == 0 ||
        d > UINT32_MAX || k > UINT32_MAX || yo > UINT32_MAX || wo > UINT32_MAX || ao > UINT32_MAX ||
        oo > UINT32_MAX)
        return GEIST_E_INVALID_ARG;
    enum geist_status s = metal_ensure(be, METAL_TAB_MOE);
    if (s != GEIST_OK)
        return s;
    struct metal_state                             *st   = be->state;
    const struct metal_moe_sum_params               q    = {.d  = (uint32_t) d,
                                                            .k  = (uint32_t) k,
                                                            .yo = (uint32_t) yo,
                                                            .wo = (uint32_t) wo,
                                                            .ao = (uint32_t) ao,
                                                            .oo = (uint32_t) oo,
                                                            .hb = hb ? 1u : 0u,
                                                            .bo = (uint32_t) bo};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "MoE weighted sum", &cmd);
    if (enc == nullptr)
        return GEIST_E_BACKEND;
    metal_msg_send_set_pipeline(st, enc, st->moe_wsum_pipeline);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, w->buffer->buffer, w->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, add->buffer->buffer, add->buffer->base_off, 2);
    metal_msg_send_set_buffer(st, enc, out->buffer->buffer, out->buffer->base_off, 3);
    metal_msg_send_set_bytes(st, enc, &q, sizeof q, 4);
    /* No bias: y stands in for the unread bindings. */
    if (hb) {
        metal_msg_send_set_buffer(st, enc, bias->buffer->buffer, bias->buffer->base_off, 5);
        metal_msg_send_set_buffer(st, enc, ids->buffer, ids->base_off, 6);
    } else {
        metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 5);
        metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 6);
    }
    metal_msg_send_dispatch(
            st,
            enc,
            (struct metal_size) {.width = (d + 255u) / 256u, .height = m, .depth = 1},
            (struct metal_size) {.width = 256, .height = 1, .depth = 1});
    return metal_op_end(be, cmd, enc, "MoE weighted sum");
}

/* fused->glu (#373): the expert FFN's activation with its biases, one
 * thread per element; rows and bias rows dense. */
[[nodiscard]] static enum geist_status metal_glu(struct geist_backend        *be,
                                                 const struct geist_glu_args *a,
                                                 const struct geist_tensor   *x,
                                                 const struct geist_tensor   *z,
                                                 struct geist_tensor         *y) {
    if (be == nullptr || be->state == nullptr || a == nullptr || x == nullptr || z == nullptr ||
        y == nullptr)
        return GEIST_E_INVALID_ARG;
    if (a->act != GEIST_GLU_SILU && a->act != GEIST_GLU_SWIGLU_OAI)
        return GEIST_E_UNSUPPORTED;
    size_t xr = 0, xc = 0, xo = 0, xs = 0, zr = 0, zc = 0, zo = 0, zs = 0, yr = 0, yc = 0, yo = 0,
           ys = 0, xbo = 0, zbo = 0, need = 0;
    bool   hx = false, hz = false;
    if (!metal_tensor_is_f32_matrix(x, &xr, &xc, &xo, &xs) ||
        !metal_tensor_is_f32_matrix(z, &zr, &zc, &zo, &zs) ||
        !metal_tensor_is_f32_matrix(y, &yr, &yc, &yo, &ys) || xr != zr || xr != yr || xc != zc ||
        xc != yc || xs != xc || zs != zc || ys != yc || xc > UINT32_MAX || xr > UINT32_MAX ||
        xo > UINT32_MAX || zo > UINT32_MAX || yo > UINT32_MAX ||
        !metal_bias_of(a->x_bias, xc, &hx, &xbo) || !metal_bias_of(a->z_bias, xc, &hz, &zbo) ||
        (a->ids != nullptr && (a->ids->owner != be->state || ckd_mul(&need, xr, sizeof(uint32_t)) ||
                               need > a->ids->bytes)))
        return GEIST_E_INVALID_ARG;
    if (xr == 0)
        return GEIST_OK;
    enum geist_status s = metal_ensure(be, METAL_TAB_MOE);
    if (s != GEIST_OK)
        return s;
    struct metal_state                             *st   = be->state;
    const struct metal_moe_glu_params               q    = {.n     = (uint32_t) xc,
                                                            .act   = a->act == GEIST_GLU_SWIGLU_OAI,
                                                            .hx    = hx ? 1u : 0u,
                                                            .hz    = hz ? 1u : 0u,
                                                            .hi    = a->ids != nullptr ? 1u : 0u,
                                                            .xo    = (uint32_t) xo,
                                                            .zo    = (uint32_t) zo,
                                                            .yo    = (uint32_t) yo,
                                                            .xbo   = (uint32_t) xbo,
                                                            .zbo   = (uint32_t) zbo,
                                                            .alpha = a->alpha,
                                                            .limit = a->limit};
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h                         *enc  = metal_op_begin(be, "MoE GLU", &cmd);
    if (enc == nullptr)
        return GEIST_E_BACKEND;
    /* Unread bindings (no bias, no ids) take x's buffer. */
    const struct geist_tensor *xb = hx ? a->x_bias : x, *zb = hz ? a->z_bias : x;
    metal_msg_send_set_pipeline(st, enc, st->moe_glu_pipeline);
    metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 0);
    metal_msg_send_set_buffer(st, enc, z->buffer->buffer, z->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, y->buffer->buffer, y->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, &q, sizeof q, 3);
    metal_msg_send_set_buffer(st, enc, xb->buffer->buffer, xb->buffer->base_off, 4);
    metal_msg_send_set_buffer(st, enc, zb->buffer->buffer, zb->buffer->base_off, 5);
    if (a->ids != nullptr)
        metal_msg_send_set_buffer(st, enc, a->ids->buffer, a->ids->base_off, 6);
    else
        metal_msg_send_set_buffer(st, enc, x->buffer->buffer, x->buffer->base_off, 6);
    metal_msg_send_dispatch(
            st,
            enc,
            (struct metal_size) {.width = (xc + 255u) / 256u, .height = xr, .depth = 1},
            (struct metal_size) {.width = 256, .height = 1, .depth = 1});
    return metal_op_end(be, cmd, enc, "MoE GLU");
}

/* The fused gate / up GEMM with the GLU for a dtype (#486): its
 * tensor-API form where the device has the matrix units, else the
 * simdgroup one; nullptr: none (the dtypes metal_moe_mm_pipe has). */
static struct metal_pipeline_h *metal_moe_mm_glu_pipe(const struct metal_state *st,
                                                      enum geist_dtype          dtype) {
    if (metal_moe_mm_pipe(st, dtype) == nullptr)
        return nullptr;
    const bool tc = st->tensor_mm;
    switch (dtype) {
    case GEIST_DTYPE_Q4_K:
        return tc && st->moe_mm_tc_glu_q4k_pipeline != nullptr ? st->moe_mm_tc_glu_q4k_pipeline
                                                               : st->moe_mm_glu_q4k_pipeline;
    case GEIST_DTYPE_Q6_K:
        return tc && st->moe_mm_tc_glu_q6k_pipeline != nullptr ? st->moe_mm_tc_glu_q6k_pipeline
                                                               : st->moe_mm_glu_q6k_pipeline;
    case GEIST_DTYPE_Q8_0:
        return tc && st->moe_mm_tc_glu_q80_pipeline != nullptr ? st->moe_mm_tc_glu_q80_pipeline
                                                               : st->moe_mm_glu_q80_pipeline;
    case GEIST_DTYPE_MXFP4:
        return tc && st->moe_mm_tc_glu_mx4_pipeline != nullptr ? st->moe_mm_tc_glu_mx4_pipeline
                                                               : st->moe_mm_glu_mx4_pipeline;
    case GEIST_DTYPE_Q5_0:
        return tc && st->moe_mm_tc_glu_q50_pipeline != nullptr ? st->moe_mm_tc_glu_q50_pipeline
                                                               : st->moe_mm_glu_q50_pipeline;
    case GEIST_DTYPE_F32:
    case GEIST_DTYPE_F16:
    case GEIST_DTYPE_BF16:
    case GEIST_DTYPE_I8:
    case GEIST_DTYPE_U8:
    case GEIST_DTYPE_Q4_0:
    case GEIST_DTYPE_Q4_1:
    case GEIST_DTYPE_Q3_K:
    case GEIST_DTYPE_Q5_K:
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
    return nullptr;
}

/* fused->moe_ffn_ids (#486): one bucketing (moe_map) for the three
 * projections, gate and up with the activation as one grouped GEMM
 * (moe_mm_glu_<T>: x staged once, no g / u round trip through memory, no
 * GLU dispatch) and down as moe_mm_<T>, all over the tiles that have rows.
 * Below METAL_MOE_MM_MIN_ROWS (a decode step's rows), with gate and up of
 * different dtypes or geometry, or a dtype without the kernels:
 * GEIST_E_UNSUPPORTED before anything is recorded. */
[[nodiscard]] static enum geist_status metal_moe_ffn_ids(struct geist_backend            *be,
                                                         const struct geist_moe_ffn_args *a) {
    if (be == nullptr || be->state == nullptr || a == nullptr || a->ids == nullptr ||
        a->x == nullptr || a->g == nullptr || a->y == nullptr)
        return GEIST_E_INVALID_ARG;
    for (size_t i = 0; i < 3; i++)
        if (a->w0[i] == nullptr || a->experts[i] == nullptr)
            return GEIST_E_INVALID_ARG;
    const struct geist_weight *wg = a->w0[0], *wu = a->w0[1], *wd = a->w0[2];
    const enum geist_dtype     dg = (enum geist_dtype) wg->dtype, dd = (enum geist_dtype) wd->dtype;
    const enum geist_glu_act   act = a->glu != nullptr ? a->glu->act : GEIST_GLU_SILU;
    if (a->m < METAL_MOE_MM_MIN_ROWS || wu->dtype != wg->dtype || wu->n_in != wg->n_in ||
        wu->n_out != wg->n_out || wu->raw_nbytes != wg->raw_nbytes ||
        (act != GEIST_GLU_SILU && act != GEIST_GLU_SWIGLU_OAI))
        return GEIST_E_UNSUPPORTED;
    enum geist_status s = metal_ensure(be, METAL_TAB_MOE);
    if (s != GEIST_OK)
        return s;
    struct metal_state *st = be->state;
    if (st->tensor_mm)
        (void) metal_ensure(be, METAL_TAB_TENSOR); /* not fatal: drops tensor_mm */
    struct metal_pipeline_h *pg = nullptr, *pd = nullptr, *glu = metal_moe_mm_glu_pipe(st, dg);
    uint32_t                 rpg = 0, bg = 0, bd = 0;
    if (glu == nullptr || !metal_moe_ids_pipe(st, dg, &pg, &rpg, &bg) || pg == nullptr ||
        !metal_moe_ids_pipe(st, dd, &pd, &rpg, &bd) || pd == nullptr ||
        !metal_moe_mm_takes(st, dg, a->m, (size_t) wg->n_in) ||
        !metal_moe_mm_takes(st, dd, a->m, (size_t) wd->n_in))
        return GEIST_E_UNSUPPORTED;
    /* The up projection is gate's geometry with its own weights: checked
     * as a linear of its own into g. */
    struct metal_q4k_params p, pu, pdn;
    s = metal_moe_ids_geometry(
            st, a->n, a->m, a->k, bg, false, wg, a->experts[0], a->ids, a->x, a->g, &p);
    if (s == GEIST_OK)
        s = metal_moe_ids_geometry(
                st, a->n, a->m, a->k, bg, false, wu, a->experts[1], a->ids, a->x, a->g, &pu);
    if (s == GEIST_OK)
        s = metal_moe_ids_geometry(
                st, a->n, a->m, a->k, bd, true, wd, a->experts[2], a->ids, a->g, a->y, &pdn);
    if (s != GEIST_OK)
        return s;
    size_t     inter = p.n_out, bias_len = 0, xbo = 0, zbo = 0;
    bool       hx = false, hz = false;
    const bool biases_ok =
            !ckd_mul(&bias_len, a->n, inter) &&
            (a->glu == nullptr || (metal_bias_of(a->glu->x_bias, bias_len, &hx, &xbo) &&
                                   metal_bias_of(a->glu->z_bias, bias_len, &hz, &zbo)));
    if (!biases_ok)
        return GEIST_E_INVALID_ARG;
    if (!metal_moe_grouped_ready(be, a->n, a->m, a->k, &p) ||
        !metal_moe_grouped_ready(be, a->n, a->m, a->k, &pdn))
        return GEIST_E_UNSUPPORTED;
    size_t words = 0, tiles = 0;
    (void) metal_moe_map_size(a->n, a->m * a->k, &words, &tiles); /* grouped_ready checked it */
    const struct metal_moe_glu_mm_params q   = {.n     = (uint32_t) a->n,
                                                .k     = (uint32_t) a->k,
                                                .es    = (uint32_t) wg->raw_nbytes,
                                                .tb    = (uint32_t) (a->n + 1u + a->m * a->k),
                                                .wu    = pu.w_byte_offset,
                                                .act   = act == GEIST_GLU_SWIGLU_OAI ? 1u : 0u,
                                                .hx    = hx ? 1u : 0u,
                                                .hz    = hz ? 1u : 0u,
                                                .xbo   = (uint32_t) xbo,
                                                .zbo   = (uint32_t) zbo,
                                                .alpha = a->glu != nullptr ? a->glu->alpha : 0.0f,
                                                .limit = a->glu != nullptr ? a->glu->limit : 0.0f};
    struct geist_buffer                 *map = st->moe_map_buffer;
    GEIST_CLEANUP(metal_pool_end) struct metal_pool pool = metal_standalone_pool(st);
    struct metal_cmdbuf_h                          *cmd  = nullptr;
    struct metal_encoder_h *enc = metal_op_begin(be, "MoE expert FFN", &cmd);
    if (enc == nullptr)
        return GEIST_E_BACKEND;
    if (!metal_moe_encode_map(st, enc, a->n, a->m * a->k, a->ids, map)) {
        (void) metal_op_end(be, cmd, enc, "MoE expert FFN");
        return GEIST_E_BACKEND;
    }
    /* No bias: x stands in for the unread bindings. */
    const struct geist_tensor *xb = hx ? a->glu->x_bias : a->x, *zb = hz ? a->glu->z_bias : a->x;
    metal_msg_send_set_pipeline(st, enc, glu);
    metal_msg_send_set_buffer(st, enc, a->x->buffer->buffer, a->x->buffer->base_off, 0);
    metal_msg_send_set_buffer(
            st, enc, a->experts[0]->buffer->buffer, a->experts[0]->buffer->base_off, 1);
    metal_msg_send_set_buffer(st, enc, a->g->buffer->buffer, a->g->buffer->base_off, 2);
    metal_msg_send_set_bytes(st, enc, &p, sizeof p, 3);
    metal_msg_send_set_buffer(st, enc, map->buffer, map->base_off, 4);
    metal_msg_send_set_bytes(st, enc, &q, sizeof q, 5);
    metal_msg_send_set_buffer(
            st, enc, a->experts[1]->buffer->buffer, a->experts[1]->buffer->base_off, 6);
    metal_msg_send_set_buffer(st, enc, xb->buffer->buffer, xb->buffer->base_off, 7);
    metal_msg_send_set_buffer(st, enc, zb->buffer->buffer, zb->buffer->base_off, 8);
    metal_msg_send_set_threadgroup_memory(st, enc, 8192u, 0u);
    const struct metal_size groups = {.width = tiles, .height = (inter + 31u) / 32u, .depth = 1};
    metal_profile_add_dispatch(st, METAL_PROFILE_DISPATCH_MOE_MM_GLU, groups);
    metal_msg_send_dispatch(
            st, enc, groups, (struct metal_size) {.width = 32u, .height = 4u, .depth = 1});
    metal_moe_encode_mm(st, enc, a->n, a->m, a->k, true, wd, &pdn, map, a->g, a->experts[2], a->y);
    return metal_op_end(be, cmd, enc, "MoE expert FFN");
}

/* GEIST_FUSED_MOE_DEVICE: the three experts' dtypes have an id-indexed
 * matvec and their widths its block. Any m: the route, the matvec and the
 * sum take one row (or slot) per threadgroup row (#245); from
 * METAL_MOE_MM_MIN_ROWS rows the dtypes need the grouped GEMM too (#482). */
static bool metal_moe_device_supported(struct geist_backend            *be,
                                       const struct geist_fusion_query *q) {
    if (q->m == 0 || q->m > UINT32_MAX || q->gate_w == nullptr || q->up_w == nullptr ||
        q->down_w == nullptr || (q->moe_route != nullptr && !metal_route_ok(q->moe_route)) ||
        metal_ensure(be, METAL_TAB_MOE) != GEIST_OK)
        return false;
    const struct geist_weight *ws[] = {q->gate_w, q->up_w, q->down_w};
    for (size_t i = 0; i < 3; i++) {
        struct metal_pipeline_h *pipe = nullptr;
        uint32_t                 rpg = 0, block = 0;
        if (!metal_moe_ids_pipe(be->state, (enum geist_dtype) ws[i]->dtype, &pipe, &rpg, &block) ||
            pipe == nullptr || (size_t) ws[i]->n_in % block != 0u)
            return false;
        /* #482: a prefill chunk's rows only as grouped GEMMs. */
        if (q->m >= METAL_MOE_MM_MIN_ROWS &&
            !metal_moe_mm_takes(
                    be->state, (enum geist_dtype) ws[i]->dtype, q->m, (size_t) ws[i]->n_in))
            return false;
    }
    return true;
}

/* Probe pairing for the fused table below. gate_up (GeGLU and SwiGLU)
 * mirrors metal_gate_up's entry checks (decode-only matvec kernel); the
 * elementwise GEGLU epilogue works for any F32 row block. */
static bool metal_fused_supported(struct geist_backend *be, const struct geist_fusion_query *q) {
    if (q == nullptr) {
        return false;
    }
    switch (q->op) {
    case GEIST_FUSED_GELU_TANH_MUL:
    case GEIST_FUSED_SILU_MUL:
        return true; /* F32 elementwise, any geometry, any m */
    case GEIST_FUSED_FFN_GATE_UP:
    case GEIST_FUSED_FFN_GATE_UP_SILU: {
        /* Q4_K or Q8_0, both weights the same: metal_gate_up's checks. */
        if (q->m != 1 || q->gate_w == nullptr || q->up_w == nullptr ||
            q->gate_w->dtype != q->up_w->dtype ||
            (q->gate_w->dtype != GEIST_DTYPE_Q4_K && q->gate_w->dtype != GEIST_DTYPE_Q8_0) ||
            q->d_model % (q->gate_w->dtype == GEIST_DTYPE_Q4_K ? 256u : 32u) != 0u ||
            (size_t) q->gate_w->n_in != q->d_model || (size_t) q->up_w->n_in != q->d_model ||
            q->gate_w->n_out != q->up_w->n_out) {
            return false;
        }
        if (metal_ensure(be, METAL_TAB_QUANT) != GEIST_OK) {
            return false;
        }
        const struct metal_state *st   = be->state;
        const bool                silu = q->op == GEIST_FUSED_FFN_GATE_UP_SILU;
        return (q->gate_w->dtype == GEIST_DTYPE_Q4_K
                        ? (silu ? st->q4k_gate_up_silu_n4_pipeline : st->q4k_gate_up_n4_pipeline)
                        : (silu ? st->q80_gate_up_silu_n4_pipeline
                                : st->q80_gate_up_n4_pipeline)) != nullptr;
    }
    case GEIST_FUSED_MOE_DEVICE:
        return metal_moe_device_supported(be, q);
    case GEIST_FUSED_RMSNORM_ADD:
    case GEIST_FUSED_RMSNORM_ADD_NORM:
    case GEIST_FUSED_ARGMAX_F32:
        /* All-F32 tensor ops; the kernels accept any well-formed row
         * block the arch passes. Pipeline creation failure at run time
         * is a real device error, not capability negotiation. */
        return true;
    case GEIST_FUSED_HADAMARD_ROTATE:
        /* Geometry only: the pipeline is still built at the first call,
         * so a shader compile failure surfaces there (#495). */
        return q->m <= UINT32_MAX &&
               metal_hadamard_geometry_ok(
                       q->width, q->block, q->perm_hd, q->perm_nk, q->perm_rep, q->inverse);
    case GEIST_FUSED_ATTN_QKV_PREP:
        /* Half-split RoPE per-head norm kernel: any row count, head_dim
         * must be even (mirrors metal_attn_qkv_prep's hd % 2 check). */
        return q->head_dim > 0 && (q->head_dim % 2u) == 0u;
    case GEIST_FUSED_ATTN_ROPE_APPEND:
        /* rope_append_rows stages a head in 512 floats of threadgroup
         * memory (mirrors metal_attn_rope_append's checks). */
        return q->head_dim > 0 && q->head_dim <= 512u && (q->head_dim % 2u) == 0u;
    case GEIST_FUSED_PLE_BLOCK:
        /* F32 gate/proj matrices AND m==1 (mirrors metal_ple_block's
         * checks — its kernels are naive decode GEMVs, rows==1 only).
         * Without the m check the plan binds fuse_ple_block_mN and every
         * gemma4 prefill fails at layer 0. */
        return q->m == 1 && q->gate_w != nullptr && q->up_w != nullptr &&
               q->gate_w->dtype == GEIST_DTYPE_F32 && q->up_w->dtype == GEIST_DTYPE_F32;
    case GEIST_FUSED_EMBEDDING_LOOKUP_SCALED:
        /* Dtype set of metal_embedding_lookup_scaled's row decoders. */
        switch ((enum geist_dtype) q->table_dtype) {
        case GEIST_DTYPE_F32:
        case GEIST_DTYPE_F16:
        case GEIST_DTYPE_BF16:
        case GEIST_DTYPE_Q4_0:
        case GEIST_DTYPE_Q8_0:
        case GEIST_DTYPE_Q4_K:
        case GEIST_DTYPE_Q5_K:
        case GEIST_DTYPE_Q6_K:
        case GEIST_DTYPE_PQ2_0:
            return true;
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
        case GEIST_DTYPE_Q5_0:
        case GEIST_DTYPE_MXFP4:
        case GEIST_DTYPE_COUNT:
            break;
        }
        return false;
    case GEIST_FUSED_GELU_TANH_MUL_SCALED:
    case GEIST_FUSED_FFN_NORM_GATE_UP:
    case GEIST_FUSED_BITNET_ACT_QUANT:
    case GEIST_FUSED_ATTN_KV_INT8:
    case GEIST_FUSED_ATTN_KV_INT4:
    case GEIST_FUSED_DELTANET_MIX:
    case GEIST_FUSED_LINEAR_GROUPED:
    case GEIST_FUSED_ROWS_WEIGHTED_SUM:
    case GEIST_FUSED_ROWS_GATHER:
        break;
    }
    return false;
}

static const struct geist_backend_primitives metal_prims =
        GEIST_BACKEND_PRIMS(metal_rmsnorm,
                            metal_add,
                            metal_mul,
                            metal_gelu_tanh,
                            metal_silu,
                            metal_rope_apply,
                            metal_attention,
                            .relu_squared = metal_relu_squared,
                            .scale_f32    = metal_scale_f32,
                            .add_bias     = metal_add_bias,
                            .layernorm    = metal_layernorm);

static const struct geist_backend_fused metal_fused = {
        .supported                    = metal_fused_supported,
        .gelu_tanh_mul                = metal_gelu_tanh_mul,
        .silu_mul                     = metal_silu_mul,
        .glu                          = metal_glu,
        .linear_t                     = metal_linear_t,
        .linear_t_pair                = metal_linear_t_pair,
        .linear_t_triple              = metal_linear_t_triple,
        .embedding_lookup_scaled      = metal_embedding_lookup_scaled,
        .embedding_lookup_scaled_rows = metal_embedding_lookup_scaled_rows,
        .kv_append_f16                = metal_kv_append_f16,
        .argmax_f32                   = metal_argmax_f32,
        .argmax_f32_ids               = metal_argmax_f32_ids,
        .embedding_lookup_scaled_ids  = metal_embedding_lookup_scaled_ids,
        .region_end_async             = metal_region_end_async,
        .async_wait                   = metal_async_wait,
        .ffn_gate_up                  = metal_ffn_gate_up,
        .ffn_gate_up_silu             = metal_ffn_gate_up_silu,
        .attn_qkv_prep                = metal_attn_qkv_prep,
        .attn_rope_append             = metal_attn_rope_append,
        .ple_block                    = metal_ple_block,
        .rmsnorm_add                  = metal_rmsnorm_add,
        .deltanet_mix                 = metal_deltanet_mix,
        .deltanet_mix_states          = metal_deltanet_mix_states,
        .attn_qgate_split             = metal_attn_qgate_split,
        .sigmoid_mul                  = metal_sigmoid_mul,
        .attention_sinks              = metal_attention_sinks,
        .hadamard_rotate              = metal_hadamard_rotate,
        .rmsnorm_add_norm             = metal_rmsnorm_add_norm,
        .moe_route                    = metal_moe_route,
        .linear_t_ids                 = metal_linear_t_ids,
        .moe_weighted_sum             = metal_moe_weighted_sum,
        .moe_ffn_ids                  = metal_moe_ffn_ids,
};

/* The immutable device belongs to this live backend. This getter intentionally
 * does not touch command queues, inference state, buffer registries or budgets. */
static enum geist_status metal_resources_snapshot(const struct geist_backend     *be,
                                                  struct geist_backend_resources *out) {
    struct metal_state *st = be->state;
    if (st == nullptr || st->device == nullptr)
        return GEIST_E_INVALID_STATE;
    *out = (struct geist_backend_resources) {
            .allocated_bytes = metal_msg_send_ulong0(st, st->device, "currentAllocatedSize"),
            .source          = GEIST_RESOURCE_METAL_DEVICE,
            .unified_memory  = metal_msg_send_bool0(st, st->device, "hasUnifiedMemory"),
    };
    return GEIST_OK;
}

/* The working set the admission check (metal_budget_admit) enforces and
 * what is left of it. currentAllocatedSize counts this device's buffers in
 * this process only, so the answer is not device-wide. */
static enum geist_status metal_memory_info(const struct geist_backend  *be,
                                           struct geist_backend_memory *out) {
    struct metal_state *st = be->state;
    if (st == nullptr || st->device == nullptr)
        return GEIST_E_INVALID_STATE;
    if (st->ws_budget == 0)
        return GEIST_E_UNSUPPORTED;
    const uint64_t used = metal_msg_send_ulong0(st, st->device, "currentAllocatedSize");
    *out                = (struct geist_backend_memory) {
            .total_bytes    = st->ws_budget,
            .free_bytes     = used < st->ws_budget ? st->ws_budget - used : 0,
            .device_wide    = false,
            .unified_memory = metal_msg_send_bool0(st, st->device, "hasUnifiedMemory"),
    };
    return GEIST_OK;
}

const struct geist_backend_descriptor geist_backend_metal =
        GEIST_BACKEND_DESCRIPTOR("metal",
                                 metal_vtbl,
                                 metal_prims,
                                 .resources_snapshot = metal_resources_snapshot,
                                 .memory_info        = metal_memory_info,
                                 .fused              = &metal_fused,
                                 .tunables           = metal_tunables,
                                 .caps = {.kv_f16_attention  = true,
                                          .kv_f16_by_default = true,
                                          .batched_submit    = true,
                                          /* Binding pages a buffer in whole (#529). */
                                          .lookup_tables_on_host = true,
                                          /* metal_linear_t switches on the resolver's dtypes. */
                                          .resolve_weight_complete = true,
                                          /* deepseek2's latent attention (#376) */
                                          .mla_device = true,
                                          /* deltanet_mix encodes 64-token sub-chunks internally
                                           * (#322), so DN models keep preferred_m_max. */
                                          .dn_subchunk = true,
                                          /* 512 would double the m_max-scaled logits scratch
                                           * (m_max x VOCAB floats — 256 MB at vocab 262k) for no
                                           * prefill gain; DN models are capped at 64 in
                                           * arch_state anyway (O(C^2) chunk cost). */
                                          .preferred_m_max = 256,
                                          .max_m = 512, /* batched-submit pipeline bound */
                                          .preferred_kv_mode = GEIST_KV_FP32});
