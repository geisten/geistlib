/*
 * src/archs/transformer/forward/qwen4exp.c - qwen4exp's blocks: the
 * hyper-connection residual around the shared token mixers and MoE FFN,
 * the n-gram embedding stage, the head mixer. See families/qwen35.c.
 *
 * The residual R [seq, hc, HIDDEN] lives in sess->hc_res for one pass over
 * the layers; h_in / h_out carry nothing between layers except the
 * embedding into layer 0 and the head mixer's row out of the last one.
 * The hyper-connection steps run as the backend's fusions where it has
 * them (Vulkan), else on the host over mapped buffers (the CPU backends,
 * Metal), a chunk's tokens spread over the threads; the n-gram stage runs
 * on the host; the projections go through the backend's kernels.
 *
 * Same math as llama.cpp src/models/qwen4exp.cpp (build_hc_mix,
 * build_hc_combine, build_ple).
 */
#define GEIST_INTERNAL_ARCH_LAYER

#include "internal.h"
#include "blocks.h"
#include "ple_ngram.h"
#include "gguf_dequant.h"
#include "heap.h"
#include "par.h"

#include <math.h>
#include <string.h>

static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* 1 / rms(x[0, n)) for an RMSNorm with eps. */
static float inv_rms(size_t n, const float x[static n], float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++)
        ss += (double) x[i] * x[i];
    return 1.0f / sqrtf((float) (ss / (double) n) + eps);
}

/* y[s, :] = rmsnorm(x[s, :]) * g[s, :] for the hc rows of n of one token. */
static void grouped_norm(size_t hc, size_t n, float eps, const float *x, const float *g, float *y) {
    for (size_t s = 0; s < hc; s++) {
        const float r = inv_rms(n, x + s * n, eps);
        for (size_t c = 0; c < n; c++)
            y[s * n + c] = x[s * n + c] * r * g[s * n + c];
    }
}

/* The host loops' tokens [t0, t1), for geist_par_for: one job for the
 * three steps, each reading what it needs of it. */
struct hc_job {
    size_t       hc, d;
    float        eps, sc;
    bool         accumulate;
    const float *x, *g; /* the step's two inputs; g may be null (hc_scatter) */
    float       *y;
};

static void hc_norm_rows(void *ctx, size_t t0, size_t t1) {
    const struct hc_job *j = ctx;
    for (size_t t = t0; t < t1; t++)
        grouped_norm(j->hc, j->d, j->eps, j->x + t * j->hc * j->d, j->g, j->y + t * j->hc * j->d);
}

static void hc_collapse_rows(void *ctx, size_t t0, size_t t1) {
    const struct hc_job *j  = ctx;
    const size_t         hc = j->hc, d = j->d;
    for (size_t t = t0; t < t1; t++)
        for (size_t c = 0; c < d; c++) {
            float acc = 0.0f;
            for (size_t k = 0; k < hc; k++)
                acc += j->x[(t * hc + k) * d + c] * sigmoidf(j->g[(t * hc + k) * d + c]);
            j->y[t * d + c] = acc / (float) hc;
        }
}

static void hc_scatter_rows(void *ctx, size_t t0, size_t t1) {
    const struct hc_job *j  = ctx;
    const size_t         hc = j->hc, d = j->d;
    for (size_t t = t0; t < t1; t++)
        for (size_t k = 0; k < hc; k++) {
            const float w  = j->g != nullptr ? 2.0f * sigmoidf(j->sc * j->g[t * hc + k]) : 1.0f;
            float      *rt = j->y + (t * hc + k) * d;
            for (size_t c = 0; c < d; c++)
                rt[c] = (j->accumulate ? rt[c] : 0.0f) + w * j->x[t * d + c];
        }
}

static float *map_f(struct transformer_layer_forward_ctx *ctx, struct geist_buffer *b) {
    return (float *) ctx->v->buffer_map(b);
}

/* The three hyper-connection steps: the backend's fusion where it has one
 * (fused->grouped_rmsnorm, hc_collapse, hc_scatter: Vulkan), else the
 * host loops above over mapped buffers, the same definitions, a prefill
 * chunk's tokens spread over the threads. */

static enum geist_status hc_norm(struct transformer_layer_forward_ctx *ctx,
                                 size_t                                rows,
                                 struct geist_buffer                  *x,
                                 const struct geist_tensor            *w,
                                 struct geist_buffer                  *y) {
    const size_t                      hc = ctx->st->config.hc, d = ctx->st->d_model;
    const struct geist_backend_fused *f = ctx->fused;
    if (f != nullptr && f->grouped_rmsnorm != nullptr) {
        const struct geist_tensor tx = view_2d(x, (int64_t) rows, (int64_t) hc * (int64_t) d);
        struct geist_tensor       ty = view_2d(y, (int64_t) rows, (int64_t) hc * (int64_t) d);
        const enum geist_status   s  = f->grouped_rmsnorm(ctx->be, hc, ctx->eps, &tx, w, &ty);
        if (s != GEIST_E_UNSUPPORTED)
            return s;
    }
    const float *xp = map_f(ctx, x), *g = map_f(ctx, w->buffer);
    float       *yp = map_f(ctx, y);
    if (xp == nullptr || g == nullptr || yp == nullptr)
        return GEIST_E_BACKEND;
    struct hc_job job = {.hc = hc, .d = d, .eps = ctx->eps, .x = xp, .g = g, .y = yp};
    geist_par_for(rows, hc_norm_rows, &job);
    ctx->v->buffer_unmap(y);
    ctx->v->buffer_unmap(w->buffer);
    ctx->v->buffer_unmap(x);
    return GEIST_OK;
}

/* out[t, c] = (1/hc) sum_s x[t, s, c] * sigmoid(gate[t, s, c]). */
static enum geist_status hc_collapse(struct transformer_layer_forward_ctx *ctx,
                                     struct geist_buffer                  *x,
                                     struct geist_buffer                  *gate,
                                     struct geist_buffer                  *out) {
    const size_t                      hc = ctx->st->config.hc, d = ctx->st->d_model;
    const size_t                      seq = ctx->seq;
    const struct geist_backend_fused *f   = ctx->fused;
    if (f != nullptr && f->hc_collapse != nullptr) {
        const struct geist_tensor tx = view_2d(x, (int64_t) seq, (int64_t) hc * (int64_t) d);
        const struct geist_tensor tg = view_2d(gate, (int64_t) seq, (int64_t) hc * (int64_t) d);
        struct geist_tensor       ty = view_2d(out, (int64_t) seq, (int64_t) d);
        const enum geist_status   s  = f->hc_collapse(ctx->be, hc, &tx, &tg, &ty);
        if (s != GEIST_E_UNSUPPORTED)
            return s;
    }
    const float *gp = map_f(ctx, gate), *xp = map_f(ctx, x);
    float       *y = map_f(ctx, out);
    if (gp == nullptr || xp == nullptr || y == nullptr)
        return GEIST_E_BACKEND;
    struct hc_job job = {.hc = hc, .d = d, .x = xp, .g = gp, .y = y};
    geist_par_for(seq, hc_collapse_rows, &job);
    ctx->v->buffer_unmap(out);
    ctx->v->buffer_unmap(x);
    ctx->v->buffer_unmap(gate);
    return GEIST_OK;
}

/* R[t, s, :] = (accumulate ? R[t, s, :] : 0) + w * o[t, :], w = 2 *
 * sigmoid(inj[t, s] / hc), or 1 without inj. */
static enum geist_status hc_scatter(struct transformer_layer_forward_ctx *ctx,
                                    bool                                  accumulate,
                                    struct geist_buffer                  *inj,
                                    struct geist_buffer                  *o_buf) {
    struct transformer_arch_session  *sess = ctx->sess;
    const size_t                      hc = ctx->st->config.hc, d = ctx->st->d_model;
    const size_t                      seq = ctx->seq;
    const float                       sc  = 1.0f / (float) hc;
    const struct geist_backend_fused *f   = ctx->fused;
    if (f != nullptr && f->hc_scatter != nullptr) {
        const struct geist_tensor ti = view_2d(inj, (int64_t) seq, (int64_t) hc);
        const struct geist_tensor to = view_2d(o_buf, (int64_t) seq, (int64_t) d);
        struct geist_tensor tr = view_2d(sess->hc_res, (int64_t) seq, (int64_t) hc * (int64_t) d);
        const enum geist_status s = f->hc_scatter(
                ctx->be, hc, sc, accumulate, inj != nullptr ? &ti : nullptr, &to, &tr);
        if (s != GEIST_E_UNSUPPORTED)
            return s;
    }
    float       *R  = map_f(ctx, sess->hc_res);
    const float *ip = inj != nullptr ? map_f(ctx, inj) : nullptr;
    const float *o  = map_f(ctx, o_buf);
    if (R == nullptr || (inj != nullptr && ip == nullptr) || o == nullptr)
        return GEIST_E_BACKEND;
    struct hc_job job = {
            .hc = hc, .d = d, .sc = sc, .accumulate = accumulate, .x = o, .g = ip, .y = R};
    geist_par_for(seq, hc_scatter_rows, &job);
    ctx->v->buffer_unmap(o_buf);
    if (inj != nullptr)
        ctx->v->buffer_unmap(inj);
    ctx->v->buffer_unmap(sess->hc_res);
    return GEIST_OK;
}

/* lo = silu(lo / hc), on the backend's scale_f32 and silu where it has them. */
static enum geist_status hc_lo_act(struct transformer_layer_forward_ctx *ctx) {
    struct geist_buffer                   *lo = ctx->sess->hc_lo;
    const size_t                           n  = ctx->seq * ctx->st->config.hc_rank;
    const float                            sc = 1.0f / (float) ctx->st->config.hc;
    const struct geist_backend_primitives *p  = ctx->prims;
    if (p->scale_f32 != nullptr && p->silu != nullptr) {
        struct geist_tensor     t = view_1d(lo, (int64_t) n);
        const enum geist_status s = p->scale_f32(ctx->be, &t, sc, &t);
        return s == GEIST_OK ? p->silu(ctx->be, &t, &t) : s;
    }
    float *l = map_f(ctx, lo);
    if (l == nullptr)
        return GEIST_E_BACKEND;
    for (size_t i = 0; i < n; i++) {
        const float v = l[i] * sc;
        l[i]          = v * sigmoidf(v);
    }
    ctx->v->buffer_unmap(lo);
    return GEIST_OK;
}

/* The mixer before a block (or the head's, inject == nullptr): out[t, :] =
 * mean_s(xn_s * sigmoid(gate_s)) with xn = grouped_norm(R), gate =
 * up(silu(down(xn) / hc)); hc_inj = inject(xn), scaled by 1/hc where
 * hc_scatter reads it. */
static enum geist_status hc_mix(struct transformer_layer_forward_ctx *ctx,
                                const struct geist_tensor            *norm,
                                const struct geist_tensor            *down,
                                const struct geist_weight            *down_w,
                                const struct geist_tensor            *inject,
                                const struct geist_weight            *inject_w,
                                const struct geist_tensor            *up,
                                const struct geist_weight            *up_w,
                                struct geist_buffer                  *out) {
    struct transformer_arch_session *sess = ctx->sess;
    enum geist_status                s    = hc_norm(ctx, ctx->seq, sess->hc_res, norm, sess->hc_xn);
    if (s == GEIST_OK)
        s = blk_linear(ctx, sess->hc_xn, down, down_w, sess->hc_lo);
    if (s == GEIST_OK && inject != nullptr)
        s = blk_linear(ctx, sess->hc_xn, inject, inject_w, sess->hc_inj);
    if (s == GEIST_OK)
        s = hc_lo_act(ctx);
    if (s == GEIST_OK)
        s = blk_linear(ctx, sess->hc_lo, up, up_w, sess->hc_gate);
    return s == GEIST_OK ? hc_collapse(ctx, sess->hc_xn, sess->hc_gate, out) : s;
}

/* Every stream adds the block's output by its scatter weight. */
static enum geist_status hc_combine(struct transformer_layer_forward_ctx *ctx,
                                    struct geist_buffer                  *o_buf) {
    return hc_scatter(ctx, true, ctx->sess->hc_inj, o_buf);
}

/* Layer 0: every stream starts as the embedding. */
static enum geist_status hc_init(struct transformer_layer_forward_ctx *ctx) {
    return hc_scatter(ctx, false, nullptr, ctx->h_in_buf);
}

/* The n-gram rows of the chunk, gathered and dequantized into ple_emb
 * [seq, heads * head_dim]; the ids come from tok_hist (written before the
 * forward), -1 (a soft token) hashing as the image token. */
static enum geist_status ngram_gather(struct transformer_layer_forward_ctx *ctx) {
    const struct transformer_arch_state *st     = ctx->st;
    struct transformer_arch_session     *sess   = ctx->sess;
    const struct ple_ngram              *g      = &st->ngram;
    const size_t                         n_prev = g->ngram - 1;
    const size_t                         heads  = n_prev * g->heads_per_gram;
    const size_t                         dim    = st->config.ngram_head_dim;
    float                               *emb    = map_f(ctx, sess->ple_emb);
    if (emb == nullptr || sess->tok_hist == nullptr)
        return GEIST_E_BACKEND;
    enum geist_status s = GEIST_OK;
    for (size_t t = 0; t < ctx->seq && s == GEIST_OK; t++) {
        const size_t p   = ctx->q_position + t;
        int32_t      tok = sess->tok_hist[p];
        if (tok < 0)
            tok = st->config.ngram_image_token;
        int32_t prev[PLE_NGRAM_MAX];
        for (size_t j = 0; j < n_prev; j++) { /* oldest first */
            const size_t back = n_prev - j;
            prev[j]           = p >= back ? sess->tok_hist[p - back] : -1;
        }
        int32_t rows[PLE_NGRAM_HEADS_MAX];
        ple_ngram_rows(g, tok, prev, rows);
        for (size_t h = 0; h < heads; h++) {
            if (!gguf_dequant_row_to_fp32(
                        st->ngram_table, (size_t) rows[h], dim, emb + (t * heads + h) * dim)) {
                geist_backend_set_error(
                        ctx->be, GEIST_E_FORMAT, "qwen4exp: n-gram row %d unreadable", rows[h]);
                s = GEIST_E_FORMAT;
                break;
            }
        }
    }
    ctx->v->buffer_unmap(sess->ple_emb);
    return s;
}

/* The n-gram stage before layer ngram_layer's mixer (build_ple):
 *   key   = grouped_norm(ple_key(e)),  q = grouped_norm(R)
 *   gate  = sigmoid(sign(sc) sqrt(|sc|)), sc_s = <key_s, q_s> / sqrt(HIDDEN)
 *   gated = ple_value(e) * gate_s on every stream
 *   R    += gated + silu(conv(grouped_norm(gated)))
 * conv: depthwise, causal, kernel K dilated by the n-gram size over the
 * positions' normed rows, which the ring keeps. */
static enum geist_status ngram_stage(struct transformer_layer_forward_ctx *ctx) {
    const struct transformer_arch_state *st   = ctx->st;
    struct transformer_arch_session     *sess = ctx->sess;
    struct transformer_layer_weights    *L    = ctx->L;
    const size_t                         hc = st->config.hc, d = st->d_model, wide = hc * d;
    const size_t                         K = st->config.ngram_conv_kernel, dil = st->ngram.ngram;
    const size_t                         ring_n = sess->ple_ring_n;

    enum geist_status s = ngram_gather(ctx);
    if (s == GEIST_OK)
        s = blk_linear(ctx, sess->ple_emb, &L->ple_key, &L->ple_key_w, sess->ple_k);
    if (s == GEIST_OK)
        s = blk_linear(ctx, sess->ple_emb, &L->ple_value, &L->ple_value_w, sess->ple_v);
    if (s != GEIST_OK)
        return s;

    /* One bulk copy of every input into host memory, one upload of R
     * after: on a GPU backend the buffers are device memory the host reads
     * uncached (BAR), where this loop's scattered reads took 38 s of a
     * 512-token prefill on the RTX 2080 Ti. */
    const size_t seq = ctx->seq;
    void *raw = heap_alloc_n_aligned(seq * (2 * wide + d) + wide * (5 + K), sizeof(float), 64);
    if (raw == nullptr)
        return GEIST_E_OOM;
    float *mem = raw;
    float *R = mem, *key = R + seq * wide, *val = key + seq * wide, *q = val + seq * d;
    float *gt = q + wide, *nk = gt + wide, *nq = nk + wide, *nc = nq + wide, *cw = nc + wide;
    struct {
        struct geist_buffer *b;
        size_t               n;
        float               *dst;
    } const in[] = {{sess->hc_res, seq * wide, R},
                    {sess->ple_k, seq * wide, key},
                    {sess->ple_v, seq * d, val},
                    {L->ple_norm_key.buffer, wide, nk},
                    {L->ple_norm_query.buffer, wide, nq},
                    {L->ple_norm_conv.buffer, wide, nc},
                    {L->ple_conv.buffer, wide * K, cw}};
    for (size_t i = 0; i < sizeof in / sizeof in[0] && s == GEIST_OK; i++)
        s = ctx->v->buffer_download(in[i].n * sizeof(float), (uint8_t *) in[i].dst, in[i].b);
    const float inv_sqrt_d = 1.0f / sqrtf((float) d);
    for (size_t t = 0; t < seq && s == GEIST_OK; t++) {
        const size_t p  = ctx->q_position + t;
        float       *Rt = R + t * wide, *kt = key + t * wide, *qt = q;
        grouped_norm(hc, d, ctx->eps, kt, nk, kt);
        grouped_norm(hc, d, ctx->eps, Rt, nq, qt);
        for (size_t k = 0; k < hc; k++) {
            double dot = 0.0;
            for (size_t c = 0; c < d; c++)
                dot += (double) kt[k * d + c] * qt[k * d + c];
            const float sc  = (float) dot * inv_sqrt_d;
            const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            const float gw  = sigmoidf(sc < 0.0f ? -mag : sc > 0.0f ? mag : 0.0f);
            for (size_t c = 0; c < d; c++)
                gt[k * d + c] = val[t * d + c] * gw;
        }
        /* This position's normed row into the ring, then the conv over it
         * and the K - 1 dilated predecessors (zeros before position 0). */
        float *slot = sess->ple_ring + (p % ring_n) * wide;
        grouped_norm(hc, d, ctx->eps, gt, nc, slot);
        sess->ple_ring_pos[p % ring_n] = (int64_t) p;
        const float *src[8]            = {};
        for (size_t k = 0; k < K && k < 8; k++) {
            const size_t back = (K - 1 - k) * dil;
            if (back > p)
                continue;
            const size_t pp = p - back;
            if (sess->ple_ring_pos[pp % ring_n] != (int64_t) pp) {
                geist_backend_set_error(ctx->be,
                                        GEIST_E_UNSUPPORTED,
                                        "qwen4exp: n-gram history for position %zu is gone "
                                        "(a rewind past the last %zu positions)",
                                        pp,
                                        ring_n);
                s = GEIST_E_UNSUPPORTED;
                break;
            }
            src[k] = sess->ple_ring + (pp % ring_n) * wide;
        }
        for (size_t c = 0; c < wide && s == GEIST_OK; c++) {
            float acc = 0.0f;
            for (size_t k = 0; k < K && k < 8; k++)
                if (src[k] != nullptr)
                    acc += cw[c * K + k] * src[k][c];
            Rt[c] += gt[c] + acc * sigmoidf(acc);
        }
    }
    if (s == GEIST_OK)
        s = ctx->v->buffer_upload(sess->hc_res, seq * wide * sizeof(float), (const uint8_t *) R);
    safe_free(&raw);
    return s;
}

/* What runs before either token mixer: the residual's start at layer 0,
 * the n-gram stage at its layer, then the mixer into scratch_normed. */
static enum geist_status mixer_in(struct transformer_layer_forward_ctx *ctx) {
    struct transformer_layer_weights *L = ctx->L;
    enum geist_status                 s = ctx->layer_idx == 0 ? hc_init(ctx) : GEIST_OK;
    if (s == GEIST_OK && ctx->layer_idx == ctx->st->config.ngram_layer)
        s = ngram_stage(ctx);
    if (s == GEIST_OK)
        s = hc_mix(ctx,
                   &L->hc_norm[0],
                   &L->hc_down[0],
                   &L->hc_down_w[0],
                   &L->hc_inject[0],
                   &L->hc_inject_w[0],
                   &L->hc_up[0],
                   &L->hc_up_w[0],
                   ctx->sess->scratch_normed);
    return s;
}

enum geist_status q4x_attention_block(struct transformer_layer_forward_ctx *ctx) {
    struct transformer_layer_weights *L = ctx->L;
    enum geist_status                 s = mixer_in(ctx);
    ctx->x_prenormed                    = true;
    /* blk_attention leaves the block's output in scratch_o; its residual
     * step writes scratch_h_post_attn, which nothing here reads. */
    if (s == GEIST_OK)
        s = blk_attention(
                ctx, &L->q_norm, &L->k_norm, 1.0f / sqrtf((float) ctx->hd), nullptr, false);
    return s == GEIST_OK ? hc_combine(ctx, ctx->sess->scratch_o) : s;
}

enum geist_status q4x_deltanet_block(struct transformer_layer_forward_ctx *ctx) {
    enum geist_status s = mixer_in(ctx);
    ctx->block_only     = true;
    if (s == GEIST_OK)
        s = transformer_layer_run_deltanet_block(ctx);
    ctx->block_only = false;
    return s == GEIST_OK ? hc_combine(ctx, ctx->sess->scratch_o) : s;
}

enum geist_status q4x_ffn_block(struct transformer_layer_forward_ctx *ctx) {
    struct transformer_layer_weights *L    = ctx->L;
    struct transformer_arch_session  *sess = ctx->sess;
    enum geist_status                 s    = hc_mix(ctx,
                                                    &L->hc_norm[1],
                                                    &L->hc_down[1],
                                                    &L->hc_down_w[1],
                                                    &L->hc_inject[1],
                                                    &L->hc_inject_w[1],
                                                    &L->hc_up[1],
                                                    &L->hc_up_w[1],
                                                    sess->scratch_pre_ff);
    ctx->block_only                        = true;
    if (s == GEIST_OK)
        s = blk_moe_ffn(ctx);
    ctx->block_only = false;
    if (s == GEIST_OK)
        s = hc_combine(ctx, sess->moe_acc);
    /* The head mixer is the output norm: the last layer hands the head its
     * row (config.no_output_norm). */
    const struct transformer_arch_state *st = ctx->st;
    if (s == GEIST_OK && (size_t) ctx->layer_idx + 1 == st->n_layers)
        s = hc_mix(ctx,
                   &st->hc_head_norm,
                   &st->hc_head_down,
                   &st->hc_head_down_w,
                   nullptr,
                   nullptr,
                   &st->hc_head_up,
                   &st->hc_head_up_w,
                   ctx->h_out_buf);
    return s;
}
