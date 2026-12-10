/*
 * src/archs/transformer/forward/layer_deltanet.c — gated-DeltaNet token
 * mixer (qwen35 family).
 *
 * Layer: ARCHITECTURE.
 *
 * Replaces the attention block for layers with mixer == GEIST_MIXER_DELTANET.
 * Evaluation order per token (HF modeling code; spec in #281):
 *
 *   x               = rmsnorm(h, attn_norm)
 *   qkv             = W_qkv x                    [conv_dim]
 *   z               = W_z x                      [value_dim]  (output gate)
 *   b, a            = W_b x, W_a x               [n_v_heads] each
 *   beta_h          = sigmoid(b_h)
 *   g_h             = ssm_a_h * softplus(a_h + dt_bias_h)      (<= 0)
 *   y               = silu(causal_depthwise_conv1d(qkv))       (kernel K,
 *                       state = last K-1 pre-conv qkv vectors)
 *   q,k,v           = split(y); q,k = l2norm per head; q *= head_k^-0.5
 *   per v-head:  S  = S*exp(g);  d = (v - S^T k)*beta;  S += k (x) d;
 *                o  = S^T q
 *   o_h             = rmsnorm(o_h, ssm_norm) * silu(z_h)
 *   out             = W_out concat(o)            [d_model]
 *   h_out           = h + out                    (plain residual add)
 *
 * Projections run through the backend's quantized linear kernels into
 * session scratch buffers; conv + recurrence + norms are host-side f32
 * loops over mapped pointers. Decode (seq == 1) runs the sequential
 * per-token recurrence; prefill (seq > 1) runs the chunked GEMM
 * formulation (dn_head_chunk), equivalence pinned by
 * test_deltanet_chunk_int. GEIST_DN_SEQ_PREFILL=1 forces the
 * sequential path everywhere (the test oracle).
 */
#define GEIST_INTERNAL_ARCH_LAYER

#include "internal.h"
#include "profile.h"
#include "../rotation.h"
#include "../arch_state.h"

#include "checked.h"
#include "geist_gemm.h"
#include "heap.h"
#include "par.h"

#include <geist.h>
#include <geist_backend.h>

#include <math.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <stddef.h>
#include <string.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static inline float silu_f(float v) {
    const float e = expf(-fabsf(v));
    return (v >= 0.0f) ? v / (1.0f + e) : (v * e) / (1.0f + e);
}

/* The output gate: silu(z), or sigmoid(z) for qwen4exp. */
static inline float dn_gate(float z, bool sigmoid) {
    return sigmoid ? 1.0f / (1.0f + expf(-z)) : silu_f(z);
}

/* RMS-normalize `n` values of x in place with weight w (plain 1-centered
 * weight — the GGUF converter bakes any zero-centering in). */
static void rmsnorm_row(float *x, const float *w, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++)
        ss += (double) x[i] * (double) x[i];
    const float inv = (float) (1.0 / sqrt(ss / (double) n + (double) eps));
    for (size_t i = 0; i < n; i++)
        x[i] = x[i] * inv * w[i];
}

static void l2norm_row(float *x, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++)
        ss += (double) x[i] * (double) x[i];
    const float inv = (float) (1.0 / sqrt(ss + (double) eps));
    for (size_t i = 0; i < n; i++)
        x[i] *= inv;
}

/* One delta-rule step for one v-head:
 *   pass 1: S *= exp(g);  kv_mem = S^T k        (kv_mem stays L1-resident)
 *   delta  = (v - kv_mem) * beta
 *   pass 2: S += k (x) delta;  o = S^T q
 * The two passes are a real data dependency (delta needs the full
 * kv_mem). NEON: d_v-contiguous rows as float32x4 FMA chains; the
 * scalar tail covers d_v % 4 != 0 (none of the known variants). */
void transformer_dn_head_step(float       *S,  /* [d_k, d_v] */
                              const float *qh, /* [d_k] */
                              const float *kh, /* [d_k] */
                              const float *vh, /* [d_v] */
                              float        decay,
                              float        beta,
                              size_t       d_k,
                              size_t       d_v,
                              float       *kv_mem, /* scratch [d_v] */
                              float       *delta,  /* scratch [d_v] */
                              float       *o_h) {  /* out [d_v] */
#if defined(__ARM_NEON)
    const float32x4_t vdec = vdupq_n_f32(decay);
    for (size_t j = 0; j < d_v; j += 4)
        vst1q_f32(kv_mem + j, vdupq_n_f32(0.0f));
    for (size_t i = 0; i < d_k; i++) {
        float            *Srow = S + i * d_v;
        const float32x4_t vki  = vdupq_n_f32(kh[i]);
        for (size_t j = 0; j < d_v; j += 4) {
            float32x4_t sv = vmulq_f32(vld1q_f32(Srow + j), vdec);
            vst1q_f32(Srow + j, sv);
            vst1q_f32(kv_mem + j, vfmaq_f32(vld1q_f32(kv_mem + j), sv, vki));
        }
    }
    const float32x4_t vbeta = vdupq_n_f32(beta);
    for (size_t j = 0; j < d_v; j += 4) {
        const float32x4_t dv =
                vmulq_f32(vsubq_f32(vld1q_f32(vh + j), vld1q_f32(kv_mem + j)), vbeta);
        vst1q_f32(delta + j, dv);
        vst1q_f32(o_h + j, vdupq_n_f32(0.0f));
    }
    for (size_t i = 0; i < d_k; i++) {
        float            *Srow = S + i * d_v;
        const float32x4_t vki  = vdupq_n_f32(kh[i]);
        const float32x4_t vqi  = vdupq_n_f32(qh[i]);
        for (size_t j = 0; j < d_v; j += 4) {
            float32x4_t sv = vfmaq_f32(vld1q_f32(Srow + j), vld1q_f32(delta + j), vki);
            vst1q_f32(Srow + j, sv);
            vst1q_f32(o_h + j, vfmaq_f32(vld1q_f32(o_h + j), sv, vqi));
        }
    }
#else
    for (size_t j = 0; j < d_v; j++)
        kv_mem[j] = 0.0f;
    for (size_t i = 0; i < d_k; i++) {
        float      *Srow = S + i * d_v;
        const float ki   = kh[i];
        for (size_t j = 0; j < d_v; j++) {
            Srow[j] *= decay;
            kv_mem[j] += Srow[j] * ki;
        }
    }
    for (size_t j = 0; j < d_v; j++) {
        delta[j] = (vh[j] - kv_mem[j]) * beta;
        o_h[j]   = 0.0f;
    }
    for (size_t i = 0; i < d_k; i++) {
        float      *Srow = S + i * d_v;
        const float ki   = kh[i];
        const float qi   = qh[i];
        for (size_t j = 0; j < d_v; j++) {
            Srow[j] += ki * delta[j];
            o_h[j] += Srow[j] * qi;
        }
    }
#endif
}

/* No decay factor of the chunk is taken below e^DN_EXP_FLOOR: one below
 * it is 0. A fast-forgetting head runs gamma past -87 within a 64-token
 * chunk, and the decays and their products then become denormals, each a
 * microcode assist on x86 (about 3x head-loop time on a 27B). A factor
 * below e^-60 = 8.8e-27 changes no result that matters. The argument is
 * clamped as well, so a vectorized expf (libmvec) never sees one below
 * -87.3, where it takes a scalar slow path. Same floor as ATTN_EXP_FLOOR. */
static constexpr float DN_EXP_FLOOR = -60.0f;

/* e^x for x <= 0, and 0 below DN_EXP_FLOOR. */
static inline float dn_decay(float x) {
    return x < DN_EXP_FLOOR ? 0.0f : expf(fmaxf(x, DN_EXP_FLOOR));
}

/* Chunked delta-rule for C tokens of one v-head.
 * Mathematically equivalent to C sequential dn_head_step calls — pinned
 * by test_deltanet_chunk_int against the sequential path. Formulation
 * per the HF/llama.cpp chunk recipe (see #281), with
 * the (I - A_strict)^-1 forward substitution folded as (A + I) into the
 * single GEMM that consumes it. All exp arguments are <= 0 (g <= 0 and
 * gamma is non-increasing), so nothing overflows; none below
 * DN_EXP_FLOOR is taken.
 *
 *   Q,K: [C, d_k] rows at stride sq/sk (already l2-normed; Q carries
 *   d_k^-1/2)   V: [C, d_v] rows at stride sv — strides let the rows
 *   live directly in the [seq, conv_dim] y buffer, no gather copies.
 *   beta,g: [C] at element stride sbg   S: [d_k, d_v] in/out
 *   o: [C, d_v] dense out
 *
 * ws layout (see dn_chunk_ws_floats): gamma C | eg C | Kb C*d_k |
 * KCe C*d_k | Qg C*d_k | Vb C*d_v | vnew C*d_v | A C*C | attn C*C |
 * row C (scratch for the substitution).
 *
 * fresh: S is the empty sequence's
 * state, zeros, whatever its floats hold (dn_fresh), and is only written.
 * The two GEMMs that read it are zero and do not run, nor are KCe and Qg
 * formed, which only they read: 2 of the 7 GEMMs, 40 % of the
 * multiply-adds of a 64-token chunk at d_k = d_v = 128. The result is the
 * !fresh one on a zeroed S but for the sign of a zero.
 */
size_t transformer_dn_chunk_ws_floats(size_t C, size_t d_k, size_t d_v) {
    return 2 * C + 3 * C * d_k + 2 * C * d_v + 2 * C * C + C;
}

[[gnu::always_inline]] static inline void dn_head_chunk(bool         fresh,
                                                        float       *S,
                                                        const float *Q,
                                                        size_t       sq,
                                                        const float *K,
                                                        size_t       sk,
                                                        const float *V,
                                                        size_t       sv,
                                                        const float *beta,
                                                        const float *g,
                                                        size_t       sbg,
                                                        size_t       C,
                                                        size_t       d_k,
                                                        size_t       d_v,
                                                        float       *o,
                                                        float       *ws) {
    float *gamma = ws;
    float *eg    = gamma + C;
    float *Kb    = eg + C;
    float *KCe   = Kb + C * d_k;
    float *Qg    = KCe + C * d_k;
    float *Vb    = Qg + C * d_k;
    float *vnew  = Vb + C * d_v;
    float *A     = vnew + C * d_v;
    float *attn  = A + C * C;
    float *rowt  = attn + C * C;

    /* gamma = cumsum(g); scaled row variants. */
    float acc = 0.0f;
    for (size_t t = 0; t < C; t++) {
        acc += g[t * sbg];
        gamma[t] = acc;
        eg[t]    = dn_decay(acc);
    }
    for (size_t t = 0; t < C; t++) {
        const float bt = beta[t * sbg];
        for (size_t i = 0; i < d_k; i++) {
            Kb[t * d_k + i] = bt * K[t * sk + i];
            if (!fresh) { /* only the GEMMs on S read them */
                KCe[t * d_k + i] = Kb[t * d_k + i] * eg[t];
                Qg[t * d_k + i]  = Q[t * sq + i] * eg[t];
            }
        }
        for (size_t j = 0; j < d_v; j++)
            Vb[t * d_v + j] = bt * V[t * sv + j];
    }

    /* A = -(Kb K^T) o D_strict, then forward-substitute (I-A)^-1 rows.
     * Each path i > j > l through the substitution carries
     * e^(gamma_i - gamma_l), the decays telescoping, so an entry whose
     * own decay is below the floor is 0: computing it would only make
     * denormals. */
    geist_sgemm(GEIST_OP_N,
                GEIST_OP_T,
                (int) C,
                (int) C,
                (int) d_k,
                1.0f,
                Kb,
                (int) d_k,
                K,
                (int) sk,
                0.0f,
                A,
                (int) C);
    for (size_t i = 0; i < C; i++) {
        for (size_t j = 0; j < C; j++) {
            A[i * C + j] = (i > j) ? -A[i * C + j] * dn_decay(gamma[i] - gamma[j]) : 0.0f;
        }
    }
    for (size_t i = 1; i < C; i++) {
        memcpy(rowt, A + i * C, i * sizeof(float));
        for (size_t l = 0; l < i; l++) {
            if (gamma[i] - gamma[l] < DN_EXP_FLOOR) {
                A[i * C + l] = 0.0f;
                continue;
            }
            float a = rowt[l];
            for (size_t j = l + 1; j < i; j++)
                a += rowt[j] * A[j * C + l];
            A[i * C + l] = a;
        }
    }

    /* v_new = (A+I)(Vb - KCe S): the spec transforms Vb and KCe through
     * (A+I) separately, but both feed the same difference, so fold the
     * substitution into it — one C x C GEMM instead of two. Stage A*vnew
     * in Vb, which is dead after the difference. Fresh, the difference is
     * Vb: v_new = A Vb + Vb, the same sums. */
    if (fresh) {
        geist_sgemm(GEIST_OP_N,
                    GEIST_OP_N,
                    (int) C,
                    (int) d_v,
                    (int) C,
                    1.0f,
                    A,
                    (int) C,
                    Vb,
                    (int) d_v,
                    0.0f,
                    vnew,
                    (int) d_v);
        for (size_t i = 0; i < C * d_v; i++)
            vnew[i] += Vb[i];
    } else {
        geist_sgemm(GEIST_OP_N,
                    GEIST_OP_N,
                    (int) C,
                    (int) d_v,
                    (int) d_k,
                    -1.0f,
                    KCe,
                    (int) d_k,
                    S,
                    (int) d_v,
                    0.0f,
                    vnew,
                    (int) d_v);
        for (size_t i = 0; i < C * d_v; i++)
            vnew[i] += Vb[i];
        geist_sgemm(GEIST_OP_N,
                    GEIST_OP_N,
                    (int) C,
                    (int) d_v,
                    (int) C,
                    1.0f,
                    A,
                    (int) C,
                    vnew,
                    (int) d_v,
                    0.0f,
                    Vb,
                    (int) d_v);
        for (size_t i = 0; i < C * d_v; i++)
            vnew[i] += Vb[i];
    }

    /* attn = (Q K^T) o D_incl */
    geist_sgemm(GEIST_OP_N,
                GEIST_OP_T,
                (int) C,
                (int) C,
                (int) d_k,
                1.0f,
                Q,
                (int) sq,
                K,
                (int) sk,
                0.0f,
                attn,
                (int) C);
    for (size_t i = 0; i < C; i++)
        for (size_t j = 0; j < C; j++)
            attn[i * C + j] = (i >= j) ? attn[i * C + j] * dn_decay(gamma[i] - gamma[j]) : 0.0f;

    /* O = Qg S + attn v_new. */
    if (!fresh)
        geist_sgemm(GEIST_OP_N,
                    GEIST_OP_N,
                    (int) C,
                    (int) d_v,
                    (int) d_k,
                    1.0f,
                    Qg,
                    (int) d_k,
                    S,
                    (int) d_v,
                    0.0f,
                    o,
                    (int) d_v);
    geist_sgemm(GEIST_OP_N,
                GEIST_OP_N,
                (int) C,
                (int) d_v,
                (int) C,
                1.0f,
                attn,
                (int) C,
                vnew,
                (int) d_v,
                fresh ? 0.0f : 1.0f,
                o,
                (int) d_v);

    /* S = e^{gamma_last} S + (K o e^{gamma_last - gamma})^T v_new.
     * Reuse Kb as the decayed-K staging. */
    const float glast = gamma[C - 1];
    for (size_t t = 0; t < C; t++) {
        const float w = dn_decay(glast - gamma[t]);
        for (size_t i = 0; i < d_k; i++)
            Kb[t * d_k + i] = K[t * sk + i] * w;
    }
    if (!fresh) {
        const float eglast = dn_decay(glast);
        for (size_t i = 0; i < d_k * d_v; i++)
            S[i] *= eglast;
    }
    geist_sgemm(GEIST_OP_T,
                GEIST_OP_N,
                (int) d_k,
                (int) d_v,
                (int) C,
                1.0f,
                Kb,
                (int) d_k,
                vnew,
                (int) d_v,
                fresh ? 0.0f : 1.0f,
                S,
                (int) d_v);
}

void transformer_dn_head_chunk(bool         fresh,
                               float       *S,
                               const float *Q,
                               size_t       sq,
                               const float *K,
                               size_t       sk,
                               const float *V,
                               size_t       sv,
                               const float *beta,
                               const float *g,
                               size_t       sbg,
                               size_t       C,
                               size_t       d_k,
                               size_t       d_v,
                               float       *o,
                               float       *ws) {
    /* Two inlined bodies, each with fresh a constant: the branch is taken
     * once per chunk, never inside its loops. */
    if (fresh)
        dn_head_chunk(true, S, Q, sq, K, sk, V, sv, beta, g, sbg, C, d_k, d_v, o, ws);
    else
        dn_head_chunk(false, S, Q, sq, K, sk, V, sv, beta, g, sbg, C, d_k, d_v, o, ws);
}

/* Largest delta-rule chunk the host path runs at once; see
 * dn_run_prefill_chunked. Matches the metal sub-chunk (#340). */
constexpr size_t DN_SUBCHUNK = 64;

/* Per-thread delta-rule workspace of a chunked prefill of seq tokens:
 * dn_head_chunk's scratch for one sub-chunk, then the seq output rows. */
static size_t dn_prefill_thread_ws_floats(size_t seq, size_t d_k, size_t d_v) {
    const size_t sub_c = seq < DN_SUBCHUNK ? seq : DN_SUBCHUNK;
    return transformer_dn_chunk_ws_floats(sub_c, d_k, d_v) + seq * d_v;
}

/* Floats a chunked prefill of seq tokens stages on nthr threads: the conv
 * output [seq, convd], beta and g [seq, n_vh] each, the old conv state
 * [K-1, convd] and one workspace per thread. 0 if that overflows; when it
 * does not, neither does any term above. d_k and d_v are at most 512 (the
 * caller's check), so dn_head_chunk's part cannot. */
static size_t dn_prefill_ws_floats(
        size_t seq, size_t nthr, size_t n_vh, size_t d_k, size_t d_v, size_t K, size_t convd) {
    const size_t sub_c = seq < DN_SUBCHUNK ? seq : DN_SUBCHUNK;
    size_t       y_f, bg_f, old_f, o_f, thr_f, ws_all, total;
    if (K == 0 || ckd_mul(&y_f, seq, convd) || ckd_mul(&bg_f, seq, n_vh) ||
        ckd_mul(&old_f, K - 1, convd) || ckd_mul(&o_f, seq, d_v) ||
        ckd_add(&thr_f, transformer_dn_chunk_ws_floats(sub_c, d_k, d_v), o_f) ||
        ckd_mul(&ws_all, nthr, thr_f) || ckd_add(&total, y_f, bg_f) ||
        ckd_add(&total, total, bg_f) || ckd_add(&total, total, old_f) ||
        ckd_add(&total, total, ws_all)) {
        return 0;
    }
    return total;
}

/* The session's staging for a chunked prefill that needs `need` floats.
 * The first call sizes it for m_max tokens on the current team, so a
 * shorter chunk or a later call reuses it; a larger team grows it. nullptr
 * if that allocation fails, the old buffer then kept. */
static float *dn_prefill_ws(struct transformer_arch_session *sess,
                            size_t                           need,
                            size_t                           nthr,
                            size_t                           n_vh,
                            size_t                           d_k,
                            size_t                           d_v,
                            size_t                           K,
                            size_t                           convd) {
    if (need != 0 && need <= sess->dn_prefill_ws_floats) {
        return sess->dn_prefill_ws;
    }
    const size_t full = dn_prefill_ws_floats(sess->m_max, nthr, n_vh, d_k, d_v, K, convd);
    const size_t want = full > need ? full : need;
    size_t       bytes;
    if (need == 0 || ckd_mul(&bytes, want, sizeof(float))) {
        return nullptr;
    }
    float *ws = heap_alloc_aligned(bytes, OPTIMAL_ALIGNMENT);
    if (ws == nullptr) {
        return nullptr;
    }
    void *old = sess->dn_prefill_ws;
    safe_free(&old);
    sess->dn_prefill_ws        = ws;
    sess->dn_prefill_ws_floats = want;
    return ws;
}

/* Row i of the conv input: the K - 1 = hist rows of old_cst, then qkv's. */
static inline const float *
dn_conv_row(size_t i, size_t hist, size_t convd, const float *old_cst, const float *qkv) {
    return i < hist ? old_cst + i * convd : qkv + (i - hist) * convd;
}

/* Causal depthwise conv + silu for token t. The input rows are picked
 * before the channel loop, so it has no branch and vectorizes. K == 4,
 * every known variant's kernel, names its taps, so the four weights of a
 * channel load as one group; another K adds tap after tap into y_t. silu
 * gets a pass of its own: it vectorizes only where libm has a vector expf
 * (glibc's libmvec), and the conv should vectorize everywhere. */
void transformer_dn_conv_silu_row(size_t       t,
                                  size_t       K,
                                  size_t       convd,
                                  const float *old_cst,
                                  const float *qkv,
                                  const float *convw,
                                  float        y_t[static convd]) {
    const size_t hist = K - 1;
    if (K == 4) {
        const float *x0 = dn_conv_row(t, hist, convd, old_cst, qkv);
        const float *x1 = dn_conv_row(t + 1, hist, convd, old_cst, qkv);
        const float *x2 = dn_conv_row(t + 2, hist, convd, old_cst, qkv);
        const float *x3 = dn_conv_row(t + 3, hist, convd, old_cst, qkv);
        for (size_t c = 0; c < convd; c++)
            y_t[c] = convw[c * 4] * x0[c] + convw[c * 4 + 1] * x1[c] + convw[c * 4 + 2] * x2[c] +
                     convw[c * 4 + 3] * x3[c];
    } else {
        for (size_t c = 0; c < convd; c++)
            y_t[c] = 0.0f;
        for (size_t j = 0; j < K; j++) {
            const float *x = dn_conv_row(t + j, hist, convd, old_cst, qkv);
            for (size_t c = 0; c < convd; c++)
                y_t[c] += convw[c * K + j] * x[c];
        }
    }
    for (size_t c = 0; c < convd; c++)
        y_t[c] = silu_f(y_t[c]);
}

/* A chunked prefill's arguments, for its two geist_par_for bodies. */
struct dn_prefill_job {
    float        *y, *betas, *gs, *ws_all, *S, *zg;
    const float  *old_cst, *qkv, *convw, *bb, *baa, *aw, *dtb, *nrm;
    size_t        seq, n_kh, n_vh, d_k, d_v, K, keyd, vald, convd, ws_f;
    float         eps, qscale;
    bool          fresh;
    bool          gate_sigmoid; /* config.dn_gate_sigmoid */
    atomic_size_t next_slot;    /* the next range's staging slot, below nthr */
};

/* Tokens [t0, t1): conv + silu (reads only pre-conv qkv + old state, so
 * tokens are independent), per-head l2 norm + q scale, gating scalars. */
static void dn_prefill_conv_rows(void *ctx, size_t t0, size_t t1) {
    /* Locals, not j->: with -fno-strict-aliasing a store through a float
     * pointer could change *j, and the reloads would keep the gating loop
     * from vectorizing as it did before (different expf/log1pf bits). */
    const struct dn_prefill_job *j       = ctx;
    float *const                 y       = j->y;
    float *const                 betas   = j->betas;
    float *const                 gs      = j->gs;
    const float *const           old_cst = j->old_cst;
    const float *const           qkv     = j->qkv;
    const float *const           convw   = j->convw;
    const float *const           bb      = j->bb;
    const float *const           baa     = j->baa;
    const float *const           aw      = j->aw;
    const float *const           dtb     = j->dtb;
    const size_t                 n_kh    = j->n_kh;
    const size_t                 n_vh    = j->n_vh;
    const size_t                 d_k     = j->d_k;
    const size_t                 K       = j->K;
    const size_t                 keyd    = j->keyd;
    const size_t                 convd   = j->convd;
    const float                  eps     = j->eps;
    const float                  qscale  = j->qscale;
    for (size_t t = t0; t < t1; t++) {
        float *y_t = y + t * convd;
        transformer_dn_conv_silu_row(t, K, convd, old_cst, qkv, convw, y_t);
        float *q = y_t;
        float *k = y_t + keyd;
        for (size_t h = 0; h < n_kh; h++) {
            l2norm_row(q + h * d_k, d_k, eps);
            l2norm_row(k + h * d_k, d_k, eps);
            for (size_t i = 0; i < d_k; i++)
                q[h * d_k + i] *= qscale;
        }
        for (size_t hv = 0; hv < n_vh; hv++) {
            betas[t * n_vh + hv] = 1.0f / (1.0f + expf(-bb[t * n_vh + hv]));
            const float sp       = log1pf(expf(baa[t * n_vh + hv] + dtb[hv]));
            gs[t * n_vh + hv]    = aw[hv] * sp;
        }
    }
}

/* V-heads [h0, h1): the delta rule in sub-chunks of DN_SUBCHUNK tokens, S
 * threaded through, then the gated RMSNorm, in this range's staging slot. */
static void dn_prefill_heads(void *ctx, size_t h0, size_t h1) {
    struct dn_prefill_job *j     = ctx;
    const float *const     y     = j->y;
    const float *const     betas = j->betas;
    const float *const     gs    = j->gs;
    float *const           S     = j->S;
    float *const           zg    = j->zg;
    const float *const     nrm   = j->nrm;
    const bool             fresh = j->fresh;
    const size_t           seq   = j->seq;
    const size_t           n_kh  = j->n_kh;
    const size_t           n_vh  = j->n_vh;
    const size_t           d_k   = j->d_k;
    const size_t           d_v   = j->d_v;
    const size_t           convd = j->convd;
    const size_t           keyd  = j->keyd;
    const size_t           vald  = j->vald;
    const size_t           ws_f  = j->ws_f;
    const float            eps   = j->eps;
    float                 *ws    = j->ws_all + geist_par_slot(&j->next_slot) * ws_f;
    float                 *o     = ws + ws_f - seq * d_v;
    for (size_t hv = h0; hv < h1; hv++) {
        const size_t hk = hv % n_kh; /* tiled v-head order, see decode path */
        for (size_t off = 0; off < seq; off += DN_SUBCHUNK) {
            const size_t c  = seq - off < DN_SUBCHUNK ? seq - off : DN_SUBCHUNK;
            const float *yr = y + off * convd;
            float       *Sh = S + hv * d_k * d_v;
            const float *qr = yr + hk * d_k;
            const float *kr = yr + keyd + hk * d_k;
            const float *vr = yr + 2 * keyd + hv * d_v;
            const float *br = betas + off * n_vh + hv;
            const float *gr = gs + off * n_vh + hv;
            /* The first sub-chunk writes a fresh S, every later one reads it. */
            transformer_dn_head_chunk(fresh && off == 0,
                                      Sh,
                                      qr,
                                      convd,
                                      kr,
                                      convd,
                                      vr,
                                      convd,
                                      br,
                                      gr,
                                      n_vh,
                                      c,
                                      d_k,
                                      d_v,
                                      o + off * d_v,
                                      ws);
        }
        for (size_t t = 0; t < seq; t++) {
            float *o_t = o + t * d_v;
            float *z_t = zg + t * vald + hv * d_v;
            rmsnorm_row(o_t, nrm, d_v, eps);
            for (size_t i = 0; i < d_v; i++)
                z_t[i] = o_t[i] * dn_gate(z_t[i], j->gate_sigmoid); /* read, then reused */
        }
    }
}

/* Chunked prefill. Conv + norms + gating run as whole-batch passes into
 * the session's staging (dn_prefill_ws), then the delta rule per v-head
 * (OMP) in sub-chunks of DN_SUBCHUNK tokens. Returns false if that staging
 * cannot be had; the caller falls back to the sequential token loop. */
static bool dn_run_prefill_chunked(struct transformer_arch_session *sess,
                                   bool         fresh, /* the state is zeros (dn_fresh) */
                                   float       *qkv,   /* [seq, convd] pre-conv, mapped */
                                   float       *zg,    /* [seq, vald] gate in / mix out */
                                   const float *bb,
                                   const float *baa,
                                   const float *convw,
                                   const float *aw,
                                   const float *dtb,
                                   const float *nrm,
                                   float       *cstate, /* [(K-1) * convd] */
                                   float       *S,      /* [n_vh * d_k * d_v] */
                                   size_t       seq,
                                   size_t       n_kh,
                                   size_t       n_vh,
                                   size_t       d_k,
                                   size_t       d_v,
                                   size_t       K,
                                   size_t       keyd,
                                   size_t       vald,
                                   size_t       convd,
                                   float        eps,
                                   float        qscale) {
    const size_t hist_rows = K - 1;
    const size_t y_f       = seq * convd;
    const size_t bg_f      = seq * n_vh;
    const size_t old_f     = hist_rows * convd;
    /* The delta rule runs in sub-chunks of at most DN_SUBCHUNK tokens, S
     * threaded through: its O(C^2) terms then cost the same whatever m the
     * caller batches, so the surrounding GEMMs may take larger m
     * (caps.dn_subchunk). Boundaries sit at multiples of DN_SUBCHUNK. */
    const size_t ws_f = dn_prefill_thread_ws_floats(seq, d_k, d_v);
    const size_t nthr = geist_par_max_threads();
    /* All staging up front — nothing inside the head loop, so a failure
     * here leaves state untouched and the sequential fallback stays
     * valid. The session keeps it across layers and calls. */
    float *y = dn_prefill_ws(sess,
                             dn_prefill_ws_floats(seq, nthr, n_vh, d_k, d_v, K, convd),
                             nthr,
                             n_vh,
                             d_k,
                             d_v,
                             K,
                             convd);
    if (y == nullptr)
        return false;
    float *betas   = y + y_f;
    float *gs      = betas + bg_f;
    float *old_cst = gs + bg_f;
    float *ws_all  = old_cst + old_f;
    if (fresh)
        memset(old_cst, 0, old_f * sizeof(float));
    else
        memcpy(old_cst, cstate, old_f * sizeof(float));

    struct dn_prefill_job job = {.y            = y,
                                 .betas        = betas,
                                 .gs           = gs,
                                 .ws_all       = ws_all,
                                 .S            = S,
                                 .zg           = zg,
                                 .old_cst      = old_cst,
                                 .qkv          = qkv,
                                 .convw        = convw,
                                 .bb           = bb,
                                 .baa          = baa,
                                 .aw           = aw,
                                 .dtb          = dtb,
                                 .nrm          = nrm,
                                 .seq          = seq,
                                 .n_kh         = n_kh,
                                 .n_vh         = n_vh,
                                 .d_k          = d_k,
                                 .d_v          = d_v,
                                 .K            = K,
                                 .keyd         = keyd,
                                 .vald         = vald,
                                 .convd        = convd,
                                 .ws_f         = ws_f,
                                 .eps          = eps,
                                 .gate_sigmoid = sess->model->config.dn_gate_sigmoid,
                                 .qscale       = qscale,
                                 .fresh        = fresh};
    /* Conv + silu for every token, then gating scalars. */
    geist_par_for(seq, dn_prefill_conv_rows, &job);

    /* Roll the conv state forward by seq tokens: the new last K-1
     * pre-conv rows, taking from old state when seq < K-1. */
    for (size_t j = 0; j < hist_rows; j++) {
        const ptrdiff_t src = (ptrdiff_t) (seq + j) - (ptrdiff_t) hist_rows;
        const float    *row = (src >= 0) ? qkv + (size_t) src * convd : old_cst + (seq + j) * convd;
        memcpy(cstate + j * convd, row, convd * sizeof(float));
    }

    /* Each range of v-heads claims one of the nthr staging slots: a call
     * runs at most geist_par_max_threads() ranges, each once. */
    atomic_init(&job.next_slot, 0);
    geist_par_for(n_vh, dn_prefill_heads, &job);
    return true;
}

/* One token's sequential step, for geist_par_for over its v-heads. */
struct dn_step_job {
    const float *q, *k, *val, *b_t, *a_t, *aw, *dtb, *nrm;
    float       *S, *z_t, *o_t; /* o_t aliases z_t */
    size_t       n_kh, d_k, d_v;
    float        eps;
    bool         gate_sigmoid; /* config.dn_gate_sigmoid */
};

/* V-heads [h0, h1): gating scalars, the delta-rule recurrence, then the
 * gated per-head RMSNorm. */
static void dn_step_heads(void *ctx, size_t h0, size_t h1) {
    const struct dn_step_job *j    = ctx; /* locals: see dn_prefill_conv_rows */
    const float *const        q    = j->q;
    const float *const        k    = j->k;
    const float *const        val  = j->val;
    const float *const        b_t  = j->b_t;
    const float *const        a_t  = j->a_t;
    const float *const        aw   = j->aw;
    const float *const        dtb  = j->dtb;
    const float *const        nrm  = j->nrm;
    float *const              S    = j->S;
    float *const              z_t  = j->z_t;
    float *const              o_t  = j->o_t;
    const size_t              n_kh = j->n_kh;
    const size_t              d_k  = j->d_k;
    const size_t              d_v  = j->d_v;
    const float               eps  = j->eps;
    for (size_t hv = h0; hv < h1; hv++) {
        const float beta = 1.0f / (1.0f + expf(-b_t[hv]));
        /* softplus in f32; aw = -exp(A_log) already */
        const float sp    = log1pf(expf(a_t[hv] + dtb[hv]));
        const float g     = aw[hv] * sp;
        const float decay = expf(g);

        /* GGUF v-heads are in TILED order [G0_v0, G1_v0, ...] (the
         * converter's _reorder_v_heads): v-head position hv maps to
         * k-head hv % n_kh. Identity when n_vh == n_kh (0.8B);
         * load-bearing for the 27B's 16:48 split. */
        const size_t hk = hv % n_kh;
        const float *qh = q + hk * d_k;
        const float *kh = k + hk * d_k;
        const float *vh = val + hv * d_v;
        float       *Sh = S + hv * d_k * d_v;

        float kv_mem[512], delta[512], o_h[512];
        transformer_dn_head_step(Sh, qh, kh, vh, decay, beta, d_k, d_v, kv_mem, delta, o_h);

        /* 6. gated per-head RMSNorm + silu(z) gate. o_t aliases z_t,
         * so read the gate BEFORE overwriting. */
        rmsnorm_row(o_h, nrm, d_v, eps);
        for (size_t i = 0; i < d_v; i++) {
            const float gate  = dn_gate(z_t[hv * d_v + i], j->gate_sigmoid);
            o_t[hv * d_v + i] = o_h[i] * gate;
        }
    }
}

enum dn_profile_stage : uint32_t {
    DN_PROFILE_NORM = 0,
    DN_PROFILE_BETA_ALPHA,
    DN_PROFILE_QKV,
    DN_PROFILE_Z,
    DN_PROFILE_MIX,
    DN_PROFILE_OUT,
    DN_PROFILE_COUNT,
};
static_assert(sizeof(enum dn_profile_stage) == sizeof(uint32_t));

TRANSFORMER_PROFILE_DEFINE(g_dn_profile,
                           "transformer deltanet",
                           DN_PROFILE_COUNT,
                           "norm",
                           "beta_alpha",
                           "qkv",
                           "z",
                           "mix",
                           "out");

/* Close stage `stage` and start the next one at now. */
static inline void dn_profile_mark(size_t stage, uint64_t *t0) {
    if (*t0 != 0) {
        transformer_profile_add(&g_dn_profile, stage, *t0);
        *t0 = geist_now_ns();
    }
}

[[nodiscard]] enum geist_status
transformer_layer_run_deltanet_block(struct transformer_layer_forward_ctx *ctx) {
    struct transformer_arch_session       *sess  = ctx->sess;
    struct transformer_arch_state         *st    = ctx->st;
    struct transformer_layer_weights      *L     = ctx->L;
    struct geist_backend                  *be    = ctx->be;
    const struct geist_backend_vtbl       *v     = ctx->v;
    const struct geist_backend_primitives *prims = ctx->prims;
    const struct geist_backend_fused      *fused = ctx->fused;
    const size_t                           seq   = ctx->seq;

    const size_t n_kh   = st->config.dn_n_k_heads;
    const size_t n_vh   = st->config.dn_n_v_heads;
    const size_t d_k    = st->config.dn_head_k;
    const size_t d_v    = st->config.dn_head_v;
    const size_t K      = st->config.dn_conv_kernel;
    const size_t keyd   = n_kh * d_k;
    const size_t vald   = n_vh * d_v;
    const size_t convd  = 2 * keyd + vald;
    const float  eps    = ctx->eps;
    const float  qscale = 1.0f / sqrtf((float) d_k);
    /* 0.8B has n_kh == n_vh; larger variants (27B: 16 k-heads, 48
     * v-heads) share each k-head across n_vh/n_kh v-heads. */
    const size_t vh_per_kh = n_vh / n_kh;

    if (sess->dn_conv_state == nullptr || sess->dn_S == nullptr ||
        sess->dn_conv_state[ctx->layer_idx] == nullptr || sess->dn_S[ctx->layer_idx] == nullptr ||
        vh_per_kh == 0) {
        geist_backend_set_error(be, GEIST_E_INVALID_STATE, "deltanet: state not allocated");
        return GEIST_E_INVALID_STATE;
    }

    /* 1. Input norm into scratch_normed [seq, d_model]. */
    struct geist_tensor t_h_2d  = view_2d(ctx->h_in_buf, ctx->SEQ, st->d_model);
    struct geist_tensor t_x_2d  = view_2d(sess->scratch_normed, ctx->SEQ, st->d_model);
    struct geist_tensor t_gamma = view_1d(L->attn_norm.buffer, st->d_model);
    uint64_t            t0      = transformer_profile_enabled(&g_dn_profile) ? geist_now_ns() : 0;
    enum geist_status   s =
            ctx->block_only ? GEIST_OK : prims->rmsnorm(be, &t_h_2d, &t_gamma, eps, &t_x_2d);
    if (s != GEIST_OK)
        return s;
    dn_profile_mark(DN_PROFILE_NORM, &t0);

    /* 2. Projections through the backend linear kernels. beta and alpha
     * run first: on a prism.hadamard model they are the one pair that
     * reads the normed input unrotated, and qkv / z read it rotated in
     * place (rotation.h). */
    /* beta and alpha each in their own scratch — the resolved CPU
     * kernels write at buffer_map(y_buf) start, so a shared buffer with
     * offset views would alias. */
    struct geist_tensor t_b = view_2d(sess->dn_scratch_b, ctx->SEQ, (int64_t) n_vh);
    s                       = linear_w_or_legacy(be,
                                                 v,
                                                 sess->scratch_normed,
                                                 sess->dn_scratch_b,
                                                 &L->dn_beta_w,
                                                 seq,
                                                 &t_x_2d,
                                                 &L->dn_beta,
                                                 &t_b);
    if (s != GEIST_OK)
        return s;
    struct geist_tensor t_a = view_2d(sess->dn_scratch_a, ctx->SEQ, (int64_t) n_vh);
    s                       = linear_w_or_legacy(be,
                                                 v,
                                                 sess->scratch_normed,
                                                 sess->dn_scratch_a,
                                                 &L->dn_alpha_w,
                                                 seq,
                                                 &t_x_2d,
                                                 &L->dn_alpha,
                                                 &t_a);
    if (s != GEIST_OK)
        return s;

    dn_profile_mark(DN_PROFILE_BETA_ALPHA, &t0);
    s = transformer_rotate_rows(st, seq, st->d_model, sess->scratch_normed);
    if (s != GEIST_OK)
        return s;
    struct geist_tensor t_qkv = view_2d(sess->dn_scratch_qkv, ctx->SEQ, (int64_t) convd);
    s                         = linear_w_or_legacy(be,
                                                   v,
                                                   sess->scratch_normed,
                                                   sess->dn_scratch_qkv,
                                                   &L->dn_qkv_w,
                                                   seq,
                                                   &t_x_2d,
                                                   &L->dn_qkv,
                                                   &t_qkv);
    if (s != GEIST_OK)
        return s;
    dn_profile_mark(DN_PROFILE_QKV, &t0);
    struct geist_tensor t_z = view_2d(sess->dn_scratch_z, ctx->SEQ, (int64_t) vald);
    s                       = linear_w_or_legacy(be,
                                                 v,
                                                 sess->scratch_normed,
                                                 sess->dn_scratch_z,
                                                 &L->dn_z_w,
                                                 seq,
                                                 &t_x_2d,
                                                 &L->dn_z,
                                                 &t_z);
    if (s != GEIST_OK)
        return s;
    dn_profile_mark(DN_PROFILE_Z, &t0);
    /* 3..7: a batched-submit backend may keep the complete stateful mixer
     * on-device. Unsupported is side-effect free by contract, so the host
     * oracle below remains the universal fallback. */
    bool mixed_on_backend = false;
    /* Per-row state slots of a speculative verify (#192): only a backend
     * mixer that reports writing them keeps the verify's rows_ok. */
    bool       rows_written = false;
    const bool rows_req     = sess->dn_txn_active && sess->dn_rows_req && seq == sess->dn_txn_k &&
                              sess->dn_row_S_buf != nullptr;
    if (fused != nullptr && fused->deltanet_mix != nullptr) {
        struct geist_tensor t_conv_w = view_2d(L->dn_conv.buffer, (int64_t) convd, (int64_t) K);
        struct geist_tensor t_aw     = view_1d(L->dn_a.buffer, (int64_t) n_vh);
        struct geist_tensor t_dtb    = view_1d(L->dn_dt_bias.buffer, (int64_t) n_vh);
        struct geist_tensor t_nrm    = view_1d(L->dn_norm.buffer, (int64_t) d_v);
        struct geist_tensor t_cstate =
                view_2d(sess->dn_conv_state[ctx->layer_idx], (int64_t) (K - 1), (int64_t) convd);
        struct geist_tensor t_S =
                view_3d(sess->dn_S[ctx->layer_idx], (int64_t) n_vh, (int64_t) d_k, (int64_t) d_v);
        struct geist_deltanet_mix_args args = {.gate_sigmoid = st->config.dn_gate_sigmoid,
                                               .qkv          = &t_qkv,
                                               .z            = &t_z,
                                               .beta         = &t_b,
                                               .alpha        = &t_a,
                                               .conv_w       = &t_conv_w,
                                               .ssm_a        = &t_aw,
                                               .dt_bias      = &t_dtb,
                                               .norm_w       = &t_nrm,
                                               .conv_state   = &t_cstate,
                                               .delta_state  = &t_S,
                                               .seq          = seq,
                                               .n_k_heads    = n_kh,
                                               .n_v_heads    = n_vh,
                                               .head_k       = d_k,
                                               .head_v       = d_v,
                                               .conv_kernel  = K,
                                               .eps          = eps};
        /* Per-row state slots of a speculative verify (#192). */
        struct geist_tensor t_rc, t_rs;
        if (rows_req) {
            size_t dn = 0;
            for (size_t li = 0; li < (size_t) ctx->layer_idx; li++)
                dn += st->layers[li].mixer == GEIST_MIXER_DELTANET;
            const size_t conv_n = (K - 1) * convd, s_n = n_vh * d_k * d_v;
            t_rc = view_1d(sess->dn_row_conv_buf, (int64_t) (TRANSFORMER_DN_ROW_SLOTS * conv_n));
            t_rc.offset = dn * TRANSFORMER_DN_ROW_SLOTS * conv_n * sizeof(float);
            t_rs        = view_1d(sess->dn_row_S_buf, (int64_t) (TRANSFORMER_DN_ROW_SLOTS * s_n));
            t_rs.offset = dn * TRANSFORMER_DN_ROW_SLOTS * s_n * sizeof(float);
            args.row_conv_state  = &t_rc;
            args.row_delta_state = &t_rs;
            args.rows_written    = &rows_written;
        }
        /* A forward committed ahead (#590) leaves this state as it is and
         * writes the next one to the second buffers; there is no host
         * mixer for that. */
        struct geist_tensor t_co, t_so;
        if (sess->ahead.encoding) {
            t_co = view_2d(sess->ahead.dn_conv[ctx->layer_idx], (int64_t) (K - 1), (int64_t) convd);
            t_so = view_3d(
                    sess->ahead.dn_S[ctx->layer_idx], (int64_t) n_vh, (int64_t) d_k, (int64_t) d_v);
            args.conv_state_out  = &t_co;
            args.delta_state_out = &t_so;
        }
        s = fused->deltanet_mix(be, &args);

        if (s == GEIST_OK)
            mixed_on_backend = true;
        else if (s != GEIST_E_UNSUPPORTED || sess->ahead.encoding)
            return s;
    }
    if (rows_req && !(mixed_on_backend && rows_written))
        sess->dn_rows_ok = false;

    if (!mixed_on_backend) {
        /* Host oracle: conv + gating + recurrence + gated norm. */
        float       *qkv    = (float *) v->buffer_map(sess->dn_scratch_qkv);
        float       *zg     = (float *) v->buffer_map(sess->dn_scratch_z);
        float       *bb     = (float *) v->buffer_map(sess->dn_scratch_b);
        float       *baa    = (float *) v->buffer_map(sess->dn_scratch_a);
        const float *convw  = (const float *) v->buffer_map(L->dn_conv.buffer);
        const float *aw     = (const float *) v->buffer_map(L->dn_a.buffer);
        const float *dtb    = (const float *) v->buffer_map(L->dn_dt_bias.buffer);
        const float *nrm    = (const float *) v->buffer_map(L->dn_norm.buffer);
        float       *cstate = (float *) v->buffer_map(sess->dn_conv_state[ctx->layer_idx]);
        float       *S      = (float *) v->buffer_map(sess->dn_S[ctx->layer_idx]);
        if (cstate == nullptr || S == nullptr) {
            /* Device-only state and no fused kernel for this geometry: the
             * host oracle cannot reach it. Name the geometry so this reads
             * as an unsupported model shape, not a backend fault (#470). */
            geist_backend_set_error(be,
                                    GEIST_E_UNSUPPORTED,
                                    "deltanet: recurrent state not host-mappable and no fused "
                                    "kernel covers this geometry (head_k=%zu, head_v=%zu, "
                                    "n_v_heads=%zu, conv_kernel=%zu)",
                                    d_k,
                                    d_v,
                                    n_vh,
                                    K);
            return GEIST_E_UNSUPPORTED;
        }
        if (qkv == nullptr || zg == nullptr || bb == nullptr || baa == nullptr ||
            convw == nullptr || aw == nullptr || dtb == nullptr || nrm == nullptr || d_v > 512 ||
            d_k > 512) {
            geist_backend_set_error(be, GEIST_E_BACKEND, "deltanet: buffer_map failed");
            return GEIST_E_BACKEND;
        }

        /* mixer output rows accumulate here, then one linear to d_model */
        float *mix = zg; /* reuse the z buffer in place: gate consumed per row */

        /* Prefill (seq > 1): chunked delta rule — GEMM work instead of seq
         * sequential state passes. Decode and the (alloc-failure) fallback
         * take the exact sequential loop below. */
        const bool fresh   = sess->dn_fresh != nullptr && sess->dn_fresh[ctx->layer_idx];
        const bool chunked = seq > 1 && !st->runtime_flags.dn_seq_prefill &&
                             dn_run_prefill_chunked(sess,
                                                    fresh,
                                                    qkv,
                                                    zg,
                                                    bb,
                                                    baa,
                                                    convw,
                                                    aw,
                                                    dtb,
                                                    nrm,
                                                    cstate,
                                                    S,
                                                    seq,
                                                    n_kh,
                                                    n_vh,
                                                    d_k,
                                                    d_v,
                                                    K,
                                                    keyd,
                                                    vald,
                                                    convd,
                                                    eps,
                                                    qscale);
        if (fresh) {
            /* The token loop reads the state: make it the zeros it stands for. */
            if (!chunked) {
                memset(cstate, 0, (K - 1) * convd * sizeof(float));
                memset(S, 0, n_vh * d_k * d_v * sizeof(float));
            }
            sess->dn_fresh[ctx->layer_idx] = false;
        }

        for (size_t t = 0; chunked == false && t < seq; t++) {
            float *qkv_t = qkv + t * convd;

            /* 3. causal depthwise conv over [cstate | current]: y[c] =
             * silu(sum_j w[c][j] * hist[j][c]) where hist is the last K
             * pre-conv vectors ending at t. Conv weight layout from GGUF
             * [K, convd] row-major C: convw[c*K + j]. Update the rolling
             * state BEFORE overwriting qkv_t with the conv result. */
            float y[16384]; /* convd <= 16384 for all known variants (27B: 10240) */
            if (convd > sizeof y / sizeof y[0]) {
                geist_backend_set_error(be, GEIST_E_UNSUPPORTED, "deltanet: conv_dim too large");
                return GEIST_E_UNSUPPORTED;
            }
#if defined(__ARM_NEON)
            if (K == 4) {
                /* Kernel-4 fast path: vld4 deinterleaves w[c][4] into 4
                 * per-tap vectors of 4 channels; history rows are channel-
                 * contiguous. silu stays scalar (expf). */
                const float *h0 = cstate;             /* t-3 */
                const float *h1 = cstate + convd;     /* t-2 */
                const float *h2 = cstate + 2 * convd; /* t-1 */
                size_t       c  = 0;
                for (; c + 4 <= convd; c += 4) {
                    const float32x4x4_t wv  = vld4q_f32(convw + c * 4);
                    float32x4_t         acc = vmulq_f32(wv.val[0], vld1q_f32(h0 + c));
                    acc                     = vfmaq_f32(acc, wv.val[1], vld1q_f32(h1 + c));
                    acc                     = vfmaq_f32(acc, wv.val[2], vld1q_f32(h2 + c));
                    acc                     = vfmaq_f32(acc, wv.val[3], vld1q_f32(qkv_t + c));
                    float av[4];
                    vst1q_f32(av, acc);
                    y[c]     = silu_f(av[0]);
                    y[c + 1] = silu_f(av[1]);
                    y[c + 2] = silu_f(av[2]);
                    y[c + 3] = silu_f(av[3]);
                }
                for (; c < convd; c++) {
                    float acc = convw[c * 4] * h0[c] + convw[c * 4 + 1] * h1[c] +
                                convw[c * 4 + 2] * h2[c] + convw[c * 4 + 3] * qkv_t[c];
                    y[c]      = silu_f(acc);
                }
            } else
#endif
            {
                for (size_t c = 0; c < convd; c++) {
                    float acc = 0.0f;
                    for (size_t j = 0; j < K; j++) {
                        /* history index: j=0..K-2 from cstate, j=K-1 is current */
                        const float xv = (j + 1 < K) ? cstate[j * convd + c] : qkv_t[c];
                        acc += convw[c * K + j] * xv;
                    }
                    y[c] = silu_f(acc);
                }
            }
            /* roll conv state: drop oldest, append current pre-conv vector */
            if (K >= 2) {
                memmove(cstate, cstate + convd, (K - 2) * convd * sizeof(float));
                memcpy(cstate + (K - 2) * convd, qkv_t, convd * sizeof(float));
            }

            /* 4. split + per-head l2 norm + q scale */
            float *q   = y;            /* [n_kh, d_k] */
            float *k   = y + keyd;     /* [n_kh, d_k] */
            float *val = y + 2 * keyd; /* [n_vh, d_v] */
            for (size_t h = 0; h < n_kh; h++) {
                l2norm_row(q + h * d_k, d_k, eps);
                l2norm_row(k + h * d_k, d_k, eps);
                for (size_t i = 0; i < d_k; i++)
                    q[h * d_k + i] *= qscale;
            }

            /* 5. gating scalars + delta-rule recurrence per v-head */
            const float *b_t = bb + t * n_vh;
            const float *a_t = baa + t * n_vh;
            float       *z_t = zg + t * vald;
            float       *o_t = mix + t * vald; /* == z_t buffer, overwritten below */

            const struct dn_step_job job = {.q            = q,
                                            .k            = k,
                                            .val          = val,
                                            .b_t          = b_t,
                                            .a_t          = a_t,
                                            .aw           = aw,
                                            .dtb          = dtb,
                                            .nrm          = nrm,
                                            .S            = S,
                                            .z_t          = z_t,
                                            .o_t          = o_t,
                                            .n_kh         = n_kh,
                                            .d_k          = d_k,
                                            .d_v          = d_v,
                                            .eps          = eps,
                                            .gate_sigmoid = st->config.dn_gate_sigmoid};
            geist_par_for(n_vh, dn_step_heads, (void *) &job);
        }

        v->buffer_unmap(sess->dn_scratch_qkv);
        v->buffer_unmap(sess->dn_scratch_z);
        v->buffer_unmap(sess->dn_scratch_b);
        v->buffer_unmap(sess->dn_scratch_a);
        v->buffer_unmap(L->dn_conv.buffer);
        v->buffer_unmap(L->dn_a.buffer);
        v->buffer_unmap(L->dn_dt_bias.buffer);
        v->buffer_unmap(L->dn_norm.buffer);
        v->buffer_unmap(sess->dn_conv_state[ctx->layer_idx]);
        v->buffer_unmap(sess->dn_S[ctx->layer_idx]);
    }

    /* 7. out projection [seq, vald] -> [seq, d_model] into scratch_o,
     * then plain residual add into h_out (h_post_attn slot, so the FFN
     * block reads the same place as after an attention block). */
    /* A rotated ssm_out reads H(S P mix): permuted, so out of place, into
     * the qkv scratch the mixer has finished with. */
    dn_profile_mark(DN_PROFILE_MIX, &t0);
    struct geist_buffer *mix_buf = sess->dn_scratch_z;
    if (st->rotation.active) {
        s = transformer_rotate(
                st, seq, vald, true, false, sess->dn_scratch_z, sess->dn_scratch_qkv);
        if (s != GEIST_OK)
            return s;
        mix_buf = sess->dn_scratch_qkv;
    }
    struct geist_tensor t_mix  = view_2d(mix_buf, ctx->SEQ, (int64_t) vald);
    struct geist_tensor t_o_2d = view_2d(sess->scratch_o, ctx->SEQ, st->d_model);
    s                          = linear_w_or_legacy(
            be, v, mix_buf, sess->scratch_o, &L->dn_out_w, seq, &t_mix, &L->dn_out, &t_o_2d);
    if (s != GEIST_OK || ctx->block_only)
        return s;
    struct geist_tensor t_h_post = view_2d(sess->scratch_h_post_attn, ctx->SEQ, st->d_model);
    s                            = prims->add(be, &t_h_2d, &t_o_2d, &t_h_post);
    if (s != GEIST_OK)
        return s;
    dn_profile_mark(DN_PROFILE_OUT, &t0);
    /* Recurrent state advanced — there is no KV to advance, but the
     * shared kv_len bookkeeping still drives positions for the attn
     * layers; ctx->kv_len_now is applied by the caller as usual. */
    return GEIST_OK;
}

/* Batched decode (#26): the DeltaNet block for n independent sessions
 * stepped as one pass. The norm and the four input projections run
 * once over the carrier's n rows, the stateful mixer once per sequence on its
 * row (seq = 1, that sequence's own conv and recurrent state), and the out
 * projection and residual once over the n rows again. Row b of every carrier
 * buffer belongs to seqs[b]; no state is shared between sequences. Needs the
 * backend's fused mixer (Metal, Vulkan). */
enum geist_status
transformer_layer_run_deltanet_multi(struct transformer_layer_forward_ctx  *ctx,
                                     size_t                                 n,
                                     struct transformer_arch_session *const seqs[static n]) {
    struct transformer_arch_session       *sess  = ctx->sess; /* the carrier */
    struct transformer_arch_state         *st    = ctx->st;
    struct transformer_layer_weights      *L     = ctx->L;
    struct geist_backend                  *be    = ctx->be;
    const struct geist_backend_vtbl       *v     = ctx->v;
    const struct geist_backend_primitives *prims = ctx->prims;
    const struct geist_backend_fused      *fused = ctx->fused;
    const size_t                           seq   = ctx->seq;
    const size_t                           n_kh  = st->config.dn_n_k_heads;
    const size_t                           n_vh  = st->config.dn_n_v_heads;
    const size_t                           d_k   = st->config.dn_head_k;
    const size_t                           d_v   = st->config.dn_head_v;
    const size_t                           K     = st->config.dn_conv_kernel;
    const size_t                           keyd  = n_kh * d_k;
    const size_t                           vald  = n_vh * d_v;
    const size_t                           convd = 2 * keyd + vald;
    if (seq != n || fused == nullptr || fused->deltanet_mix == nullptr) {
        return GEIST_E_UNSUPPORTED;
    }
    struct geist_tensor t_h_2d  = view_2d(ctx->h_in_buf, ctx->SEQ, st->d_model);
    struct geist_tensor t_x_2d  = view_2d(sess->scratch_normed, ctx->SEQ, st->d_model);
    struct geist_tensor t_gamma = view_1d(L->attn_norm.buffer, st->d_model);
    enum geist_status   s       = prims->rmsnorm(be, &t_h_2d, &t_gamma, ctx->eps, &t_x_2d);
    struct geist_tensor t_b     = view_2d(sess->dn_scratch_b, ctx->SEQ, (int64_t) n_vh);
    struct geist_tensor t_a     = view_2d(sess->dn_scratch_a, ctx->SEQ, (int64_t) n_vh);
    struct geist_tensor t_qkv   = view_2d(sess->dn_scratch_qkv, ctx->SEQ, (int64_t) convd);
    struct geist_tensor t_z     = view_2d(sess->dn_scratch_z, ctx->SEQ, (int64_t) vald);
    if (s == GEIST_OK)
        s = linear_w_or_legacy(be,
                               v,
                               sess->scratch_normed,
                               sess->dn_scratch_b,
                               &L->dn_beta_w,
                               seq,
                               &t_x_2d,
                               &L->dn_beta,
                               &t_b);
    if (s == GEIST_OK)
        s = linear_w_or_legacy(be,
                               v,
                               sess->scratch_normed,
                               sess->dn_scratch_a,
                               &L->dn_alpha_w,
                               seq,
                               &t_x_2d,
                               &L->dn_alpha,
                               &t_a);
    if (s == GEIST_OK)
        s = transformer_rotate_rows(st, seq, st->d_model, sess->scratch_normed);
    if (s == GEIST_OK)
        s = linear_w_or_legacy(be,
                               v,
                               sess->scratch_normed,
                               sess->dn_scratch_qkv,
                               &L->dn_qkv_w,
                               seq,
                               &t_x_2d,
                               &L->dn_qkv,
                               &t_qkv);
    if (s == GEIST_OK)
        s = linear_w_or_legacy(be,
                               v,
                               sess->scratch_normed,
                               sess->dn_scratch_z,
                               &L->dn_z_w,
                               seq,
                               &t_x_2d,
                               &L->dn_z,
                               &t_z);
    struct geist_tensor t_conv_w = view_2d(L->dn_conv.buffer, (int64_t) convd, (int64_t) K);
    struct geist_tensor t_aw     = view_1d(L->dn_a.buffer, (int64_t) n_vh);
    struct geist_tensor t_dtb    = view_1d(L->dn_dt_bias.buffer, (int64_t) n_vh);
    struct geist_tensor t_nrm    = view_1d(L->dn_norm.buffer, (int64_t) d_v);
    /* One call for every session's mixer step where the backend has it
     * (batch 3, deltanet_mix_states): the same math, in the same order, as
     * the per-session calls below. GEIST_DECODE_BATCH_PER_SESSION=1 at load
     * keeps the per-session calls (the A/B and the identity test). */
    if (s == GEIST_OK && !st->runtime_flags.batch_per_session &&
        fused->deltanet_mix_states != nullptr && n <= 8) {
        struct geist_tensor  cs_t[8], s_t[8];
        struct geist_tensor *cs_p[8], *s_p[8];
        bool                 ok = true;
        for (size_t b = 0; b < n; b++) {
            struct transformer_arch_session *q = seqs[b];
            if (q->dn_conv_state == nullptr || q->dn_S == nullptr ||
                q->dn_conv_state[ctx->layer_idx] == nullptr || q->dn_S[ctx->layer_idx] == nullptr) {
                ok = false;
                break;
            }
            cs_t[b] = view_2d(q->dn_conv_state[ctx->layer_idx], (int64_t) (K - 1), (int64_t) convd);
            s_t[b] = (struct geist_tensor) {.buffer = q->dn_S[ctx->layer_idx],
                                            .dtype  = GEIST_DTYPE_F32,
                                            .layout = GEIST_LAYOUT_DENSE,
                                            .ndim   = 3,
                                            .shape = {(int64_t) n_vh, (int64_t) d_k, (int64_t) d_v},
                                            .stride = {(int64_t) (d_k * d_v), (int64_t) d_v, 1}};
            cs_p[b] = &cs_t[b], s_p[b] = &s_t[b];
        }
        struct geist_deltanet_mix_args args = {.gate_sigmoid = st->config.dn_gate_sigmoid,
                                               .qkv          = &t_qkv,
                                               .z            = &t_z,
                                               .beta         = &t_b,
                                               .alpha        = &t_a,
                                               .conv_w       = &t_conv_w,
                                               .ssm_a        = &t_aw,
                                               .dt_bias      = &t_dtb,
                                               .norm_w       = &t_nrm,
                                               .seq          = n,
                                               .n_k_heads    = n_kh,
                                               .n_v_heads    = n_vh,
                                               .head_k       = d_k,
                                               .head_v       = d_v,
                                               .conv_kernel  = K,
                                               .eps          = ctx->eps};
        const enum geist_status        ms =
                ok ? fused->deltanet_mix_states(be, n, &args, cs_p, s_p) : GEIST_E_UNSUPPORTED;
        if (ms == GEIST_OK) {
            for (size_t b = 0; b < n; b++)
                if (seqs[b]->dn_fresh != nullptr)
                    seqs[b]->dn_fresh[ctx->layer_idx] = false;
            goto mixed;
        }
        if (ms != GEIST_E_UNSUPPORTED)
            return ms;
    }
    for (size_t b = 0; s == GEIST_OK && b < n; b++) {
        struct transformer_arch_session *q = seqs[b];
        if (q->dn_conv_state == nullptr || q->dn_S == nullptr ||
            q->dn_conv_state[ctx->layer_idx] == nullptr || q->dn_S[ctx->layer_idx] == nullptr) {
            return GEIST_E_INVALID_STATE;
        }
        struct geist_tensor r_qkv =
                view_2d_at(sess->dn_scratch_qkv, b * convd * sizeof(float), 1, (int64_t) convd);
        struct geist_tensor r_z =
                view_2d_at(sess->dn_scratch_z, b * vald * sizeof(float), 1, (int64_t) vald);
        struct geist_tensor r_b =
                view_2d_at(sess->dn_scratch_b, b * n_vh * sizeof(float), 1, (int64_t) n_vh);
        struct geist_tensor r_a =
                view_2d_at(sess->dn_scratch_a, b * n_vh * sizeof(float), 1, (int64_t) n_vh);
        struct geist_tensor t_cstate =
                view_2d(q->dn_conv_state[ctx->layer_idx], (int64_t) (K - 1), (int64_t) convd);
        struct geist_tensor t_S = {.buffer = q->dn_S[ctx->layer_idx],
                                   .dtype  = GEIST_DTYPE_F32,
                                   .layout = GEIST_LAYOUT_DENSE,
                                   .ndim   = 3,
                                   .shape  = {(int64_t) n_vh, (int64_t) d_k, (int64_t) d_v},
                                   .stride = {(int64_t) (d_k * d_v), (int64_t) d_v, 1}};
        struct geist_deltanet_mix_args args = {.gate_sigmoid = st->config.dn_gate_sigmoid,
                                               .qkv          = &r_qkv,
                                               .z            = &r_z,
                                               .beta         = &r_b,
                                               .alpha        = &r_a,
                                               .conv_w       = &t_conv_w,
                                               .ssm_a        = &t_aw,
                                               .dt_bias      = &t_dtb,
                                               .norm_w       = &t_nrm,
                                               .conv_state   = &t_cstate,
                                               .delta_state  = &t_S,
                                               .seq          = 1,
                                               .n_k_heads    = n_kh,
                                               .n_v_heads    = n_vh,
                                               .head_k       = d_k,
                                               .head_v       = d_v,
                                               .conv_kernel  = K,
                                               .eps          = ctx->eps};
        s                                   = fused->deltanet_mix(be, &args);
        if (s == GEIST_OK && q->dn_fresh != nullptr)
            q->dn_fresh[ctx->layer_idx] = false;
    }
    if (s != GEIST_OK)
        return s;
mixed:;
    struct geist_buffer *mix_buf = sess->dn_scratch_z;
    if (st->rotation.active) {
        s = transformer_rotate(
                st, seq, vald, true, false, sess->dn_scratch_z, sess->dn_scratch_qkv);
        if (s != GEIST_OK)
            return s;
        mix_buf = sess->dn_scratch_qkv;
    }
    struct geist_tensor t_mix  = view_2d(mix_buf, ctx->SEQ, (int64_t) vald);
    struct geist_tensor t_o_2d = view_2d(sess->scratch_o, ctx->SEQ, st->d_model);
    s                          = linear_w_or_legacy(
            be, v, mix_buf, sess->scratch_o, &L->dn_out_w, seq, &t_mix, &L->dn_out, &t_o_2d);
    if (s != GEIST_OK)
        return s;
    struct geist_tensor t_h_post = view_2d(sess->scratch_h_post_attn, ctx->SEQ, st->d_model);
    return prims->add(be, &t_h_2d, &t_o_2d, &t_h_post);
}
