/*
 * src/backends/cpu_xtensa/attention.c — causal attention over an FP32 KV
 * cache for the ESP32-S3. Layer: BACKEND.
 *
 * The arithmetic of the shared reference (attention_kv_rows in
 * common/gemma4_kernels.c): per query head one dot per key in index order,
 * softmax with the running max per block of ATTN_F32_BLOCK, the exp sum in
 * double, the values accumulated in key order, divided by the sum last. Only
 * the loop order differs: heads outermost, four keys at a time. Each key's dot is still its
 * own chain over i, and each output element still adds the keys in order,
 * so the result is the reference's bit for bit (same compiler flags).
 *
 * Why: on the LX7 a single dot chain waits on the FPU latency, about 9
 * cycles per multiply-add measured (2026-11-29); four independent chains
 * fill it. One pass over out[] now serves four keys instead of one.
 * F16 KV goes to the reference unchanged.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "internal.h"

#include "../common/gemma4_kernels.h"

#include <math.h>

static void xt_attn_head(size_t       n_keys,
                         size_t       kv_stride,
                         size_t       head_dim,
                         const float *qv,
                         const float *k,
                         const float *v,
                         float       *outv) {
    float  scores[ATTN_F32_BLOCK];
    float  max_score = 0.0f;
    double sum_exp   = 0.0;
    for (size_t i = 0; i < head_dim; i++) {
        outv[i] = 0.0f;
    }
    for (size_t b0 = 0; b0 < n_keys; b0 += ATTN_F32_BLOCK) {
        const size_t n  = n_keys - b0 < ATTN_F32_BLOCK ? n_keys - b0 : ATTN_F32_BLOCK;
        const float *kb = k + b0 * kv_stride, *vb = v + b0 * kv_stride;
        size_t       j = 0;
        for (; j + 4 <= n; j += 4) {
            const float *k0 = kb + j * kv_stride, *k1 = k0 + kv_stride, *k2 = k1 + kv_stride,
                        *k3 = k2 + kv_stride;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (size_t i = 0; i < head_dim; i++) {
                d0 += qv[i] * k0[i];
                d1 += qv[i] * k1[i];
                d2 += qv[i] * k2[i];
                d3 += qv[i] * k3[i];
            }
            scores[j]     = d0;
            scores[j + 1] = d1;
            scores[j + 2] = d2;
            scores[j + 3] = d3;
        }
        for (; j < n; j++) {
            const float *kr = kb + j * kv_stride;
            float        d  = 0.0f;
            for (size_t i = 0; i < head_dim; i++) {
                d += qv[i] * kr[i];
            }
            scores[j] = d;
        }
        float block_max = scores[0];
        for (j = 1; j < n; j++) {
            block_max = scores[j] > block_max ? scores[j] : block_max;
        }
        if (b0 == 0) {
            max_score = block_max;
        } else if (block_max > max_score) {
            const float d = max_score - block_max;
            const float c = d < ATTN_EXP_FLOOR ? 0.0f : expf(d);
            sum_exp *= c;
            for (size_t i = 0; i < head_dim; i++) {
                outv[i] *= c;
            }
            max_score = block_max;
        }
        for (j = 0; j < n; j++) {
            scores[j] = expf(fmaxf(scores[j] - max_score, ATTN_EXP_FLOOR));
            sum_exp += scores[j];
        }
        for (j = 0; j + 4 <= n; j += 4) {
            const float *v0 = vb + j * kv_stride, *v1 = v0 + kv_stride, *v2 = v1 + kv_stride,
                        *v3 = v2 + kv_stride;
            const float s0 = scores[j], s1 = scores[j + 1], s2 = scores[j + 2], s3 = scores[j + 3];
            for (size_t i = 0; i < head_dim; i++) {
                float o = outv[i];
                o += s0 * v0[i];
                o += s1 * v1[i];
                o += s2 * v2[i];
                o += s3 * v3[i];
                outv[i] = o;
            }
        }
        for (; j < n; j++) {
            const float *vv = vb + j * kv_stride;
            for (size_t i = 0; i < head_dim; i++) {
                outv[i] += scores[j] * vv[i];
            }
        }
    }
    if (sum_exp > 0.0) {
        const float inv_sum = (float) (1.0 / sum_exp);
        for (size_t i = 0; i < head_dim; i++) {
            outv[i] *= inv_sum;
        }
    }
}

void cpu_xtensa_attention_f32(size_t       n_q,
                              size_t       n_kv,
                              size_t       q_offset,
                              size_t       n_q_heads,
                              size_t       n_kv_heads,
                              size_t       head_dim,
                              size_t       sliding_window,
                              const float *q,
                              const float *k,
                              const float *v,
                              float       *out) {
    const size_t group  = n_q_heads / n_kv_heads;
    const size_t stride = n_kv_heads * head_dim;
    /* Head-major: the queries of one head walk the same K / V columns, which
     * then stay in the 64 kB data cache; token-major cycled through every
     * head's columns and missed when the KV cache lives in PSRAM. */
    for (size_t h = 0; h < n_q_heads; h++) {
        const size_t kv_h = h / group;
        for (size_t t = 0; t < n_q; t++) {
            const size_t q_pos = q_offset + t;
            const size_t s_lo  = sliding_window > 0 && q_pos + 1 > sliding_window
                                         ? q_pos + 1 - sliding_window
                                         : 0;
            const size_t s_hi  = q_pos < n_kv ? q_pos : n_kv - 1; /* inclusive */
            const size_t base  = (t * n_q_heads + h) * head_dim;
            xt_attn_head(s_hi + 1 - s_lo,
                         stride,
                         head_dim,
                         q + base,
                         k + s_lo * stride + kv_h * head_dim,
                         v + s_lo * stride + kv_h * head_dim,
                         out + base);
        }
    }
}
