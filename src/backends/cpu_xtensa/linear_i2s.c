/*
 * src/backends/cpu_xtensa/linear_i2s.c — I2_S (BitNet b1.58) linear on
 * int8 activations: W2A8, the formulation of cpu_neon and cpu_x86.
 *
 * Layer: BACKEND.
 *
 *   y[r] = tensor_scale * (max|x| / 127) * (sum(code * xq) - sum(xq))
 *
 * Like the other W2A8 paths this is not bit-exact to cpu_scalar, which runs
 * ternary weights on float activations (docs/ARCHITECTURE.md, "where the
 * oracle stops"). The integer dot is exact; the portable form below and the
 * PIE kernel give the same integer.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "internal.h"

#include <geist_weight.h>

#include "clock.h"
#include "quant.h"

#include <math.h>
#include <string.h>

constexpr size_t XT_I2S_GROUP_ELEMS = 128;
constexpr size_t XT_VEC_BYTES       = 16;

/* Rounds half away from zero like cpu_x86: q - 0.5f and q + (-0.5f) are the
 * same IEEE operation, so selecting the half (movt.s) instead of branching
 * keeps the result bit-identical. */
static inline int32_t xt_quant_one(float q) {
    const float h  = q < 0.0f ? -0.5f : 0.5f;
    int32_t     qi = (int32_t) (q + h);
    qi             = qi > 127 ? 127 : qi;
    return qi < -128 ? -128 : qi;
}

/* Four independent chains per loop: one chain stalled on the FPU latency
 * (abs.s -> olt.s -> movt.s); measured on the chip 111 -> 80 ns per value
 * (2026-11-29, row of 768 in internal RAM). The max is exact, so splitting
 * it does not change it. noinline for the reason cpu_x86 gives: one compiled
 * instance, one rounding of max / 127 for every caller. */
[[gnu::noinline]] float
cpu_xtensa_quantize_act_row(size_t n_in, const float *x, int8_t *xq, int32_t *sum_out) {
    float  m0 = 1e-5f, m1 = 1e-5f, m2 = 1e-5f, m3 = 1e-5f;
    size_t i = 0;
    for (; i + 4 <= n_in; i += 4) {
        const float a0 = fabsf(x[i]), a1 = fabsf(x[i + 1]), a2 = fabsf(x[i + 2]),
                    a3 = fabsf(x[i + 3]);
        m0             = a0 > m0 ? a0 : m0;
        m1             = a1 > m1 ? a1 : m1;
        m2             = a2 > m2 ? a2 : m2;
        m3             = a3 > m3 ? a3 : m3;
    }
    for (; i < n_in; i++) {
        const float a = fabsf(x[i]);
        m0            = a > m0 ? a : m0;
    }
    m0                    = m1 > m0 ? m1 : m0;
    m2                    = m3 > m2 ? m3 : m2;
    const float max_abs   = m2 > m0 ? m2 : m0;
    const float act_scale = 127.0f / max_abs;
    int32_t     sum       = 0;
    for (i = 0; i + 4 <= n_in; i += 4) {
        const int32_t q0 = xt_quant_one(x[i] * act_scale), q1 = xt_quant_one(x[i + 1] * act_scale);
        const int32_t q2 = xt_quant_one(x[i + 2] * act_scale),
                      q3 = xt_quant_one(x[i + 3] * act_scale);
        xq[i]            = (int8_t) q0;
        xq[i + 1]        = (int8_t) q1;
        xq[i + 2]        = (int8_t) q2;
        xq[i + 3]        = (int8_t) q3;
        sum += q0 + q1 + q2 + q3;
    }
    for (; i < n_in; i++) {
        const int32_t q = xt_quant_one(x[i] * act_scale);
        xq[i]           = (int8_t) q;
        sum += q;
    }
    *sum_out = sum;
    return max_abs / 127.0f;
}

int32_t cpu_xtensa_i2s_row_dot(size_t n_in, const uint8_t *row, const int8_t *xq) {
#if defined(__XTENSA__)
    static const uint32_t mask03 = 0x03030303u;
    return cpu_xtensa_pie_i2s_dot128(row, xq, (int) (n_in / XT_I2S_GROUP_ELEMS), &mask03);
#else
    int32_t acc = 0;
    for (size_t g = 0; g < n_in / XT_I2S_GROUP_ELEMS; g++, row += 32, xq += XT_I2S_GROUP_ELEMS) {
        for (size_t bb = 0; bb < 32; bb++) {
            const unsigned v = row[bb];
            acc += (int32_t) (v >> 6) * xq[bb] + (int32_t) ((v >> 4) & 3u) * xq[32 + bb] +
                   (int32_t) ((v >> 2) & 3u) * xq[64 + bb] + (int32_t) (v & 3u) * xq[96 + bb];
        }
    }
    return acc;
#endif
}

static inline float i2s_scale(const struct geist_weight *w) {
    float s;
    memcpy(&s,
           (const uint8_t *) w->raw + i2_s_scale_offset((size_t) w->n_in * (size_t) w->n_out),
           sizeof s);
    return s;
}

/* The quantized row lives on the caller's stack: n_in bytes plus the vector
 * the kernel reads ahead and never multiplies. A linear must not allocate
 * (geist_weight.h). Kept beside mN: calling mN with one token measured 98.5
 * instead of 100.9 tokens/s on the chip (2026-11-29, bitnet_check, two runs
 * each). */
static void cpu_xtensa_linear_i2s_m1(const float               *x,
                                     const struct geist_weight *w,
                                     struct geist_backend      *be,
                                     float                     *y) {
    (void) be;
    const size_t   n_in      = (size_t) w->n_in;
    const size_t   n_out     = (size_t) w->n_out;
    const size_t   row_bytes = n_in / 4;
    const uint8_t *raw       = (const uint8_t *) w->raw;
    int8_t    *xq   = (int8_t *) __builtin_alloca_with_align(n_in + XT_VEC_BYTES, 8 * XT_VEC_BYTES);
    int32_t    sum  = 0;
    const bool prof = cpu_xtensa_profile_on;
    const uint64_t t0    = prof ? geist_now_ns() : 0;
    const float    scale = i2s_scale(w) * cpu_xtensa_quantize_act_row(n_in, x, xq, &sum);
    const uint64_t t1    = prof ? geist_now_ns() : 0;
    for (size_t r = 0; r < n_out; r++) {
        y[r] = (float) (cpu_xtensa_i2s_row_dot(n_in, raw + r * row_bytes, xq) - sum) * scale;
    }
    if (prof) {
        cpu_xtensa_profile_add(CPU_XTENSA_PROF_I2S_QUANT, t1 - t0);
        cpu_xtensa_profile_add(CPU_XTENSA_PROF_I2S_DOT, geist_now_ns() - t1);
    }
}

/* Prefill: each row is read once and dotted with up to XT_MN_CHUNK tokens.
 * Calling m1 per token read every weight once per token from PSRAM; a row
 * (n_in / 4 bytes) now stays in the cache for the whole chunk. The integer
 * dots and the scaling are m1's, so the result is bit-identical to it.
 * The chunk bounds the stack: XT_MN_CHUNK * n_in bytes. */
/* 16 or 32 measured the same (2026-11-29, prompts of 33 tokens): the dots
 * are bound by the kernel, not by reading the rows. */
constexpr size_t XT_MN_CHUNK = 8;

static void cpu_xtensa_linear_i2s_mN(size_t                     m,
                                     const float               *x,
                                     const struct geist_weight *w,
                                     struct geist_backend      *be,
                                     float                     *y) {
    (void) be;
    const size_t   n_in      = (size_t) w->n_in;
    const size_t   n_out     = (size_t) w->n_out;
    const size_t   row_bytes = n_in / 4;
    const uint8_t *raw       = (const uint8_t *) w->raw;
    const float    ts        = i2s_scale(w);
    int8_t        *xq   = (int8_t *) __builtin_alloca_with_align(XT_MN_CHUNK * n_in + XT_VEC_BYTES,
                                                                 8 * XT_VEC_BYTES);
    const bool     prof = cpu_xtensa_profile_on;
    for (size_t i0 = 0; i0 < m; i0 += XT_MN_CHUNK) {
        const size_t   mc = m - i0 < XT_MN_CHUNK ? m - i0 : XT_MN_CHUNK;
        float          scale[XT_MN_CHUNK];
        int32_t        sum[XT_MN_CHUNK];
        const uint64_t t0 = prof ? geist_now_ns() : 0;
        for (size_t t = 0; t < mc; t++) {
            scale[t] = ts * cpu_xtensa_quantize_act_row(
                                    n_in, x + (i0 + t) * n_in, xq + t * n_in, &sum[t]);
        }
        const uint64_t t1 = prof ? geist_now_ns() : 0;
        float         *yc = y + i0 * n_out;
        for (size_t r = 0; r < n_out; r++) {
            const uint8_t *row = raw + r * row_bytes;
            for (size_t t = 0; t < mc; t++) {
                yc[t * n_out + r] =
                        (float) (cpu_xtensa_i2s_row_dot(n_in, row, xq + t * n_in) - sum[t]) *
                        scale[t];
            }
        }
        if (prof) {
            cpu_xtensa_profile_add(CPU_XTENSA_PROF_I2S_QUANT, t1 - t0);
            cpu_xtensa_profile_add(CPU_XTENSA_PROF_I2S_DOT, geist_now_ns() - t1);
        }
    }
}

void cpu_xtensa_linear_i2s_bind(struct geist_weight *w) {
    static_assert(I2_S_BLOCK_ELEMS % XT_I2S_GROUP_ELEMS == 0,
                  "the precheck's block is whole groups");
    if ((uintptr_t) w->raw % XT_VEC_BYTES != 0) {
        return;
    }
    w->linear_m1 = cpu_xtensa_linear_i2s_m1;
    w->linear_mN = cpu_xtensa_linear_i2s_mN;
}
