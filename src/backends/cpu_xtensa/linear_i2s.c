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

#include "quant.h"

#include <math.h>
#include <string.h>

constexpr size_t XT_I2S_GROUP_ELEMS = 128;
constexpr size_t XT_VEC_BYTES       = 16;

/* noinline for the reason cpu_x86 gives: one compiled instance, one
 * rounding of max / 127 for every caller. */
[[gnu::noinline]] float
cpu_xtensa_quantize_act_row(size_t n_in, const float *x, int8_t *xq, int32_t *sum_out) {
    float max_abs = 1e-5f;
    for (size_t i = 0; i < n_in; i++) {
        const float a = fabsf(x[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const float act_scale = 127.0f / max_abs;
    int32_t     sum       = 0;
    for (size_t i = 0; i < n_in; i++) {
        const float q  = x[i] * act_scale;
        int32_t     qi = (int32_t) (q < 0.0f ? q - 0.5f : q + 0.5f);
        if (qi > 127) {
            qi = 127;
        }
        if (qi < -128) {
            qi = -128;
        }
        xq[i] = (int8_t) qi;
        sum  += qi;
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
 * the kernel reads ahead. A linear must not allocate (geist_weight.h). */
static void cpu_xtensa_linear_i2s_m1(const float               *x,
                                     const struct geist_weight *w,
                                     struct geist_backend      *be,
                                     float                     *y) {
    (void) be;
    const size_t   n_in      = (size_t) w->n_in;
    const size_t   n_out     = (size_t) w->n_out;
    const size_t   row_bytes = n_in / 4;
    const uint8_t *raw       = (const uint8_t *) w->raw;
    int8_t        *xq = (int8_t *) __builtin_alloca_with_align(n_in + XT_VEC_BYTES, 8 * XT_VEC_BYTES);
    memset(xq + n_in, 0, XT_VEC_BYTES);
    int32_t        sum   = 0;
    const bool     prof  = cpu_xtensa_profile_on;
    const uint64_t t0    = prof ? cpu_xtensa_profile_now() : 0;
    const float    scale = i2s_scale(w) * cpu_xtensa_quantize_act_row(n_in, x, xq, &sum);
    const uint64_t t1    = prof ? cpu_xtensa_profile_now() : 0;
    for (size_t r = 0; r < n_out; r++) {
        y[r] = (float) (cpu_xtensa_i2s_row_dot(n_in, raw + r * row_bytes, xq) - sum) * scale;
    }
    if (prof) {
        cpu_xtensa_profile_add(CPU_XTENSA_PROF_I2S_QUANT, t0 + (cpu_xtensa_profile_now() - t1));
        cpu_xtensa_profile_add(CPU_XTENSA_PROF_I2S_DOT, t1);
    }
}

static void cpu_xtensa_linear_i2s_mN(size_t                     m,
                                     const float               *x,
                                     const struct geist_weight *w,
                                     struct geist_backend      *be,
                                     float                     *y) {
    for (size_t i = 0; i < m; i++) {
        cpu_xtensa_linear_i2s_m1(x + i * (size_t) w->n_in, w, be, y + i * (size_t) w->n_out);
    }
}

bool cpu_xtensa_linear_i2s_bind(struct geist_weight *w) {
    if (w->raw == nullptr || w->n_in <= 0 || w->n_out <= 0 ||
        (size_t) w->n_in % XT_I2S_GROUP_ELEMS != 0 || (uintptr_t) w->raw % XT_VEC_BYTES != 0) {
        return false;
    }
    w->linear_m1 = cpu_xtensa_linear_i2s_m1;
    w->linear_mN = cpu_xtensa_linear_i2s_mN;
    return true;
}
