/*
 * src/backends/cpu_xtensa/linear_f16.c — a dense F16 weight, decoded once.
 *
 * Layer: BACKEND.
 *
 * The LX7 has a single-precision FPU and no half-precision conversion:
 * cpu_scalar's F16 kernel converts every weight in software on every call.
 * Measured on an ESP32-S3 (2026-11-27, one board, one run): the tied F16
 * head of a 311 x 256 model took 107 of 125 ms per token. This path decodes
 * the weight to FP32 once, at load, and runs a plain FP32 dot product.
 *
 * The decode is exact (every F16 value is an FP32 value), so the result
 * differs from cpu_scalar's only by the order of the additions. It costs
 * four bytes per weight of heap, twice the file's; raw stays in use for the
 * embedding lookup of a tied head.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "internal.h"

#include <geist_weight.h>

#include "heap.h"
#include "host_ops.h"
#include "quant.h"

/* Four accumulators: the FPU's multiply-add has a latency of several
 * cycles, and one chain would wait on it. */
static void cpu_xtensa_linear_f16_m1(const float               *x,
                                     const struct geist_weight *w,
                                     struct geist_backend      *be,
                                     float                     *y) {
    (void) be;
    const size_t   n_in = (size_t) w->n_in, n_out = (size_t) w->n_out;
    const float   *row  = w->aux_fp32;
    const uint64_t t0   = cpu_xtensa_profile_on ? cpu_xtensa_profile_now() : 0;
    for (size_t r = 0; r < n_out; r++, row += n_in) {
        float  a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        size_t i = 0;
        for (; i + 4 <= n_in; i += 4) {
            a0 += row[i] * x[i];
            a1 += row[i + 1] * x[i + 1];
            a2 += row[i + 2] * x[i + 2];
            a3 += row[i + 3] * x[i + 3];
        }
        for (; i < n_in; i++) {
            a0 += row[i] * x[i];
        }
        y[r] = (a0 + a1) + (a2 + a3);
    }
    if (cpu_xtensa_profile_on) {
        cpu_xtensa_profile_add(CPU_XTENSA_PROF_F16, t0);
    }
}

static void cpu_xtensa_linear_f16_mN(size_t                     m,
                                     const float               *x,
                                     const struct geist_weight *w,
                                     struct geist_backend      *be,
                                     float                     *y) {
    for (size_t i = 0; i < m; i++) {
        cpu_xtensa_linear_f16_m1(x + i * (size_t) w->n_in, w, be, y + i * (size_t) w->n_out);
    }
}

bool cpu_xtensa_linear_f16_bind(struct geist_weight *w) {
    if (w->raw == nullptr || w->n_in <= 0 || w->n_out <= 0 || w->aux_fp32 != nullptr ||
        (w->flags & GEIST_W_EXACT) != 0) {
        return false;
    }
    const size_t n = (size_t) w->n_in * (size_t) w->n_out;
    if (n > (size_t) INT32_MAX / sizeof(float)) { /* aux_n holds the byte count */
        return false;
    }
    float *f32 = heap_alloc_aligned(n * sizeof(float), OPTIMAL_ALIGNMENT);
    if (f32 == nullptr) {
        return false; /* no room: cpu_scalar's kernel stays bound */
    }
    const uint16_t *h = (const uint16_t *) w->raw;
    for (size_t i = 0; i < n; i++) {
        f32[i] = fp16_to_fp32(h[i]);
    }
    geist_weight_attach_aux(w, f32, n * sizeof(float), 0, 0, 0);
    w->linear_m1      = cpu_xtensa_linear_f16_m1;
    w->linear_mN      = cpu_xtensa_linear_f16_mN;
    w->linear_m1_rows = nullptr;
    return true;
}
