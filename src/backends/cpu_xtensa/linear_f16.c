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

#include "env.h"
#include "heap.h"
#include "host_ops.h"
#include "quant.h"

#include <math.h>
#include <string.h>

#if defined(ESP_PLATFORM)
#include "esp_heap_caps.h"
#endif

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

/* ---- W8A8: per-row int8 weight in internal RAM ----
 *
 * Measured on an ESP32-S3 (2026-11-28): the FP32 copy of the tied head
 * (318 kB) sits in PSRAM, and reading it was 3.8 of 15.3 ms per token. As
 * int8 it is a quarter of that and fits the internal heap, and the PIE
 * multiplies 16 int8 pairs per instruction. Like cpu_x86's Q8 head it is a
 * per-row symmetric quantization (scale = max|w| / 127); the activations go
 * through the same per-row int8 rule as the W2A8 linears. The logits move
 * by the two rounding errors; GEIST_Q8_LMHEAD=0 keeps the FP32 path.
 *
 * aux holds n_out rows of n_in int8, then n_out float scales. */

int32_t cpu_xtensa_q8_row_dot(size_t n_in, const int8_t *w, const int8_t *x) {
#if defined(__XTENSA__)
    return cpu_xtensa_pie_q8_dot32(w, x, (int) (n_in / 32));
#else
    int32_t acc = 0;
    for (size_t i = 0; i < n_in; i++) {
        acc += (int32_t) w[i] * x[i];
    }
    return acc;
#endif
}

static void cpu_xtensa_linear_q8_m1(const float               *x,
                                    const struct geist_weight *w,
                                    struct geist_backend      *be,
                                    float                     *y) {
    (void) be;
    const size_t   n_in   = (size_t) w->n_in, n_out = (size_t) w->n_out;
    const int8_t  *wq     = (const int8_t *) w->aux_fp32;
    const float   *scales = (const float *) (wq + n_in * n_out);
    int8_t        *xq     = (int8_t *) __builtin_alloca_with_align(n_in + 16, 128);
    memset(xq + n_in, 0, 16);
    const uint64_t t0 = cpu_xtensa_profile_on ? cpu_xtensa_profile_now() : 0;
    int32_t        sum_unused;
    const float    xs = cpu_xtensa_quantize_act_row(n_in, x, xq, &sum_unused);
    for (size_t r = 0; r < n_out; r++) {
        y[r] = (float) cpu_xtensa_q8_row_dot(n_in, wq + r * n_in, xq) * (scales[r] * xs);
    }
    if (cpu_xtensa_profile_on) {
        cpu_xtensa_profile_add(CPU_XTENSA_PROF_Q8, t0);
    }
}

static void cpu_xtensa_linear_q8_mN(size_t                     m,
                                    const float               *x,
                                    const struct geist_weight *w,
                                    struct geist_backend      *be,
                                    float                     *y) {
    for (size_t i = 0; i < m; i++) {
        cpu_xtensa_linear_q8_m1(x + i * (size_t) w->n_in, w, be, y + i * (size_t) w->n_out);
    }
}

static bool cpu_xtensa_linear_q8_bind(struct geist_weight *w) {
    const size_t n_in = (size_t) w->n_in, n_out = (size_t) w->n_out;
    if (n_in % 32 != 0 || !geist_env_flag("GEIST_Q8_LMHEAD", true) ||
        n_in * n_out > (size_t) INT32_MAX / 2) {
        return false;
    }
    const size_t bytes = n_in * n_out + n_out * sizeof(float);
#if defined(ESP_PLATFORM)
    /* ponytail: internal RAM first, PSRAM when it does not fit (a 1024 x 256
     * head is 257 kB, about all the internal heap has). free() releases both. */
    int8_t *wq = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (wq == nullptr) {
        wq = heap_alloc_aligned(bytes, OPTIMAL_ALIGNMENT);
    }
#else
    int8_t *wq = heap_alloc_aligned(bytes, OPTIMAL_ALIGNMENT);
#endif
    if (wq == nullptr) {
        return false;
    }
    float          *scales = (float *) (wq + n_in * n_out);
    const uint16_t *h      = (const uint16_t *) w->raw;
    for (size_t r = 0; r < n_out; r++, h += n_in) {
        float m = 0.0f;
        for (size_t i = 0; i < n_in; i++) {
            m = fmaxf(m, fabsf(fp16_to_fp32(h[i])));
        }
        const float inv = m > 0.0f ? 127.0f / m : 0.0f;
        for (size_t i = 0; i < n_in; i++) {
            wq[r * n_in + i] = (int8_t) lrintf(fp16_to_fp32(h[i]) * inv);
        }
        scales[r] = m / 127.0f;
    }
    geist_weight_attach_aux(w, wq, bytes, 0, 0, 0);
    w->linear_m1      = cpu_xtensa_linear_q8_m1;
    w->linear_mN      = cpu_xtensa_linear_q8_mN;
    w->linear_m1_rows = nullptr;
    return true;
}

bool cpu_xtensa_linear_f16_bind(struct geist_weight *w) {
    if (w->raw == nullptr || w->n_in <= 0 || w->n_out <= 0 || w->aux_fp32 != nullptr ||
        (w->flags & GEIST_W_EXACT) != 0) {
        return false;
    }
    if (cpu_xtensa_linear_q8_bind(w)) {
        return true;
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
