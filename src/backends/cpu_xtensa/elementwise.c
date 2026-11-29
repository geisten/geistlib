/*
 * src/backends/cpu_xtensa/elementwise.c — elementwise primitives that
 * cpu_scalar computes in double.
 *
 * Layer: BACKEND.
 *
 * The LX7 has a single-precision FPU; double arithmetic is software.
 * cpu_scalar's rmsnorm sums its squares in double and cost about 1 us per
 * element on an ESP32-S3 (0.26 ms for the final norm of a d = 256 model,
 * 2026-11-27, one board). This one sums in float, in four chains.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "internal.h"

#include <geist.h>
#include <geist_backend.h>

#include "host_ops.h"

#include <math.h>

/* y = x * weight * rsqrt(mean(x^2) + eps), per row; y may alias x. The sum
 * of squares in float: for the few hundred to few thousand features of a
 * row its relative error is around 1e-6, below what the int8 activations
 * downstream resolve. Not bit-exact to cpu_scalar. */
[[nodiscard]] enum geist_status cpu_xtensa_rmsnorm(struct geist_backend      *be,
                                                   const struct geist_tensor *x,
                                                   const struct geist_tensor *w,
                                                   float                      eps,
                                                   struct geist_tensor       *y) {
    struct geist_host_ew    v;
    const enum geist_status s =
            geist_host_ew_views(be, "rmsnorm", GEIST_EW_W, x, nullptr, w, y, &v);
    if (s != GEIST_OK) {
        return s;
    }
    const size_t feat = v.feat;
    for (size_t r = 0; r < v.n / feat; r++) {
        const float *row_x = v.x + r * feat;
        float       *row_y = v.y + r * feat;
        float        s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        size_t       i = 0;
        for (; i + 4 <= feat; i += 4) {
            s0 += row_x[i] * row_x[i];
            s1 += row_x[i + 1] * row_x[i + 1];
            s2 += row_x[i + 2] * row_x[i + 2];
            s3 += row_x[i + 3] * row_x[i + 3];
        }
        for (; i < feat; i++) {
            s0 += row_x[i] * row_x[i];
        }
        const float inv = 1.0f / sqrtf(((s0 + s1) + (s2 + s3)) / (float) feat + eps);
        for (i = 0; i < feat; i++) {
            row_y[i] = row_x[i] * inv * v.w[i];
        }
    }
    return GEIST_OK;
}
