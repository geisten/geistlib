//
// The logistic function in float with the exp argument never above 0.
//
// 1 / (1 + expf(-x)) divides by infinity once expf overflows (x < -88.72),
// and gcc's -ffast-math on x86 vectorizes a float division as rcpps and a
// Newton-Raphson step, r * (2 - d * r): for d = inf that is 0 * inf = NaN
// where the division gives 0 (#522). Here the divisor stays in [1, 2].
//
#pragma once

#include <math.h>

[[nodiscard]] static inline float sigmoidf(float x) {
    const float e = expf(-fabsf(x));
    return (x >= 0.0f ? 1.0f : e) / (1.0f + e);
}
