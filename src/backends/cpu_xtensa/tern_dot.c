/*
 * src/backends/cpu_xtensa/tern_dot.c — ternary dot product over striped
 * 2-bit weights: the portable form and the dispatch to the PIE kernel.
 *
 * Layer: BACKEND.
 *
 * Measured on an ESP32-S3 at 240 MHz (2026-11-27, one board, one run): the
 * PIE kernel takes 1.4 to 2.1 ns per weight from internal RAM, against
 * about 30 ns for the portable loop below. Not yet bound to a dtype: see
 * weight binding in backend.c and docs/ESP32S3.md.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "internal.h"

void cpu_xtensa_tern_pack_row(size_t n_in, const int8_t *w, uint8_t *row) {
    for (size_t b = 0; b < n_in / 64; b++) {
        for (size_t j = 0; j < 16; j++) {
            unsigned v = 0;
            for (size_t k = 0; k < 4; k++) {
                v |= (unsigned) (w[b * 64 + k * 16 + j] + 1) << (2 * k);
            }
            row[b * 16 + j] = (uint8_t) v;
        }
    }
}

int32_t cpu_xtensa_tern_dot(size_t n_in, const uint8_t *row, const int8_t *x, int32_t x_sum) {
#if defined(__XTENSA__)
    static const uint32_t mask03 = 0x03030303u;
    return cpu_xtensa_pie_tern_dot64(row, x, (int) (n_in / 64), &mask03) - x_sum;
#else
    int32_t acc = 0;
    for (size_t b = 0; b < n_in / 64; b++, row += 16, x += 64) {
        for (size_t j = 0; j < 16; j++) {
            const unsigned v = row[j];
            acc += (int32_t) (v & 3u) * x[j] + (int32_t) ((v >> 2) & 3u) * x[16 + j] +
                   (int32_t) ((v >> 4) & 3u) * x[32 + j] + (int32_t) (v >> 6) * x[48 + j];
        }
    }
    return acc - x_sum;
#endif
}
