/*
 * src/formats/gguf/ptq1_0.c — PTQ1_0 (PrismML ternary, group 128, base-3
 * packed) to PQ2_0. geist has no PTQ1_0 kernels: a tensor in it is
 * repacked once at load and runs on PQ2_0's.
 *
 * Layout and element order: quant.h. Mirrors dequantize_row_ptq1_0 in
 * PrismML-Eng/llama.cpp (ggml/src/ggml-quants.c).
 */
#include "quant.h"

#include <stdint.h>

/* Trit n (0 = most significant) of a base-3 packed byte, 0..2. */
static inline uint8_t ptq1_0_trit(uint8_t q, uint8_t pow3) {
    return (uint8_t) (((uint16_t) (uint8_t) (q * pow3) * 3) >> 8);
}

void ptq1_0_to_pq2_0(size_t n_blocks, const uint8_t *src, uint8_t *dst) {
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    for (size_t i = 0; i < n_blocks; i++) {
        const uint8_t *qs = src + i * PTQ1_0_BLOCK_BYTES;
        uint8_t       *o  = dst + i * PQ2_0_BLOCK_BYTES;
        uint8_t        t[PTQ1_0_BLOCK_ELEMS];
        size_t         k = 0;
        for (size_t n = 0; n < 5; n++)
            for (size_t m = 0; m < 16; m++)
                t[k++] = ptq1_0_trit(qs[m], pow3[n]);
        for (size_t n = 0; n < 5; n++)
            for (size_t m = 16; m < 24; m++)
                t[k++] = ptq1_0_trit(qs[m], pow3[n]);
        for (size_t n = 0; n < 4; n++)
            for (size_t h = 24; h < 26; h++)
                t[k++] = ptq1_0_trit(qs[h], pow3[n]);
        o[0] = qs[26]; /* the fp16 scale: last here, first there */
        o[1] = qs[27];
        for (size_t b = 0; b < PQ2_0_BLOCK_ELEMS / 4; b++)
            o[2 + b] = (uint8_t) (t[4 * b] | t[4 * b + 1] << 2 | t[4 * b + 2] << 4 |
                                  t[4 * b + 3] << 6);
    }
}
