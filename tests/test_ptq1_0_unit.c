/*
 * test_ptq1_0_unit — ptq1_0_to_pq2_0, the repack a PTQ1_0 tensor (PrismML
 * ternary, 1.75 bpw) loads through: the PQ2_0 blocks it writes must
 * dequantize to the floats the PTQ1_0 blocks stand for, bit for bit.
 *
 *   1. Layout: a block packed here the way quantize_row_ptq1_0_ref in
 *      PrismML-Eng/llama.cpp packs it (element k of the block a known
 *      trit; five base-3 digits a byte, most significant first, stored as
 *      ceil(v * 256 / 243); the qh bytes four digits shifted up by one;
 *      the fp16 scale last). Every element must come out as
 *      (trit - 1) * d at its own position, which pins the element order
 *      (16 bytes trit-major, 8 bytes trit-major, 2 bytes trit-major).
 *   2. Any bytes: 4096 blocks of random bytes, the 13 values no packer
 *      writes (243..255) included, against the decode of
 *      dequantize_row_ptq1_0 written out here.
 *
 * Deterministic, no model needed.
 */
#include "test_helpers.h"

#include "quant.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Element k's trit in the layout case: no period of 2, 5, 8 or 16. */
static uint8_t trit_of(size_t k) {
    return (uint8_t) ((k * k + k / 7) % 3);
}

/* `digits` base-3 digits, most significant first, as PTQ1_0 stores them. */
static uint8_t pack(size_t digits, const uint8_t t[static digits]) {
    unsigned v = 0;
    for (size_t n = 0; n < 5; n++)
        v = v * 3 + (n < digits ? t[n] : 0);
    return (uint8_t) ((v * 256 + 242) / 243);
}

/* dequantize_row_ptq1_0's decode of one block. */
static void reference(const uint8_t blk[static PTQ1_0_BLOCK_BYTES],
                      float         out[static PTQ1_0_BLOCK_ELEMS]) {
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    uint16_t             bits;
    memcpy(&bits, blk + 26, 2);
    const float d = fp16_to_fp32(bits);
    size_t      k = 0;
    for (size_t n = 0; n < 5; n++)
        for (size_t m = 0; m < 16; m++)
            out[k++] = (float) ((((uint8_t) (blk[m] * pow3[n])) * 3 >> 8) - 1) * d;
    for (size_t n = 0; n < 5; n++)
        for (size_t m = 16; m < 24; m++)
            out[k++] = (float) ((((uint8_t) (blk[m] * pow3[n])) * 3 >> 8) - 1) * d;
    for (size_t n = 0; n < 4; n++)
        for (size_t h = 24; h < 26; h++)
            out[k++] = (float) ((((uint8_t) (blk[h] * pow3[n])) * 3 >> 8) - 1) * d;
}

static int check_layout(void) {
    uint8_t blk[PTQ1_0_BLOCK_BYTES], t[5];
    for (size_t m = 0; m < 16; m++) { /* elements n * 16 + m */
        for (size_t n = 0; n < 5; n++)
            t[n] = trit_of(n * 16 + m);
        blk[m] = pack(5, t);
    }
    for (size_t m = 0; m < 8; m++) { /* elements 80 + n * 8 + m */
        for (size_t n = 0; n < 5; n++)
            t[n] = trit_of(80 + n * 8 + m);
        blk[16 + m] = pack(5, t);
    }
    for (size_t h = 0; h < 2; h++) { /* elements 120 + n * 2 + h */
        for (size_t n = 0; n < 4; n++)
            t[n] = trit_of(120 + n * 2 + h);
        blk[24 + h] = pack(4, t);
    }
    blk[26] = 0x00; /* fp16 0.5 = 0x3800, little-endian, scale last */
    blk[27] = 0x38;

    uint8_t pq[PQ2_0_BLOCK_BYTES];
    float   out[PQ2_0_BLOCK_ELEMS];
    ptq1_0_to_pq2_0(1, blk, pq);
    dequant_pq2_0_row(PQ2_0_BLOCK_ELEMS, pq, out);
    size_t bad = 0;
    for (size_t k = 0; k < PQ2_0_BLOCK_ELEMS; k++)
        bad += out[k] != ((float) trit_of(k) - 1.0f) * 0.5f;
    if (bad != 0)
        fprintf(stderr, "  layout: %zu of 128 elements differ\n", bad);
    return geist_expect(bad == 0, "layout: element k is (trit - 1) * d at position k") +
           geist_expect(pq[0] == 0x00 && pq[1] == 0x38, "layout: the scale's bits, first");
}

static int check_random(void) {
    constexpr size_t N = 4096;
    static uint8_t   src[N * PTQ1_0_BLOCK_BYTES], dst[N * PQ2_0_BLOCK_BYTES];
    static float     got[N * PQ2_0_BLOCK_ELEMS], want[N * PTQ1_0_BLOCK_ELEMS];
    uint32_t         seed = 0x1234567u;
    for (size_t i = 0; i < sizeof src; i++) {
        seed   = seed * 1664525u + 1013904223u;
        src[i] = (uint8_t) (seed >> 16);
    }
    for (size_t b = 0; b < N; b++) { /* a finite scale: 2^-9 .. 2^-7 */
        const uint16_t bits = (uint16_t) (0x1800u + (b * 2654435761u >> 20) % 0x1000u);
        memcpy(src + b * PTQ1_0_BLOCK_BYTES + 26, &bits, 2);
        reference(src + b * PTQ1_0_BLOCK_BYTES, want + b * PTQ1_0_BLOCK_ELEMS);
    }
    ptq1_0_to_pq2_0(N, src, dst);
    dequant_pq2_0_row(N * PQ2_0_BLOCK_ELEMS, dst, got);
    return geist_expect(memcmp(got, want, sizeof got) == 0,
                        "random bytes: the PQ2_0 blocks dequantize to PTQ1_0's floats");
}

int main(void) {
    const int fails = check_layout() + check_random();
    if (fails == 0)
        printf("PASS test_ptq1_0_unit\n");
    return fails ? GEIST_TEST_FAIL : GEIST_TEST_PASS;
}
