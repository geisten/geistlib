/*
 * test_cpu_xtensa_i2s_parity_unit — cpu_xtensa's I2_S linear against the
 * W2A8 oracle of cpu_x86 (i2s_gemv_m1_scalar), bit for bit.
 *
 * Both quantize a row to int8 by the same rule and scale the same integer;
 * this test is what keeps the two rules from drifting apart. Built only
 * where both backends are compiled in.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "test_helpers.h"

#include "../src/backends/cpu_x86/kernel_i2s.h"

#include <geist.h>
#include <geist_backend.h>
#include <geist_weight.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x9e3779b9u;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static int shape(struct geist_backend *be, size_t n_in, size_t n_out, float amp) {
    const size_t packed = n_in * n_out / 4;
    uint8_t     *raw    = aligned_alloc(64, (packed + 4 + 63) / 64 * 64);
    float       *x      = malloc(n_in * sizeof(float));
    float       *y      = malloc(n_out * sizeof(float));
    float       *want   = malloc(n_out * sizeof(float));
    if (raw == nullptr || x == nullptr || y == nullptr || want == nullptr) {
        return 1;
    }
    for (size_t i = 0; i < packed; i++) {
        unsigned v = 0;
        for (int k = 0; k < 4; k++) {
            v |= (rng() % 3u) << (2 * k); /* codes 0, 1, 2 only */
        }
        raw[i] = (uint8_t) v;
    }
    const float tensor_scale = 0.0123f + (float) (rng() % 100u) / 1000.0f;
    memcpy(raw + packed, &tensor_scale, sizeof tensor_scale);
    for (size_t i = 0; i < n_in; i++) {
        x[i] = amp * ((float) (rng() % 20001u) - 10000.0f) / 10000.0f;
    }

    struct geist_weight w = {
            .raw        = raw,
            .raw_nbytes = packed + 4,
            .n_in       = (int32_t) n_in,
            .n_out      = (int32_t) n_out,
            .dtype      = (uint16_t) GEIST_DTYPE_I2_S,
    };
    int bad = 1;
    if (be->desc->vtbl->resolve_weight(be, &w) == GEIST_OK && w.linear_m1 != nullptr) {
        w.linear_m1(x, &w, be, y);
        i2s_gemv_m1_scalar(n_out, n_in, x, raw, tensor_scale, want);
        bad = memcmp(y, want, n_out * sizeof(float)) != 0;
    }
    if (bad) {
        fprintf(stderr,
                "FAIL: n_in=%zu n_out=%zu amp=%g differs from the oracle\n",
                n_in,
                n_out,
                (double) amp);
    }
    free(raw);
    free(x);
    free(y);
    free(want);
    return bad;
}

int main(void) {
    struct geist_backend *be = nullptr;
    if (geist_backend_create("cpu_xtensa", nullptr, nullptr, &be) != GEIST_OK || be == nullptr) {
        fprintf(stderr, "FAIL: create cpu_xtensa: %s\n", geist_last_create_error());
        return GEIST_TEST_FAIL;
    }
    int          fails = 0, cases = 0;
    const size_t n_ins[]  = {256, 512, 2560};
    const size_t n_outs[] = {1, 7, 64};
    const float  amps[]   = {1e-6f, 0.3f, 1.0f, 250.0f};
    for (size_t a = 0; a < 3; a++) {
        for (size_t b = 0; b < 3; b++) {
            for (size_t c = 0; c < 4; c++, cases++) {
                fails += shape(be, n_ins[a], n_outs[b], amps[c]);
            }
        }
    }
    geist_backend_destroy(be);
    if (fails == 0) {
        printf("cpu_xtensa I2_S: %d shapes bit-identical to the cpu_x86 W2A8 oracle\n", cases);
    }
    return fails == 0 ? GEIST_TEST_PASS : GEIST_TEST_FAIL;
}
