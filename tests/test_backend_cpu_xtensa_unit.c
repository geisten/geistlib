/*
 * test_backend_cpu_xtensa_unit — the cpu_xtensa backend on a host.
 *
 * Verifies:
 *   - geist_backend_create("cpu_xtensa") succeeds and reports its name
 *   - an F32 DENSE linear through its resolver gives cpu_scalar's result
 *   - an I2_S weight is bound to the W2A8 kernels, its integer row dot
 *     equals a trit-by-trit decode, and the float result equals the
 *     quantize / dot / scale formula evaluated by hand
 *   - an I2_S weight the kernel cannot take keeps cpu_scalar's binding
 *   - a dense F16 weight gets an FP32 copy and matches cpu_scalar's kernel;
 *     with n_in a multiple of 32 it is an int8 copy (W8A8) and matches it
 *     to the two roundings; one flagged exact keeps cpu_scalar's kernel
 *
 * The PIE kernels themselves only exist on the chip; ports/esp32s3 checks them
 * there against the same portable forms.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "test_helpers.h"

#include "../src/backends/cpu_xtensa/internal.h"
#include "../src/backends/common/gemma4_kernels.h"

#include <geist.h>
#include <geist_backend.h>
#include <geist_weight.h>

#include "../src/base/heap.h"

#include <stdio.h>
#include <string.h>

static uint32_t rng_state = 0x1234567u;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* I2_S: element h*128 + g*32 + bb of a 256-block sits in byte h*32 + bb at
 * shift 6 - 2g (cpu_x86/kernel_i2s.h). */
enum { I2S_N_IN = 512, I2S_N_OUT = 5 };

static int i2s_case(struct geist_backend *be) {
    alignas(64) static uint8_t raw[I2S_N_OUT * I2S_N_IN / 4 + 4];
    static int8_t              trit[I2S_N_OUT][I2S_N_IN];
    static float               x[I2S_N_IN], y[I2S_N_OUT];
    alignas(16) static int8_t  xq[I2S_N_IN + 16];
    int                        fails = 0;

    memset(raw, 0, sizeof(raw));
    for (size_t r = 0; r < I2S_N_OUT; r++) {
        for (size_t i = 0; i < I2S_N_IN; i++) {
            const int    t = (int) (rng() % 3u) - 1;
            const size_t g = (i % 128) / 32, bb = i % 32;
            trit[r][i] = (int8_t) t;
            raw[r * (I2S_N_IN / 4) + (i / 128) * 32 + bb] |=
                    (uint8_t) ((unsigned) (t + 1) << (6 - 2 * g));
        }
    }
    const float tensor_scale = 0.0371f;
    memcpy(raw + I2S_N_OUT * I2S_N_IN / 4, &tensor_scale, sizeof tensor_scale);
    for (size_t i = 0; i < I2S_N_IN; i++) {
        x[i] = ((float) (rng() % 20001u) - 10000.0f) / 3000.0f;
    }

    struct geist_weight w = {
            .raw        = raw,
            .raw_nbytes = sizeof(raw),
            .n_in       = I2S_N_IN,
            .n_out      = I2S_N_OUT,
            .dtype      = (uint16_t) GEIST_DTYPE_I2_S,
    };
    enum geist_status s = be->desc->vtbl->resolve_weight(be, &w);
    fails += geist_expect(s == GEIST_OK && w.linear_m1 != nullptr, "resolve_weight(I2_S) binds");
    if (w.linear_m1 == nullptr) {
        return fails;
    }
    w.linear_m1(x, &w, be, y);

    int32_t     sum     = 0;
    const float inv     = cpu_xtensa_quantize_act_row(I2S_N_IN, x, xq, &sum);
    int         bad_int = 0, bad_f = 0;
    for (size_t r = 0; r < I2S_N_OUT; r++) {
        int32_t ref = 0;
        for (size_t i = 0; i < I2S_N_IN; i++) {
            ref += trit[r][i] * xq[i];
        }
        const int32_t got = cpu_xtensa_i2s_row_dot(I2S_N_IN, raw + r * (I2S_N_IN / 4), xq) - sum;
        bad_int += got != ref;
        bad_f += y[r] != (float) ref * (tensor_scale * inv);
    }
    fails += geist_expect(bad_int == 0, "I2_S row dot equals the trit-by-trit sum");
    fails += geist_expect(bad_f == 0, "I2_S linear_m1 equals dot * tensor_scale * max|x| / 127");

    /* mN gives m1's result for every token, also past its chunk of 8. */
    enum { M = 11 };
    static float x2[M * I2S_N_IN], y2[M * I2S_N_OUT], y1[I2S_N_OUT];
    for (size_t t = 0; t < M; t++) {
        for (size_t i = 0; i < I2S_N_IN; i++) {
            x2[t * I2S_N_IN + i] =
                    t == 0 ? x[i] : (float) ((int) t - 5) * 0.3f * x[(i * 7 + t) % I2S_N_IN];
        }
    }
    w.linear_mN(M, x2, &w, be, y2);
    int bad_mn = 0;
    for (size_t t = 0; t < M; t++) {
        w.linear_m1(x2 + t * I2S_N_IN, &w, be, y1);
        bad_mn += memcmp(y2 + t * I2S_N_OUT, y1, sizeof(y1)) != 0;
    }
    fails += geist_expect(bad_mn == 0 && memcmp(y2, y, sizeof(y)) == 0,
                          "I2_S linear_mN equals linear_m1 for each of 11 tokens");

    /* A weight at an address the vector loads cannot take keeps cpu_scalar's
     * kernels: same shape, raw one byte further. */
    alignas(64) static uint8_t off[sizeof(raw) + 1];
    memcpy(off + 1, raw, sizeof(raw));
    struct geist_weight w_off = w;
    w_off.raw                 = off + 1;
    w_off.linear_m1           = nullptr;
    w_off.linear_mN           = nullptr;
    s                         = be->desc->vtbl->resolve_weight(be, &w_off);
    fails += geist_expect(s == GEIST_OK && w_off.linear_m1 != nullptr &&
                                  w_off.linear_m1 != w.linear_m1,
                          "a misaligned I2_S weight keeps the fallback kernel");
    return fails;
}

/* A dense F16 weight is decoded once: n_in 70 to FP32 (same values as
 * cpu_scalar's per-call decode, the additions in another order, `tol` 1e-3
 * absolute), n_in 64 to int8 weights on int8 activations (`tol` relative to
 * the largest output). */
enum { F16_N_MAX = 70, F16_N_OUT = 9 };

static int f16_case(struct geist_backend *be, size_t n_in, float tol) {
    alignas(64) static uint16_t raw[F16_N_OUT * F16_N_MAX];
    static float                x[F16_N_MAX], y[F16_N_OUT], want[F16_N_OUT];
    int                         fails = 0;
    /* halves with exponent 13..17 (0.25 .. 8) and a random mantissa and sign */
    for (size_t i = 0; i < F16_N_OUT * n_in; i++) {
        raw[i] = (uint16_t) ((rng() & 0x8000u) | ((13u + rng() % 5u) << 10) | (rng() & 0x3ffu));
    }
    for (size_t i = 0; i < n_in; i++) {
        x[i] = ((float) (rng() % 20001u) - 10000.0f) / 5000.0f;
    }
    struct geist_weight w = {
            .raw        = raw,
            .raw_nbytes = F16_N_OUT * n_in * sizeof(raw[0]),
            .n_in       = n_in,
            .n_out      = F16_N_OUT,
            .dtype      = (uint16_t) GEIST_DTYPE_F16,
    };
    struct geist_weight exact = w;
    exact.flags               = GEIST_W_EXACT;
    enum geist_status s       = be->desc->vtbl->resolve_weight(be, &w);
    fails += geist_expect(s == GEIST_OK && w.linear_m1 != nullptr && w.aux_fp32 != nullptr,
                          "resolve_weight(F16) attaches a copy");
    s = be->desc->vtbl->resolve_weight(be, &exact);
    fails += geist_expect(s == GEIST_OK && exact.linear_m1 != nullptr &&
                                  exact.aux_fp32 == nullptr && exact.linear_m1 != w.linear_m1,
                          "an exact F16 weight keeps cpu_scalar's kernel");
    if (w.linear_m1 == nullptr || exact.linear_m1 == nullptr) {
        return fails + 1;
    }
    w.linear_m1(x, &w, be, y);
    exact.linear_m1(x, &exact, be, want);
    float worst = 0.0f, big = n_in % 32 == 0 ? 0.0f : 1.0f;
    for (size_t r = 0; r < F16_N_OUT; r++) {
        const float d = y[r] > want[r] ? y[r] - want[r] : want[r] - y[r];
        worst         = d > worst ? d : worst;
        if (n_in % 32 == 0 && (want[r] > big || -want[r] > big)) {
            big = want[r] > 0 ? want[r] : -want[r];
        }
    }
    fails += geist_expect(worst < tol * big, "F16 decoded once matches cpu_scalar's kernel");
    static float x2[2 * F16_N_MAX], y2[2 * F16_N_OUT];
    memcpy(x2, x, n_in * sizeof(float));
    memcpy(x2 + n_in, x, n_in * sizeof(float));
    w.linear_mN(2, x2, &w, be, y2);
    fails +=
            geist_expect(memcmp(y2, y, sizeof(y)) == 0 && memcmp(y2 + F16_N_OUT, y, sizeof(y)) == 0,
                         "F16 linear_mN equals linear_m1 per row");
    void *aux = (void *) (uintptr_t) w.aux_fp32; /* a model frees it with its state */
    safe_free(&aux);
    return fails;
}

/* cpu_xtensa's FP32 KV attention against the shared reference: prefill,
 * decode past one softmax block (rescale), grouped heads, sliding window,
 * key counts not a multiple of four. Same arithmetic; the tolerance covers
 * -ffast-math hosts, which may reassociate either loop. */
static int attn_case(void) {
    static const struct {
        size_t n_q, n_kv, q_off, hq, hkv, hd, win;
    } c[] = {
            {13, 13, 0, 4, 4, 64, 0},
            {1, 21, 20, 4, 2, 64, 0},
            {1, 600, 599, 2, 2, 32, 0},
            {9, 30, 21, 4, 1, 16, 5},
            {6, 6, 0, 2, 2, 8, 0},
    };
    float max_err = 0.0f;
    for (size_t ci = 0; ci < sizeof c / sizeof c[0]; ci++) {
        const size_t nq = c[ci].n_q * c[ci].hq * c[ci].hd, nk = c[ci].n_kv * c[ci].hkv * c[ci].hd;
        void        *mem = heap_alloc_array_aligned(float, 3 * nq + 2 * nk);
        if (mem == nullptr) {
            return geist_expect(false, "attention case alloc");
        }
        float *q = mem, *a = q + nq, *b = a + nq, *k = b + nq, *v = k + nk;
        for (size_t i = 0; i < nq; i++)
            q[i] = (float) ((int) (rng() % 2001) - 1000) * 1e-3f;
        for (size_t i = 0; i < nk; i++)
            k[i] = (float) ((int) (rng() % 2001) - 1000) * 1e-3f;
        for (size_t i = 0; i < nk; i++)
            v[i] = (float) ((int) (rng() % 2001) - 1000) * 1e-3f;
        attention_mqa_causal_kv(c[ci].n_q,
                                c[ci].n_kv,
                                c[ci].q_off,
                                c[ci].hq,
                                c[ci].hkv,
                                c[ci].hd,
                                c[ci].win,
                                q,
                                k,
                                v,
                                a);
        cpu_xtensa_attention_f32(c[ci].n_q,
                                 c[ci].n_kv,
                                 c[ci].q_off,
                                 c[ci].hq,
                                 c[ci].hkv,
                                 c[ci].hd,
                                 c[ci].win,
                                 q,
                                 k,
                                 v,
                                 b);
        for (size_t i = 0; i < nq; i++) {
            const float e = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
            max_err       = e > max_err ? e : max_err;
        }
        safe_free(&mem);
    }
    return geist_expect(max_err <= 1e-5f, "FP32 KV attention equals the reference to 1e-5");
}

int main(void) {
    int fails = 0;

    struct geist_backend *be = nullptr;
    enum geist_status     s  = geist_backend_create("cpu_xtensa", nullptr, nullptr, &be);
    if (s != GEIST_OK || be == nullptr) {
        fprintf(stderr, "FAIL: create cpu_xtensa: %s\n", geist_last_create_error());
        return GEIST_TEST_FAIL;
    }
    fails += geist_expect(strcmp(geist_backend_name(be), "cpu_xtensa") == 0, "name is cpu_xtensa");
    fails += geist_expect(be->desc->prims != nullptr && be->desc->prims->rmsnorm != nullptr,
                          "primitives table has rmsnorm");
    fails += geist_expect(geist_backend_fused_tbl(be) != nullptr, "fused table resolves");

    /* y = x @ W^T, the case test_backend_cpu_scalar_unit runs. */
    const float         xdata[] = {1, 2, 3, 4, 5, 6};
    const float         wdata[] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1};
    const float         want[]  = {1, 2, 3, 6, 4, 5, 6, 15};
    float               got[8]  = {0};
    struct geist_weight wkr     = {
            .raw        = wdata,
            .raw_nbytes = sizeof(wdata),
            .n_in       = 3,
            .n_out      = 4,
            .dtype      = (uint16_t) GEIST_DTYPE_F32,
    };
    s = be->desc->vtbl->resolve_weight(be, &wkr);
    fails += geist_expect(s == GEIST_OK && wkr.linear_mN != nullptr,
                          "resolve_weight(F32) binds linear_mN");
    if (wkr.linear_mN != nullptr) {
        wkr.linear_mN(2, xdata, &wkr, be, got);
        fails += geist_expect(memcmp(got, want, sizeof(want)) == 0, "F32 linear matches");
    }

    fails += i2s_case(be);
    fails += attn_case();
    fails += f16_case(be, 70, 1e-3f);
    fails += f16_case(be, 64, 2e-2f);

    geist_backend_destroy(be);
    if (fails == 0) {
        printf("cpu_xtensa: backend ok, I2_S W2A8 and F16 ok\n");
    }
    return fails == 0 ? GEIST_TEST_PASS : GEIST_TEST_FAIL;
}
