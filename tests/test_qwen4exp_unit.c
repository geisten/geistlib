/*
 * test_qwen4exp_unit — qwen4exp's sigmoids with inputs far past the float
 * exp overflow at -88.72.
 *
 * 1 / (1 + expf(-x)) divides by infinity there, and gcc's x86 -ffast-math
 * vectorizes the division as rcpps and a Newton-Raphson step, which gives
 * NaN for it instead of 0 (the same as #522). Qwen4-35B-A3B's gates go that
 * deep: "moe: layer 14 router logits are not finite" on every prompt.
 *
 * A Qwen4 fixture (model_fixtures.h) with its gate weights drawn 1e4 times
 * wider, on every CPU backend in the build: a 24-token prefill, the decode
 * steps after it and the same tokens one at a time run, and every logit is
 * finite. The mixers' gates and scatter weights, the attention's output gate
 * and the DeltaNet's are all saturated in it, both ways.
 *
 * sigmoidf itself, over a loop gcc vectorizes: within 1e-6 (relative)
 * of the double value from -80 to 200, below 1e-34 from there down to -1e6.
 */
#include "test_helpers.h"
#include "model_fixtures.h"
#include "../src/base/sigmoid.h"

#include <geist.h>
#include <geist_util.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

constexpr size_t PROMPT = 24;
constexpr size_t STEPS  = 4;

/* No NaN or Inf, read from the bits: gcc's -ffast-math may fold isfinite
 * and a comparison against NaN. */
static bool all_finite(size_t n, const float x[static n]) {
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &x[i], sizeof bits);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            return false;
        }
    }
    return true;
}

static int expect(const char *backend, bool cond, const char *what) {
    char msg[224];
    snprintf(msg, sizeof msg, "%s: %s", backend, what);
    return geist_expect(cond, msg);
}

static bool logits_finite(struct geist_session *s) {
    size_t       n = 0;
    const float *p = geist_session_peek_logits(&n, s);
    return p != nullptr && n > 0 && all_finite(n, p);
}

/* The prompt in calls of `chunk` tokens, then STEPS decode steps. */
static int run(const char *backend, struct geist_session *s, size_t chunk) {
    geist_token_t ids[PROMPT];
    for (size_t i = 0; i < PROMPT; i++) {
        ids[i] = (geist_token_t) (1 + (i * 7) % 45);
    }
    int fails = expect(backend, geist_session_reset(s) == GEIST_OK, "reset");
    for (size_t i = 0; i < PROMPT; i += chunk) {
        if (geist_session_prefill_tokens(s, chunk, ids + i) != GEIST_OK) {
            return fails + expect(backend, false, geist_session_errmsg(s));
        }
    }
    fails += expect(backend, logits_finite(s), "finite logits after the prompt");
    for (size_t i = 0; i < STEPS; i++) {
        geist_token_t t = 0;
        if (geist_session_decode_step(s, &t) != GEIST_OK) {
            return fails + expect(backend, false, geist_session_errmsg(s));
        }
        fails += expect(backend, logits_finite(s), "finite logits after a decode step");
    }
    return fails;
}

static int check_sigmoid(void) {
    constexpr size_t N = 4096;
    static float     x[N], y[N];
    for (size_t i = 0; i < N; i++) {
        x[i] = -200.0f + 400.0f * (float) i / (float) (N - 1);
    }
    x[0] = -1e6f;
    x[1] = -1e4f;
    for (size_t i = 0; i < N; i++) {
        y[i] = sigmoidf(x[i]);
    }
    bool ok = all_finite(N, y);
    for (size_t i = 0; i < N; i++) {
        const double want = 1.0 / (1.0 + exp(-(double) x[i]));
        ok                = ok && (x[i] < -80.0f ? y[i] >= 0.0f && y[i] < 1e-34f
                                                 : fabs((double) y[i] - want) <= 1e-6 * want);
    }
    return expect("base", ok, "sigmoidf matches the double sigmoid");
}

int main(void) {
    struct tf_vocab          v          = tf_make_vocab("\xc4\xa0", false);
    const struct mf_qwen4exp c          = {.q          = {.layers     = 4,
                                                          .interval   = 4,
                                                          .d_model    = 64,
                                                          .heads      = 4,
                                                          .kv_heads   = 2,
                                                          .head_dim   = 16,
                                                          .rope_dims  = 8,
                                                          .ffn        = 64,
                                                          .dn_k_heads = 2,
                                                          .dn_v_heads = 4,
                                                          .dn_head_k  = 16,
                                                          .dn_head_v  = 16,
                                                          .dn_conv    = 4,
                                                          .seed       = 3,
                                                          .tok        = &v,
                                                          .experts    = 4,
                                                          .used       = 2},
                                           .hc         = 2,
                                           .hc_rank    = 8,
                                           .ngram      = 2,
                                           .ple_layer  = 1,
                                           .ple_vocab  = 61,
                                           .ple_dim    = 32,
                                           .ple_conv   = 4,
                                           .gate_scale = 1e4f};
    struct tf_buf            g          = mf_qwen4exp_gguf(&c);
    static const char *const BACKENDS[] = {"cpu_x86", "cpu_neon", "cpu_scalar"};
    int                      fails = check_sigmoid(), ran = 0;
    for (size_t b = 0; b < sizeof BACKENDS / sizeof BACKENDS[0]; b++) {
        struct geist_backend *be = nullptr;
        if (geist_backend_create(BACKENDS[b], nullptr, nullptr, &be) != GEIST_OK || be == nullptr) {
            continue; /* not in this build */
        }
        ran++;
        struct geist_model             *m = nullptr;
        struct geist_session           *s = nullptr;
        const struct geist_session_opts o = {.top_p = 1.0f, .max_seq_len = 64};
        if (geist_model_load_from_memory(g.b, g.n, be, &m) != GEIST_OK ||
            geist_session_create(m, be, &o, &s) != GEIST_OK) {
            fails += expect(BACKENDS[b], false, geist_last_create_error());
        } else {
            fails += run(BACKENDS[b], s, PROMPT);
            fails += run(BACKENDS[b], s, 1);
        }
        geist_session_destroy(s);
        geist_model_destroy(m);
        geist_backend_destroy(be);
    }
    free(g.b);
    tf_free_vocab(&v);
    if (ran == 0 && fails == 0) {
        printf("SKIP: no CPU backend in this build\n");
        return GEIST_TEST_SKIP;
    }
    if (fails > 0) {
        fprintf(stderr, "%d check(s) failed\n", fails);
        return GEIST_TEST_FAIL;
    }
    printf("PASS: saturated qwen4exp gates give finite logits\n");
    return GEIST_TEST_PASS;
}
