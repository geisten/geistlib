/*
 * test_moe_folded_unit — a mixture of experts whose routed experts alone
 * are stored in prism.hadamard's rotated basis (Ternary-Bonsai-3 on
 * Qwen4-35B-A3B) computes what the unfolded model computes.
 *
 * mf_qwen35_gguf with fold_experts writes the qwen35moe of
 * test_qwen35moe_unit with every row of ffn_{gate,up,down}_exps folded,
 * w' = H(S w), by a transform written out in the fixture, and the
 * prism.hadamard.* keys that name those tensors. The router, the shared
 * expert and everything outside the FFN are the unfolded model's. So
 * blk_moe_ffn must rotate exactly the routed experts' inputs — the rows
 * gathered for gate / up and the activation before down — and nothing
 * else, for the logits to come out the same:
 *
 *   - folded == unfolded on every CPU backend (relative L2 <= 1e-3;
 *     cpu_x86, whose W8A8 kernels quantize the two bases differently,
 *     cosine >= 0.99), for a 21-token prompt in chunks of 8 (each expert
 *     its rows in one call), token by token (a decode step's experts split
 *     over the threads, the activation rotated between the two passes),
 *     and token by token with GEIST_MOE_SPLIT=0 (one thread an expert);
 *   - the folded weights without the keys: nothing rotates, and the
 *     logits must differ (relative L2 > 0.05) — what the first check would
 *     pass on if the fold were too small to matter;
 *   - on Metal, where the folded experts stay on the model's CPU backend
 *     (moe_cpu): a 200-token prompt in one call, so every expert kernel
 *     gets more rows than cpu_neon's take a call (GEIST_QUANT_M_CAP, 128)
 *     and blk_moe_ffn has to hand them over in pieces, against the
 *     unfolded model on cpu_scalar.
 */
#define _POSIX_C_SOURCE 200809L /* setenv */
#include "model_fixtures.h"
#include "test_helpers.h"

#include <geist.h>
#include <geist_backend.h>
#include <geist_util.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_PROMPT = 21, N_WIDE = 200, MAX_VOCAB = 1024 };

static struct tf_vocab g_vocab;

static const struct geist_session_opts OPTS = {.top_p = 1.0f, .m_max = 8, .max_seq_len = 256};
static const struct geist_session_opts WIDE = {.top_p = 1.0f, .m_max = 256, .max_seq_len = 256};

/* test_qwen35moe_unit's model; block 16 divides the residual's 64 and the
 * experts' 32, two widths with a sign vector each. */
static struct mf_qwen35 geom(uint32_t fold, bool keys) {
    return (struct mf_qwen35) {.layers       = 4,
                               .interval     = 2,
                               .d_model      = 64,
                               .heads        = 4,
                               .kv_heads     = 2,
                               .head_dim     = 16,
                               .rope_dims    = 8,
                               .ffn          = 32,
                               .dn_k_heads   = 2,
                               .dn_v_heads   = 4,
                               .dn_head_k    = 16,
                               .dn_head_v    = 16,
                               .dn_conv      = 4,
                               .seed         = 11,
                               .tok          = &g_vocab,
                               .experts      = 8,
                               .used         = 2,
                               .fold_experts = fold,
                               .fold_no_keys = !keys};
}

/* Next-token logits of model `c` on `be` after an n-token prompt, `step`
 * tokens a call. */
static bool run_n(const struct mf_qwen35          *c,
                  struct geist_backend            *be,
                  const struct geist_session_opts *opts,
                  size_t                           n,
                  size_t                           step,
                  float                            out[static MAX_VOCAB]) {
    struct tf_buf         g = mf_qwen35_gguf(c);
    struct geist_model   *m = nullptr;
    struct geist_session *s = nullptr;
    geist_token_t         ids[N_WIDE];
    for (size_t i = 0; i < n; i++)
        ids[i] = (geist_token_t) ((i * 37 + 5) % g_vocab.n_tok);
    bool ok = geist_model_load_from_memory(g.b, g.n, be, &m) == GEIST_OK &&
              geist_session_create(m, be, opts, &s) == GEIST_OK;
    for (size_t i = 0; ok && i < n; i += step)
        ok = geist_session_prefill_tokens(s, n - i < step ? n - i : step, ids + i) == GEIST_OK;
    size_t       nl = 0;
    const float *lg = ok ? geist_session_peek_logits(&nl, s) : nullptr;
    ok              = lg != nullptr && nl == g_vocab.n_tok;
    if (ok)
        memcpy(out, lg, nl * sizeof(float));
    else
        fprintf(stderr,
                "  %s: %s\n",
                geist_backend_name(be),
                geist_last_create_error() ? geist_last_create_error() : geist_backend_errmsg(be));
    geist_session_destroy(s);
    geist_model_destroy(m);
    free(g.b);
    return ok;
}

static bool
run(const struct mf_qwen35 *c, struct geist_backend *be, size_t step, float out[static MAX_VOCAB]) {
    return run_n(c, be, &OPTS, N_PROMPT, step, out);
}

static double rel_l2(const float *a, const float *b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < g_vocab.n_tok; i++) {
        num += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        den += (double) b[i] * b[i];
    }
    return sqrt(num / (den > 0.0 ? den : 1.0));
}

static double cosine(const float *a, const float *b) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < g_vocab.n_tok; i++) {
        ab += (double) a[i] * b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
    }
    return ab / sqrt(aa * bb > 0.0 ? aa * bb : 1.0);
}

static int check_backend(const char *name) {
    struct geist_backend *be = nullptr;
    if (geist_backend_create(name, nullptr, nullptr, &be) != GEIST_OK) {
        printf("skip %s: not in this build\n", name);
        return 0;
    }
    static float           plain[MAX_VOCAB], folded[MAX_VOCAB];
    const struct mf_qwen35 c_plain = geom(0, false), c_fold = geom(16, true),
                           c_bare = geom(16, false);
    const bool             w8a8   = strcmp(name, "cpu_x86") == 0;
    static const struct {
        size_t      step;
        const char *split; /* GEIST_MOE_SPLIT, or nullptr for the default */
        const char *what;
    } runs[]  = {{8, nullptr, "chunks of 8"},
                 {1, nullptr, "token by token"},
                 {1, "0", "token by token, one thread an expert"}};
    int fails = 0;
    for (size_t i = 0; i < sizeof runs / sizeof runs[0]; i++) {
        if (runs[i].split != nullptr)
            setenv("GEIST_MOE_SPLIT", runs[i].split, 1);
        const bool ok =
                run(&c_plain, be, runs[i].step, plain) && run(&c_fold, be, runs[i].step, folded);
        unsetenv("GEIST_MOE_SPLIT");
        if (!ok) {
            fails += geist_expect(false, "the unfolded and the folded model run");
            continue;
        }
        const double e = rel_l2(folded, plain), c = cosine(folded, plain);
        printf("%s, %s: folded vs unfolded relative L2 %.3g, cosine %.6f\n",
               name,
               runs[i].what,
               e,
               c);
        fails += geist_expect(w8a8 ? c >= 0.99 : e <= 1e-3, "folded experts: the unfolded logits");
    }
    if (run(&c_plain, be, 8, plain) && run(&c_bare, be, 8, folded)) {
        const double e = rel_l2(folded, plain);
        printf("%s: folded weights, no keys: relative L2 %.3g\n", name, e);
        fails += geist_expect(e > 0.05, "without the keys the folded weights compute otherwise");
    } else
        fails += geist_expect(false, "the folded model without keys runs");
    geist_backend_destroy(be);
    return fails;
}

/* The folded model on Metal, its whole prompt one chunk, against the
 * unfolded one on cpu_scalar. */
static int check_metal_wide(void) {
    struct geist_backend *gpu = nullptr, *cpu = nullptr;
    if (geist_backend_create("metal", nullptr, nullptr, &gpu) != GEIST_OK ||
        geist_backend_create("cpu_scalar", nullptr, nullptr, &cpu) != GEIST_OK) {
        printf("skip metal: not in this build, or no device\n");
        geist_backend_destroy(gpu);
        return 0;
    }
    static float           plain[MAX_VOCAB], folded[MAX_VOCAB];
    const struct mf_qwen35 c_plain = geom(0, false), c_fold = geom(16, true);
    int                    fails = 0;
    if (run_n(&c_plain, cpu, &OPTS, N_WIDE, 8, plain) &&
        run_n(&c_fold, gpu, &WIDE, N_WIDE, N_WIDE, folded)) {
        const double e = rel_l2(folded, plain), c = cosine(folded, plain);
        printf("metal, %d tokens in one call: folded vs cpu_scalar unfolded relative L2 %.3g, "
               "cosine %.6f\n",
               N_WIDE,
               e,
               c);
        fails += geist_expect(e <= 1e-3, "metal, experts on the CPU: the unfolded logits");
    } else
        fails += geist_expect(false, "the folded model runs on metal");
    geist_backend_destroy(gpu);
    geist_backend_destroy(cpu);
    return fails;
}

int main(void) {
    /* No profile cache in the user's home (#165). */
    setenv("GEIST_MOE_PROFILE_CACHE", "0", 1);
    g_vocab   = tf_make_vocab("\xc4\xa0", false);
    int fails = geist_expect(g_vocab.n_tok <= MAX_VOCAB, "the vocabulary fits");
    if (fails == 0) {
        const char *const cpus[] = {"cpu_scalar", "cpu_neon", "cpu_x86"};
        for (size_t i = 0; i < sizeof cpus / sizeof cpus[0]; i++)
            fails += check_backend(cpus[i]);
        fails += check_metal_wide();
    }
    if (fails == 0)
        printf("PASS test_moe_folded_unit\n");
    return fails ? GEIST_TEST_FAIL : GEIST_TEST_PASS;
}
