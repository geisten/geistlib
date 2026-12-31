/*
 * test_prefill_twins_unit — GEIST_SPLIT_PREFILL: the model on a CPU backend,
 * a copy of every layer (the twins) on a second backend that runs the large
 * prefill chunks, the session's state passing between the two.
 *
 * Four models built in memory (model_fixtures.h): a llama (KV rows only), a
 * Qwen3.5 hybrid (DeltaNet conv and recurrent state beside the KV cache), a
 * qwen35moe with folded experts (the twins' experts, and their rotation)
 * and a qwen4exp (hyper connections and the n-gram stage's conv history).
 * Each runs one script once on the CPU backend alone and once with twins
 * on a second instance of the same backend, GEIST_OFFLOAD_M_MIN=8:
 *
 *   a prompt (twins), greedy decode steps (CPU), a second prompt (twins,
 *   after the decode steps' KV rows caught up), a short one (CPU), a third
 *   (twins again), a snapshot, more decode steps, the restore and a prompt
 *   after it (twins, over the restored rows), a reset and a prompt (twins).
 *
 * Both backends compute with the same kernels, so the logits after every
 * step and the decoded tokens are BYTE-identical, with an FP32 KV cache and
 * with the family's default; a difference is a bug in the handover. The
 * script must have used the twins: the model's own count of the chunks that
 * ran there (its GEIST_VERBOSE line at destroy) is checked. With an INT8
 * cache the twins attend over denser rows than the CPU keeps, each step on
 * the CPU mirrors its rows, and after the restore the twins sit out until
 * the reset: the script completes with 4 chunks there and logits within
 * 0.05 relative L2 of the CPU's.
 *
 * Where the build has Metal, the twins on Metal against the CPU alone: the
 * same top-1 after every step and logits within 1e-4 relative L2 (GPU
 * kernels are not bit-exact with the CPU's).
 *
 * Without GEIST_OFFLOAD_M_MIN the threshold is measured at the first load
 * and kept in the cache directory: the script is byte-identical whatever
 * comes out, and the file is there for the next load.
 *
 * "auto" (where it picks a GPU: Metal): a qwen4exp model loads on the CPU
 * backend with that GPU as its twins, a qwen35 on the GPU as before.
 *
 * Refused: a load backend that is not a CPU backend (INVALID_ARG).
 */
#include "test_helpers.h"
#include "model_fixtures.h"

#include <geist.h>
#include <geist_util.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <dirent.h>
#include <string.h>
#include <unistd.h>

constexpr size_t MAX_VOCAB = 512;
constexpr size_t N_DECODE  = 5;
constexpr size_t N_MARKS   = 7; /* logits compared at each */

struct out {
    float         logits[N_MARKS][MAX_VOCAB];
    geist_token_t tok[2 * N_DECODE];
    unsigned long chunks; /* prefill chunks the model counted on its twins */
};

static bool mark(struct geist_session *s, size_t vocab, float dst[static MAX_VOCAB]) {
    size_t       n = 0;
    const float *p = geist_session_peek_logits(&n, s);
    if (p == nullptr || n != vocab)
        return false;
    memcpy(dst, p, vocab * sizeof(float));
    return true;
}

static bool feed(struct geist_session *s, size_t vocab, size_t n, size_t salt) {
    geist_token_t ids[32];
    for (size_t i = 0; i < n; i++)
        ids[i] = (geist_token_t) (1 + (i * 37 + salt * 11 + 5) % (vocab - 1));
    return geist_session_prefill_tokens(s, n, ids) == GEIST_OK;
}

/* The script on model image `g`, loaded on `be`, with twins on `twin` when
 * that is not null. */
static bool script(const struct tf_buf  *g,
                   size_t                vocab,
                   struct geist_backend *be,
                   struct geist_backend *twin,
                   enum geist_kv_mode    kv,
                   size_t                m_max,
                   struct out           *o) {
    const struct geist_session_opts opts = {.kv_mode       = kv,
                                            .m_max         = m_max,
                                            .top_p         = 1.0f,
                                            .max_seq_len   = 128,
                                            .split_backend = twin,
                                            .split_layers =
                                                    twin != nullptr ? GEIST_SPLIT_PREFILL : 0};
    struct geist_model             *m    = nullptr;
    struct geist_session           *s    = nullptr;
    uint8_t                        *img  = nullptr;
    size_t                          need = 0, got = 0;
    bool ok = geist_model_load_from_memory_with_opts(g->b, g->n, be, &opts, &m) == GEIST_OK &&
              geist_session_create(m, be, &opts, &s) == GEIST_OK;
    ok      = ok && feed(s, vocab, 24, 0) && mark(s, vocab, o->logits[0]);
    for (size_t i = 0; ok && i < N_DECODE; i++)
        ok = geist_session_decode_step(s, &o->tok[i]) == GEIST_OK;
    ok = ok && mark(s, vocab, o->logits[1]);
    ok = ok && feed(s, vocab, 12, 1) && mark(s, vocab, o->logits[2]);
    ok = ok && feed(s, vocab, 3, 2) && feed(s, vocab, 10, 3) && mark(s, vocab, o->logits[3]);
    ok = ok && geist_session_snapshot_size(&need, s) == GEIST_OK &&
         (img = malloc(need)) != nullptr && geist_session_snapshot(&got, need, img, s) == GEIST_OK;
    for (size_t i = 0; ok && i < N_DECODE; i++)
        ok = geist_session_decode_step(s, &o->tok[N_DECODE + i]) == GEIST_OK;
    ok = ok && mark(s, vocab, o->logits[4]);
    ok = ok && geist_session_restore(got, img, s) == GEIST_OK && feed(s, vocab, 9, 4) &&
         mark(s, vocab, o->logits[5]);
    ok = ok && geist_session_reset(s) == GEIST_OK && feed(s, vocab, 16, 5) &&
         mark(s, vocab, o->logits[6]);
    if (!ok)
        fprintf(stderr,
                "  %s: %s\n",
                geist_backend_name(be),
                m == nullptr && geist_last_create_error() ? geist_last_create_error()
                                                          : geist_backend_errmsg(be));
    free(img);
    geist_session_destroy(s);
    /* The model says at destroy how many chunks its twins ran. */
    fflush(stderr);
    FILE     *cap   = tmpfile();
    const int saved = dup(STDERR_FILENO);
    o->chunks       = 0;
    if (cap != nullptr && saved >= 0)
        dup2(fileno(cap), STDERR_FILENO);
    geist_model_destroy(m);
    if (cap != nullptr && saved >= 0) {
        fflush(stderr);
        dup2(saved, STDERR_FILENO);
        char line[256];
        rewind(cap);
        while (fgets(line, sizeof line, cap) != nullptr)
            (void) sscanf(line, "geist: offload: %lu prefill chunks", &o->chunks);
    }
    if (cap != nullptr)
        fclose(cap);
    if (saved >= 0)
        close(saved);
    return ok;
}

static size_t argmax(size_t n, const float x[static n]) {
    size_t b = 0;
    for (size_t i = 1; i < n; i++)
        b = x[i] > x[b] ? i : b;
    return b;
}

static double rel_l2(size_t n, const float a[static n], const float b[static n]) {
    double d = 0.0, r = 0.0;
    for (size_t i = 0; i < n; i++) {
        d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        r += (double) b[i] * b[i];
    }
    return sqrt(d / (r > 0.0 ? r : 1.0));
}

int main(void) {
    setenv("GEIST_OFFLOAD_M_MIN", "8", 1);
    setenv("GEIST_VERBOSE", "1", 1);
    struct tf_vocab        v    = tf_make_vocab("\xc4\xa0", false);
    const struct mf_qwen35 base = {.layers     = 4,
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
                                   .seed       = 5,
                                   .tok        = &v};
    struct mf_qwen35       moe = base, q4x = base;
    moe.experts      = 8;
    moe.used         = 2;
    moe.fold_experts = 16;
    q4x.experts      = 8;
    q4x.used         = 2;
    q4x.hc           = 2;
    q4x.hc_rank      = 4;
    const struct {
        const char   *name;
        struct tf_buf g;
        size_t        vocab;
    } models[] = {
            {"llama",
             mf_llama_gguf(&(struct mf_llama) {.layers   = 2,
                                               .d_model  = 64,
                                               .heads    = 4,
                                               .kv_heads = 2,
                                               .ffn      = 128,
                                               .vocab    = MAX_VOCAB,
                                               .context  = 256,
                                               .seed     = 9}),
             MAX_VOCAB},
            {"qwen35", mf_qwen35_gguf(&base), v.n_tok},
            {"qwen35moe folded", mf_qwen35_gguf(&moe), v.n_tok},
            {"qwen4exp", mf_qwen35_gguf(&q4x), v.n_tok},
    };
    /* F16 by name, not the default: that is a quantized cache on some
     * hosts. Chunks of 8: the restore's catch-up is longer than a chunk. */
    static const struct {
        enum geist_kv_mode kv;
        size_t             m_max;
        const char        *name;
    } kvs[]                     = {{GEIST_KV_FP32, 0, "FP32"},
                                   {GEIST_KV_F16, 0, "F16"},
                                   {GEIST_KV_FP32, 8, "FP32, chunks of 8"}};
    int                   fails = 0;
    static struct out     alone, twins;
    struct geist_backend *be = nullptr, *be2 = nullptr, *gpu = nullptr;
    if (geist_backend_create(GEIST_TEST_CPU_BACKEND, nullptr, nullptr, &be) != GEIST_OK ||
        geist_backend_create(GEIST_TEST_CPU_BACKEND, nullptr, nullptr, &be2) != GEIST_OK) {
        printf("SKIP: no %s backend\n", GEIST_TEST_CPU_BACKEND);
        return GEIST_TEST_SKIP;
    }
    if (geist_backend_create("metal", nullptr, nullptr, &gpu) != GEIST_OK)
        gpu = nullptr;
    for (size_t i = 0; i < sizeof models / sizeof models[0]; i++) {
        const size_t vocab = models[i].vocab;
        for (size_t k = 0; k < sizeof kvs / sizeof kvs[0]; k++) {
            char what[256];
            snprintf(what,
                     sizeof what,
                     "%s, KV %s: both runs complete",
                     models[i].name,
                     kvs[k].name);
            const size_t mm = kvs[k].m_max;
            const bool   ok = script(&models[i].g, vocab, be, nullptr, kvs[k].kv, mm, &alone) &&
                              script(&models[i].g, vocab, be, be2, kvs[k].kv, mm, &twins);
            fails += geist_expect(ok, what);
            if (!ok)
                continue;
            bool   same = memcmp(alone.tok, twins.tok, sizeof alone.tok) == 0;
            size_t at   = N_MARKS;
            for (size_t j = N_MARKS; j-- > 0;)
                if (memcmp(alone.logits[j], twins.logits[j], vocab * sizeof(float)) != 0)
                    at = j;
            /* Chunks of 8: the prompt of 9 is 5 + 4 rows alone and 8 + 1
             * with twins (a chunk does not shrink below their threshold),
             * so the last bits differ from there on. */
            const double d = at < N_MARKS ? rel_l2(vocab, twins.logits[at], alone.logits[at]) : 0.0;
            same           = same && (mm == 0 ? at == N_MARKS : at >= 5 && d <= 1e-5);
            snprintf(what,
                     sizeof what,
                     "%s, KV %s: %s with twins (first other mark %zu of %zu, rel L2 %.2e)",
                     models[i].name,
                     kvs[k].name,
                     mm == 0 ? "byte-identical"
                             : "byte-identical up to the prompt of 9, 1e-5 after",
                     at,
                     N_MARKS,
                     d);
            fails += geist_expect(same, what);
            /* Every prompt of eight tokens or more; with chunks of 8, every
             * chunk of 8 of the five prompts. */
            snprintf(what,
                     sizeof what,
                     "%s, KV %s: 5 chunks ran on the twins (%lu), none without them (%lu)",
                     models[i].name,
                     kvs[k].name,
                     twins.chunks,
                     alone.chunks);
            fails += geist_expect(
                    (mm == 0 ? twins.chunks == 5 : twins.chunks >= 5) && alone.chunks == 0, what);
        }
        {
            char       what[256];
            const bool ok = script(&models[i].g, vocab, be, nullptr, GEIST_KV_INT8, 0, &alone) &&
                            script(&models[i].g, vocab, be, be2, GEIST_KV_INT8, 0, &twins);
            /* The twins attend over the rows as computed, the load backend
             * over its quantized ones: the logits differ by that, and where
             * two candidates are that close a decode step may pick the other
             * one. A mark is compared while the tokens decoded before it
             * are the same: 0 and 6 always (no decode before the first, a
             * reset before the last), 1 to 3 and 5 after the first five, 4
             * after all ten. */
            const bool t1    = memcmp(alone.tok, twins.tok, N_DECODE * sizeof alone.tok[0]) == 0;
            const bool t2    = memcmp(alone.tok, twins.tok, sizeof alone.tok) == 0;
            double     worst = 0.0;
            size_t     n_cmp = 0;
            for (size_t j = 0; ok && j < N_MARKS; j++) {
                if (j == 0 || j == 6 || (j == 4 ? t2 : t1)) {
                    const double d = rel_l2(vocab, twins.logits[j], alone.logits[j]);
                    worst          = d > worst ? d : worst;
                    n_cmp++;
                }
            }
            snprintf(what,
                     sizeof what,
                     "%s, KV INT8: rel L2 %.2e <= 0.05 over %zu marks of %zu, 4 chunks on the "
                     "twins (%lu)",
                     models[i].name,
                     worst,
                     n_cmp,
                     N_MARKS,
                     twins.chunks);
            fails += geist_expect(ok && worst <= 0.05 && twins.chunks == 4, what);
        }
        if (gpu == nullptr)
            continue;
        char       what[256];
        const bool ok    = script(&models[i].g, vocab, be, nullptr, GEIST_KV_FP32, 0, &alone) &&
                           script(&models[i].g, vocab, be, gpu, GEIST_KV_FP32, 0, &twins);
        double     worst = 0.0;
        bool       top   = ok;
        for (size_t j = 0; ok && j < N_MARKS; j++) {
            const double d = rel_l2(vocab, twins.logits[j], alone.logits[j]);
            worst          = d > worst ? d : worst;
            top = top && argmax(vocab, twins.logits[j]) == argmax(vocab, alone.logits[j]);
        }
        snprintf(what,
                 sizeof what,
                 "%s: twins on metal, same top-1, rel L2 %.2e <= 1e-4, %lu chunks of 5",
                 models[i].name,
                 worst,
                 twins.chunks);
        fails += geist_expect(ok && top && worst <= 1e-4 && twins.chunks == 5, what);
    }
    /* The measured threshold: byte-identical, and cached. */
    {
        char        tmp[]      = "/tmp/geist-twins-XXXXXX", dir[64];
        const bool  have       = mkdtemp(tmp) != nullptr;
        const char *ci         = getenv("CI");
        char        ci_was[64] = "";
        if (ci != nullptr)
            snprintf(ci_was, sizeof ci_was, "%s", ci);
        unsetenv("GEIST_OFFLOAD_M_MIN");
        unsetenv("CI");                            /* the cache is off under CI */
        setenv("GEIST_MOE_PROFILE_CACHE", "0", 1); /* nothing else into tmp */
        setenv("XDG_CACHE_HOME", tmp, 1);
        const size_t q = sizeof models / sizeof models[0] - 1; /* qwen4exp */
        const bool   ok =
                have &&
                script(&models[q].g, models[q].vocab, be, nullptr, GEIST_KV_FP32, 0, &alone) &&
                script(&models[q].g, models[q].vocab, be, be2, GEIST_KV_FP32, 0, &twins);
        bool same = ok && memcmp(alone.tok, twins.tok, sizeof alone.tok) == 0;
        for (size_t j = 0; j < N_MARKS; j++)
            same = same &&
                   memcmp(alone.logits[j], twins.logits[j], models[q].vocab * sizeof(float)) == 0;
        fails += geist_expect(same, "measured threshold: byte-identical with twins");
        snprintf(dir, sizeof dir, "%s/geist/offload", tmp);
        size_t         files = 0;
        DIR           *d     = opendir(dir);
        struct dirent *e;
        while (d != nullptr && (e = readdir(d)) != nullptr) {
            char path[sizeof dir + sizeof e->d_name + 1];
            snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
            if (e->d_name[0] != '.') {
                files++;
                remove(path);
            }
        }
        if (d != nullptr)
            closedir(d);
        fails += geist_expect(files == 1, "measured threshold: one cache file written");
        rmdir(dir);
        snprintf(dir, sizeof dir, "%s/geist", tmp);
        rmdir(dir);
        rmdir(tmp);
        setenv("GEIST_OFFLOAD_M_MIN", "8", 1);
        if (ci_was[0] != '\0')
            setenv("CI", ci_was, 1);
    }
    /* "auto": the family that decodes on the CPU gets it with twins. */
    struct geist_backend *aut = nullptr;
    if (gpu != nullptr && getenv("GEIST_BACKEND") == nullptr &&
        geist_backend_create("auto", nullptr, nullptr, &aut) == GEIST_OK &&
        strcmp(geist_backend_name(aut), "metal") == 0) {
        const size_t q = sizeof models / sizeof models[0] - 1;
        const bool   ok =
                script(&models[q].g, models[q].vocab, be, nullptr, GEIST_KV_FP32, 0, &alone) &&
                script(&models[q].g, models[q].vocab, aut, nullptr, GEIST_KV_FP32, 0, &twins);
        double worst = 0.0;
        for (size_t j = 0; ok && j < N_MARKS; j++) {
            const double d = rel_l2(models[q].vocab, twins.logits[j], alone.logits[j]);
            worst          = d > worst ? d : worst;
        }
        char what[256];
        snprintf(what,
                 sizeof what,
                 "auto, qwen4exp: CPU with twins, rel L2 %.2e <= 1e-4, %lu chunks of 5",
                 worst,
                 twins.chunks);
        fails += geist_expect(ok && worst <= 1e-4 && twins.chunks == 5, what);
        struct geist_model *m4 = nullptr, *m35 = nullptr;
        const bool          loaded =
                geist_model_load_from_memory(models[q].g.b, models[q].g.n, aut, &m4) == GEIST_OK &&
                geist_model_load_from_memory(models[1].g.b, models[1].g.n, aut, &m35) == GEIST_OK;
        fails += geist_expect(loaded && strncmp(geist_model_backend_name(m4), "cpu_", 4) == 0,
                              "auto, qwen4exp: the model's backend is the CPU's");
        fails += geist_expect(loaded && strcmp(geist_model_backend_name(m35), "metal") == 0,
                              "auto, qwen35: on the GPU as before");
        geist_model_destroy(m4);
        geist_model_destroy(m35);
    }
    geist_backend_destroy(aut);
    /* The load backend must be a CPU backend. */
    if (gpu != nullptr) {
        const struct geist_session_opts opts = {.split_backend = be,
                                                .split_layers  = GEIST_SPLIT_PREFILL};
        struct geist_model             *m    = nullptr;
        fails += geist_expect(geist_model_load_from_memory_with_opts(
                                      models[0].g.b, models[0].g.n, gpu, &opts, &m) ==
                                      GEIST_E_INVALID_ARG,
                              "a GPU load backend is refused");
        geist_model_destroy(m);
    }
    for (size_t i = 0; i < sizeof models / sizeof models[0]; i++)
        free(models[i].g.b);
    tf_free_vocab(&v);
    geist_backend_destroy(gpu);
    geist_backend_destroy(be2);
    geist_backend_destroy(be);
    if (fails > 0) {
        fprintf(stderr, "%d check(s) failed\n", fails);
        return GEIST_TEST_FAIL;
    }
    printf("PASS: prefill twins give the CPU's bytes on a second CPU backend%s\n",
           gpu != nullptr ? " and its top-1 on metal" : "");
    return GEIST_TEST_PASS;
}
