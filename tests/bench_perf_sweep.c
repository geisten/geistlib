/*
 * tests/bench_perf_sweep — sequence-length-sweep perf bench for geist.
 *
 * For each (seq_len, decode_n) point in the sweep:
 *   1. Reset session, build a `seq_len`-length pseudo-random prompt.
 *   2. Prefill it — measure wall-clock ms.
 *   3. Decode `decode_n` tokens — measure wall-clock ms. The prefill plus
 *      the first of these steps is also recorded on its own: the time to
 *      the first token (ttft_ms).
 *   4. Emit one JSON line per row.
 *
 * Args:
 *   --gguf PATH                GGUF model path (overrides GEIST_GGUF_PATH /
 *                              fixture lookup; consumed by bench_standard.py)
 *   --seq-lens 32,128,...      comma-separated prefill lengths (required)
 *   --decode-n N               decode steps after each prefill (default 64)
 *   --warmup N                 warmup prefill+decode run before any measurement
 *                              (default 64); this run is DISCARDED — it pages the
 *                              weights resident, resolves backend kernels, and
 *                              spins up the OpenMP pool so timings reflect steady
 *                              state, not cold-start.
 *   --repeats N                measured repeats per seq_len; JSON core metrics
 *                              report the MEAN over the repeats, plus best/worst
 *                              (default 10)
 *   --m-max N                  session prefill chunk cap (default arch cap)
 *   --temperature F            sampler temperature (default 0 = greedy, which
 *                              bypasses the sampler entirely)
 *   --top-k N                  top-k filter when --temperature > 0 (default 0)
 *   --vocab N                  pseudo-random token range upper bound
 *   --prompt-file F            the prompt is F's tokens instead (repeated to
 *                              the length), so a mixture of experts routes as
 *                              on real text
 *                              (default 32000 — works for Llama2 SP and Llama3 BPE)
 *   --threads N                informational only; the active thread count is
 *                              controlled by OMP_NUM_THREADS. We echo it back
 *                              in the JSONL for reproducibility.
 *   --emit-jsonl               accepted alias; output is JSONL by default.
 *   --spec K                   decode through geist_session_decode_speculative
 *                              with k_max K (the architecture's own drafter,
 *                              e.g. GEIST_MTP=1, else the n-gram one) instead
 *                              of decode_step; decode_tps counts the tokens
 *                              emitted. Adds "spec":{calls, single (calls that
 *                              fell back to one token), accept[i] (calls whose
 *                              draft i+1 was accepted)} to the row.
 *   --emit-tokens              add the first repeat's decoded tokens
 *                              ("tokens":[...], decode_n of them), for greedy
 *                              equivalence checks between runs.
 *   --emit-margins             with --emit-tokens and decode_step: per token
 *                              the runner-up and the logit gap to it
 *                              ("margins":[[id,gap],...]), so a divergence
 *                              between runs can be told from a near-tie. Reads
 *                              the logits before every step: slower, so not
 *                              for timing.
 *
 * Output: one JSON object per line on stdout, e.g.
 *   {"seq_len":256,"decode_n":64,"prefill_ms":1234.5,"decode_ms":890.1,
 *    "total_ms":2124.6,"ttft_ms":1248.4,"prefill_tps":207.4,"decode_tps":71.9,
 *    "total_tps":150.6,"rss_mb":4321.2,"threads":4,
 *    "samples":{"prefill_ms":[...],"decode_ms":[...],"total_ms":[...],
 *               "ttft_ms":[...]}}
 *
 * Bench-only; not a correctness test. Exits 77 (SKIP) if no GGUF found.
 */
#define _POSIX_C_SOURCE 200809L

#include "test_helpers.h"

#include <geist.h>
#include <geist_util.h>
#ifdef GEIST_BACKEND_METAL
#include "../src/backends/metal/metal_internal.h"
#endif
#include <geist_backend.h>

#include <dlfcn.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#else
#include <sys/resource.h>
#endif

/* A named time stamp in the trace of tools/probes/metal_trace.m when that
 * library is loaded into the process (DYLD_INSERT_LIBRARIES); nothing
 * otherwise. The report cuts the trace into phases at these. */
static void trace_mark(const char *name) {
    static union {
        void *raw;
        void (*fn)(const char *);
    } mark;
    static bool looked;
    if (!looked) {
        looked       = true;
        void *handle = dlopen(nullptr, RTLD_LAZY);
        mark.raw     = handle != nullptr ? dlsym(handle, "metal_trace_mark") : nullptr;
    }
    if (mark.raw != nullptr) {
        mark.fn(name);
    }
}

static double process_rss_mb(void) {
#if defined(__APPLE__)
    struct mach_task_basic_info info;
    mach_msg_type_number_t      count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t) &info, &count) !=
        KERN_SUCCESS) {
        return 0.0;
    }
    return (double) info.resident_size / (1024.0 * 1024.0);
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0.0;
    }
    /* Linux reports ru_maxrss in KB; macOS in B (handled above). */
    return (double) ru.ru_maxrss / 1024.0;
#endif
}

[[nodiscard]] static size_t
parse_csv_ints(size_t out_cap, int out[static out_cap], const char *csv) {
    size_t      n = 0;
    const char *p = csv;
    while (*p && n < out_cap) {
        char *end;
        long  v = strtol(p, &end, 10);
        if (end == p || v <= 0 || v > INT_MAX)
            break;
        out[n++] = (int) v;
        p        = end;
        if (*p == ',')
            p++;
    }
    return n;
}

[[nodiscard]] static bool parse_nonnegative_int(const char *text, int *out) {
    char *end = nullptr;
    long  v   = strtol(text, &end, 10);
    if (end == text || *end != '\0' || v < 0 || v > INT_MAX) {
        return false;
    }
    *out = (int) v;
    return true;
}

[[nodiscard]] static double mean_of(size_t n, const double v[static n]) {
    if (n == 0)
        return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += v[i];
    return sum / (double) n;
}

static void extrema_of(size_t n, const double v[static n], double *min_out, double *max_out) {
    double min_v = v[0];
    double max_v = v[0];
    for (size_t i = 1; i < n; i++) {
        if (v[i] < min_v)
            min_v = v[i];
        if (v[i] > max_v)
            max_v = v[i];
    }
    *min_out = min_v;
    *max_out = max_v;
}

static void print_json_samples(size_t n, const double samples[static n]) {
    putchar('[');
    for (size_t i = 0; i < n; i++) {
        printf(i == 0 ? "%.3f" : ",%.3f", samples[i]);
    }
    putchar(']');
}

/* decode_speculative's k_max cap (GEIST_SPEC_KMAX_HARDCAP in session.c). */
constexpr int SPEC_K_CAP = 16;

/* What a speculative decode loop did: calls, calls that emitted one token
 * (no draft verified), and per draft position how many calls accepted it. */
struct spec_stats {
    size_t calls;
    size_t single;
    size_t accept[SPEC_K_CAP];
};

/* decode_n tokens (at least; a call can overshoot) after the prefill of
 * hist[0..n_p): decode_step, or decode_speculative with k_max spec_k fed the
 * growing history. hist has room for n_p + decode_n + spec_k + 1 tokens.
 * Returns the tokens emitted (0 on failure, s says why). */
static size_t decode_run(struct geist_session *sess,
                         int                   spec_k,
                         size_t                n_p,
                         size_t                decode_n,
                         geist_token_t        *hist,
                         struct spec_stats    *st,
                         float                *margins,
                         double               *t_first,
                         enum geist_status    *s) {
    const double t1   = geist_test_now_ms();
    double       step = t1;
    const bool   ms   = getenv("GEIST_BENCH_STEP_MS") != nullptr;
    size_t       n    = 0;
    *s                = GEIST_OK;
    while (n < decode_n) {
        size_t got = 0;
        if (spec_k > 0) {
            *s = geist_session_decode_speculative(sess,
                                                  (size_t) spec_k,
                                                  n_p + n,
                                                  hist,
                                                  (size_t) spec_k + 1,
                                                  hist + n_p + n,
                                                  &got);
            if (*s == GEIST_OK) {
                st->calls++;
                st->single += got == 1;
                /* got = seed + accepted drafts + correction. */
                for (size_t i = 0; got >= 2 && i < got - 2; i++)
                    st->accept[i]++;
            }
        } else {
            if (margins != nullptr) { /* the runner-up before the step picks */
                size_t       nl = 0;
                const float *l  = geist_session_peek_logits(&nl, sess);
                size_t       a = 0, b = 1;
                for (size_t i = 0; l != nullptr && nl > 1 && i < nl; i++) {
                    if (l[i] > l[a]) {
                        b = a;
                        a = i;
                    } else if (i != a && (b == a || l[i] > l[b])) {
                        b = i;
                    }
                }
                margins[2 * n]     = l != nullptr && nl > 1 ? (float) b : -1.0f;
                margins[2 * n + 1] = l != nullptr && nl > 1 ? l[a] - l[b] : 0.0f;
            }
            *s  = geist_session_decode_step(sess, hist + n_p + n);
            got = 1;
        }
        if (ms) { /* GEIST_BENCH_STEP_MS: each step's wall time, stderr */
            const double now = geist_test_now_ms();
            fprintf(stderr, "step %zu %zu %.3f\n", n, got, now - step);
            step = now;
        }
        if (*s != GEIST_OK || got == 0) {
            fprintf(stderr, "decode failed at token %zu (status %d)\n", n, (int) *s);
            return 0;
        }
        if (n == 0)
            *t_first = geist_test_now_ms() - t1;
        n += got;
    }
    return n;
}

/* A rate for the JSON line: 0 for a duration the clock read as 0, where
 * the quotient would print as inf, which is not JSON (#592). */
static double rate(double n, double ms) {
    return ms > 0.0 ? n / ms : 0.0;
}

int main(int argc, char **argv) {
    int         seq_lens[16];
    size_t      n_seq_lens  = 0;
    int         decode_n    = 64;
    int         warmup      = 64;
    int         repeats     = 10;
    int         m_max       = 0;
    int         vocab_cap   = 32000;
    const char *prompt_file = nullptr;
    int         threads     = 0;    /* informational; the runtime reads OMP_NUM_THREADS. */
    float       temperature = 0.0f; /* 0 = greedy; >0 engages the sampler */
    int         top_k       = 0;
    const char *gguf_arg    = nullptr;
    int         spec_k      = 0; /* 0: decode_step */
    bool        emit_tokens = false;
    bool        emit_margin = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seq-lens") == 0 && i + 1 < argc) {
            n_seq_lens = parse_csv_ints(16, seq_lens, argv[++i]);
        } else if (strcmp(argv[i], "--decode-n") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &decode_n))
                return GEIST_TEST_ERROR;
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &warmup))
                return GEIST_TEST_ERROR;
        } else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &repeats))
                return GEIST_TEST_ERROR;
        } else if (strcmp(argv[i], "--m-max") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &m_max))
                return GEIST_TEST_ERROR;
        } else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            temperature = (float) atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &vocab_cap) || vocab_cap < 2)
                return GEIST_TEST_ERROR;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &threads))
                return GEIST_TEST_ERROR;
        } else if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) {
            gguf_arg = argv[++i];
        } else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) {
            if (!parse_nonnegative_int(argv[++i], &spec_k) || spec_k > SPEC_K_CAP)
                return GEIST_TEST_ERROR;
        } else if (strcmp(argv[i], "--emit-tokens") == 0) {
            emit_tokens = true;
        } else if (strcmp(argv[i], "--emit-margins") == 0) {
            emit_margin = true;
        } else if (strcmp(argv[i], "--emit-jsonl") == 0) {
            /* Accepted alias; stdout is already JSONL. */
        }
    }
    if (n_seq_lens == 0) {
        fprintf(stderr,
                "usage: %s [--gguf PATH] --seq-lens 32,128,256,512,1024,2048 "
                "[--decode-n 64] [--warmup 64] [--repeats 10] [--vocab 32000] "
                "[--threads N] [--emit-jsonl]\n",
                argv[0]);
        return GEIST_TEST_ERROR;
    }
    if (repeats < 1) {
        repeats = 1;
    }

    const char *model_path = gguf_arg;
    if (model_path == nullptr) {
        model_path = geist_test_find_gguf();
        GEIST_SKIP_IF(model_path == nullptr,
                      "GGUF model not found. Set GEIST_GGUF_PATH, pass "
                      "--gguf PATH, or place model in ./, ../models/");
    }

    /* This benchmark measures text decoder throughput. Loading optional
     * audio/vision towers can add hundreds of MB and OOM 4 GB Pi 5 runs
     * without affecting the metric being measured. */
    setenv("GEIST_TEXT_ONLY", "1", 0);

    /* "auto" = registry preference order (cpu_neon/cpu_x86 before cpu_scalar),
     * so x86 builds do not silently measure cpu_scalar (#102). */
    const char *backend_name = getenv("GEIST_BENCH_BACKEND");
    if (backend_name == nullptr || backend_name[0] == '\0') {
        backend_name = "auto";
    }
    struct geist_backend *be = nullptr;
    enum geist_status     s  = geist_backend_create(backend_name, nullptr, nullptr, &be);
    if (s != GEIST_OK) {
        fprintf(stderr, "backend create failed: %s\n", geist_last_create_error());
        return GEIST_TEST_ERROR;
    }
    fprintf(stderr, "[bench] backend: %s\n", geist_backend_name(be));

    /* Layer split (#49): GEIST_BENCH_SPLIT_BACKEND runs the first
     * GEIST_BENCH_SPLIT_LAYERS layers ("auto": the planner's choice). Lives
     * until the process ends. */
    struct geist_session_opts load_opts  = {0};
    const char               *split_name = getenv("GEIST_BENCH_SPLIT_BACKEND");
    const char               *split_n    = getenv("GEIST_BENCH_SPLIT_LAYERS");
    if (split_name != nullptr && split_name[0] != '\0' && split_n != nullptr) {
        s = geist_backend_create(split_name, nullptr, nullptr, &load_opts.split_backend);
        if (s != GEIST_OK) {
            fprintf(stderr, "split backend create failed: %s\n", geist_last_create_error());
            geist_backend_destroy(be);
            return GEIST_TEST_ERROR;
        }
        /* "auto": the loader's planner picks (GEIST_SPLIT_AUTO, #78) for the
         * positions this run's session holds (load_opts.max_seq_len below). */
        const bool plan        = strcmp(split_n, "auto") == 0;
        const bool prefill     = strcmp(split_n, "prefill") == 0; /* GEIST_SPLIT_PREFILL */
        load_opts.split_layers = plan      ? GEIST_SPLIT_AUTO
                                 : prefill ? GEIST_SPLIT_PREFILL
                                           : (size_t) strtoull(split_n, nullptr, 10);
        if (prefill) {
            fprintf(stderr,
                    "[bench] split: prefill chunks on %s\n",
                    geist_backend_name(load_opts.split_backend));
        } else if (plan) {
            fprintf(stderr,
                    "[bench] split: planned on %s\n",
                    geist_backend_name(load_opts.split_backend));
        } else {
            fprintf(stderr,
                    "[bench] split: layers 0..%zu on %s\n",
                    load_opts.split_layers - 1,
                    geist_backend_name(load_opts.split_backend));
        }
    }
    /* Find the maximum seq_len in the sweep so we size the session right. */
    int max_seq = 0;
    for (size_t i = 0; i < n_seq_lens; i++) {
        if (seq_lens[i] > max_seq)
            max_seq = seq_lens[i];
    }
    size_t session_seq = (size_t) max_seq;
    if ((size_t) decode_n > SIZE_MAX - session_seq) {
        fprintf(stderr, "requested session length overflows size_t\n");
        geist_backend_destroy(be);
        return GEIST_TEST_ERROR;
    }
    session_seq += (size_t) decode_n;
    if ((size_t) warmup > SIZE_MAX - session_seq || 32 > SIZE_MAX - session_seq - (size_t) warmup) {
        fprintf(stderr, "requested session length overflows size_t\n");
        geist_backend_destroy(be);
        return GEIST_TEST_ERROR;
    }
    session_seq += (size_t) warmup + 32;
    if (session_seq > INT_MAX) {
        fprintf(stderr, "requested session length is too large\n");
        geist_backend_destroy(be);
        return GEIST_TEST_ERROR;
    }
    /* The model's sequence bound is fixed at load (default 4096): size
     * it for the longest run, or a sweep past 4096 cannot create its
     * session. */
    load_opts.max_seq_len     = session_seq;
    struct geist_model *model = nullptr;
    s                         = geist_model_load_with_opts(model_path, be, &load_opts, &model);
    if (s != GEIST_OK) {
        fprintf(stderr, "model_load failed: %s\n", geist_last_create_error());
        geist_backend_destroy(be);
        return GEIST_TEST_FAIL;
    }

    struct geist_session_opts opts = {
            .max_seq_len = session_seq,
            .temperature = temperature,
            .top_k       = top_k,
            .random_seed = 20260830u, /* fixed: same token stream every run */
            .m_max       = m_max > 0 ? (size_t) m_max : 0,
    };
    struct geist_session *sess = nullptr;
    s                          = geist_session_create(model, be, &opts, &sess);
    if (s != GEIST_OK) {
        fprintf(stderr, "session_create failed: %s\n", geist_backend_errmsg(be));
        geist_model_destroy(model);
        geist_backend_destroy(be);
        return GEIST_TEST_FAIL;
    }

    /* Pre-generate token buffer for the largest prefill. Pseudo-random in
     * [1, vocab_cap) — avoid token 0 (often <pad> / <unk>). */
    if ((size_t) max_seq > SIZE_MAX / sizeof(geist_token_t) / 2) {
        fprintf(stderr, "token buffer size overflow\n");
        geist_session_destroy(sess);
        geist_model_destroy(model);
        geist_backend_destroy(be);
        return GEIST_TEST_ERROR;
    }
    /* The prompt, then the decoded tokens (decode_run's history). */
    const size_t   n_ids = (size_t) max_seq + (size_t) decode_n + (size_t) spec_k + 1;
    geist_token_t *ids   = (geist_token_t *) malloc(n_ids * sizeof(*ids));
    if (ids == nullptr) {
        fprintf(stderr, "token buffer allocation failed\n");
        geist_session_destroy(sess);
        geist_model_destroy(model);
        geist_backend_destroy(be);
        return GEIST_TEST_ERROR;
    }
    for (int i = 0; i < max_seq; i++) {
        ids[i] = 1 + (geist_token_t) ((i * 2654435761u) % (unsigned) (vocab_cap - 1));
    }
    if (prompt_file != nullptr) {
        FILE  *f    = fopen(prompt_file, "rb");
        char  *text = nullptr;
        long   len  = -1;
        size_t nt   = 0;
        bool   bos  = false;
        if (f != nullptr && fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) > 0 &&
            fseek(f, 0, SEEK_SET) == 0 && (text = malloc((size_t) len + 1)) != nullptr &&
            fread(text, 1, (size_t) len, f) == (size_t) len) {
            text[len]          = '\0';
            geist_token_t *tok = malloc(((size_t) len + 16) * sizeof *tok);
            if (tok != nullptr &&
                geist_session_tokenize(sess, text, (size_t) len + 16, tok, &nt) == GEIST_OK &&
                nt > 0) {
                /* BOS first where the model asks for one and the text does
                 * not start with it, as geist_session_set_prompt does (#592). */
                bos = geist_model_add_bos(model) && tok[0] != geist_model_bos_token(model);
                if (bos)
                    ids[0] = geist_model_bos_token(model);
                for (int i = bos; i < max_seq; i++)
                    ids[i] = tok[(size_t) (i - bos) % nt];
            } else {
                nt = 0;
            }
            free(tok);
        }
        free(text);
        if (f != nullptr)
            fclose(f);
        if (nt == 0) {
            fprintf(stderr, "--prompt-file %s: no tokens\n", prompt_file);
            free(ids);
            geist_session_destroy(sess);
            geist_model_destroy(model);
            geist_backend_destroy(be);
            return GEIST_TEST_ERROR;
        }
        fprintf(stderr,
                "[bench] prompt: %zu tokens of %s%s\n",
                nt,
                prompt_file,
                bos ? ", after a BOS" : "");
    }

    /* WARMUP PHASE (discarded, not measured) — one prefill + a few decode
     * steps to page the weights resident, resolve backend kernels, and spin up
     * the OpenMP pool, so the measured repeats reflect steady state rather than
     * cold-start. Announced on stderr; stdout stays clean JSONL. */
    const int warmup_n = (warmup > max_seq) ? max_seq : warmup;
    if (warmup_n > 0) {
        fprintf(stderr,
                "[bench] warmup phase (discarded): %d-token prefill + 4 decode "
                "steps\n",
                warmup_n);
        (void) geist_session_reset(sess);
        (void) geist_session_prefill_tokens(sess, (size_t) warmup_n, ids);
        geist_token_t junk = 0;
        for (int i = 0; i < 4; i++)
            (void) geist_session_decode_step(sess, &junk);
    }
    fprintf(stderr,
            "[bench] measuring %d repeat(s) per seq_len; reporting the MEAN "
            "(with best/worst)\n",
            repeats);

    bool failed = false;
    for (size_t idx = 0; idx < n_seq_lens; idx++) {
        uint64_t pq2_q_before = 0, pq2_m_before = 0;
#ifdef GEIST_BACKEND_METAL
        if (strcmp(be->desc->name, "metal") == 0) {
            const struct metal_state *st = be->state;
            pq2_q_before                 = st->pq2_lowp_quant_dispatches;
            pq2_m_before                 = st->pq2_lowp_mm_dispatches;
        }
#endif

        const int n_p = seq_lens[idx];
        if ((size_t) repeats > SIZE_MAX / sizeof(double)) {
            fprintf(stderr, "sample buffer size overflow\n");
            failed = true;
            break;
        }
        double *prefill_ms       = (double *) malloc((size_t) repeats * sizeof(*prefill_ms));
        double *decode_ms        = (double *) malloc((size_t) repeats * sizeof(*decode_ms));
        double *total_ms_repeats = (double *) malloc((size_t) repeats * sizeof(*total_ms_repeats));
        double *ttft_ms          = (double *) malloc((size_t) repeats * sizeof(*ttft_ms));
        if (prefill_ms == nullptr || decode_ms == nullptr || total_ms_repeats == nullptr ||
            ttft_ms == nullptr) {
            free(prefill_ms);
            free(decode_ms);
            free(total_ms_repeats);
            free(ttft_ms);
            fprintf(stderr, "alloc failed for repeats=%d\n", repeats);
            failed = true;
            break;
        }

        struct spec_stats spec = {0};
        geist_token_t *tokens  = emit_tokens ? malloc((size_t) decode_n * sizeof *tokens) : nullptr;
        float         *margins = emit_tokens && emit_margin && spec_k == 0
                                         ? calloc(2 * (size_t) decode_n, sizeof *margins)
                                         : nullptr;
        size_t         n_tokens  = 0;
        size_t         n_decoded = 0;
        size_t         measured  = 0;
        for (int r = 0; r < repeats; r++) {
            s = geist_session_reset(sess);
            if (s != GEIST_OK) {
                fprintf(stderr, "reset failed at seq_len=%d repeat=%d\n", n_p, r);
                continue;
            }

            char mark[32];
            snprintf(mark, sizeof mark, "r%d.start", r);
            trace_mark(mark);
            const double t0        = geist_test_now_ms();
            s                      = geist_session_prefill_tokens(sess, (size_t) n_p, ids);
            const double t_prefill = geist_test_now_ms() - t0;
            snprintf(mark, sizeof mark, "r%d.first", r);
            trace_mark(mark);
            if (s != GEIST_OK) {
                fprintf(stderr,
                        "prefill failed at seq_len=%d repeat=%d (status %d)\n",
                        n_p,
                        r,
                        (int) s);
                continue;
            }

            const double t1       = geist_test_now_ms();
            double       t_first  = 0.0;
            const size_t got      = decode_run(sess,
                                               spec_k,
                                               (size_t) n_p,
                                               (size_t) decode_n,
                                               ids,
                                               &spec,
                                               n_tokens == 0 ? margins : nullptr,
                                               &t_first,
                                               &s);
            const double t_decode = geist_test_now_ms() - t1;
            snprintf(mark, sizeof mark, "r%d.end", r);
            trace_mark(mark);
            if (s != GEIST_OK)
                continue;
            if (tokens != nullptr && n_tokens == 0) {
                n_tokens = (size_t) decode_n;
                memcpy(tokens, ids + n_p, n_tokens * sizeof *tokens);
            }
            n_decoded += got;

            prefill_ms[measured]       = t_prefill;
            decode_ms[measured]        = t_decode;
            total_ms_repeats[measured] = t_prefill + t_decode;
            ttft_ms[measured]          = t_prefill + t_first;
            measured++;
        }

        if (measured == 0) {
            free(margins);
            free(tokens);
            free(prefill_ms);
            free(decode_ms);
            free(total_ms_repeats);
            free(ttft_ms);
            failed = true;
            continue;
        }

        /* Core metric is the MEAN over the measured repeats. Preserve sample
         * order in JSONL; interleaved A/B tooling needs the raw chronology,
         * not only aggregates or sorted values. */
        const double t_prefill = mean_of(measured, prefill_ms);
        const double t_decode  = mean_of(measured, decode_ms);
        const double t_ttft    = mean_of(measured, ttft_ms);

        const double pre_tps = rate((double) n_p * 1000.0, t_prefill);
        /* A speculative call can emit past decode_n: count what came out. */
        const double dec_tps =
                decode_n > 0 ? rate((double) n_decoded / (double) measured * 1000.0, t_decode)
                             : 0.0;
        const double total_ms  = t_prefill + t_decode;
        const double total_tps = rate((double) (n_p + decode_n) * 1000.0, total_ms);
        double       pre_best;
        double       pre_worst;
        double       dec_best;
        double       dec_worst;
        double       total_best;
        double       total_worst;
        extrema_of(measured, prefill_ms, &pre_best, &pre_worst);
        extrema_of(measured, decode_ms, &dec_best, &dec_worst);
        extrema_of(measured, total_ms_repeats, &total_best, &total_worst);
        const double total_tps_best  = rate((double) (n_p + decode_n) * 1000.0, total_best);
        const double total_tps_worst = rate((double) (n_p + decode_n) * 1000.0, total_worst);

        struct geist_backend_resources resources;
        const double allocated_mb = geist_backend_resources_snapshot(be, &resources) == GEIST_OK
                                            ? (double) resources.allocated_bytes / (1024.0 * 1024.0)
                                            : -1.0;
        uint64_t     pq2_quant = 0, pq2_gemm = 0;
#ifdef GEIST_BACKEND_METAL
        if (strcmp(geist_backend_name(be), "metal") == 0) {
            const struct metal_state *st = be->state;
            pq2_quant                    = st->pq2_lowp_quant_dispatches;
            pq2_gemm                     = st->pq2_lowp_mm_dispatches;
        }
#endif
        pq2_quant -= pq2_q_before;
        pq2_gemm -= pq2_m_before;
        printf("{\"seq_len\":%d,\"decode_n\":%d,"
               "\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"total_ms\":%.2f,\"ttft_ms\":%.2f,"
               "\"prefill_tps\":%.3f,\"decode_tps\":%.3f,\"total_tps\":%.3f,"
               "\"prefill_ms_best\":%.2f,\"prefill_ms_worst\":%.2f,"
               "\"decode_ms_best\":%.2f,\"decode_ms_worst\":%.2f,"
               "\"total_ms_best\":%.2f,\"total_ms_worst\":%.2f,"
               "\"total_tps_best\":%.3f,\"total_tps_worst\":%.3f,"
               "\"agg\":\"mean\",\"repeats\":%zu,\"repeats_requested\":%d,"
               "\"warmup\":%d,\"rss_mb\":%.2f,\"backend_allocated_mb\":%.2f,\"metal_pq2_quant_"
               "dispatches\":%" PRIu64 ",\"pq2_native_calls\":%" PRIu64
               ",\"threads\":%d,\"samples\":{"
               "\"prefill_ms\":",
               n_p,
               decode_n,
               t_prefill,
               t_decode,
               total_ms,
               t_ttft,
               pre_tps,
               dec_tps,
               total_tps,
               pre_best,
               pre_worst,
               dec_best,
               dec_worst,
               total_best,
               total_worst,
               total_tps_best,
               total_tps_worst,
               measured,
               repeats,
               warmup_n,
               process_rss_mb(),
               allocated_mb,
               pq2_quant,
               pq2_gemm,
               threads);
        print_json_samples(measured, prefill_ms);
        printf(",\"decode_ms\":");
        print_json_samples(measured, decode_ms);
        printf(",\"total_ms\":");
        print_json_samples(measured, total_ms_repeats);
        printf(",\"ttft_ms\":");
        print_json_samples(measured, ttft_ms);
        printf("}");
        if (spec_k > 0) {
            printf(",\"spec\":{\"k\":%d,\"calls\":%zu,\"single\":%zu,\"decoded\":%zu,\"accept\":[",
                   spec_k,
                   spec.calls,
                   spec.single,
                   n_decoded);
            for (int i = 0; i + 1 < spec_k; i++)
                printf(i == 0 ? "%zu" : ",%zu", spec.accept[i]);
            printf("]}");
        }
        if (n_tokens > 0) {
            printf(",\"tokens\":[");
            for (size_t i = 0; i < n_tokens; i++)
                printf(i == 0 ? "%d" : ",%d", (int) tokens[i]);
            printf("]");
        }
        if (n_tokens > 0 && margins != nullptr) {
            printf(",\"margins\":[");
            for (size_t i = 0; i < n_tokens; i++)
                printf(i == 0 ? "[%d,%.3f]" : ",[%d,%.3f]",
                       (int) margins[2 * i],
                       margins[2 * i + 1]);
            printf("]");
        }
        printf("}\n");
        free(margins);
        free(tokens);
        fflush(stdout);
        free(prefill_ms);
        free(decode_ms);
        free(total_ms_repeats);
        free(ttft_ms);
    }

    free(ids);
    geist_session_destroy(sess);
    geist_model_destroy(model);
    geist_backend_destroy(load_opts.split_backend);
    geist_backend_destroy(be);
    return failed ? GEIST_TEST_ERROR : GEIST_TEST_PASS;
}
