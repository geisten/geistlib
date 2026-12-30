/*
 * geist — Pure C23 multimodal-realtime inference library.
 *
 * Core public API: the minimal surface to load and run a model
 *   backend → model → session → set_prompt → decode_step → token_to_str.
 *
 * Helpers and advanced features (special tokens, tokenization, multimodal
 * attach, speculative decode, raw logits, telemetry, backend-capability
 * queries) live in <geist_util.h>. Low-level tensor / op / dtype types
 * (backend-author territory) live in <geist_types.h>. Everything under
 * src/ is internal and may break between versions without notice.
 *
 * Stability tags per declaration:
 *   @stability STABLE        — won't break in 0.x; deprecation cycle for 1.x.
 *   @stability EXPERIMENTAL  — signature may change in any minor version.
 *
 * See README.md and docs/ARCHITECTURE.md for the design rationale.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ====================================================================== */
/* Array-parameter contracts                                               */
/* ====================================================================== */

/* `T arr[GEIST_AT_LEAST(n)]` — "non-null, and at least n elements".
 * Expands to `static n` in C and to nothing in C++, which has no such
 * syntax; both forms declare the same parameter type (`T *`). */
#ifdef __cplusplus
#define GEIST_AT_LEAST(n)
#else
#define GEIST_AT_LEAST(n) static n
#endif

/* ====================================================================== */
/* Version                                                                 */
/* ====================================================================== */

#define GEIST_VERSION_MAJOR 0
#define GEIST_VERSION_MINOR 21
#define GEIST_VERSION_PATCH 0
#define GEIST_VERSION_STRING "0.21.0"

/* @stability STABLE since 0.1.0 */
const char *geist_version_string(void);
void        geist_version_components(int *major, int *minor, int *patch);

/* ====================================================================== */
/* Status / Errors                                                         */
/* ====================================================================== */

enum geist_status : uint32_t {
    GEIST_OK = 0,

    /* Generic */
    GEIST_E_OOM,         /* allocation failed */
    GEIST_E_INVALID_ARG, /* nullptr where not allowed, bad enum, etc. */
    GEIST_E_INTERNAL,    /* programmer error, shouldn't happen */

    /* I/O */
    GEIST_E_FILE_NOT_FOUND,
    GEIST_E_IO,     /* read/write failed */
    GEIST_E_FORMAT, /* corrupt file, wrong magic, etc. */

    /* Capability */
    GEIST_E_UNSUPPORTED, /* backend cannot run this op/dtype/layout */
    GEIST_E_NOT_FOUND,   /* tensor name not in model, etc. */
    GEIST_E_BACKEND,     /* backend-specific failure */

    /* Lifecycle */
    GEIST_E_INVALID_STATE,   /* op called in wrong order */
    GEIST_E_TOO_MANY_TOKENS, /* hit max_seq_len */

    /* -- calibration (EXPERIMENTAL) -- */
    GEIST_E_STALE_CALIBRATION, /* blob valid but keyed to another
                                * machine / kernel generation — normal
                                * signal to recalibrate, not a bug */

    /* -- EXPERIMENTAL (#628) -- */
    GEIST_E_CANCELLED, /* geist_session_cancel stopped the call */
};
static_assert(sizeof(enum geist_status) == sizeof(uint32_t));

/* @stability STABLE since 0.1.0
 * Returns a stable identifier string for the status code. Never returns
 * nullptr. Useful for log messages. */
const char *geist_status_to_string(enum geist_status s);

/* @stability STABLE since 0.1.0
 * Thread-local fallback for errors during create-time API (e.g.
 * geist_backend_create) where no handle exists yet. After a handle is
 * obtained, prefer the per-handle errmsg accessors. */
const char *geist_last_create_error(void);

/* ====================================================================== */
/* Logging                                                                 */
/* ====================================================================== */

enum geist_log_level : uint32_t {
    GEIST_LOG_ERROR = 0,
    GEIST_LOG_WARN  = 1,
    GEIST_LOG_INFO  = 2,
    GEIST_LOG_DEBUG = 3,
    GEIST_LOG_TRACE = 4,
};
static_assert(sizeof(enum geist_log_level) == sizeof(uint32_t));

/* @stability EXPERIMENTAL — categories and call frequency may evolve. */
typedef void (*geist_log_callback_t)(enum geist_log_level level,
                                     const char          *category,
                                     const char          *message,
                                     void                *user_data);

/* ====================================================================== */
/* Memory / Allocator                                                      */
/* ====================================================================== */

/* @stability STABLE since 0.1.0 */
struct geist_allocator {
    void *(*alloc)(void *ctx, size_t bytes, size_t alignment);
    void (*free)(void *ctx, void *ptr);
    void (*free_all)(void *ctx); /* optional, arena-style; nullptr for malloc-based */
    void *ctx;
};

/* libc malloc/free wrapper. Default if user passes nullptr to *_create. */
extern const struct geist_allocator geist_libc_allocator;

/* ====================================================================== */
/* Backend                                                                 */
/* ====================================================================== */

struct geist_backend;

struct geist_backend_opts {
    /* @stability EXPERIMENTAL — additional fields may be added. */
    int max_threads;             /* hint; 0 = backend default */
    int max_concurrent_sessions; /* hint for scratch-pool sizing */

    geist_log_callback_t log_cb;
    void                *log_user_data;
    enum geist_log_level log_level_max; /* WARN by default */

    bool enable_op_profiling; /* opt-in expensive timing */
};

/* @stability STABLE since 0.1.0
 * Create a backend by name (e.g. "cpu_neon", "cpu_scalar", "auto"). The
 * special name "auto" (also nullptr or "") picks the best linked backend for
 * the host: Metal on Apple silicon when it is built in and finds a GPU, else
 * the preferred CPU backend; GEIST_BACKEND=<name> in the environment
 * replaces it with that explicit name. A model that the GPU picked by "auto"
 * refuses (weight formats or memory budget) loads on the CPU backend
 * instead; geist_model_backend_name says which one runs it
 * (docs/API_CONTRACT.md). Explicit names never fall back. Pass nullptr
 * opts/alloc for defaults. */
enum geist_status geist_backend_create(const char                      *name,
                                       const struct geist_backend_opts *opts,
                                       const struct geist_allocator    *alloc,
                                       struct geist_backend           **out);

void              geist_backend_destroy(struct geist_backend *be);
const char       *geist_backend_name(const struct geist_backend *be);
const char       *geist_backend_errmsg(const struct geist_backend *be);
enum geist_status geist_backend_errcode(const struct geist_backend *be);

/* ====================================================================== */
/* Model                                                                   */
/* ====================================================================== */

struct geist_model;

/* @stability STABLE since 0.1.0
 * Loads a GGUF model file. Architecture is detected from the GGUF
 * `general.architecture` metadata key; returns GEIST_E_UNSUPPORTED if
 * no architecture matching this build's compiled set is registered. */
enum geist_status
geist_model_load(const char *path, struct geist_backend *be, struct geist_model **out);

/* Forward declaration: a struct first named inside a parameter list would
 * be scoped to that list, a different type from the one defined below. */
struct geist_session_opts;

/* @stability STABLE since 0.20.0 — geist-runtime contract (#622).
 * geist_model_load with load-time options: `opts->max_seq_len` sizes the
 * buffers the model owns (RoPE tables, the default session's scratch) and
 * caps every session created on it. nullptr opts (what geist_model_load
 * passes) keeps the architecture's default. Only `max_seq_len` and
 * `awq_scales_path` are read at load time; pass the same max_seq_len again
 * to geist_session_create. */
enum geist_status geist_model_load_with_opts(const char                      *path,
                                             struct geist_backend            *be,
                                             const struct geist_session_opts *opts,
                                             struct geist_model             **out);

/* @stability STABLE since 0.2.1
 * Load a GGUF that is already in memory (e.g. embedded in the executable).
 * The bytes are aliased read-only, zero-copy, and NOT freed by
 * geist_model_destroy: `data` must stay valid for the model's lifetime.
 * The GGUF must carry its own tokenizer (no sibling file is searched);
 * text-only (no external vision/audio safetensors). */
enum geist_status geist_model_load_from_memory(const void           *data,
                                               size_t                size,
                                               struct geist_backend *be,
                                               struct geist_model  **out);

void        geist_model_destroy(struct geist_model *m);
const char *geist_model_errmsg(const struct geist_model *m);

/* @stability STABLE since 0.20.0 — geist-runtime contract (#622).
 * In-memory twin of geist_model_load_with_opts: `opts->max_seq_len` caps
 * every session on the model (0 or nullptr opts: 4096). `data` must outlive
 * the model. */
enum geist_status geist_model_load_from_memory_with_opts(const void                      *data,
                                                         size_t                           size,
                                                         struct geist_backend            *be,
                                                         const struct geist_session_opts *opts,
                                                         struct geist_model             **out);

/* @stability STABLE since 0.9.0 — agent-runtime contract (docs/API_CONTRACT.md).
 * The GGUF's general.architecture string ("gemma4", "bitnet-b1.58", "llama", …),
 * captured at load; "transformer" if the key is absent. A chat layer selects
 * its model-specific template by this key. Owned by the model; valid until
 * geist_model_destroy. */
const char *geist_model_arch(const struct geist_model *m);

/* @stability EXPERIMENTAL
 * The name of the backend the model runs on ("metal", "cpu_neon", ...). It
 * is geist_backend_name of the backend passed to the load, except when that
 * backend came from "auto" and refused the model: the model then runs on a
 * CPU backend it created and owns, and the name is that backend's. nullptr
 * for a null model. Valid until geist_model_destroy. */
const char *geist_model_backend_name(const struct geist_model *m);

/* @stability EXPERIMENTAL (#622)
 * A string entry of the model's GGUF metadata ("tokenizer.chat_template",
 * "general.name", …), kept from load. nullptr if the key is absent or its
 * value is not a string. The value is NUL-terminated and owned by the model
 * until geist_model_destroy; GGUF strings may contain NUL bytes, so
 * *out_len (when out_len is not nullptr) gives the full length. */
const char *geist_model_metadata_str(const struct geist_model *m, const char *key, size_t *out_len);

/* @stability EXPERIMENTAL (#622)
 * The context length the model was trained for (<arch>.context_length), or
 * 0 if the GGUF does not say. Independent of the max_seq_len the model or a
 * session was created with. */
[[nodiscard]] size_t geist_model_context_length(const struct geist_model *m);

/* ====================================================================== */
/* Session                                                                 */
/* ====================================================================== */

struct geist_session;

typedef int32_t geist_token_t;

/* @stability EXPERIMENTAL — per-session KV-cache quantization mode.
 * AUTO = env / platform default; FP32/INT8/KIVI/F16 = explicit override.
 * F16 requires a backend with a fused f32→f16 KV append (GPU backends);
 * on other backends it silently falls back to FP32. */
enum geist_kv_mode : uint32_t {
    GEIST_KV_AUTO = 0,
    GEIST_KV_FP32 = 1,
    /* INT8 K and V, per-token per-head scales, Hadamard-rotated by default
     * (#53; GEIST_KV_ROT=0 opts out). */
    GEIST_KV_INT8 = 2,
    GEIST_KV_KIVI = 3,
    GEIST_KV_F16  = 4,
    /* K at INT8, V packed symmetric 4-bit (2 values/byte), each with a
     * per-token per-head scale: 3/4 of the INT8 footprint. K stays at 8
     * bits because a 4-bit K breaks QK-norm models (Qwen3, Gemma: #53);
     * V at 4 bits costs next to nothing. Rotated as INT8 is. Env:
     * GEIST_KV_INT4=1. */
    GEIST_KV_INT4 = 5,
};
static_assert(sizeof(enum geist_kv_mode) == sizeof(uint32_t));

struct geist_session_opts {
    /* Sequence length cap; 0 = use model default. */
    size_t max_seq_len;

    /* Sampler configuration, applied at session_create; not overridable
     * per decode_step.
     *
     *   temperature  0.0    → greedy argmax (default). >0 → softmax-sample.
     *   top_k        0 or 1 → no top-k filter (or argmax when temp=0).
     *                >1     → keep the top_k largest logits before sampling.
     *   top_p        1.0    → no nucleus filter (default).
     *                0<p<1  → smallest set whose cumulative prob exceeds p.
     *   random_seed  0      → architecture picks a default fixed seed.
     *                != 0   → use this value (deterministic across runs).
     *
     * When both top_k>1 and top_p<1 are set, top_k takes precedence. */
    float    temperature;
    float    top_p;
    int      top_k;
    uint64_t random_seed;

    /* @stability EXPERIMENTAL — AWQ (Activation-aware Weight Quantization)
     * scales file; nullptr = no AWQ. Read by geist_model_load_with_opts
     * only (geist_session_create ignores it): folds into attn_norm/ffn_norm
     * gamma at load and scales the o_proj/down_proj input at runtime. In
     * mmap-alias mode (the CPU and Metal default) the folded norms get
     * buffers of their own, a few KB per layer; every other weight stays
     * aliased. Independent of the weight quantization format. */
    const char *awq_scales_path;

    /* @stability EXPERIMENTAL — per-session KV cache quantization mode.
     * AUTO = take the env-var / platform default (GEIST_KV_KIVI > GEIST_KV_INT8
     *        > Apple FP32 / non-Apple INT8); other values override the env.
     * Different sessions on the same model may use different modes. */
    enum geist_kv_mode kv_mode;

    /* @stability EXPERIMENTAL — verify-forward batch cap; sizes scratch
     * buffers and the KIVI residual ring. 0 = arch default (transformer: 64). */
    size_t m_max;

    /* @stability EXPERIMENTAL — repetition control (#695). Every field is
     * off when zero, so a zero-initialized struct decodes as before, bit
     * for bit. The arithmetic is llama.cpp's (its `penalties` and `dry`
     * samplers), applied in its order: penalties, then DRY, then the
     * top-k / top-p / temperature filters above. Greedy decoding
     * (temperature 0) takes the argmax of the penalized logits.
     *
     * The history the penalties look back over is every text token in the
     * session's context: the prompt, the decoded tokens and tokens fed with
     * geist_session_prefill_tokens, as llama.cpp's server accepts its
     * prompt into the sampler. Audio and image soft tokens are skipped.
     * geist_session_peek_logits keeps returning the model's logits, not the
     * penalized ones.
     *
     *   repeat_penalty      0 or 1 → off. Over the distinct tokens of the
     *                       last repeat_last_n: a logit > 0 is divided by
     *                       it, any other multiplied. Must be > 0.
     *   repeat_last_n       window of the three penalties, in tokens.
     *                       0 → 64 (llama.cpp's default). Must be >= 0.
     *   frequency_penalty   0 → off. logit -= count * frequency_penalty,
     *   presence_penalty    0 → off.        - (count > 0) * presence_penalty,
     *                       count = occurrences in the same window
     *                       (OpenAI's formula, llama.cpp's window).
     *   dry_multiplier      0 → DRY off. A token that would extend a
     *                       sequence already in the window beyond
     *                       dry_allowed_length tokens gets
     *                       logit -= dry_multiplier
     *                                * dry_base^(length - dry_allowed_length).
     *   dry_base            0 → 1.75. Must be >= 1.
     *   dry_allowed_length  0 → 2 (llama.cpp's 0 is not expressible).
     *   dry_penalty_last_n  DRY's window in tokens. 0 → 64.
     *   dry_sequence_breakers, n_dry_sequence_breakers
     *                       strings a repeat may not run across. nullptr →
     *                       llama.cpp's defaults "\n", ":", "\"", "*"; a
     *                       non-null array with n == 0 → none. Matched
     *                       against the vocabulary at geist_session_create
     *                       exactly as llama.cpp does (each truncated to 40
     *                       bytes); the strings are not kept. Needs the
     *                       GGUF-embedded tokenizer — a model with only an
     *                       external tokenizer.bin gets no breakers.
     *
     * Invalid values (a non-finite one, a negative window, a
     * repeat_penalty < 0, a dry_base in (0, 1)) fail geist_session_create
     * with GEIST_E_INVALID_ARG. */
    float              repeat_penalty;
    int32_t            repeat_last_n;
    float              frequency_penalty;
    float              presence_penalty;
    float              dry_multiplier;
    float              dry_base;
    int32_t            dry_allowed_length;
    int32_t            dry_penalty_last_n;
    const char *const *dry_sequence_breakers;
    size_t             n_dry_sequence_breakers;

    /* @stability EXPERIMENTAL — layer split (#49). Read only at model load
     * (geist_model_load_with_opts and its in-memory twin), ignored by
     * geist_session_create. The first split_layers layers run on
     * split_backend; the embedding, the remaining layers and the LM head
     * run on the backend the model is loaded on. Placement is fixed at
     * load. Each layer's weights and KV cache live only on its backend,
     * and one hidden-state transfer per step and direction crosses the
     * boundary. split_layers == 0 or split_backend == nullptr: no split.
     * split_layers == the layer count puts every layer on split_backend.
     * split_layers == GEIST_SPLIT_AUTO lets the loader pick it (#78): the
     * most leading layers whose weights and KV cache (for max_seq_len, else
     * 4096 positions) fit split_backend's free memory with a reserve for its
     * scratch; 0 of them runs the model on the load backend alone.
     * The caller owns split_backend and keeps it alive while the model
     * lives. Models with per-layer embeddings, shared KV, DeltaNet layers,
     * MTP blocks, a rotated basis or AWQ scales are refused
     * (GEIST_E_UNSUPPORTED), and so are KIVI sessions and session
     * snapshots on a split model. */
    struct geist_backend *split_backend;
    size_t                split_layers;
#define GEIST_SPLIT_AUTO SIZE_MAX /* @stability EXPERIMENTAL, see split_layers */
/* @stability EXPERIMENTAL
 * split_layers == GEIST_SPLIT_PREFILL: no layer leaves the load backend,
 * which must be a CPU backend; split_backend holds a copy of every layer
 * and runs the prefill chunks of GEIST_OFFLOAD_M_MIN rows or more (default
 * 64), the session's state passing between the two (docs/OFFLOAD.md).
 * Decode steps and smaller chunks run on the load backend. */
#define GEIST_SPLIT_PREFILL (SIZE_MAX - 1)

    /* @stability EXPERIMENTAL — sessions the caller will keep at once, e.g.
     * the n of geist_session_decode_batch. Read only at model load. A
     * mixture-of-experts model on a GPU fills the device with copies of its
     * hottest experts; the budget leaves room for this many sessions'
     * buffers (KV cache at max_seq_len, scratch, recurrent and routing
     * state) instead of one, so the sessions fit next to the experts.
     * 0 = 1. Other models ignore it.
     * Every declared session costs hot experts (each one goes to the CPU
     * for every token of every session), so declare only the sessions
     * actually used at once; 4-5 is usually a good value. Qwen3-30B-A3B
     * loses more per declared session than Qwen3.6-35B-A3B: bigger experts
     * and 48 layers of KV cache (RTX 2080 Ti, docs/OFFLOAD.md, #317). */
    size_t batch_sessions;

    /* @stability EXPERIMENTAL — the m_max the batch's further sessions
     * (all but one of batch_sessions) will be created with. Read only at
     * model load; the expert budget sizes their buffers for it. A session
     * created with a small m_max (e.g. 8, the most rows of a batched decode
     * step) skips the large prefill scratch: on an RTX 2080 Ti a
     * Qwen3.6-35B-A3B session takes 185 MiB at m_max 8 against 297 MiB at
     * the MoE default of 512, so more hot experts fit next to the batch. It
     * still prefills, in chunks of m_max rows (slower: docs/OFFLOAD.md).
     * Recommended: 64 in general (most of the decode gain, prefill at half
     * speed); 8 when the members start from a snapshot of a full-size
     * session and rarely prefill themselves (e.g. #26's shared prefix).
     * 0 = the model's default m_max. */
    size_t batch_m_max;
};

/* @stability STABLE since 0.1.0
 * `be` must be the backend `m` was loaded on (pointer identity); any
 * other backend fails with GEIST_E_INVALID_ARG. */
enum geist_status geist_session_create(struct geist_model              *m,
                                       struct geist_backend            *be,
                                       const struct geist_session_opts *opts,
                                       struct geist_session           **out);

void        geist_session_destroy(struct geist_session *s);
const char *geist_session_errmsg(const struct geist_session *s);

/* @stability STABLE since 0.1.0
 * Reset KV / logits state for a new conversation, keep weights and the
 * session's sampler config. */
enum geist_status geist_session_reset(struct geist_session *s);

/* @stability STABLE since 0.1.0
 * Tokenize `prompt` and prefill it into the session. The generation loop
 * then calls geist_session_decode_step until it emits the model's EOS
 * token (get its id from geist_model_eos_token in <geist_util.h>).
 *
 * When the model expects BOS (geist_model_add_bos), the prefilled sequence
 * starts with exactly one: set_prompt prepends it unless the prompt's own
 * tokens already begin with it, as a chat template rendered with its BOS
 * text ("<bos>", "<s>") does. The same for a GGUF tokenizer and a
 * tokenizer.bin (#263). */
enum geist_status geist_session_set_prompt(struct geist_session *s, const char *prompt);

/* @stability STABLE since 0.1.0
 * Decode one token autoregressively. Returns GEIST_OK and writes the
 * token id to *out_token. EOS is signalled by token-id, not status —
 * compare against geist_model_eos_token (<geist_util.h>) to stop. */
enum geist_status geist_session_decode_step(struct geist_session *s, geist_token_t *out_token);

/* @stability STABLE since 0.1.0
 * Translate a token id back to its surface form. Returns nullptr for
 * unknown / control tokens. The pointer is stable for the session's
 * lifetime. */
const char *geist_session_token_to_str(struct geist_session *s, geist_token_t t);

#ifdef __cplusplus
} /* extern "C" */
#endif
