/*
 * src/archs/transformer/arch_family.h — per-family populator dispatch.
 *
 * Layer: ARCHITECTURE (internal).
 *
 * A `struct transformer_family` is the small sub-vtable that turns a
 * GGUF metadata blob into a populated `struct transformer_arch_state`
 * + matching `struct geist_arch_config`. One entry per architecture
 * family the engine supports.
 *
 * Selection happens at state_create from the `general.architecture`
 * metadata string. Unknown or missing arch fails closed — no family,
 * no load. The engine gate (arch_registry lookup in model.c) rejects
 * such GGUFs before state_create; the nullptr return here is the
 * belt-and-suspenders for callers that bypass the engine.
 *
 * Families differ in:
 *   - which meta keys carry the geometry (`gemma4.*` vs `llama.*` ...)
 *   - the feature flags in geist_arch_config (PLE, logit softcap, KV
 *     sharing, SubLN, DeltaNet, ...); the forward pass reads those flags
 *     to skip family-specific stages.
 */
#ifndef GEIST_INTERNAL_ARCH_TRANSFORMER_FAMILY_H
#define GEIST_INTERNAL_ARCH_TRANSFORMER_FAMILY_H

#ifndef GEIST_INTERNAL_ARCH_LAYER
#error "transformer/arch_family.h is internal to the architecture layer."
#endif

#include "arch_state.h"
#include "family_list.h"
#include "prefill_tuning.h"
#include "gguf_reader.h"

struct transformer_layer_forward_ctx;

enum transformer_decode_batch : uint8_t {
    TRANSFORMER_DECODE_BATCH_NO,
    TRANSFORMER_DECODE_BATCH_YES,
    TRANSFORMER_DECODE_BATCH_GATED_ATTN,
};
static_assert(sizeof(enum transformer_decode_batch) == sizeof(uint8_t));

struct transformer_family {
    /* Lowercase identifier matching the `general.architecture` GGUF
     * value (e.g. "gemma4", "llama"). */
    const char *name;

    /* Populator: read the family-specific metadata keys and write
     * the runtime fields on `st` (n_layers, d_model, n_q_heads, ...)
     * + the family-specific bits of `st->config` (rms_eps,
     * logit_softcap, has_ple, kv_*_src, ...). Called on a NEUTRAL config
     * (every feature off), so the populator declares only what the family
     * has. */
    void (*populate)(struct gguf_ctx *gguf, struct transformer_arch_state *st);

    /* Per-layer geometry filler. Called AFTER state_create
     * has heap-allocated st->layers to the right count. Fills the
     * geometry fields of every layer slot — `is_full`,
     * `is_kv_shared`, `head_dim`, `q_out`, `kv_out`, `intermediate`,
     * `sliding_window`, `rope_theta`, `n_rotated_dims`, `layer_idx`.
     *
     * load_one_layer reads these pre-filled fields, so the layer pattern
     * (Gemma's sliding/full mix + KV sharing vs Llama's uniform full-attn)
     * is a family concern, not the loader's.
     *
     * Returns false when the geometry is NOT derivable (metadata keys
     * missing for a non-default layer count, inconsistent pattern
     * length, ...) — state_create then fails with a message naming
     * the geometry instead of a downstream weight-wiring error (#258). */
    bool (*populate_layers)(struct transformer_arch_state *st);

    /* ---- Family unit hooks (#37).
     *
     * wire_layer (optional): load the family's own per-layer tensors, before
     *   the generic set (load_one_layer). A tensor every family has but this
     *   one names or shapes its own way (qwen35's q_proj and pre-FFN norm)
     *   is loaded here too: the generic set skips a slot already filled.
     * session_alloc / session_free (optional): the session state only this
     *   family has, allocated after the generic state (KV caches, scratch
     *   pool, arena). session_alloc stops at its first failure and leaves
     *   what it got in the session; session_free then releases it, and takes
     *   every slot as possibly null (it also runs for a session refused
     *   before session_alloc).
     * attention_block, ffn_block (required): the layer, composed of the
     *   shared blocks in forward/blocks.h. ffn_block owns the layer tail
     *   (PLE, layer scale) where the family has one. They read no family
     *   flag; whatever the family cannot run is refused at load. DeltaNet
     *   layers are dispatched to the DeltaNet block instead of
     *   attention_block. TRANSFORMER_FAMILY (below) requires them, and
     *   populate and populate_layers, at compile time. */
    /* ---- Family capabilities shared code asks about (#37). Zero = no.
     *
     * rotation: prism.hadamard rotated checkpoints are wired for this
     *   family (rotation.c refuses them otherwise).
     * prefill_delta: a larger prefill chunk from a model size on
     *   (prefill_tuning.h).
     * towers: the bundled audio/vision towers' soft tokens fit this family's
     *   residual stream (geist_arch_ops_decoder.supports_towers).
     * fused_residual_norms: the blocks take the plan's fuse_attn_add_norm
     *   and fuse_tail_norm (#17): the attention block's residual step also
     *   writes the FFN's pre-norm, the FFN (or PLE) tail the next layer's
     *   attention pre-norm, and both blocks then skip that norm. */
    bool                             rotation;
    struct transformer_prefill_delta prefill_delta;
    bool                             towers;
    bool                             fused_residual_norms;
    /* A GPU that "auto" picked does not take the model whole: its decode
     * step there is slower than the CPU's (host stages between the
     * kernels). The model loads on the CPU backend with that GPU as its
     * prefill twins (GEIST_SPLIT_PREFILL). A named backend runs it as
     * asked. */
    bool decode_on_cpu;
    /* The KV cache a session gets when it leaves kv_mode on AUTO and sets
     * no GEIST_KV_* override; GEIST_KV_AUTO = the backend's preference.
     * An F16 request falls back to FP32 on a backend without an F16 cache,
     * never to a quantized one (#48: an MoE amplifies KV quantization
     * error ~16x over a dense model). */
    enum geist_kv_mode kv_auto;
    /* The KV cache a GEIST_KV_INT4 request gets instead, where INT4 misses
     * the quality bar on this family (#53; test_kv_quality_int states the
     * bar); GEIST_KV_AUTO = INT4 is fine. */
    enum geist_kv_mode kv_int4_instead;
    /* The speculative i8-sketch output head (forward/spec_head.c) is on by
     * default for greedy decode. It can emit a token that is not the full
     * head's argmax (#384), so only families where it pays for that are on:
     * BitNet, whose tied F16 head is ~50 % of a decode step's bytes.
     * GEIST_SPEC_HEAD=0/1 overrides it either way. */
    bool spec_head_default;
    /* Batched decode (transformer_decode_batch_max, forward/step.c, #26,
     * #245): the families whose layers the multi-row decode step has been
     * proven on. GATED_ATTN: only for a checkpoint with the gated attention
     * output (Qwen3.5's has_attn_output_gate). */
    enum transformer_decode_batch decode_batch;

    enum geist_status (*wire_layer)(struct transformer_arch_state    *st,
                                    struct gguf_ctx                  *gguf,
                                    struct transformer_layer_weights *L);
    enum geist_status (*session_alloc)(struct transformer_arch_session *sess);
    void (*session_free)(struct transformer_arch_session *sess);
    enum geist_status (*attention_block)(struct transformer_layer_forward_ctx *ctx);
    enum geist_status (*ffn_block)(struct transformer_layer_forward_ctx *ctx);
    /* Optional: a DeltaNet layer's token mixer in place of the shared
     * DeltaNet block (qwen4exp wraps it in its hyper-connections). */
    enum geist_status (*deltanet_block)(struct transformer_layer_forward_ctx *ctx);
};

/* The family tables and their names, one per line of family_list.h. A
 * table is declared whether or not the build selected its unit; only a
 * selected unit's table is defined, and only REGISTRY (arch_family.c)
 * refers to one by name. Shared code asks a capability instead. */
#define TRANSFORMER_FAMILY_DECLARE_(unit, UNIT, sym, gguf_name)             \
    extern const char                      transformer_family_name_##sym[]; \
    extern const struct transformer_family transformer_family_##sym;
GEIST_FAMILY_LIST(TRANSFORMER_FAMILY_DECLARE_)
#undef TRANSFORMER_FAMILY_DECLARE_

/* Mixtral: llama's table under the same name, chosen by
 * transformer_family_select when the file has experts. Not a registry
 * entry of its own. */
extern const struct transformer_family transformer_family_llama_moe;

/* ---- Defining a family table (#345) --------------------------------------
 *
 * Every unit defines its tables with this, never with a bare initializer:
 *
 *   TRANSFORMER_FAMILY(qwen3, populate_qwen3, populate_layers_qwen3,
 *                      qwen3_attention_block, blk_ffn_swiglu,
 *                      .wire_layer = qwen3_wire_layer,
 *                      .fused_residual_norms = true);
 *
 * The four hooks after the symbol are required, so a table without one does
 * not compile: a missing argument is a preprocessor error, and each is
 * taken by address, which a function has and nullptr (or 0) has not. The
 * name is family_list.h's, so a symbol without a line there is an
 * undeclared identifier. Everything after the hooks is an optional member
 * by designator (wire_layer, session_alloc, session_free and the
 * capabilities); setting a required one there again is an override that
 * -Woverride-init / -Winitializer-overrides reject under -Werror.
 *
 * TRANSFORMER_FAMILY_AS(sym, listed, ...) defines a variant table under the
 * name of another line (llama_moe under "llama"). */
#define TRANSFORMER_FAMILY_AS(                                                       \
        sym, listed, populate_, populate_layers_, attention_block_, ffn_block_, ...) \
    const struct transformer_family transformer_family_##sym = {                     \
            .name            = transformer_family_name_##listed,                     \
            .populate        = &(populate_),                                         \
            .populate_layers = &(populate_layers_),                                  \
            .attention_block = &(attention_block_),                                  \
            .ffn_block       = &(ffn_block_),                                        \
            __VA_ARGS__}
#define TRANSFORMER_FAMILY(sym, ...) TRANSFORMER_FAMILY_AS(sym, sym, __VA_ARGS__)

/* arch_family.c — the BitNet embedding variant's metadata (per-projection
 * input norms, pooling), read by the qwen3 and gemma3 populators. */
void populate_bitnet_embedding_meta(struct gguf_ctx               *gguf,
                                    const char                    *arch,
                                    struct transformer_arch_state *st);

/* arch_family.c — metadata and geometry every family reads the same way.
 *
 * family_meta_u32 / _f32: "<arch>.<key>", else "<alt>.<key>" when alt is
 *   set (BitNet's two key spellings). Return false and leave *out alone
 *   when neither is present.
 * family_populate_common: block_count, embedding_length,
 *   attention.head_count, attention.head_count_kv and
 *   attention.layer_norm_rms_epsilon, each left alone when absent.
 * family_vocab_size: vocab_size, else the tokenizer.ggml.tokens count (many
 *   converters write no vocab_size), else 0, which state_create refuses.
 * family_uniform_layer: layer `i` of a uniform stack: full softmax
 *   attention, no KV sharing, no window, RoPE over the first n_rotated
 *   dims of head_dim at rope_theta. family_uniform_layers applies it to
 *   every layer with n_rotated = head_dim. */
bool family_meta_u32(
        struct gguf_ctx *g, const char *arch, const char *alt, const char *key, uint32_t *out);
bool family_meta_f32(
        struct gguf_ctx *g, const char *arch, const char *alt, const char *key, float *out);
void   family_populate_common(struct gguf_ctx               *g,
                              const char                    *arch,
                              const char                    *alt,
                              struct transformer_arch_state *st);
size_t family_vocab_size(struct gguf_ctx *g, const char *arch, const char *alt);
void   family_uniform_layer(const struct transformer_arch_state *st,
                            size_t                               i,
                            size_t                               head_dim,
                            size_t                               intermediate,
                            float                                rope_theta,
                            int                                  n_rotated,
                            struct transformer_layer_weights    *L);
void   family_uniform_layers(struct transformer_arch_state *st,
                             size_t                         head_dim,
                             size_t                         intermediate,
                             float                          rope_theta);

/* attention.key_length, else d_model / n_q_heads as a last resort (#258:
 * the quotient is wrong exactly where the key matters), else 0. */
uint32_t family_head_dim(const struct transformer_arch_state *st, const char *arch);

/* MoE metadata: expert_count, expert_used_count, expert_weights_norm
 * (absent: true, Qwen3-MoE's norm_topk_prob); family_moe_ok: at least one
 * expert to pick, no more picks than experts, every slot within
 * GEIST_MOE_MAX_EXPERTS. */
void family_populate_moe(struct gguf_ctx *g, const char *arch, struct transformer_arch_state *st);
bool family_moe_ok(const struct geist_arch_config *c);

/* <arch>.rope.scaling.type = "yarn": the YaRN fields of st->config
 * (arch_config.h) from rope.scaling.{factor, original_context_length,
 * yarn_beta_fast, yarn_beta_slow, attn_factor}, as llama.cpp's context
 * derives them. True when there is no YaRN or it was read; false for YaRN
 * metadata this cannot follow (no factor > 1, no original context, a
 * yarn_log_multiplier), which the family refuses. */
[[nodiscard]] bool
family_populate_yarn(struct gguf_ctx *g, const char *arch, struct transformer_arch_state *st);

/* Select a family by `general.architecture` string. Returns the
 * matching family entry, or nullptr when the key is absent or no
 * entry matches (fail closed — caller aborts the load). */
const struct transformer_family *transformer_family_select(struct gguf_ctx *gguf);

#endif /* GEIST_INTERNAL_ARCH_TRANSFORMER_FAMILY_H */
