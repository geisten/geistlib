/*
 * src/archs/transformer/arch_state.h — transformer model state (weights in
 * backend-owned buffers) and per-session state (KV cache, scratch, sampler).
 *
 * Layer: ARCHITECTURE.
 *
 * Field comments quote Gemma 4 E2B dimensions as examples:
 *   - 35 layers, hidden 1536, vocab 262144, n_q_heads 8, n_kv_heads 1.
 *   - Alternating sliding (256 head_dim, window 512) / full (512 head_dim,
 *     unbounded) attention in a 4+1 pattern.
 *   - Per-Layer Embeddings (PLE): every layer adds a gated contribution
 *     from a per-token 256-dim vector projected from a Q-quantized table.
 *   - KV-cache sharing: layers 15..34 reuse the K/V from layers 13/14
 *     (sliding) and 14 (full) — they hold no own K/V projections.
 *   - Per-layer output scalar (layer_output_scale) and softcap on logits.
 */
#ifndef GEIST_INTERNAL_ARCH_TRANSFORMER_STATE_V2_H
#define GEIST_INTERNAL_ARCH_TRANSFORMER_STATE_V2_H

#ifndef GEIST_INTERNAL_ARCH_LAYER
#error "transformer/arch_state.h is internal to the architecture layer."
#endif

#define GEIST_INTERNAL_ENGINE_LAYER

#include <geist.h>
#include <geist_types.h>
#include <geist_weight.h>

#include "arch_config.h"
#include "forward/ple_ngram.h"
#include "arena.h"
#include "exec_plan.h"
#include "sampler.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>

struct gguf_tensor_t;
#include <stdint.h>

/* Largest attention head_dim the forward pass supports. The attention
 * kernels hold one head in stack arrays of this size (forward/attention.c)
 * and the scratch plan sizes Q/K/V rows for it. head_dim comes from GGUF
 * metadata — untrusted — so transformer_state_create_from_gguf rejects a
 * model whose layers ask for more, before anything is sized from it. */
constexpr size_t TRANSFORMER_HEAD_DIM_MAX = 512;

/* The widest head a layer may have: absorbed multi-head latent attention
 * (#375) attends with one KV head of kv_lora_rank + rope = 576 dims
 * (DeepSeek-V2/V3, Kimi K2). Past TRANSFORMER_HEAD_DIM_MAX only the F32
 * and F16 caches hold it, whose CPU attention takes any head_dim (the
 * shared F16 reference up to 1024), so a session of such a model gets one
 * of them whatever KV mode it asks for (transformer_kv_layout_resolve):
 * the quantized caches' per-head stack arrays stop at 512. */
constexpr size_t TRANSFORMER_HEAD_DIM_MAX_WIDE = 576;

/* ---- Per-layer weight bundle ------------------------------------------- */

/* Per-layer token mixer. The layer loop dispatches on this before any
 * attention code runs, so attention paths stay mixer-agnostic. */
enum transformer_mixer_kind : uint32_t {
    GEIST_MIXER_ATTN = 0, /* softmax attention (KV cache) */
    GEIST_MIXER_DELTANET, /* gated DeltaNet (recurrent conv+delta state) */
};
static_assert(sizeof(enum transformer_mixer_kind) == sizeof(uint32_t));

/* Every weight tensor of one transformer layer. Projections keep their
 * native dtype/layout (F32 DENSE or BLOCK_QUANTIZED). KV-shared layers
 * leave k_proj / v_proj / k_norm null and reuse the source layer's K/V. */
struct transformer_layer_weights {
    /* ---- Geometry derived from layer_idx (set by loader). ------------- */
    int                         layer_idx;
    enum transformer_mixer_kind mixer;          /* 0 = attention (all pre-qwen35 families) */
    bool                        is_full;        /* full-attn (vs sliding-window) */
    bool                        is_kv_shared;   /* layers 15..34: no own K/V projections */
    size_t                      head_dim;       /* 512 if is_full else 256 */
    size_t                      q_out;          /* N_Q_HEADS * head_dim */
    size_t                      kv_out;         /* N_KV_HEADS * head_dim */
    size_t                      intermediate;   /* FFN inner dim — 12288 if kv_shared else 6144 */
    size_t                      sliding_window; /* 0 (unbounded) for full; 512 for sliding */
    /* Chunked attention (Llama 4, #244): q at position p sees the keys of
     * its own chunk, [p - p % attn_chunk, p]; 0 = none. */
    size_t attn_chunk;
    float  rope_theta;     /* 1000000.0 for full; 10000.0 for sliding */
    int    n_rotated_dims; /* 128 for full; head_dim for sliding */
    float  layer_scalar;   /* per-layer output scale (scalar tensor) */

    /* ---- Norm weights (always F32 DENSE). ----------------------------- */
    struct geist_tensor attn_norm;           /* [HIDDEN] */
    struct geist_tensor q_norm;              /* [head_dim] */
    struct geist_tensor k_norm;              /* [head_dim] — unused if kv_shared */
    struct geist_tensor post_attn_norm;      /* [HIDDEN] */
    struct geist_tensor ffn_norm;            /* [HIDDEN] */
    struct geist_tensor post_ffw_norm;       /* [HIDDEN] */
    struct geist_tensor post_per_layer_norm; /* [HIDDEN] */
    /* SubLN (BitNet b1.58): RMSNorm before o_proj input ([q_out]) and
     * before down_proj input ([intermediate]). buffer == nullptr when
     * the family doesn't use SubLN (Gemma / Llama); the forward path
     * skips the rmsnorm call in that case. */
    struct geist_tensor attn_sub_norm; /* [q_out] — SubLN before o_proj */
    struct geist_tensor ffn_sub_norm;  /* [intermediate] — SubLN before down_proj */
    /* Per-projection input norms (BitNet embedding models):
     * an RMSNorm on the input of q/k/v/gate/up, all [d_model]. The other
     * two of the seven — before o_proj and before down_proj — reuse
     * attn_sub_norm / ffn_sub_norm above, which sit at exactly those
     * positions. buffer == nullptr when the family has none; gated by
     * config.has_projection_input_norms. */
    struct geist_tensor q_norm_in;    /* [d_model] — before q_proj */
    struct geist_tensor k_norm_in;    /* [d_model] — before k_proj */
    struct geist_tensor v_norm_in;    /* [d_model] — before v_proj */
    struct geist_tensor gate_norm_in; /* [d_model] — before gate_proj */
    struct geist_tensor up_norm_in;   /* [d_model] — before up_proj */
    /* config.norm_layernorm (#523): the biases of attn_norm and ffn_norm,
     * which are then LayerNorms; buffer == nullptr otherwise. */
    struct geist_tensor attn_norm_b; /* [HIDDEN] */
    struct geist_tensor ffn_norm_b;  /* [HIDDEN] */

    /* ---- Projection weights (Q-format or F32, BLOCK_QUANTIZED/DENSE). - */
    struct geist_tensor q_proj;         /* [q_out, HIDDEN] */
    struct geist_tensor k_proj;         /* [kv_out, HIDDEN] — null/unused if kv_shared */
    struct geist_tensor v_proj;         /* [kv_out, HIDDEN] — null/unused if kv_shared */
    struct geist_tensor o_proj;         /* [HIDDEN, q_out] */
    struct geist_tensor gate_proj;      /* [intermediate, HIDDEN] */
    struct geist_tensor up_proj;        /* [intermediate, HIDDEN] */
    struct geist_tensor down_proj;      /* [HIDDEN, intermediate] */
    struct geist_tensor per_layer_gate; /* [HIDDEN_PER_LAYER, HIDDEN] */
    struct geist_tensor per_layer_proj; /* [HIDDEN, HIDDEN_PER_LAYER] */
    /* Projection biases (GPT-OSS, #243), F32 DENSE; buffer == nullptr
     * where the layer has none. They are added to the projection's rows. */
    struct geist_tensor q_bias; /* [q_out] */
    struct geist_tensor k_bias; /* [kv_out] */
    struct geist_tensor v_bias; /* [kv_out] */
    struct geist_tensor o_bias; /* [HIDDEN] */
    /* Attention sinks (GPT-OSS, #243), host [N_Q_HEADS] or nullptr: a
     * per-head logit that joins every query's softmax with a zero value
     * row. Host memory: the sink attention runs on the host. */
    float              *attn_sinks;
    struct geist_tensor attn_sinks_t; /* the same, F32 DENSE on the backend */
    /* Multi-head latent attention (config.mla_kv_rank > 0, #242). */
    struct geist_tensor mla_q_a;         /* [mla_q_rank, HIDDEN], when mla_q_rank > 0 */
    struct geist_tensor mla_q_a_norm;    /* [mla_q_rank] */
    struct geist_tensor mla_kv_a;        /* [mla_rope + mla_kv_rank, HIDDEN] */
    float              *mla_kv_a_norm;   /* [mla_kv_rank], host: the latent is normalised there */
    struct geist_tensor mla_kv_a_norm_t; /* the same on a GPU, which normalises it (#376) */
    struct geist_tensor mla_kv_b;        /* [N_Q_HEADS * (nope + mla_v_dim), mla_kv_rank] */
    struct geist_weight mla_q_a_w, mla_kv_a_w, mla_kv_b_w;
    /* Absorbed MLA (config.mla_absorbed, #375): the file's attn_k_b and
     * attn_v_b, one slice per head (mla_n_heads of them, all set or all
     * null): k_b[h] [mla_kv_rank, nope] takes a head's q_nope into the
     * latent, v_b[h] [mla_v_dim, mla_kv_rank] its attention output out. */
    struct geist_tensor *mla_k_b, *mla_v_b;
    struct geist_weight *mla_k_b_w, *mla_v_b_w;
    size_t               mla_n_heads;

    /* ---- qwen4exp (config.hc > 0; zero otherwise). Two hyper-connection
     * mixers per layer, [0] before the token mixer, [1] before the FFN:
     * hc_norm [hc * HIDDEN] f32 (a gamma per stream), hc_down
     * [hc_rank, hc * HIDDEN], hc_inject [hc, hc * HIDDEN], hc_up
     * [hc * HIDDEN, hc_rank]. The n-gram layer's stage: ple_key
     * [hc * HIDDEN, ngram width], ple_value [HIDDEN, ngram width], three
     * grouped norms [hc * HIDDEN] f32, ple_conv [hc * HIDDEN, kernel] f32. */
    struct geist_tensor hc_norm[2], hc_down[2], hc_inject[2], hc_up[2];
    struct geist_weight hc_down_w[2], hc_inject_w[2], hc_up_w[2];
    struct geist_tensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv;
    struct geist_weight ple_key_w, ple_value_w;

    /* ---- Pre-resolved kernels, one per projection. ---------------------- *
     * Filled at load time by the backend's resolve_weight; the forward
     * path calls them directly (no vtable, no dtype switch). A null
     * linear_m1 / linear_mN makes that linear GEIST_E_UNSUPPORTED. */
    struct geist_weight q_proj_w;
    struct geist_weight k_proj_w;
    struct geist_weight v_proj_w;
    struct geist_weight o_proj_w;
    struct geist_weight gate_proj_w;
    struct geist_weight up_proj_w;
    struct geist_weight down_proj_w;
    struct geist_weight per_layer_gate_w;
    struct geist_weight per_layer_proj_w;

    /* ---- AWQ inverse scales (host arrays; nullptr if no AWQ). --------- *
     * Applied per-token to attn_out (before o_proj) and to post-GeGLU
     * gate (before down_proj). attn_norm/ffn_norm gammas are pre-divided
     * at load time so no runtime AWQ work is needed for those. */
    float *o_awq_inv_scale;    /* [q_out] or nullptr */
    float *down_awq_inv_scale; /* [intermediate] or nullptr */

    /* ---- Gated-DeltaNet weights (mixer == GEIST_MIXER_DELTANET only;
     * all-zero otherwise). Dims from config.dn_*. ------------------------ */
    struct geist_tensor dn_qkv;     /* [conv_dim, d_model]  in_proj_qkv */
    struct geist_tensor dn_z;       /* [value_dim, d_model] in_proj_z (output gate) */
    struct geist_tensor dn_conv;    /* [conv_dim, kernel]   depthwise conv1d */
    struct geist_tensor dn_beta;    /* [n_v_heads, d_model] in_proj_b */
    struct geist_tensor dn_alpha;   /* [n_v_heads, d_model] in_proj_a */
    struct geist_tensor dn_a;       /* [n_v_heads] f32 — GGUF ssm_a = -exp(A_log) */
    struct geist_tensor dn_dt_bias; /* [n_v_heads] f32 — ssm_dt.bias */
    struct geist_tensor dn_norm;    /* [head_v] gated RMSNorm weight (1-centered) */
    struct geist_tensor dn_out;     /* [d_model, value_dim] out_proj */
    struct geist_weight dn_qkv_w, dn_z_w, dn_beta_w, dn_alpha_w, dn_out_w;

    /* ---- Mixture of experts (config.moe_n_experts > 0; zero otherwise).
     * moe_router [moe_n_experts, HIDDEN]. The experts are heap arrays of
     * moe_n_experts entries per projection, views into the GGUF's 3-D
     * ffn_{gate,up,down}_exps tensors (one buffer each, in bufs[]):
     * gate/up [intermediate, HIDDEN], down [HIDDEN, intermediate]. */
    size_t moe_n_experts;  /* entries in each expert array (routed + shared) */
    float *moe_shexp_gate; /* [HIDDEN], host: the shared expert's gate */
    /* Biases, host, nullptr where the layer has none (GPT-OSS, #243): the
     * router's [moe_n_experts] (added to its logits) and the routed
     * experts' [moe_n_experts, intermediate] after gate and up and
     * [moe_n_experts, HIDDEN] after down. */
    float *moe_router_b, *moe_gate_b, *moe_up_b, *moe_down_b;
    /* DeepSeek-V3's selection bias (exp_probs_b) [moe_n_experts], host, or
     * nullptr (#242). */
    float               *moe_sel_b;
    struct geist_tensor  moe_router;
    struct geist_weight  moe_router_w;
    struct geist_tensor *moe_gate, *moe_up, *moe_down;
    struct geist_weight *moe_gate_w, *moe_up_w, *moe_down_w;

    /* ---- Owning buffer handles, freed by destroy. NULL slots are "not
     * allocated". A BitNet-embedding block loads 20 tensors (7 projections,
     * 13 norms); overflowing this list is a hard load failure. */
    struct geist_buffer *bufs[40]; /* qwen4exp layer 1: ~27, ~32 with F32 widening */
    size_t               n_bufs;
    /* Host memory of tensors that load repacked (PTQ1_0 experts as PQ2_0,
     * load_slices): what their bufs[] entries alias, freed after them. */
    void  *repacked[3];
    size_t n_repacked;
};

/* One Qwen3.5 multi-token-prediction block. GGUF appends these blocks
 * after the autoregressive stack and gives them the regular attention/FFN
 * tensors plus four nextn-specific tensors. They stay separate from
 * `layers`: normal decoding must never traverse an MTP block. */
struct transformer_mtp_layer_weights {
    struct transformer_layer_weights block;

    struct geist_tensor eh_proj;          /* [HIDDEN, 2 * HIDDEN] */
    struct geist_tensor enorm;            /* [HIDDEN] */
    struct geist_tensor hnorm;            /* [HIDDEN] */
    struct geist_tensor shared_head_norm; /* [HIDDEN] */
    struct geist_weight eh_proj_w;
};

/* DeltaNet row-state slots of a verify (dn_row_*_buf): verify rows - 1, so
 * a k_max of 7. */
constexpr unsigned TRANSFORMER_DN_ROW_SLOTS = 7u;
/* Checkpoints geist_session_checkpoint keeps (ckpt_lens). */
constexpr unsigned TRANSFORMER_CKPT_SLOTS = 8u;

/* ---- Per-session mutable state ----------------------------------------- *
 *
 * All mutable state for ONE inference stream; the model
 * (transformer_arch_state) stays immutable, so a model can serve several
 * sessions.
 *
 *   KV cache       : per-session inference state (kv_len, the buffers,
 *                    drain counters).
 *   scratch pool   : per-session reserved memory backing the long-
 *                    lived scratch buffers.
 *   scratch arena  : per-session frame-arena for hot-path transients.
 *   sampler        : per-session RNG + workspace, temperature, top-k,
 *                    top-p.
 *   pending logits : the prediction the next decode_step returns, and
 *                    whether the forward that appends the token the
 *                    last one returned is still owed (advance_deferred).
 */
struct transformer_arch_session {
    /* Owning model. Set once at session creation, never changed. Internal
     * forward code takes a session handle and reaches weights/config
     * through this pointer — there is no ambient "active session" on the
     * model, so sessions on one model may run concurrently (one thread
     * per session; see the contract in geist_arch.h). */
    struct transformer_arch_state *model;

    /* ---- KV-cache state. Layers 0..14 own buffers; 15..34 alias them
     * via GEMMA4_KV_*_SRC. One of three representations is active:
     *   FP32 (default on Apple): k_cache[] / v_cache[].
     *   INT8 (GEIST_KV_INT8=1; default non-Apple): k_cache_q8[] /
     *        v_cache_q8[] + per-(token, kv_head) scales.
     *   KIVI (GEIST_KV_KIVI=1): 2-bit channel-grouped K + 2-bit per-
     *        token V + R-token FP32 residual ring (k_residual /
     *        v_residual); kivi_residual_count + kivi_drained_count
     *        shared across layers (lock-step drain). */
    bool kv_int8_enabled;
    bool kv_kivi_enabled;
    /* FWHT-rotate Q/K/V before the INT8 / INT4 quantization to spread
     * activation outliers (#61; default-on since #53). Honored only on the
     * INT8 storage path and only when head_dim is a power of two. Env:
     * GEIST_KV_ROT=0 opts out. */
    bool kv_rot_enabled;
    /* Experiment (issue #61): quantize the INT8 K/V cache on an N-bit grid
     * (scale = amax / (2^(N-1)-1)) — quality-only simulation of a symmetric
     * low-bit cache that reuses the INT8 storage + kernel (no packing, no
     * memory win yet). Measures whether rotation rescues low-bit quality.
     * 0 = native 8-bit; 2..7 forces the INT8 storage path on. Env:
     * GEIST_KV_QBITS=N. */
    int kv_sim_qbits;
    /* INT4 KV cache (issues #61, #53). Rides the INT8 storage path
     * (kv_int8_enabled is also set for buffer alloc + ctx wiring): K is
     * INT8 as there, the V data buffers are allocated half-size and hold
     * two 4-bit values per byte; append packs V, attention unpacks it. 3/4
     * of the INT8 KV footprint. Env: GEIST_KV_INT4=1. */
    bool kv_int4_packed_enabled;
    /* F16 KV cache: k_cache[]/v_cache[] hold half floats (2 bytes/elem);
     * appends convert through the backend's kv_append_f16 slot and
     * attention reads F16 views. Only set when that slot is non-null. */
    bool kv_f16_enabled;
    /* Per-layer KV slot arrays, heap-allocated at session_alloc, sized to
     * state->n_layers. Exactly one of the
     * three representations (FP32 / INT8 / KIVI) holds non-null slots
     * per non-KV-shared layer per the kv_*_enabled flags. */
    struct geist_buffer **k_cache;
    struct geist_buffer **v_cache;
    struct geist_buffer **k_cache_q8;
    struct geist_buffer **v_cache_q8;
    struct geist_buffer **k_cache_scale;
    struct geist_buffer **v_cache_scale;
    struct geist_buffer **k_kivi_q;
    struct geist_buffer **v_kivi_q;
    struct geist_buffer **k_kivi_scales;
    struct geist_buffer **k_kivi_zeros;
    struct geist_buffer **v_kivi_scales;
    struct geist_buffer **v_kivi_zeros;
    struct geist_buffer **k_residual;
    struct geist_buffer **v_residual;
    /* On a backend with caps.kv_q8_block (INT8/INT4) or caps.kv_dense_block
     * (FP32/F16): the buffer that holds the layer's K and V data, the k/v
     * cache slots being aliased slices of it (see alloc_kv_block); nullptr
     * otherwise. */
    struct geist_buffer **kv_data;
    size_t                kivi_residual_count;
    size_t                kivi_drained_count;
    size_t                kv_len;        /* valid prefix across all caches */
    size_t                prefix_length; /* pinned prefix; reset truncates here */
    size_t                m_max;         /* prefill chunk size for this session */
    size_t                max_seq_len;   /* KV-cache capacity in rows — the
                                          * session cap (≤ the state's); the KV
                                          * caches are sized from it and forward
                                          * paths reject writes past it */
    /* A pinned prefix's rows in the KIVI residual ring (prefix_length mod
     * R of them), copied at pin time for reset to write back: the drains
     * of later turns move other rows over them. Host memory, per layer
     * with a ring its K rows then its V rows; kivi_pin_rows is 0 without
     * a copy. */
    float *kivi_pin_tail;
    size_t kivi_pin_rows;

    /* The layer whose attention input the previous layer's tail already
     * normalised into scratch_normed (#17), with the h buffer, position
     * and row count it was computed for; 0 = none (layer 0 has no
     * predecessor). transformer_forward_one_layer takes it and clears it,
     * so only the very next layer call can use it. */
    size_t               prenorm_layer;
    size_t               prenorm_pos;
    size_t               prenorm_seq;
    struct geist_buffer *prenorm_h;

    /* ---- Scratch buffers (per-forward-pass workspace), slices of the
     * scratch pool. */
    struct geist_buffer *scratch_normed;
    /* Holds one projection's own normalised input when
     * config.has_projection_input_norms is set: scratch_normed stays the
     * shared attn_norm/ffn_norm output, and each of q/k/v/gate/up is
     * normalised from it into here immediately before its matmul. One
     * buffer suffices because each is consumed before the next is
     * written. [m_max, d_model]. */
    struct geist_buffer *scratch_proj_in;
    struct geist_buffer *scratch_q;
    struct geist_buffer *scratch_k;
    struct geist_buffer *scratch_v;
    struct geist_buffer *scratch_attn;
    struct geist_buffer *scratch_o;
    struct geist_buffer *scratch_post_attn;
    struct geist_buffer *scratch_h_post_attn;
    struct geist_buffer *scratch_pre_ff;
    struct geist_buffer *scratch_gate;
    struct geist_buffer *scratch_up;
    struct geist_buffer *scratch_ffn_out;
    struct geist_buffer *scratch_post_ff;
    struct geist_buffer *scratch_h_post_ff;
    struct geist_buffer *scratch_gate_ple;
    struct geist_buffer *scratch_proj_ple;
    struct geist_buffer *scratch_ones_headdim_max;
    struct geist_buffer *scratch_ple_lookup;
    struct geist_buffer *scratch_h_a;
    struct geist_buffer *scratch_h_b;
    struct geist_buffer *scratch_per_layer_input;
    struct geist_buffer *scratch_logits;
    /* Multi-head latent attention's own rows (#242), [m_max, n] each:
     * kv_a (mla_rope + mla_kv_rank), the normalised latent (mla_kv_rank),
     * kv_b's heads (n_q_heads * (nope + mla_v_dim)) and q_a (mla_q_rank,
     * when the model has it); nullptr without MLA. */
    struct geist_buffer *mla_kv_a, *mla_lat, *mla_kv, *mla_q_a;
    /* Absorbed MLA (#375): mla_kv holds q before the absorption
     * (n_q_heads * (mla_rope + nope)) instead, and every head's rows go
     * through k_b / v_b gathered in mla_hx and out of mla_hy,
     * [n_q_heads, m_max, max(nope, mla_kv_rank)] and
     * [n_q_heads, m_max, max(mla_kv_rank, mla_v_dim)]. */
    struct geist_buffer *mla_hx, *mla_hy;
    /* MLA on a GPU (#376): uint32 h for slot t * n_q_heads + h, the ids
     * that run k_b / v_b per head as fused->linear_t_ids' experts. */
    struct geist_buffer *mla_ids;

    /* ---- Memory backing for the buffers above.
     * scratch_arena: per-forward frame-arena, reset per layer.
     * scratch_pool: never reset, holds the scratch buffer slices. */
    void              *scratch_arena_base;
    size_t             scratch_arena_bytes;
    struct frame_arena scratch_arena;
    struct frame_arena scratch_pool;
    /* Pool allocated through the backend so GPU backends can bind aliased
     * slices directly; scratch_pool.base == buffer_map(buf). */
    struct geist_buffer *scratch_pool_buf;
    /* The device-local part of the pool (#488), when the session runs with
     * one (scratch_device; see scratch_device_wanted in arch_state.c). Every
     * slot but h_a, h_b and logits — the ones the host maps — is then a
     * buffer_create_view slice of it, and scratch_pool_buf holds only those
     * three. nullptr otherwise. */
    struct geist_buffer *scratch_dev_pool_buf;
    size_t               scratch_dev_pool_bytes;
    size_t               scratch_dev_pool_used;
    bool                 scratch_device;

    /* ---- Gated-DeltaNet recurrent state. Backend buffers,
     * allocated at session_alloc only for layers with mixer == DELTANET;
     * nullptr slots otherwise. Zeroed on session reset, or marked fresh.
     *   dn_conv_state[li]: [(kernel-1) * conv_dim]  rolling pre-conv qkv
     *   dn_S[li]:          [n_v_heads * head_k * head_v]  delta state */
    struct geist_buffer **dn_conv_state;
    struct geist_buffer **dn_S;
    /* dn_fresh[li]: layer li's state is the empty sequence's, all zeros,
     * whatever its two buffers hold. A reset sets it instead of clearing
     * them (157 MB on Qwen3.5-27B); the layer's next forward clears it:
     * the chunked prefill reads zeros for
     * the state and skips the GEMMs on S of its first sub-chunk, the token
     * loop and a speculative snapshot zero the buffers first. nullptr, and
     * a reset clears the buffers as before, when the backend has a
     * deltanet_mix that may read them on-device. */
    bool *dn_fresh;
    /* verify_forward mutates DeltaNet state in place. A single checkpoint,
     * allocated once at session_alloc (n_dn * conv_n / n_dn * s_n floats,
     * independent of the speculative width, which matters for
     * Qwen3.5-27B), lets kv_truncate restore the backend buffers and replay
     * exactly the accepted draft prefix. Backend buffers, not host memory
     * (#463): on batched-submit GPUs the snapshot/restore copy is recorded
     * on-device via vtbl->buffer_copy, no PCIe round trip and no fence wait
     * per speculative verify. */
    struct geist_buffer *dn_txn_conv_buf;
    struct geist_buffer *dn_txn_S_buf;
    geist_token_t       *dn_txn_ids;
    size_t               dn_txn_base_kv_len;
    size_t               dn_txn_k;
    size_t               dn_txn_kivi_residual_count;
    size_t               dn_txn_kivi_drained_count;
    bool                 dn_txn_active;
    /* Per-row DeltaNet state of the current verify (#192): slots x conv_n /
     * slots x s_n floats per DeltaNet layer, written by the backend
     * (geist_deltanet_mix_args.row_*) so a rejected suffix rolls back by one
     * copy instead of a replay. Allocated on the first verify that can use
     * them; dn_rows_req: this verify asks for them; dn_rows_ok: every
     * DeltaNet layer wrote them; dn_rows_off: the backend never does. */
    struct geist_buffer *dn_row_conv_buf;
    struct geist_buffer *dn_row_S_buf;
    bool                 dn_rows_req;
    bool                 dn_rows_ok;
    bool                 dn_rows_off;
    /* A speculative verify of an MoE with experts on a GPU (#246): its rows'
     * experts run as decode steps' do, one row at a time (the batched
     * decode's decode_rows, #245), not as a prefill chunk's per-expert GEMMs.
     * Set by verify_forward around its layer loop only. */
    bool verify_rows;
    /* Prefill rows whose hidden state nobody reads (#591): the layer loop
     * runs layers [0, n_cache_layers) for them, which writes every cache a
     * later row reads, and leaves its output buffer alone. Set by the
     * prefill loops around their layer loop only (arch_ops.c).
     * n_cache_rows counts them over the session's life: what the tests read
     * to know the rows were left out, not merely that nothing changed. */
    bool   cache_rows;
    size_t cache_keep; /* with cache_rows: the pass's last rows that run every layer */
    size_t n_cache_rows;
    /* geist_session_checkpoint (#192): up to TRANSFORMER_CKPT_SLOTS lengths
     * to which truncate can return, DeltaNet state included (ckpt_conv_buf /
     * ckpt_S_buf: slots x n_dn x conv_n / s_n floats, allocated on the first
     * checkpoint). ckpt_lens rise; a reset, or a truncate below one, drops
     * the checkpoints above. */
    struct geist_buffer *ckpt_conv_buf;
    struct geist_buffer *ckpt_S_buf;
    size_t               ckpt_lens[TRANSFORMER_CKPT_SLOTS]; /* oldest first */
    size_t               n_ckpt;
    size_t               ckpt_base; /* buffer slot of the oldest: a ring */
    /* qwen35 scratch: joint q+gate projection result
     * [m_max, 2*q_out] + saved per-head gate [m_max, q_out], and the
     * DeltaNet projection outputs (qkv [m_max, conv_dim], z
     * [m_max, value_dim], beta+alpha [m_max, 2*n_v_heads]) — backend
     * buffers so the quantized linear kernels write them directly;
     * the recurrence itself maps them host-side. */
    struct geist_buffer *qgate_joint;
    struct geist_buffer *qgate_gate;
    struct geist_buffer *dn_scratch_qkv;
    struct geist_buffer *dn_scratch_z;
    struct geist_buffer *dn_scratch_b; /* beta projection  [m_max, n_v_heads] */
    struct geist_buffer *dn_scratch_a; /* alpha projection [m_max, n_v_heads] */
    /* qwen4exp: the hyper-connection residual [m_max, hc * HIDDEN] the
     * family carries through the layers (h_in / h_out hold one mixed row)
     * and its mixers' scratch: hc_xn and hc_gate [m_max, hc * HIDDEN],
     * hc_lo [m_max, hc_rank], hc_inj [m_max, hc]. The n-gram stage's rows
     * [m_max, ngram width], key [m_max, hc * HIDDEN], value
     * [m_max, HIDDEN], and its conv history: ple_ring_n rows of
     * hc * HIDDEN, row p % ple_ring_n holding position ple_ring_pos[...]. */
    struct geist_buffer *hc_res, *hc_xn, *hc_gate, *hc_lo, *hc_inj;
    /* [m_max, HIDDEN] zeros: what a block_only MoE layer's device route
     * adds its experts to (it writes add + sum). nullptr: no device route. */
    struct geist_buffer *block_zero;
    struct geist_buffer *ple_emb, *ple_k, *ple_v;
    float               *ple_ring;
    int64_t             *ple_ring_pos;
    size_t               ple_ring_n;
    /* Host staging of the chunked DeltaNet prefill (dn_run_prefill_chunked,
     * layer_deltanet.c), shared by the DeltaNet layers, which run one after
     * another. The first chunked prefill sizes it for m_max tokens and its
     * OpenMP team; it grows only for a larger team. Nothing in it outlives
     * a call. */
    float *dn_prefill_ws;
    size_t dn_prefill_ws_floats;
    /* Host staging of lookup rows the host gathers for a prefill chunk on a
     * backend where transformer_lookup_on_host holds (transformer_gather_rows,
     * #529, #468): the embedding or PLE rows of one chunk, uploaded from here.
     * Grown on demand; nothing in it outlives a call. */
    float *lookup_rows;
    size_t lookup_rows_floats;

    /* Qwen3.5 MTP owns a cache independent from the target trunk. Target
     * batches feed it one-position-shifted hidden rows when GEIST_MTP=1.
     * Keep dense FP32 storage here deliberately: it is one layer, avoids
     * coupling draft correctness to the target cache's optional quantization,
     * and makes reset/truncate semantics explicit. */
    struct geist_buffer *mtp_k_cache;
    struct geist_buffer *mtp_v_cache;
    struct geist_buffer *mtp_embed;
    struct geist_buffer *mtp_hidden_norm;
    struct geist_buffer *mtp_concat;
    bool                 mtp_enabled; /* GEIST_MTP=1, opt-in drafting */
    size_t               mtp_kv_len;
    float               *mtp_pending_h;      /* target h at kv_len - 1 */
    float               *mtp_target_raw;     /* [m_max, H], sync staging */
    float               *mtp_target_shifted; /* [m_max, H], h shifted right */
    float               *mtp_txn_pending_h;  /* pre-verify pending h snapshot */
    size_t               mtp_txn_base_len;

    /* ---- Mixture of experts (config.moe_n_experts > 0; null otherwise).
     * Device scratch: router logits [m_max, n_experts] and the weighted
     * expert sum [m_max, d_model]. Host: every selection's input row,
     * gate, up and output, bucketed by expert; each row's chosen experts
     * and weights
     * [m_max * n_used], and per expert its selections (flat index
     * row * n_used + slot into moe_ids / moe_wts), bucketed in moe_rows
     * [m_max * n_used] by moe_row_start [n_experts + 1]. */
    struct geist_buffer *moe_logits;
    struct geist_buffer *moe_acc;
    float               *moe_xg; /* [m_max * n_used, d_model], rows bucketed by expert */
    float               *moe_g;  /* [m_max * n_used, intermediate] */
    float               *moe_u;  /* [m_max * n_used, intermediate] */
    /* moe_g / moe_u as buffers of a CPU backend (nullptr on a GPU): the
     * experts' SwiGLU runs the dense FFN's silu_mul on them, so an expert
     * and the same dense FFN round alike (#479). */
    struct geist_buffer *moe_g_buf, *moe_u_buf;
    float               *moe_y; /* [m_max * n_used, d_model] */
    uint32_t            *moe_ids;
    float               *moe_wts;
    uint32_t            *moe_rows;
    size_t              *moe_row_start;
    /* Hot experts (moe_gpu.c), on the state's moe_gpu backend: the hot
     * rows packed [m_max * n_used, d_model] in cached host memory (in, out)
     * and in VRAM (x), the gate and up outputs in VRAM. nullptr: every
     * expert runs on the CPU. */
    struct geist_buffer *moe_gpu_x_io, *moe_gpu_y_io, *moe_gpu_x, *moe_gpu_g, *moe_gpu_u;
    /* #201, on the GPU: the routed ids [m_max * n_used] then the
     * non-finite flag (uint32), and their weights [m_max * n_used]. */
    struct geist_buffer *moe_dev_ids, *moe_dev_w;
    float               *moe_x_host; /* [m_max, d_model]: x when the backend cannot map it */
    /* On a GPU: x copied into cached host memory in the router's batch, so
     * one wait brings the logits and x (#78 phase 3). nullptr on a CPU. */
    struct geist_buffer *moe_x_io;
    /* moe_gpu_launch / finish (#163), host: the hot rows' source tokens
     * [m_max * n_used]; per token its hot rows and weights (CSR: start
     * [m_max + 1], fill [m_max], rows and w [m_max * n_used]). */
    uint32_t *moe_ids_hot, *moe_csr_start, *moe_csr_fill, *moe_csr_rows;
    float    *moe_csr_w;

    /* ---- Last-decode prediction (consumed by next decode_step). */
    bool logits_valid;
    /* geist_session_cancel (#628): checked before each prefill sub-batch;
     * nullptr until the engine binds it. */
    bool (*cancel_requested)(void *ctx);
    void *cancel_ctx;
    /* Embedding models only: scratch_h_a holds the pooled, output-normed,
     * L2-normalised [d_model] vector for the sequence prefilled so far.
     * Mutually exclusive with logits_valid in practice — an embedding model
     * never runs the LM head — and cleared by the same resets. */
    bool embedding_valid;
    /* [d_model] running sum for GEIST_POOLING_MEAN. Prefill runs in chunks
     * of m_max and every chunk overwrites scratch_h_b, so the sum over
     * positions has to live outside it. Allocated with the session
     * (no heap allocation in a per-call path). */
    float *embedding_acc;
    /* Whether scratch_logits already carries the Gemma final-logit softcap.
     * The greedy argmax path skips the softcap (monotonic → argmax
     * invariant), so peek_logits applies it lazily for value consumers
     * (scoring/perplexity). Reset per forward in finalize_logits_one_row. */
    bool logits_softcapped;
    /* A discrete GPU keeps scratch_logits in the BAR window or VRAM, which the
     * host reads at ~90 MB/s: a host-read row is copied on the device into
     * this readback buffer (cached system memory) first (#219,
     * transformer_logits_host). Null where the host reads the row in place
     * (CPU backends, unified memory). */
    struct geist_buffer *logits_host;
    /* Whether scratch_logits is SPARSE — the spec-head fast path computed
     * exact logits only for its top-K candidates and set every other entry to
     * -inf (fine for the greedy argmax it serves). Value consumers must not
     * see that: peek_logits lazily recomputes the dense head from the still-
     * valid normalized hidden in scratch_h_a when this is set. */
    bool          logits_sparse;
    geist_token_t next_token_pending;
    /* decode_step returned next_token_pending without the forward that
     * appends it and predicts the next token. Every op that reads or
     * extends the cache runs that forward first (settle, arch.c); reset
     * drops it. kv_len does not count the token until it has run. */
    bool advance_deferred;
    /* Decode ahead (#590, step.c): the forward advance_deferred owes,
     * committed to the device without waiting, so the device runs it while
     * the caller looks at the token, and the forward of the next token is
     * committed behind it before its own token has reached the host (the
     * device reads it from `ids`). Until it is adopted (settle, arch.c) the
     * session is what it would be had the forward not started: the forward
     * writes KV row kv_len, which no reader looks at, and the logits and
     * the DeltaNet state into the second buffers below; adopting swaps
     * them in, dropping it (reset, a batched decode) only waits. */
    struct transformer_ahead {
        bool     on;       /* this session may; cleared for good on a failure */
        bool     inflight; /* a forward is committed and not adopted */
        bool     encoding; /* one is being encoded: the embed, DeltaNet and head hooks */
        bool     chained;  /* ... and reads its token from ids[slot ^ 1] */
        unsigned slot;     /* ids slot the argmax writes: of the one in flight,
                            * or while encoding of the one being encoded */
        uint64_t ticket;   /* fused->async_wait's, of the one in flight */
        size_t   at;       /* kv_len the one in flight was committed at */
        /* Allocated at the first forward ahead. logits is one row; the
         * session's scratch_logits and it change places at each adopt, and
         * logits_small says which of the two is the one-row buffer. */
        struct geist_buffer  *ids;      /* 2 x uint32, host-visible */
        const uint32_t       *ids_host; /* its mapping, kept while it lives */
        struct geist_buffer  *logits, *logits_small;
        struct geist_buffer **dn_conv, **dn_S; /* per layer, as dn_conv_state / dn_S */
    } ahead;

    /* ---- Sampler state.
     * temperature == 0.0 → greedy argmax; top_k>1 / top_p<1 narrow the
     * candidate set before the temperature-scaled softmax sample. */
    float                          temperature;
    float                          top_p;
    int                            top_k;
    struct geist_rng               rng;
    struct geist_sampler_workspace sampler_ws;
    /* Repetition control (#695): penalties and DRY, applied to a copy of
     * the logits before the sampler above when active. */
    struct geist_sampler_penalties pen;
    /* [max_seq_len] the token at each cached position, -1 for an audio or
     * image soft token: the history the penalties look back over. Written
     * by every path that feeds a position, so truncate, reset and the
     * speculative rewind need nothing more than kv_len. */
    geist_token_t *tok_hist;

    /* ---- Spec-head per-token scratch (written every decode step, so it
     * lives here, not on the model — the sketch itself and its bound
     * terms are weight-derived and stay model-level). Allocated at
     * session creation when the model's spec head is active. */
    int8_t *spec_x_i8;       /* [HIDDEN] quantized activation scratch */
    int8_t *spec_act_sketch; /* [spec_sketch_dim] subsampled activation */
    float  *spec_rough;      /* [VOCAB] rough scores scratch */
    float  *spec_row_f32;    /* [spec_row_slots, HIDDEN] dequant scratch of
                              * the exact pass, a row per thread (quantized
                              * embeddings, e.g. Gemma's Q6_K) */
    size_t spec_row_slots;
    void  *spec_heap; /* [spec_topk] (score,idx) top-K min-heap */

    /* ---- Layer split (#49): the session on the model's split stage, which
     * runs layers [0, model->split->layer_hi) on the split backend, and the
     * host staging of the hidden rows that cross the boundary
     * ([m_max, d_model]). nullptr without a split. split_h_io: an IO buffer
     * of that size on the split backend, where it has buffer_copy: the
     * stage's output rows come back through it by a device copy into cached
     * host memory instead of a host read of the stage's own scratch, which on
     * Vulkan is the uncached BAR window (#84). nullptr: the read-back maps
     * the scratch. */
    struct transformer_arch_session *split_sess;
    float                           *split_rows;
    struct geist_buffer             *split_h_io;

    /* ---- Offload (#78): the session on the model's twins, and the IO
     * buffers on the split backend the twins' K/V rows and output rows come
     * back through. twin_valid: the positions [0, twin_valid) whose K/V the
     * twins' cache holds; a chunk runs on the twins only from a position at
     * or below it. nullptr without offload. */
    struct transformer_arch_session *twin_sess;
    struct geist_buffer             *twin_kv_io, *twin_h_io;
    size_t                           twin_valid;
};

/* Layer L has a KV cache of its own: attention that shares none. */
static inline bool transformer_layer_owns_kv(const struct transformer_layer_weights *L) {
    return !L->is_kv_shared && L->mixer != GEIST_MIXER_DELTANET;
}

struct transformer_runtime_flags {
    bool bitnet_sub_ln_enabled;
    bool dump_act_sparsity;
    bool batch_per_session; /* batched decode (#26): one mixer call per session, not one for all */
    bool batch_moe_host;    /* batched decode (#245): an MoE whose rows the host routes
                             * batches too (GEIST_DECODE_BATCH_MOE_HOST=1); off, only
                             * the device route (#201) does, where it pays */
    bool batch_attn_copy;   /* batched decode (#26): attention through each session's scratch
                             * (GEIST_DECODE_BATCH_ATTN_COPY=1, the A/B of the row path) */
    bool dn_seq_prefill;    /* force the sequential DeltaNet prefill path
                             * (GEIST_DN_SEQ_PREFILL=1) — the equivalence
                             * oracle for the chunked formulation */
    bool decode_ahead;      /* a decode step is committed without waiting where the
                             * session allows it (#590, transformer_ahead);
                             * GEIST_DECODE_AHEAD=0: every step waited for */
    bool kv_shared_full;    /* prefill runs the KV-shared layers for every row
                             * (GEIST_KV_SHARED_FULL=1), the oracle and A/B of
                             * the rows it otherwise leaves out (#591) */
};

/* ---- Top-level state --------------------------------------------------- */

struct transformer_family;

/* Offload (#78): a split model's load-backend layers [layer_lo, n_layers)
 * a second time on the split backend (`twins`, owned, weights only). A
 * prefill chunk of at least m_min rows runs them there, attention
 * included, with a KV cache of their own (the session's twin_sess), and
 * copies the chunk's K/V rows into the load backend's cache; smaller
 * steps (decode) run them on the load backend as before (forward/step.c). */
struct transformer_offload {
    struct transformer_arch_state *twins;
    size_t                         m_min;
    _Atomic uint64_t               chunks, mirrored; /* GEIST_VERBOSE at destroy */
};

/* Hot experts on a GPU backend (#78 phase 3, moe_gpu.c). */
struct transformer_moe_gpu {
    struct geist_backend *be;    /* not owned: the caller's split backend */
    size_t                n_hot; /* experts with a copy on `be` */
    /* [n_layers * moe_slots * 3]: gate, up, down of each expert, resolved
     * on `be`; raw == nullptr for an expert that stays on the CPU. */
    struct geist_weight *twins;
    /* [n_layers * 6]: aliased over each layer's expert tensors on `be`
     * (routed gate, up, down, then the shared expert's; null without one);
     * destroying them frees the copies (vk_weight_forget, #121). */
    struct geist_buffer **bufs;
    size_t                n_bufs;
    /* [n_layers]: the backend runs the layer's hot experts at decode as one
     * grouped linear per projection (supported(GEIST_FUSED_LINEAR_GROUPED)). */
    bool *grouped;
    /* The backend has submit and rows_weighted_sum for a decode step's hot
     * experts: one wait per layer (#161). */
    bool one_wait;
    /* The hot experts have no CPU copy (moe_resolve_cold, #164): every
     * session must run them here. */
    bool no_cpu_copy;
    /* [n_layers]: a decode step of the layer routes and runs its experts
     * on the device, the host out of the loop (#201): every routed expert
     * has a copy, no shared expert, fused->moe_route & co. any_device: one
     * layer does. */
    bool *device;
    bool  any_device;
    /* #245: the most rows of a batched decode the device layers take (1:
     * single decode steps only). */
    size_t device_rows;
    /* #482: a prefill chunk of the device layers routes and runs its
     * experts there too (grouped GEMMs, fused->linear_t_ids at m rows). */
    bool device_prefill;
    /* #162: a decode step routes on the device and starts the hot experts
     * there before the host has seen the router; the host runs the cold
     * ones (fused->linear_t_sel & co., layers with grouped[]). */
    bool routed;
    /* [n_layers * 3 * moe_n_experts]: per layer and projection, each routed
     * expert's twin or nullptr (no copy): linear_t_sel's w. */
    const struct geist_weight **sel_w;
    /* #239: cold experts copied to `be` for a prefill step. stage_w
     * [n_layers * moe_slots * 3] is each cold expert's gate, up and down
     * resolved on `be` with GEIST_W_HOST (raw == nullptr: none); a prefill
     * step copies those with at least stage_m_min rows into the staging
     * slots (fused->stage_weights), at most stage_max of them, the most
     * rows first. stage_m_min == 0: off. */
    struct geist_weight *stage_w;
    size_t               n_stage_w, stage_m_min, stage_max;
    _Atomic uint64_t     rows_staged, n_staged;
    _Atomic uint64_t     n_routed;                    /* layer steps that took that route */
    _Atomic uint64_t     n_device;                    /* layer steps that took that route */
    _Atomic uint64_t     rows_gpu, rows_cpu, batches; /* GEIST_VERBOSE at destroy */
    /* #373: the expert FFN has biases or SWIGLU_OAI (GPT-OSS): its
     * activation runs as fused->glu, the down bias where the outputs are
     * summed, and the grouped / #162 decode paths, which have neither, are
     * off. bias [n_layers * MOE_GPU_BIASES]: each layer's router bias
     * [n_experts], its experts' gate and up [n_experts * inter] and down
     * [n_experts * d_model] biases, and its selection bias [n_experts]
     * (DeepSeek's exp_probs_b, #376) on `be` (nullptr: none). */
    bool                  ext;
    struct geist_buffer **bias;
};

/* transformer_moe_gpu.bias: the per-layer bias buffers. */
constexpr size_t MOE_GPU_BIASES = 5;

struct transformer_arch_state {
    struct geist_backend *backend; /* not owned */
    /* Layer split (#49). The layers this state holds weights and KV caches
     * for, and runs: [layer_lo, layer_hi); [0, n_layers) without a split.
     * A split model is two states of the same GGUF: this one, on the load
     * backend, holds the embedding, layers [N, n_layers) and the head;
     * `split` (owned) holds layers [0, N) on the split backend and nothing
     * else (split_stage). Every forward runs `split`'s layers first through
     * the session's split_sess (forward/step.c). */
    size_t                         layer_lo, layer_hi;
    struct transformer_arch_state *split;
    bool                           split_stage;
    struct transformer_offload    *offload; /* owned; nullptr without offload (#78) */
    struct transformer_moe_gpu    *moe_gpu; /* owned; nullptr without hot experts */
    /* Owned: the router's selections counted at run time and kept with
     * the model (#165, moe_profile.h); nullptr for a dense model. */
    struct transformer_moe_profile *moe_prof;
    /* Owned: the experts' home when `backend` is not a CPU backend (a GPU):
     * every expert is resolved here and runs here unless moe_gpu holds a
     * copy (#78 phase 3). nullptr on a CPU backend. */
    struct geist_backend *moe_cpu;
    /* Twins of a model on a CPU backend (GEIST_SPLIT_PREFILL): moe_cpu is
     * that backend and the experts' resolved weights are copies of its
     * entries, neither owned. */
    bool moe_borrowed;
    /* The hot-expert budget (moe_gpu.c, #245 follow-up): it leaves room for
     * moe_sessions sessions (geist_session_opts.batch_sessions at load, at
     * least 1), each with moe_session_kv_bytes of KV at max_seq_len. */
    size_t moe_sessions;
    size_t moe_session_kv_bytes;
    size_t moe_session_m_max; /* the further sessions' m_max (batch_m_max), else m_max */
    bool   weights_on_host;   /* the twins (#78): matrices GEIST_W_HOST */
    /* Unique per loaded model in this process (never 0): binds a session
     * snapshot to the model it was taken on (snapshot.c). */
    uint64_t snapshot_id;

    /* GGUF source, kept open while the state lives (the mmap stays valid). */
    struct gguf_ctx *gguf; /* opaque; from gguf_reader.h */

    /* ---- Arch family config, filled at load time by the family populator
     * (arch_family.c): norms eps, logit softcap, PLE scales, KV-sharing,
     * feature flags. */
    struct geist_arch_config         config;
    struct transformer_runtime_flags runtime_flags;
    /* The family that populated `config`; its optional hooks replace the
     * generic loader/forward stages (arch_family.h). Never nullptr after
     * state_create. */
    const struct transformer_family *family;

    /* ---- Geometry: structural dims as runtime fields, filled by the
     * family populator from GGUF metadata (family defaults live in the
     * populators themselves — arch_family.c). */
    size_t n_layers;         /* autoregressive layers; Gemma 4: 35 */
    size_t n_mtp_layers;     /* trailing MTP blocks, excluded from n_layers */
    size_t d_model;          /* Gemma 4: 1536 */
    size_t vocab_size;       /* Gemma 4: 262144 */
    size_t n_q_heads;        /* Gemma 4: 8 */
    size_t n_kv_heads;       /* Gemma 4: 1 (MQA) */
    size_t hidden_per_layer; /* Gemma 4: 256 (PLE slice per layer) */
    size_t ple_out;          /* Gemma 4: n_layers * hidden_per_layer = 8960 */
    size_t max_seq_len;      /* from opts, default 4096 */
    bool   m_max_from_env;   /* GEIST_M_MAX set — family caps must not override */
    size_t m_max;            /* prefill chunk size — scratch sized for this many
                              * tokens; longer prompts are chunked. Default 64. */
    /* Layers [0, n_cache_layers) are the ones a later position depends on:
     * from there on every layer is KV-shared, reading an earlier layer's
     * cache and keeping nothing per position (Gemma 4 E2B: 15 of 35, E4B: 24
     * of 42). n_layers for a model without such layers at its end. A prefill
     * row whose output nobody reads stops there (#591, cache_rows). Set by
     * transformer_exec_plan_build. */
    size_t n_cache_layers;

    /* ---- Weight arena (β mode). ----------------------------------------- *
     * Mapped backend buffers (chunks), allocated through the backend so the
     * weights inside them are GPU-bindable; every arena-resident tensor
     * bump-allocates from the newest chunk. The first chunk is sized at
     * state create (compute_weight_arena_capacity); a tensor that does not
     * fit opens another one (arena_alloc). weight_arena is the newest
     * chunk's mapping, nullptr in mmap-alias mode; used / capacity are that
     * chunk's. Released once in transformer_state_destroy. */
    void                 *weight_arena;
    size_t                weight_arena_used;
    size_t                weight_arena_capacity;
    struct geist_buffer **weight_arena_chunks;
    size_t                n_weight_arena_chunks;
    size_t                cap_weight_arena_chunks;
    /* Permuted llama attn_q / attn_k rows (#464) on a weights_device_copy
     * backend, which keeps those matrices out of the arena: the file's pages
     * are read-only. One allocation sized on first use; released in
     * transformer_state_destroy. */
    void  *rope_il_rows;
    size_t rope_il_rows_used;
    size_t rope_il_rows_capacity;
    /* RoPE frequency factors (rope_freqs.weight, Llama 3 / 4, #244): pair i
     * of a full rotation turns at theta^(-2i/d) / rope_freq_factors[i];
     * nullptr = none. Host, [n_rope_freq_factors]; freed with the state. */
    float *rope_freq_factors;
    size_t n_rope_freq_factors;
    /* Matrices widened to F32 on a weights_device_copy backend
     * (per_layer_model_proj #658, a small half-precision projection #468):
     * plain host memory the backend copies to the device at resolve_weight,
     * so they stay out of the arena and of any device heap the backend
     * budgets for scratch (Vulkan's BAR window). Released in
     * transformer_state_destroy. */
    void **host_weights;
    size_t n_host_weights;
    size_t cap_host_weights;

    /* ---- Per-layer weight blocks, heap-sized to st->n_layers. */
    struct transformer_layer_weights     *layers;
    struct transformer_mtp_layer_weights *mtp_layers;
    struct transformer_layer_exec_plan   *layer_plans;
    struct transformer_model_fusion_plan  model_fusions; /* exec_plan_build */

    struct geist_tensor embed_table;     /* [VOCAB, HIDDEN] — Q-format */
    struct geist_tensor output_table;    /* lm_head; aliases embed_table when tied */
    struct geist_tensor ple_table;       /* [VOCAB, PLE_OUT] — Q-format */
    struct geist_tensor model_proj;      /* [PLE_OUT, HIDDEN] — Q-format */
    struct geist_tensor model_proj_norm; /* [HIDDEN_PER_LAYER] — F32 */
    struct geist_tensor output_norm;     /* [HIDDEN] — F32 */
    struct geist_tensor output_norm_b;   /* [HIDDEN] — F32; config.norm_layernorm, else no buffer */
    struct geist_tensor output_b;        /* [VOCAB] — F32; config.lm_head_bias, else no buffer */
    /* qwen4exp: the head's hyper-connection mixer (no output_norm), and
     * the n-gram table, read in place a row at a time, with its hash. */
    struct geist_tensor         hc_head_norm, hc_head_down, hc_head_up;
    struct geist_weight         hc_head_down_w, hc_head_up_w;
    const struct gguf_tensor_t *ngram_table; /* [rows, ngram_head_dim]; nullptr: none */
    struct ple_ngram            ngram;
    struct geist_weight         embed_table_w; /* lm_head kernels */
    struct geist_weight         model_proj_w;  /* PLE model_proj kernels */

    /* Activation-side Walsh-Hadamard transform for checkpoints stored in a
     * rotated basis (prism.hadamard.* keys). Loaded and validated by
     * transformer_rotation_load (rotation.c); inactive for every other
     * model. signs[i] is an F32 [width] backend buffer, nullptr in
     * sign_mode "identity".
     *
     * experts: the file folds its routed experts alone (Ternary-Bonsai-3);
     * active is then false, the dense call sites do not rotate, and the
     * experts' host rows do (blk_moe_ffn), with signs[i].host in place of
     * the backend buffer. */
    struct transformer_rotation {
        bool   active;
        bool   experts;
        bool   embed_inverse; /* token_embd stores rotated rows */
        bool   gdn_v_grouped; /* ssm_out expects grouped value heads */
        size_t block;
        size_t n_signs;
        struct {
            size_t               width;
            struct geist_buffer *buf;
            float               *host; /* [width], experts only */
        } signs[8];
    } rotation;

    /* ---- ZO-tuning gains (GEIST_TUNE builds only; nullptr otherwise). -- *
     * One f32 per linear weight, all 1.0f at load. The linear dispatcher
     * multiplies each weight's output by its slot; a caller reaches the
     * array through geist_model_gains and writes it directly. The weight
     * bytes themselves are never touched, so a "fine-tune" is n_gains
     * floats on top of the unmodified GGUF and swapping one for another
     * is a memcpy.
     *
     * Slot order — the on-disk contract for any sidecar a caller writes:
     *   layer l (0..n_layers-1) occupies slots 9*l + 0..8, in the order
     *     q, k, v, o, gate, up, down, per_layer_gate, per_layer_proj
     *   then 9*n_layers + 0 = embed_table (lm_head), +1 = model_proj.
     * n_gains = 9 * n_layers + 2. Unresolved weights keep their slot so
     * the layout depends on n_layers alone. */
    float *gains;
    size_t n_gains;

    /* Speculative output head (GEIST_SPEC_HEAD=1): for a large tied F16
     * lm_head, a stride-subsampled i8 "sketch" of the embedding table lets
     * decode rough-rank the whole vocab cheaply, pick top-K, then compute
     * EXACT f16 logits for only those K. Cuts the lm_head from ~656 MB to
     * ~82 MB read per token (the decode bottleneck on the BitNet-2B-4T
     * i2_s model). Built EAGERLY at state_create when GEIST_SPEC_HEAD is
     * enabled — immutable afterwards, so concurrent sessions read it
     * without coordination (per-token scratch lives on the session).
     * spec_state: 0 = unbuilt, 1 = built+active, -1 = ineligible/disabled. */
    int8_t *spec_sketch;    /* [VOCAB * spec_sketch_dim] i8 */
    float  *spec_row_scale; /* [VOCAB] sketch dequant scale per row */
    size_t  spec_sketch_dim;
    /* Which input dimensions the sketch keeps, chosen at load time by variance
     * across the vocabulary rather than by a fixed stride. A stride keeps every
     * n-th coordinate regardless of whether it carries any ranking signal; the
     * dimensions that actually separate one token from another are not spread
     * evenly, so picking them deliberately buys recall at the same width. */
    uint32_t *spec_dims;
    size_t    spec_topk; /* exact-finalist count (GEIST_SPEC_TOPK) */
    int       spec_state;

    /* Owning buffer handles for the globals (mirrors layer .bufs[] pattern). */
    struct geist_buffer *global_bufs[8];
    size_t               n_global_bufs;

    /* ---- Precomputed RoPE cos/sin tables. Gemma 4 has two layer types
     * with different (rope_theta, n_rotated_dims) → two tables. Shape
     * each: [max_seq_len, head_dim]. Shared across sessions and FROZEN
     * at state_create — session_alloc rejects opts.max_seq_len larger
     * than the model's, instead of regrowing tables other sessions may
     * be reading (load the model with the larger max_seq_len instead). */
    struct geist_buffer *rope_cos_sliding;
    struct geist_buffer *rope_sin_sliding;
    struct geist_buffer *rope_cos_full;
    struct geist_buffer *rope_sin_full;

    /* The model-owned session for direct-state callers that never mint their
     * own (tests, single-session tools) — fetch it via
     * transformer_default_session, which builds it on first use from the opts
     * the state was created with. It is NOT allocated at state_create: every
     * engine session has its own KV cache and scratch pool, and a second,
     * unused pool (2 x 90 MiB at m_max 64, 2 x 180 MiB at 128 for the 27B)
     * only pushes the real one out of a GPU's 256 MB BAR heap. A normal
     * session that happens to be model-owned; there is no "active session"
     * pointer — per-session ops receive their session explicitly. */
    struct transformer_arch_session *default_sess;
    struct geist_session_opts        default_opts;     /* shallow copy of the state_create opts */
    bool                             has_default_opts; /* false: state_create got nullptr */
};

/* The widest expert FFN of the stack: the per-row size of the MoE
 * session buffers. A dense layer's FFN (DeepSeek's lead layers, #376)
 * does not run there. */
static inline size_t moe_inter(const struct transformer_arch_state *st) {
    size_t inter = 0;
    for (size_t li = 0; li < st->n_layers; li++)
        if (st->layers[li].moe_gate_w != nullptr && st->layers[li].intermediate > inter)
            inter = st->layers[li].intermediate;
    return inter;
}

/* Whether `st` holds and runs layer li (#49). */
static inline bool transformer_layer_owned(const struct transformer_arch_state *st, size_t li) {
    return li >= st->layer_lo && li < st->layer_hi;
}

/* ---- Forward-pass helpers (architecture-internal) --------------------- *
 * Per-session entry points take the session handle; weights and config
 * are reached through sess->model. Handles must be non-null — the vtable
 * thunks (arch.c) guard-return on nullptr.
 *
 * One layer forward over `seq` tokens starting at q_position.
 *
 *   h_in_buf            [HIDDEN]  — residual stream input (F32).
 *   per_layer_input_buf [HIDDEN_PER_LAYER] — PLE input, or NULL.
 *   h_out_buf           [HIDDEN]  — residual stream output.
 *   q_position          — absolute position of this token (KV cache index).
 *
 * NULL per_layer_input_buf means "the per-layer input is zero", not "the
 * output is undefined": a zero PLE input makes the block vanish
 * arithmetically (gate * 0 projects to 0, the residual add returns
 * h_post_ff), so the implementation takes the shortcut of copying
 * h_post_ff instead of computing it. Either way h_out_buf is FULLY
 * written on every GEIST_OK return — no path leaves the caller's buffer
 * as it found it. test_state_layer_fwd_int gates both halves of that:
 * the shortcut must match a real zero-filled input exactly, and a
 * non-zero input must change the result.
 *
 * Side effects: appends one (K, V) pair into the layer's KV cache (a
 * KV-shared layer appends nothing: it reads its source layer's cache and
 * projects only q); advances sess->kv_len IFF
 * advance_kv == true (caller controls this so per-layer cross-refs can run
 * without polluting state).
 */
[[nodiscard]] enum geist_status
transformer_forward_one_layer(struct transformer_arch_session *sess,
                              int                              layer_idx,
                              size_t                           q_position,
                              size_t                           seq,
                              bool                             advance_kv,
                              struct geist_buffer             *h_in_buf,
                              struct geist_buffer             *per_layer_input_buf,
                              struct geist_buffer             *h_out_buf);

/* Planner (#78): how many of the leading layers fit `avail` bytes, each
 * taking its weight bytes and kv_bytes_per_layer. */
[[nodiscard]] size_t transformer_split_layers_fit(size_t       n_layers,
                                                  const size_t layer_bytes[static n_layers],
                                                  size_t       kv_bytes_per_layer,
                                                  size_t       avail);

/* Offload (#78): the rows of the next prefill chunk at q_position, n rows
 * left: up to the session's m_max when the chunk runs on the twins, else
 * at most what the load backend's kernels take per call. Without offload:
 * min(n, m_max). Up to 7 rows less when exactly one row would be left
 * after it (#554): a chunk of one row runs as a decode step, on other
 * kernels, so the last chunk gets 8, 4 or 2 rows. */
[[nodiscard]] size_t
transformer_prefill_chunk(const struct transformer_arch_session *sess, size_t q_position, size_t n);

/* Cache rows (#591, arch_ops.c): whether the rows of a prefill's chunk stop
 * after layer n_cache_layers - 1, and in *keep how many rows at the chunk's
 * end go on through the KV-shared layers: none for a chunk before the last,
 * and for the last, whose last row is the one a prefill's reader reads, that
 * row, or the last eight (prefill_keep_rows). False for a model
 * or session without cache rows and for a last chunk that runs every layer
 * for every row: one shorter than twice the rows kept, and any on Vulkan or
 * on Metal with an INT8 or INT4 cache. */
[[nodiscard]] bool transformer_prefill_cache_rows(const struct transformer_arch_session *sess,
                                                  size_t                                 chunk,
                                                  bool                                   last,
                                                  size_t                                *keep);

/* Offload (#78): write seq rows of K and V ([seq, kv_out] floats each,
 * after RoPE, as the layer's attention produces them) for layer layer_idx
 * at q_position into sess's cache, through the layer's own append (its
 * KV mode's quantization and rotation). */
[[nodiscard]] enum geist_status transformer_kv_store_rows(struct transformer_arch_session *sess,
                                                          int          layer_idx,
                                                          size_t       q_position,
                                                          size_t       seq,
                                                          const float *k,
                                                          const float *v);

/* Execute the separately loaded Qwen3.5 next-token-prediction block.
 * `target_hidden` is row-major [n, d_model] host F32 from the target trunk;
 * `ids` are the shifted token embeddings paired with those rows.  The call
 * appends to the MTP-only KV cache, returns one greedy token per row, and may
 * return the raw post-block hidden rows for recursive drafting.  It never
 * changes the target trunk's kv_len, recurrent state, or pending logits. */
[[nodiscard]] enum geist_status transformer_mtp_forward(struct transformer_arch_session *sess,
                                                        size_t                           n,
                                                        const geist_token_t             *ids,
                                                        const float   *target_hidden,
                                                        geist_token_t *out_tokens,
                                                        float         *out_hidden);

/* Discard all MTP attention history without touching target-model state. */
void transformer_mtp_reset(struct transformer_arch_session *sess);

/* Mirror a completed target batch into the MTP cache. `target_hidden_buf`
 * contains the raw post-trunk rows for `ids`; the helper performs Qwen's
 * one-position hidden shift and restores the target scratch before return. */
[[nodiscard]] enum geist_status transformer_mtp_sync_target(struct transformer_arch_session *sess,
                                                            size_t                           n,
                                                            const geist_token_t             *ids,
                                                            struct geist_buffer *target_hidden_buf);

/* Build a greedy candidate chain beginning with the target model's free seed.
 * Speculative MTP cache writes are logically discarded before return; target
 * verification will re-append the candidates with authoritative hidden rows. */
[[nodiscard]] enum geist_status transformer_mtp_draft(struct transformer_arch_session *sess,
                                                      size_t                           k_max,
                                                      geist_token_t                    seed,
                                                      geist_token_t                   *out_tokens,
                                                      size_t                          *n_out);

/* Compute the PLE per-layer-input for ONE token (decode m=1) starting
 * from the residual stream `h` at this point in the pipeline.
 *
 *   token_id            — vocab id used to look up the PLE row.
 *   h_buf               [HIDDEN] — residual stream for the model_proj path.
 *   per_layer_input_buf [NUM_LAYERS * HIDDEN_PER_LAYER] — output, ready
 *                          to be sliced per-layer at runtime.
 *
 * The PLE table stays quantized; only the needed row is dequantized (a
 * full FP32 expansion would be ~9 GB). */
[[nodiscard]] enum geist_status
transformer_compute_per_layer_input(struct transformer_arch_session *sess,
                                    geist_token_t                    token_id,
                                    struct geist_buffer             *h_buf,
                                    struct geist_buffer             *per_layer_input_buf);

/* End-to-end single-token forward + sample. Consumes the input token at
 * position sess->kv_len, advances sess->kv_len by 1, and returns the
 * predicted next token: embedding lookup and scale, PLE precompute, the
 * layer stack and the softcapped lm_head. */
[[nodiscard]] enum geist_status transformer_decode_step(struct transformer_arch_session *sess,
                                                        geist_token_t  input_token,
                                                        geist_token_t *out_token);

/* Batched decode (#26): the forwards that n independent sessions of one
 * model owe, run as one pass. Every linear (projections, FFN, lm_head) runs
 * once over n rows; RoPE, the KV append, attention and the DeltaNet mixer
 * run per session on its own cache, recurrent state and position. Row b
 * belongs to seqs[b] alone, so for a given n a session's result does not
 * depend on the other members or its row (bit for bit); n selects the row
 * kernels, so it is not bit-identical to the single-row decode or to
 * another n. seqs[0]'s scratch
 * carries the n rows. Each session consumes its next_token_pending at
 * kv_len, appends it, advances by one and samples its next token with its
 * own sampler (next_token_pending, logits_valid, its own scratch_logits).
 * Callers check transformer_decode_batch_max(st) >= n and every member
 * first (forward/step.c). On failure the members' states are partly
 * advanced; the caller resets them. */
constexpr int        TRANSFORMER_DECODE_BATCH_CAP = 8; /* rows the small-row kernels cover */
[[nodiscard]] size_t transformer_decode_batch_max(const struct transformer_arch_state *st);
[[nodiscard]] enum geist_status
transformer_decode_batch_forward(size_t n, struct transformer_arch_session *const seqs[static n]);

/* One layer of transformer_decode_batch_forward (forward/layer.c); row b of
 * carrier's buffers belongs to seqs[b]. */
[[nodiscard]] enum geist_status
transformer_multi_layer(struct transformer_arch_session       *carrier,
                        size_t                                 n,
                        struct transformer_arch_session *const seqs[static n],
                        int                                    layer_idx,
                        struct geist_buffer                   *h_in_buf,
                        struct geist_buffer                   *h_out_buf);

/* Batched text prefill: append `n` tokens to the KV cache via the
 * seq>1 path. Processes the input in chunks of at most sess->m_max
 * tokens. After the last chunk, the next-token-pending field holds the
 * greedy prediction for the position after the prefill, ready for
 * ops->decode_step to return.
 *
 * Returns GEIST_OK on success. n==0 is a no-op. */
[[nodiscard]] enum geist_status transformer_prefill_text_batch(
        struct transformer_arch_session *sess, size_t n, const geist_token_t *ids);

/* Batched audio prefill: append `n` soft-tokens to the KV cache via the
 * seq>1 path. Each soft-token is HIDDEN F32 values (no embed lookup,
 * no sqrt scale); PLE uses pad_token_id (0) for all positions. Same
 * chunking and side-effect semantics as the text batched prefill. */
[[nodiscard]] enum geist_status transformer_prefill_audio_batch(
        struct transformer_arch_session *sess, size_t n, const float *soft_tokens);

/* Pin a prefix into the KV cache:
 * truncates the cache to empty, runs a batched prefill of `ids` (no-op if
 * n==0), then snapshots the resulting kv_len into state->prefix_length.
 * Subsequent calls to transformer_state_reset truncate kv_len back to
 * this length (rather than 0), preserving the prefix's KV state across
 * conversation turns.
 *
 * Returns GEIST_OK on success; GEIST_E_INVALID_ARG if state is null. */
[[nodiscard]] enum geist_status
transformer_pin_prefix(struct transformer_arch_session *sess, size_t n, const geist_token_t *ids);

/* Session snapshot / restore (#548, snapshot.c). The image holds the used
 * KV rows, every DeltaNet layer's state, the pending logits and the
 * position/sampler bookkeeping; it restores into any session of the same
 * loaded model with the same KV cache mode. GEIST_E_UNSUPPORTED for KIVI,
 * an enabled MTP drafter and embedding models.
 *
 * transformer_snapshot_size: bytes snapshot_save needs right now.
 * transformer_snapshot_save: writes the image to buf[capacity] and its size
 *   to *out_bytes (0 on failure). Does not change the session's state.
 * transformer_snapshot_restore: replaces the session's state with the
 *   image. GEIST_E_FORMAT for anything that is not a matching image, with
 *   the session untouched; a failed transfer after that leaves it reset. */
[[nodiscard]] enum geist_status
transformer_snapshot_size(size_t *out_bytes, const struct transformer_arch_session *sess);
[[nodiscard]] enum geist_status transformer_snapshot_save(size_t *out_bytes,
                                                          size_t  capacity,
                                                          void   *buf,
                                                          struct transformer_arch_session *sess);
[[nodiscard]] enum geist_status transformer_snapshot_restore(size_t      n_bytes,
                                                             const void *buf,
                                                             struct transformer_arch_session *sess);

/* Speculative-decode primitives.
 *
 * transformer_verify_forward: process `k` candidate tokens through
 * the full layer stack and return the model's sampled token for EACH
 * position. Like prefill_text_batch but produces k outputs (one per
 * position) instead of only the last. Advances kv_len by k. The
 * caller decides accept/reject and may truncate kv_len afterwards.
 *
 * For greedy mode the produced tokens are argmaxes; for sampled mode
 * they're samples from the configured distribution at each position.
 *
 * k must be ≥ 1 and small enough that one batched chunk handles it
 * (current m_max default 64 covers any realistic speculative K).
 *
 * transformer_kv_truncate: shrink kv_len to new_len. KV state at
 * positions ≥ new_len is implicitly invalid (future writes will
 * overwrite). For DeltaNet, restore the pending verify checkpoint and replay
 * the accepted draft prefix. A non-empty prefix retains the pending prediction
 * produced by that replay; a full rewind invalidates logits. */
[[nodiscard]] enum geist_status transformer_verify_forward(struct transformer_arch_session *sess,
                                                           size_t                           k,
                                                           const geist_token_t             *ids,
                                                           geist_token_t *out_tokens);

[[nodiscard]] enum geist_status transformer_kv_truncate(struct transformer_arch_session *sess,
                                                        size_t                           new_len);

/* Normal appends after a successful verify mean that the complete draft was
 * accepted. Drop the pending checkpoint while retaining its allocation for
 * the next transaction. */
void transformer_recurrent_txn_commit(struct transformer_arch_session *sess);

/* The first `n` bytes of `buf` to or from host memory: map + memcpy where
 * the buffer is host-mappable, else the backend's upload/download (device-
 * local memory, e.g. Vulkan). `host` is read (to_device) or written
 * (!to_device). n == 0 moves nothing. */
[[nodiscard]] enum geist_status transformer_buffer_xfer(
        struct geist_backend *be, struct geist_buffer *buf, size_t n, void *host, bool to_device);

/* Whether a buffer of this role and memory_flags is host-mappable on `be`:
 * a one-float buffer is created, mapped and destroyed, and *mapped says
 * whether the map succeeded. false (and *mapped untouched) when the
 * buffer cannot be created. */
[[nodiscard]] bool transformer_buffer_probe_mappable(struct geist_backend  *be,
                                                     enum geist_buffer_role role,
                                                     unsigned int           memory_flags,
                                                     bool                  *mapped);

/* Recurrent-state buffer zeroing that survives device-only memory. A backend
 * may answer buffer_map with nullptr for a KV_CACHE-role buffer (vulkan keeps
 * them in VRAM); this falls back to buffer_upload instead of treating that
 * as a failure. `bytes` must not exceed the buffer size. */
[[nodiscard]] enum geist_status
transformer_dn_state_zero(struct geist_backend *be, struct geist_buffer *buf, size_t bytes);

/* A SCRATCH-role buffer of `bytes`, zeroed where the host maps it: session
 * state outside the scratch pool (arch_state.c; the family session hooks in
 * arch_family.h allocate theirs with it). Setup only. */
[[nodiscard]] enum geist_status
transformer_scratch_alloc(struct geist_backend *be, size_t bytes, struct geist_buffer **out);

/* Destroy *buf when it is set (and be is), and clear it. */
void transformer_buffer_release(struct geist_backend *be, struct geist_buffer **buf);

/* ---- Public functions (architecture-internal) -------------------------- */

/* Build a transformer arch state from a GGUF file. All weight bytes land in
 * backend-owned buffers. KV cache and scratch belong to sessions
 * (transformer_session_alloc).
 *
 * Returns GEIST_OK on success; on failure *out is left as nullptr and the
 * backend's error slot is populated. Caller owns *out and frees it via
 * transformer_state_destroy. */
[[nodiscard]] enum geist_status transformer_state_create(struct geist_backend            *be,
                                                         const char                      *gguf_path,
                                                         const struct geist_session_opts *opts,
                                                         struct transformer_arch_state  **out);

/* Same, but the GGUF is already in memory (embedded blob); the buffer is
 * aliased read-only and must outlive the state. No aux files searched. */
[[nodiscard]] enum geist_status
transformer_state_create_from_memory(struct geist_backend            *be,
                                     const void                      *data,
                                     size_t                           size,
                                     const struct geist_session_opts *opts,
                                     struct transformer_arch_state  **out);

/* Shared body for both entry points; takes ownership of an open gguf_ctx. */
[[nodiscard]] enum geist_status
transformer_state_create_from_gguf(struct geist_backend            *be,
                                   struct gguf_ctx                 *gguf,
                                   const struct geist_session_opts *opts,
                                   struct transformer_arch_state  **out);

void transformer_state_destroy(struct transformer_arch_state *state);

/* Reset conversational state — drops the session's KV cache and stored
 * logits; the model's weights are untouched. Used by ops->state_reset. */
void transformer_session_reset(struct transformer_arch_session *sess);

/* Plan a model without loading it (#625): from the GGUF's metadata and
 * tensor table only, the KV bytes per position a session with opts would
 * get on be, and the model's own bytes per position of max_seq_len (the
 * RoPE tables). No weight is read and nothing is allocated on be. */
[[nodiscard]] enum geist_status transformer_plan(struct geist_backend            *be,
                                                 struct gguf_ctx                 *gguf,
                                                 const struct geist_session_opts *opts,
                                                 size_t *kv_bytes_per_token,
                                                 size_t *model_bytes_per_token);

/* The KV-cache layout a session resolves to (#625): opts->kv_mode, the
 * GEIST_KV_* env and the backend. session_alloc and transformer_plan share it. */
struct transformer_kv_layout {
    bool kivi, int8, int4_packed, f16, rot;
    int  sim_qbits;
};
[[nodiscard]] struct transformer_kv_layout
transformer_kv_layout_resolve(const struct transformer_arch_state *state,
                              const struct geist_session_opts     *opts);

/* The widest head_dim of the model's layers (MTP blocks included); 0 before
 * the layers are populated. */
[[nodiscard]] size_t transformer_head_dim_max(const struct transformer_arch_state *st);

/* geist_session_truncate (#622): keep the first n positions; see the
 * truncate op in geist_arch.h. The caller has settled a deferred advance. */
[[nodiscard]] enum geist_status transformer_session_truncate(struct transformer_arch_session *sess,
                                                             size_t                           n);

/* geist_session_checkpoint (#192): record the state now so that
 * transformer_session_truncate can return to this length, DeltaNet layers
 * included (the transaction buffers, on the device). The caller has settled
 * a deferred advance. transformer_checkpoint_restore puts it back. */
[[nodiscard]] enum geist_status
transformer_session_checkpoint(struct transformer_arch_session *sess);
[[nodiscard]] enum geist_status
transformer_checkpoint_restore(struct transformer_arch_session *sess, size_t slot);

/* The KV-cache bytes per position of a layout on this model (#625): what
 * transformer_kv_bytes_per_token and transformer_plan both report. */
[[nodiscard]] enum geist_status transformer_kv_bytes_for(size_t *out_bytes,
                                                         const struct transformer_arch_state *st,
                                                         const struct transformer_kv_layout  *kl);

/* The KV-cache bytes per position of this session (#622), from the same
 * geometry and resolved KV mode alloc_kv_caches sizes the caches by. */
[[nodiscard]] enum geist_status
transformer_kv_bytes_per_token(size_t *out_bytes, const struct transformer_arch_session *sess);

/* Apply per-session opts. Called by the engine from geist_session_create.
 * Re-seeds the RNG; (re)allocates the sampler workspace if the opts
 * request a non-greedy mode — that allocation can fail (GEIST_E_OOM). */
[[nodiscard]] enum geist_status
transformer_session_apply_opts(struct transformer_arch_session *sess,
                               const struct geist_session_opts *opts);

/* Decode ahead (#590, step.c; struct transformer_ahead). _ok: a forward at
 * position `pos` may be committed ahead now. _launch commits the forward of
 * next_token_pending without waiting (chained: behind the one in flight,
 * its token read on the device) and returns its ticket and slot; on a
 * failure the session stops decoding ahead and nothing a reader sees has
 * changed. _adopt makes the in-flight forward the session's, as the
 * forward run by settle would have; _drop waits for it and forgets it;
 * _home puts the session's own logits buffer back (no copy when the logits
 * are not valid). */
bool transformer_ahead_ok(const struct transformer_arch_session *sess, size_t pos);
[[nodiscard]] enum geist_status transformer_ahead_launch(struct transformer_arch_session *sess,
                                                         bool                             chained,
                                                         uint64_t                        *ticket,
                                                         unsigned                        *slot);
[[nodiscard]] enum geist_status transformer_ahead_adopt(struct transformer_arch_session *sess);
void                            transformer_ahead_drop(struct transformer_arch_session *sess);
[[nodiscard]] enum geist_status transformer_ahead_home(struct transformer_arch_session *sess);
void                            transformer_ahead_free(struct transformer_arch_session *sess);

/* Record the tokens about to fill positions [pos, pos + n) in tok_hist (#695);
 * `ids` nullptr records soft tokens. Positions past max_seq_len are not
 * recorded: the forward that would fill them fails its KV-room check. */
static inline void transformer_hist_put(struct transformer_arch_session *sess,
                                        size_t                           pos,
                                        size_t                           n,
                                        const geist_token_t             *ids) {
    if (sess->tok_hist == nullptr || pos > sess->max_seq_len || n > sess->max_seq_len - pos) {
        return;
    }
    for (size_t i = 0; i < n; i++) {
        sess->tok_hist[pos + i] = ids != nullptr ? ids[i] : -1;
    }
}

/* ---- Multi-session API -------------------------------------------------- *
 *
 * Each engine-level geist_session owns a transformer_arch_session (KV
 * cache, scratch pool, sampler RNG, spec scratch). Sessions carry their
 * model back-pointer; per-session ops receive the session explicitly, so
 * sessions on one model may run concurrently (one thread per session).
 * Session alloc/free are setup-phase: not thread-safe against each other
 * or against running sessions — see the contract in geist_arch.h.
 *
 * session_alloc fails (returns nullptr) if opts request a max_seq_len
 * larger than the model was created with: RoPE tables and geometry are
 * frozen at state_create. */
[[nodiscard]] struct transformer_arch_session *
transformer_session_alloc(struct transformer_arch_state   *state,
                          const struct geist_session_opts *opts);

void transformer_session_free(struct transformer_arch_state   *state,
                              struct transformer_arch_session *sess);

/* The model-owned session state_create installs; vtable wrappers resolve
 * session == nullptr to this. */
struct transformer_arch_session *transformer_default_session(struct transformer_arch_state *state);

/* The arch vtable's opaque handles (<geist_arch.h>, #347) are these two
 * structs; these are the only casts between them. */
struct geist_arch_state;
struct geist_arch_session;

static inline struct transformer_arch_state *tf_state(struct geist_arch_state *h) {
    return (struct transformer_arch_state *) h;
}

static inline const struct transformer_arch_state *tf_cstate(const struct geist_arch_state *h) {
    return (const struct transformer_arch_state *) h;
}

static inline struct geist_arch_state *tf_state_handle(struct transformer_arch_state *st) {
    return (struct geist_arch_state *) st;
}

static inline const struct geist_arch_state *
tf_cstate_handle(const struct transformer_arch_state *st) {
    return (const struct geist_arch_state *) st;
}

static inline struct transformer_arch_session *tf_sess(struct geist_arch_session *h) {
    return (struct transformer_arch_session *) h;
}

static inline const struct transformer_arch_session *tf_csess(const struct geist_arch_session *h) {
    return (const struct transformer_arch_session *) h;
}

static inline struct geist_arch_session *tf_sess_handle(struct transformer_arch_session *sess) {
    return (struct geist_arch_session *) sess;
}

#endif /* GEIST_INTERNAL_ARCH_TRANSFORMER_STATE_V2_H */
