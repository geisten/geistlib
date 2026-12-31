/*
 * src/archs/transformer/families/qwen35.c - the Qwen3.5 / 3.6 / 3.8 hybrid unit.
 *
 * Layer: ARCHITECTURE.
 *
 * Dense hybrids (incl. Ternary-Bonsai-2-27B): most layers mix tokens with a
 * gated DeltaNet (layer.c dispatches those to the DeltaNet block), every
 * few layers is full attention with per-head QK-norm, partial RoPE and an
 * output gate (q_proj emits query and gate; attn *= sigmoid(gate)); SwiGLU
 * FFN; optional prism Hadamard rotation; trailing MTP block(s).
 *
 *   h_post_attn = h_in + o_proj(gate(attention(rope(qk_norm(qkv(norm(h_in)))))))
 *   h_out       = blk_ffn_swiglu(h_post_attn)
 *
 * The output gate and the rotation are model features the blocks apply.
 *
 * Removing the family is this file and its line in family_list.h (make
 * check-static builds it alone, #345); the DeltaNet block and the MTP
 * drafter, which only this family uses, can go after it.
 */
#define GEIST_INTERNAL_ARCH_LAYER

#include "../arch_family.h"
#include "../forward/blocks.h"
#include "../weight_load.h"
#include "../weight_load/internal.h"

#include "gguf_reader.h"
#include "heap.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- qwen35 (Qwen3.5/3.6/3.8 hybrid) ----------------------------------- */
/*
 * Hybrid token-mixer stack: with full_attention_interval N (default 4),
 * layer i is softmax attention iff (i+1) % N == 0, else gated DeltaNet
 * (recurrent conv + delta-rule state — see forward/layer_deltanet.c).
 * The attention layers are standard GQA with QK-norm, partial NEOX RoPE
 * (rope.dimension_count of head_dim, theta 1e7) and a sigmoid output
 * gate fed by a joint q+gate projection (has_attn_output_gate).
 *
 * block_count INCLUDES nextn_predict_layers trailing MTP block(s). They
 * are not part of the autoregressive stack: n_layers excludes them and
 * n_mtp_layers records them for separate loading/execution.
 *
 * GGUF norm weights arrive with the zero-centered (+1) already baked in
 * by the converter, so the standard rmsnorm path is correct as-is.
 */
static void
populate_q35(struct gguf_ctx *gguf, const char *arch, struct transformer_arch_state *st) {
    char key[96];
#define Q35_KEY(k) (snprintf(key, sizeof key, "%s.%s", arch, k), key)
    st->config.has_qk_norms         = true;
    st->config.has_attn_output_gate = true;
    st->config.ffn_activation       = GEIST_FFN_SWIGLU;

    family_populate_common(gguf, arch, nullptr, st);
    st->vocab_size = family_vocab_size(gguf, arch, nullptr); /* no <arch>.vocab_size key */
    uint32_t nextn = 0;
    gguf_get_meta_u32(gguf, Q35_KEY("nextn_predict_layers"), &nextn);
    if (nextn < st->n_layers) {
        st->n_mtp_layers = nextn;
        st->n_layers -= nextn;
    } else if (nextn != 0) {
        /* Make malformed geometry fail in state_create instead of treating
         * MTP blocks as autoregressive layers. */
        st->n_layers     = 0;
        st->n_mtp_layers = nextn;
    }
    /* DeltaNet geometry. GGUF key mapping (#281): state_size =
     * head_k (= head_v), group_count = n_k_heads, time_step_rank =
     * n_v_heads, inner_size = n_v_heads * head_v. */
    uint32_t u;
    if (gguf_get_meta_u32(gguf, Q35_KEY("ssm.group_count"), &u))
        st->config.dn_n_k_heads = u;
    if (gguf_get_meta_u32(gguf, Q35_KEY("ssm.time_step_rank"), &u))
        st->config.dn_n_v_heads = u;
    if (gguf_get_meta_u32(gguf, Q35_KEY("ssm.state_size"), &u))
        st->config.dn_head_k = u;
    if (gguf_get_meta_u32(gguf, Q35_KEY("ssm.inner_size"), &u) && st->config.dn_n_v_heads > 0)
        st->config.dn_head_v = u / st->config.dn_n_v_heads;
    if (gguf_get_meta_u32(gguf, Q35_KEY("ssm.conv_kernel"), &u))
        st->config.dn_conv_kernel = u;
#undef Q35_KEY
}

static void populate_qwen35(struct gguf_ctx *gguf, struct transformer_arch_state *st) {
    populate_q35(gguf, "qwen35", st);
}

/* `ff_key`: the FFN width's key, the dense FFN's or one expert's. */
static bool
populate_layers_q35(struct transformer_arch_state *st, const char *arch, const char *ff_key) {
    char key[96];
#define Q35_KEY(k) (snprintf(key, sizeof key, "%s.%s", arch, k), key)
    struct gguf_ctx *g = (struct gguf_ctx *) st->gguf;

    uint32_t head_dim = 0, intermediate = 0, rot = 0, interval = 4;
    float    freq_base = 10000000.0f;
    if (g != nullptr) {
        gguf_get_meta_u32(g, Q35_KEY("attention.key_length"), &head_dim);
        gguf_get_meta_u32(g, Q35_KEY(ff_key), &intermediate);
        gguf_get_meta_u32(g, Q35_KEY("rope.dimension_count"), &rot);
        gguf_get_meta_u32(g, Q35_KEY("full_attention_interval"), &interval);
        gguf_get_meta_f32(g, Q35_KEY("rope.freq_base"), &freq_base);
    }
    if (head_dim == 0 || intermediate == 0 || interval == 0 || rot == 0 || rot > head_dim ||
        st->config.dn_n_k_heads == 0 || st->config.dn_n_v_heads == 0 || st->config.dn_head_k == 0 ||
        st->config.dn_head_v == 0 || st->config.dn_conv_kernel < 2) {
        return false;
    }
    /* Optional explicit bool array overrides the interval formula. */
    uint32_t       rec_vt = 0;
    uint64_t       rec_n  = 0;
    const uint8_t *rec    = nullptr;
    if (g != nullptr &&
        gguf_get_meta_array_info(g, Q35_KEY("attention.recurrent_layers"), &rec_vt, &rec_n, &rec)) {
        if (rec_vt != GGUF_META_VT_BOOL || rec_n < st->n_layers)
            rec = nullptr;
    }

    for (size_t i = 0; i < st->n_layers; i++) {
        struct transformer_layer_weights *L = &st->layers[i];
        st->config.rope_partial_block       = true; /* ggml layout, see arch_config.h */
        const bool is_attn = rec != nullptr ? rec[i] == 0 : ((i + 1) % (size_t) interval == 0);
        family_uniform_layer(st, i, head_dim, intermediate, freq_base, (int) rot, L);
        L->mixer = is_attn ? GEIST_MIXER_ATTN : GEIST_MIXER_DELTANET;
    }
    for (size_t i = 0; i < st->n_mtp_layers; i++) {
        family_uniform_layer(st,
                             st->n_layers + i,
                             head_dim,
                             intermediate,
                             freq_base,
                             (int) rot,
                             &st->mtp_layers[i].block);
    }
    return true;
#undef Q35_KEY
}

static bool populate_layers_qwen35(struct transformer_arch_state *st) {
    return populate_layers_q35(st, "qwen35", "feed_forward_length");
}

/* ---- Tensors ---------------------------------------------------------- */

/* A gated-DeltaNet layer's own tensors (the dn_* group). attn_norm and the
 * dense FFN are the generic set's. */
[[nodiscard]] static enum geist_status wire_deltanet(struct transformer_arch_state    *st,
                                                     struct gguf_ctx                  *gguf,
                                                     struct transformer_layer_weights *L) {
    const size_t d         = st->d_model;
    const size_t n_v       = st->config.dn_n_v_heads;
    const size_t key_dim   = st->config.dn_n_k_heads * st->config.dn_head_k;
    const size_t value_dim = n_v * st->config.dn_head_v;
    const size_t conv_dim  = 2 * key_dim + value_dim;
    const struct {
        const char          *suffix;
        size_t               n_out, n_in; /* n_in 0: a norm-like vector of n_out */
        struct geist_tensor *view;
        struct geist_weight *w;
    } tensors[] = {
            {"attn_qkv.weight", conv_dim, d, &L->dn_qkv, &L->dn_qkv_w},
            {"attn_gate.weight", value_dim, d, &L->dn_z, &L->dn_z_w},
            {"ssm_conv1d.weight", conv_dim * st->config.dn_conv_kernel, 0, &L->dn_conv, nullptr},
            {"ssm_beta.weight", n_v, d, &L->dn_beta, &L->dn_beta_w},
            {"ssm_alpha.weight", n_v, d, &L->dn_alpha, &L->dn_alpha_w},
            {"ssm_a", n_v, 0, &L->dn_a, nullptr},
            {"ssm_dt.bias", n_v, 0, &L->dn_dt_bias, nullptr},
            {"ssm_norm.weight", st->config.dn_head_v, 0, &L->dn_norm, nullptr},
            {"ssm_out.weight", d, value_dim, &L->dn_out, &L->dn_out_w},
    };
    char name[64];
    for (size_t i = 0; i < sizeof tensors / sizeof tensors[0]; i++) {
        snprintf(name, sizeof name, "blk.%d.%s", L->layer_idx, tensors[i].suffix);
        enum geist_status s =
                tensors[i].n_in == 0
                        ? load_layer_norm(st, gguf, L, name, tensors[i].n_out, tensors[i].view)
                        : load_layer_matrix(st,
                                            gguf,
                                            L,
                                            name,
                                            tensors[i].n_out,
                                            tensors[i].n_in,
                                            false,
                                            tensors[i].view,
                                            tensors[i].w);
        if (s != GEIST_OK)
            return s;
    }
    return GEIST_OK;
}

/* The pre-FFN norm under its HF name, post_attention_norm (the qwen35
 * converter writes no ffn_norm; an attention layer takes ffn_norm where a
 * GGUF has one); then a DeltaNet layer's mixer, or an attention layer's
 * q_proj, which jointly produces query and gate: 2x rows, per head
 * [query(hd) | gate(hd)] (has_attn_output_gate). Also the MTP block's. */
[[nodiscard]] static enum geist_status qwen35_wire_layer(struct transformer_arch_state    *st,
                                                         struct gguf_ctx                  *gguf,
                                                         struct transformer_layer_weights *L) {
    const bool dn = L->mixer == GEIST_MIXER_DELTANET;
    char       name[64];
    snprintf(name, sizeof name, "blk.%d.ffn_norm.weight", L->layer_idx);
    if (dn || gguf_get_tensor(gguf, name) == nullptr) {
        snprintf(name, sizeof name, "blk.%d.post_attention_norm.weight", L->layer_idx);
    }
    enum geist_status s = load_layer_norm(st, gguf, L, name, st->d_model, &L->ffn_norm);
    if (s != GEIST_OK || dn) {
        return s == GEIST_OK ? wire_deltanet(st, gguf, L) : s;
    }
    snprintf(name, sizeof name, "blk.%d.attn_q.weight", L->layer_idx);
    return load_layer_matrix(
            st, gguf, L, name, 2 * L->q_out, st->d_model, false, &L->q_proj, &L->q_proj_w);
}

/* ---- Session state ---------------------------------------------------- */

/* Gated-DeltaNet recurrent state: backend buffers per DELTANET layer —
 * conv history (kernel-1 x conv_dim) + delta state S (n_v_heads x head_k x
 * head_v). Zero-initialized = empty sequence. */
[[nodiscard]] static enum geist_status alloc_deltanet_state(struct transformer_arch_session *sess,
                                                            size_t                           n_dn) {
    const struct transformer_arch_state *st        = sess->model;
    struct geist_backend                *be        = st->backend;
    const size_t                         key_dim   = st->config.dn_n_k_heads * st->config.dn_head_k;
    const size_t                         value_dim = st->config.dn_n_v_heads * st->config.dn_head_v;
    const size_t                         conv_dim  = 2 * key_dim + value_dim;
    const size_t                         conv_n    = (st->config.dn_conv_kernel - 1) * conv_dim;
    const size_t s_n    = st->config.dn_n_v_heads * st->config.dn_head_k * st->config.dn_head_v;
    sess->dn_conv_state = heap_alloc_aligned(st->n_layers * sizeof(*sess->dn_conv_state), 64);
    sess->dn_S          = heap_alloc_aligned(st->n_layers * sizeof(*sess->dn_S), 64);
    /* The second state of a session that decodes ahead (#590): the slots
     * here, the buffers at its first such step (step.c). */
    sess->ahead.dn_conv = heap_calloc_array_aligned(struct geist_buffer *, st->n_layers);
    sess->ahead.dn_S    = heap_calloc_array_aligned(struct geist_buffer *, st->n_layers);
    if (sess->dn_conv_state == nullptr || sess->dn_S == nullptr || sess->ahead.dn_conv == nullptr ||
        sess->ahead.dn_S == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "transformer: dn state alloc failed");
        return GEIST_E_OOM;
    }
    memset(sess->dn_conv_state, 0, st->n_layers * sizeof(*sess->dn_conv_state));
    memset(sess->dn_S, 0, st->n_layers * sizeof(*sess->dn_S));
    enum geist_status s;
    for (size_t li = 0; li < st->n_layers; li++) {
        if (st->layers[li].mixer != GEIST_MIXER_DELTANET)
            continue;
        s = be->desc->vtbl->buffer_create(be,
                                          conv_n * sizeof(float),
                                          GEIST_BUFFER_KV_CACHE,
                                          GEIST_MEMORY_AUTO,
                                          &sess->dn_conv_state[li]);
        if (s == GEIST_OK) {
            s = be->desc->vtbl->buffer_create(be,
                                              s_n * sizeof(float),
                                              GEIST_BUFFER_KV_CACHE,
                                              GEIST_MEMORY_AUTO,
                                              &sess->dn_S[li]);
        }
        if (s != GEIST_OK || sess->dn_conv_state[li] == nullptr || sess->dn_S[li] == nullptr) {
            geist_backend_set_error(be, GEIST_E_OOM, "transformer: dn state alloc failed");
            return GEIST_E_OOM;
        }
        s = transformer_dn_state_zero(be, sess->dn_conv_state[li], conv_n * sizeof(float));
        if (s == GEIST_OK) {
            s = transformer_dn_state_zero(be, sess->dn_S[li], s_n * sizeof(float));
        }
        if (s != GEIST_OK) {
            geist_backend_set_error(be, s, "transformer: dn state init failed");
            return s;
        }
    }
    /* Only the host mixer reads the state as dn_fresh says; a backend's
     * deltanet_mix gets buffers that hold the zeros. */
    if (geist_backend_fused_tbl(be)->deltanet_mix == nullptr) {
        sess->dn_fresh = heap_alloc_array_aligned(bool, st->n_layers);
        if (sess->dn_fresh == nullptr) {
            geist_backend_set_error(be, GEIST_E_OOM, "transformer: dn state alloc failed");
            return GEIST_E_OOM;
        }
        for (size_t li = 0; li < st->n_layers; li++)
            sess->dn_fresh[li] = sess->dn_S[li] != nullptr;
    }
    /* Speculative-decode transaction snapshot (#463): one backend buffer per
     * state kind, all n_dn layers concatenated, allocated once here rather
     * than lazily on the first verify. On-device (vtbl->buffer_copy) so a
     * snapshot/restore never visits host memory on batched-submit GPUs. */
    /* Device-local (#192): only device copies touch them, and on a discrete
     * GPU a host-visible snapshot crossed the bus on every verify. */
    s = be->desc->vtbl->buffer_create(be,
                                      n_dn * conv_n * sizeof(float),
                                      GEIST_BUFFER_SCRATCH,
                                      GEIST_MEMORY_DEVICE,
                                      &sess->dn_txn_conv_buf);
    if (s == GEIST_OK) {
        s = be->desc->vtbl->buffer_create(be,
                                          n_dn * s_n * sizeof(float),
                                          GEIST_BUFFER_SCRATCH,
                                          GEIST_MEMORY_DEVICE,
                                          &sess->dn_txn_S_buf);
    }
    if (s != GEIST_OK) {
        geist_backend_set_error(be, s, "transformer: DeltaNet transaction alloc failed");
    }
    return s;
}

/* Scratch slabs of their own (not pool slots, see arch_state.h): the joint
 * q+gate projection and the saved gate of the attention layers, and the
 * DeltaNet projection outputs when the model has DeltaNet layers. */
[[nodiscard]] static enum geist_status alloc_qwen35_scratch(struct transformer_arch_session *sess,
                                                            size_t                           n_dn) {
    const struct transformer_arch_state *st        = sess->model;
    struct geist_backend                *be        = st->backend;
    const size_t                         m         = sess->m_max;
    const size_t                         key_dim   = st->config.dn_n_k_heads * st->config.dn_head_k;
    const size_t                         value_dim = st->config.dn_n_v_heads * st->config.dn_head_v;
    size_t                               q_out_max = 0;
    for (size_t li = 0; li < st->n_layers; li++)
        if (st->layers[li].q_out > q_out_max)
            q_out_max = st->layers[li].q_out;
    const struct {
        bool                  want;
        size_t                floats;
        struct geist_buffer **out;
    } bufs[] = {
            {true, m * 2 * q_out_max, &sess->qgate_joint},
            {true, m * q_out_max, &sess->qgate_gate},
            {n_dn > 0, m * (2 * key_dim + value_dim), &sess->dn_scratch_qkv},
            {n_dn > 0, m * value_dim, &sess->dn_scratch_z},
            {n_dn > 0, m * st->config.dn_n_v_heads, &sess->dn_scratch_b},
            {n_dn > 0, m * st->config.dn_n_v_heads, &sess->dn_scratch_a},
    };
    /* These slabs hold m_max rows: at the MoE chunk of 512 (#163) 4-16 MiB
     * each. Host-visible, the first sessions' fit the BAR window (VRAM the
     * host can map) and every later one's landed in system memory, where
     * each batched decode step (#245) read and wrote them over PCIe: 8
     * sessions of Qwen3.6-35B-A3B on an RTX 2080 Ti ran at 87 tok/s at
     * m_max 512 against 111 at 64. So a slab the window no longer holds
     * goes to device memory when the session's scratch pool is device-local
     * (#488); one that fits stays where it was. Only the host fallbacks map
     * them, and scratch_device_wanted rules those out: the q/gate split and
     * the sigmoid gate run on the backend, and a DeltaNet mixer the backend
     * declines cannot run on a device-only recurrent state anyway
     * (exec_plan.c). */
    const bool device = sess->scratch_device && sess->scratch_dev_pool_buf != nullptr &&
                        be->desc->vtbl->fast_host_bytes != nullptr;
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) {
        if (!bufs[i].want)
            continue;
        const size_t      bytes = bufs[i].floats * sizeof(float);
        enum geist_status s =
                device && be->desc->vtbl->fast_host_bytes(be) < bytes
                        ? be->desc->vtbl->buffer_create(
                                  be, bytes, GEIST_BUFFER_SCRATCH, GEIST_MEMORY_DEVICE, bufs[i].out)
                        : transformer_scratch_alloc(be, bytes, bufs[i].out);
        if (s != GEIST_OK)
            return s;
    }
    return GEIST_OK;
}

/* The MTP attention block is not part of the target stack and must not
 * alias its cache. One dense cache is modest compared with the 27B weights
 * and gives the draft head an unambiguous correctness baseline before
 * optional cache quantization is considered. */
[[nodiscard]] static enum geist_status alloc_mtp_state(struct transformer_arch_session *sess) {
    const struct transformer_arch_state *st = sess->model;
    struct geist_backend                *be = st->backend;
    const size_t kv_elems = sess->max_seq_len * st->n_kv_heads * st->mtp_layers[0].block.head_dim;
    const size_t hidden_bytes = sess->m_max * st->d_model * sizeof(float);
    enum geist_status s       = be->desc->vtbl->buffer_create(be,
                                                              kv_elems * sizeof(float),
                                                              GEIST_BUFFER_KV_CACHE,
                                                              GEIST_MEMORY_AUTO,
                                                              &sess->mtp_k_cache);
    if (s == GEIST_OK)
        s = be->desc->vtbl->buffer_create(be,
                                          kv_elems * sizeof(float),
                                          GEIST_BUFFER_KV_CACHE,
                                          GEIST_MEMORY_AUTO,
                                          &sess->mtp_v_cache);
    if (s == GEIST_OK)
        s = transformer_scratch_alloc(be, hidden_bytes, &sess->mtp_embed);
    if (s == GEIST_OK)
        s = transformer_scratch_alloc(be, hidden_bytes, &sess->mtp_hidden_norm);
    if (s == GEIST_OK)
        s = transformer_scratch_alloc(be, 2 * hidden_bytes, &sess->mtp_concat);
    if (s != GEIST_OK)
        return s;
    sess->mtp_pending_h      = heap_alloc_aligned(st->d_model * sizeof(float), 64);
    sess->mtp_target_raw     = heap_alloc_aligned(sess->m_max * st->d_model * sizeof(float), 64);
    sess->mtp_target_shifted = heap_alloc_aligned(sess->m_max * st->d_model * sizeof(float), 64);
    sess->mtp_txn_pending_h  = heap_alloc_aligned(st->d_model * sizeof(float), 64);
    if (sess->mtp_pending_h == nullptr || sess->mtp_target_raw == nullptr ||
        sess->mtp_target_shifted == nullptr || sess->mtp_txn_pending_h == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "transformer: MTP host state alloc failed");
        return GEIST_E_OOM;
    }
    memset(sess->mtp_pending_h, 0, st->d_model * sizeof(float));
    memset(sess->mtp_txn_pending_h, 0, st->d_model * sizeof(float));
    sess->mtp_kv_len = 0;
    return GEIST_OK;
}

[[nodiscard]] static enum geist_status qwen35_session_alloc(struct transformer_arch_session *sess) {
    const struct transformer_arch_state *st   = sess->model;
    size_t                               n_dn = 0;
    for (size_t li = 0; li < st->n_layers; li++)
        if (st->layers[li].mixer == GEIST_MIXER_DELTANET)
            n_dn++;
    enum geist_status s = n_dn > 0 ? alloc_deltanet_state(sess, n_dn) : GEIST_OK;
    if (s == GEIST_OK)
        s = alloc_qwen35_scratch(sess, n_dn);
    if (s == GEIST_OK && st->n_mtp_layers > 0)
        s = alloc_mtp_state(sess);
    return s;
}

/* Destroy every set buffer of a per-layer array and free the array. */
static void
free_layer_buffers(struct geist_backend *be, size_t n_layers, struct geist_buffer ***arr) {
    if (*arr == nullptr)
        return;
    for (size_t li = 0; li < n_layers; li++)
        transformer_buffer_release(be, &(*arr)[li]);
    void *p = *arr;
    safe_free(&p);
    *arr = nullptr;
}

static void qwen35_session_free(struct transformer_arch_session *sess) {
    struct geist_backend *be = sess->model->backend;
    free_layer_buffers(be, sess->model->n_layers, &sess->dn_conv_state);
    free_layer_buffers(be, sess->model->n_layers, &sess->dn_S);
    free_layer_buffers(be, sess->model->n_layers, &sess->ahead.dn_conv);
    free_layer_buffers(be, sess->model->n_layers, &sess->ahead.dn_S);
    sess->dn_prefill_ws_floats = 0;
    void *host[]               = {
            sess->dn_prefill_ws,
            sess->dn_fresh,
            sess->dn_txn_ids,
            sess->mtp_pending_h,
            sess->mtp_target_raw,
            sess->mtp_target_shifted,
            sess->mtp_txn_pending_h,
            sess->ple_ring,
            sess->ple_ring_pos,
    };
    for (size_t i = 0; i < sizeof host / sizeof host[0]; i++)
        safe_free(&host[i]);
    sess->dn_prefill_ws          = nullptr;
    sess->dn_fresh               = nullptr;
    sess->dn_txn_ids             = nullptr;
    sess->mtp_pending_h          = nullptr;
    sess->mtp_target_raw         = nullptr;
    sess->mtp_target_shifted     = nullptr;
    sess->mtp_txn_pending_h      = nullptr;
    sess->ple_ring               = nullptr;
    sess->ple_ring_pos           = nullptr;
    struct geist_buffer **bufs[] = {
            &sess->qgate_joint,
            &sess->qgate_gate,
            &sess->dn_scratch_qkv,
            &sess->dn_scratch_z,
            &sess->dn_scratch_b,
            &sess->dn_scratch_a,
            &sess->dn_txn_conv_buf,
            &sess->dn_txn_S_buf,
            &sess->dn_row_conv_buf,
            &sess->dn_row_S_buf,
            &sess->ckpt_conv_buf,
            &sess->ckpt_S_buf,
            &sess->mtp_k_cache,
            &sess->mtp_v_cache,
            &sess->mtp_embed,
            &sess->mtp_hidden_norm,
            &sess->mtp_concat,
    };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        transformer_buffer_release(be, bufs[i]);
}

/* ---- Forward ---------------------------------------------------------- */

/* blk_qkv splits the joint q+gate, blk_o_proj applies the sigmoid gate.
 * Also the MTP block's attention (forward/layer.c, with an empty plan). */
[[nodiscard]] static enum geist_status
qwen35_attention_block(struct transformer_layer_forward_ctx *ctx) {
    struct transformer_layer_weights *L = ctx->L;
    return blk_attention(
            ctx, &L->q_norm, &L->k_norm, 1.0f / sqrtf((float) ctx->hd), nullptr, false);
}

/* ---- Registry entry --------------------------------------------------- */

TRANSFORMER_FAMILY(qwen35,
                   populate_qwen35,
                   populate_layers_qwen35,
                   qwen35_attention_block,
                   blk_ffn_swiglu,
                   .decode_batch = TRANSFORMER_DECODE_BATCH_GATED_ATTN,
                   .rotation     = true,
                   /* 27B weights (Ternary-Bonsai-2-27B, Qwen3.5-27B) dequantized once
                    * per chunk are the prefill's cost: twice the chunk from 4 GiB on
                    * (256 is no better than 128). */
                   .prefill_delta = {.from_bytes = (size_t) 4 << 30, .m_max_rows = 64},
                   .wire_layer    = qwen35_wire_layer,
                   .session_alloc = qwen35_session_alloc,
                   .session_free  = qwen35_session_free);

/* ---- qwen35moe (Qwen3.5/3.6 MoE hybrid, #169) ------------------------- */
/*
 * The qwen35 stack with blk_moe_ffn in place of the dense FFN: a softmax
 * router over expert_count experts of width expert_feed_forward_length,
 * the expert_used_count best renormalised (expert_weights_norm, default
 * true, as llama.cpp builds it), plus a shared expert every token runs,
 * weighted sigmoid(x . ffn_gate_inp_shexp). The shared expert must have
 * the routed experts' width: blk_moe_ffn runs it as one more expert.
 */
static void populate_qwen35moe(struct gguf_ctx *gguf, struct transformer_arch_state *st) {
    populate_q35(gguf, "qwen35moe", st);
    family_populate_moe(gguf, "qwen35moe", st);
    uint32_t u;
    /* A shared expert by its key or, without one, by its tensors: never
     * dropped silently (its width then is the experts', which the load's
     * shape check holds it to). */
    st->config.moe_n_shared =
            (gguf_get_meta_u32(gguf, "qwen35moe.expert_shared_feed_forward_length", &u) && u > 0) ||
            gguf_get_tensor(gguf, "blk.0.ffn_gate_inp_shexp.weight") != nullptr;
}

static bool populate_layers_qwen35moe(struct transformer_arch_state *st) {
    struct gguf_ctx                *g  = (struct gguf_ctx *) st->gguf;
    const struct geist_arch_config *c  = &st->config;
    uint32_t                        ff = 0, shared_ff = 0;
    if (g != nullptr) {
        gguf_get_meta_u32(g, "qwen35moe.expert_feed_forward_length", &ff);
        if (!gguf_get_meta_u32(g, "qwen35moe.expert_shared_feed_forward_length", &shared_ff))
            shared_ff = ff;
    }
    if (!family_moe_ok(c) || (c->moe_n_shared > 0 && shared_ff != ff)) {
        return false;
    }
    return populate_layers_q35(st, "qwen35moe", "expert_feed_forward_length");
}

[[nodiscard]] static enum geist_status qwen35moe_wire_layer(struct transformer_arch_state    *st,
                                                            struct gguf_ctx                  *gguf,
                                                            struct transformer_layer_weights *L) {
    enum geist_status s = qwen35_wire_layer(st, gguf, L);
    return s == GEIST_OK ? moe_wire_layer(st, gguf, L, "qwen35moe") : s;
}

[[nodiscard]] static enum geist_status
qwen35moe_session_alloc(struct transformer_arch_session *sess) {
    enum geist_status s = qwen35_session_alloc(sess);
    return s == GEIST_OK ? moe_session_alloc(sess) : s;
}

static void qwen35moe_session_free(struct transformer_arch_session *sess) {
    moe_session_free(sess);
    qwen35_session_free(sess);
}

TRANSFORMER_FAMILY(qwen35moe,
                   populate_qwen35moe,
                   populate_layers_qwen35moe,
                   qwen35_attention_block,
                   blk_moe_ffn,
                   .decode_batch  = TRANSFORMER_DECODE_BATCH_GATED_ATTN,
                   .rotation      = true,
                   .wire_layer    = qwen35moe_wire_layer,
                   .session_alloc = qwen35moe_session_alloc,
                   .session_free  = qwen35moe_session_free,
                   /* As qwen3moe: an MoE amplifies KV quantization error (#48, #53). */
                   .kv_auto         = GEIST_KV_F16,
                   .kv_int4_instead = GEIST_KV_F16);

/* ---- qwen4exp (Qwen4-35B-A3B; Qwen3.8-Flash-Next's architecture) ------- */
/*
 * The qwen35moe stack with three changes (llama.cpp src/models/qwen4exp.cpp):
 *
 *   - hyper-connections: hc residual streams of HIDDEN in place of the
 *     residual and its pre-norms. Before each block a mixer collapses them
 *     to one row, x = mean_s(norm_s(R_s) * sigmoid(up(silu(down(.)/hc)))_s),
 *     the block runs on x, and every stream adds 2*sigmoid(inject_s) times
 *     its output. A last mixer is the output norm.
 *   - an n-gram embedding read at one DeltaNet layer (forward/qwen4exp.c).
 *   - the DeltaNet output gate is sigmoid(z).
 *
 * Its attention layers are QSA: a block indexer picks the top 2048 tokens.
 * At most 2048 visible tokens it picks every one of them, so dense causal
 * attention computes the same thing; the window is capped there until the
 * indexer is in. The MTP head and the vision tower are separate
 * files and are not loaded. Every backend: Vulkan has the residual's
 * steps as kernels and splits the experts between the CPU and the card
 * (moe_gpu.c); elsewhere the residual, and everywhere the n-gram stage, run
 * on the host. Metal has no sigmoid DeltaNet gate (its mix is the host's)
 * and no kernels for the residual yet: its prefill is ahead of the CPU's,
 * its decode step, a wait for the card at every host stage, behind it.
 */

constexpr size_t QWEN4EXP_DENSE_MAX = 2048; /* indexer.top_k: QSA == dense up to here */

/* Element i of a numeric metadata array, any integer type; false if absent. */
static bool q4x_meta_u64(struct gguf_ctx *g, const char *key, size_t n, uint64_t out[static n]) {
    uint32_t       vt  = 0;
    uint64_t       cnt = 0;
    const uint8_t *p   = nullptr;
    if (!gguf_get_meta_array_info(g, key, &vt, &cnt, &p) || cnt < n)
        return false;
    for (size_t i = 0; i < n; i++) {
        const size_t w = vt == GGUF_META_VT_U32 || vt == GGUF_META_VT_I32   ? 4
                         : vt == GGUF_META_VT_U64 || vt == GGUF_META_VT_I64 ? 8
                                                                            : 0;
        if (w == 0)
            return false;
        uint32_t v32 = 0;
        if (w == 4) {
            memcpy(&v32, p + i * 4, 4);
            out[i] = v32;
        } else {
            memcpy(&out[i], p + i * 8, 8);
        }
    }
    return true;
}

static void populate_qwen4exp(struct gguf_ctx *gguf, struct transformer_arch_state *st) {
    populate_q35(gguf, "qwen4exp", st);
    /* A file may carry the MTP block (Ternary-Bonsai-3 does): it is not
     * loaded, as when it comes in a file of its own. */
    st->n_mtp_layers = 0;
    family_populate_moe(gguf, "qwen4exp", st);
    st->config.moe_n_shared = gguf_get_tensor(gguf, "blk.0.ffn_gate_inp_shexp.weight") != nullptr;
    st->config.dn_gate_sigmoid = true;
    st->config.no_output_norm  = true;
    uint32_t u                 = 0;
    if (gguf_get_meta_u32(gguf, "qwen4exp.hyper_connection.count", &u))
        st->config.hc = u;
    if (gguf_get_meta_u32(gguf, "qwen4exp.hyper_connection.low_rank", &u))
        st->config.hc_rank = u;

    /* The n-gram embedding; any key missing leaves ngram_table null and
     * populate_layers refuses the file. */
    struct ple_ngram        *ng     = &st->ngram;
    static const char *const keys[] = {"qwen4exp.ple.ngram_size",
                                       "qwen4exp.ple.heads_per_ngram",
                                       "qwen4exp.ple.eos_token_id",
                                       "qwen4exp.ple.conv_kernel",
                                       "qwen4exp.embedding_length_per_layer_input"};
    uint32_t                 v[5]   = {};
    uint64_t                 layer[1];
    for (size_t i = 0; i < 5; i++)
        if (!gguf_get_meta_u32(gguf, keys[i], &v[i]))
            return;
    const uint64_t ngram = v[0], per = v[1], eos = v[2], kern = v[3], dim = v[4];
    if (!q4x_meta_u64(gguf, "qwen4exp.ple.layers", 1, layer) || ngram < 2 ||
        ngram > PLE_NGRAM_MAX || per == 0 || (ngram - 1) * per > PLE_NGRAM_HEADS_MAX ||
        eos > INT32_MAX || kern == 0 || dim == 0)
        return;
    const uint64_t img   = gguf_get_meta_u32(gguf, "qwen4exp.ple.image_token_id", &u) ? u : eos;
    const size_t   heads = (size_t) ((ngram - 1) * per);
    uint64_t       off[PLE_NGRAM_HEADS_MAX], voc[PLE_NGRAM_HEADS_MAX];
    if (!q4x_meta_u64(gguf, "qwen4exp.ple.layer_multipliers", (size_t) ngram, ng->mult) ||
        !q4x_meta_u64(gguf, "qwen4exp.ple.head_offsets", heads, off) ||
        !q4x_meta_u64(gguf, "qwen4exp.ple.head_vocab_sizes", heads, voc))
        return;
    uint64_t rows_needed = 0;
    for (size_t h = 0; h < heads; h++) {
        if (voc[h] == 0 || off[h] > INT32_MAX || voc[h] > INT32_MAX - off[h])
            return;
        ng->offset[h] = (uint32_t) off[h];
        ng->vocab[h]  = (uint32_t) voc[h];
        if (off[h] + voc[h] > rows_needed)
            rows_needed = off[h] + voc[h];
    }
    const struct gguf_tensor_t *t = gguf_get_tensor(gguf, "per_layer_token_embd.weight");
    if (t == nullptr || gguf_tensor_rank(t) != 2 || t->dims[0] != dim || t->dims[1] < rows_needed ||
        gguf_get_tensor(gguf, "per_layer_token_embd.scale") != nullptr /* FP8: not yet */)
        return;
    ng->ngram                    = (size_t) ngram;
    ng->heads_per_gram           = (size_t) per;
    ng->eos                      = (int32_t) eos;
    st->config.ngram_layer       = (int) layer[0];
    st->config.ngram_head_dim    = (size_t) dim;
    st->config.ngram_conv_kernel = (size_t) kern;
    st->config.ngram_image_token = (int32_t) img;
    st->ngram_table              = t;
}

static bool populate_layers_qwen4exp(struct transformer_arch_state *st) {
    const struct geist_arch_config *c = &st->config;
    if (!family_moe_ok(c) || c->moe_n_shared == 0 || c->hc < 2 || c->hc > 16 || c->hc_rank == 0 ||
        st->ngram_table == nullptr || c->ngram_layer < 0 || (size_t) c->ngram_layer >= st->n_layers)
        return false;
    if (!populate_layers_q35(st, "qwen4exp", "expert_feed_forward_length"))
        return false;
    /* ponytail: dense attention stands in for QSA, exact only up to the
     * indexer's top_k: the model's window is capped there until the
     * indexer is in. */
    if (st->max_seq_len > QWEN4EXP_DENSE_MAX)
        st->max_seq_len = QWEN4EXP_DENSE_MAX;
    /* The n-gram conv history is kept beside a DeltaNet layer's, as in the
     * reference, which refuses it elsewhere. */
    return st->layers[c->ngram_layer].mixer == GEIST_MIXER_DELTANET;
}

/* Two projections of one input the qwen4exp converter merges, blk.N.<merged>
 * = [a | b] by rows, or, in a file that keeps them apart (Ternary-Bonsai-3),
 * blk.N.<a> and blk.N.<b>. */
[[nodiscard]] static enum geist_status q4x_load_pair(struct transformer_arch_state    *st,
                                                     struct gguf_ctx                  *gguf,
                                                     struct transformer_layer_weights *L,
                                                     size_t                            n_in,
                                                     const size_t        rows[static 2],
                                                     const char         *merged,
                                                     const char         *a,
                                                     const char         *b,
                                                     struct geist_tensor views[static 2],
                                                     struct geist_weight weights[static 2]) {
    char name[64];
    snprintf(name, sizeof name, "blk.%d.%s.weight", L->layer_idx, merged);
    if (gguf_get_tensor(gguf, name) != nullptr)
        return load_layer_row_parts(st, gguf, L, name, 2, n_in, rows, views, weights);
    const char *const part[2] = {a, b};
    enum geist_status s       = GEIST_OK;
    for (size_t i = 0; i < 2 && s == GEIST_OK; i++) {
        snprintf(name, sizeof name, "blk.%d.%s.weight", L->layer_idx, part[i]);
        s = load_layer_matrix(st, gguf, L, name, rows[i], n_in, false, &views[i], &weights[i]);
    }
    return s;
}

/* One hyper-connection mixer's tensors: blk.N.hc_<which>_{norm,down_inject,up}. */
[[nodiscard]] static enum geist_status q4x_wire_mixer(struct transformer_arch_state    *st,
                                                      struct gguf_ctx                  *gguf,
                                                      struct transformer_layer_weights *L,
                                                      const char                       *which,
                                                      size_t                            m) {
    const size_t hc = st->config.hc, wide = hc * st->d_model, rank = st->config.hc_rank;
    char         name[64];
    snprintf(name, sizeof name, "blk.%d.hc_%s_norm.weight", L->layer_idx, which);
    enum geist_status s = load_layer_norm(st, gguf, L, name, wide, &L->hc_norm[m]);
    if (s == GEIST_OK) {
        char merged[32], down[32], inject[32];
        snprintf(merged, sizeof merged, "hc_%s_down_inject", which);
        snprintf(down, sizeof down, "hc_%s_down", which);
        snprintf(inject, sizeof inject, "hc_%s_inject", which);
        const size_t        rows[2]    = {rank, hc};
        struct geist_tensor views[2]   = {};
        struct geist_weight weights[2] = {};
        s = q4x_load_pair(st, gguf, L, wide, rows, merged, down, inject, views, weights);
        L->hc_down[m]     = views[0];
        L->hc_inject[m]   = views[1];
        L->hc_down_w[m]   = weights[0];
        L->hc_inject_w[m] = weights[1];
    }
    if (s == GEIST_OK) {
        snprintf(name, sizeof name, "blk.%d.hc_%s_up.weight", L->layer_idx, which);
        s = load_layer_matrix(st, gguf, L, name, wide, rank, false, &L->hc_up[m], &L->hc_up_w[m]);
    }
    return s;
}

/* A DeltaNet layer's tensors as the qwen4exp converter merges them:
 * attn_qkv_gate = [qkv | z], ssm_beta_alpha = [beta | alpha]. */
[[nodiscard]] static enum geist_status q4x_wire_deltanet(struct transformer_arch_state    *st,
                                                         struct gguf_ctx                  *gguf,
                                                         struct transformer_layer_weights *L) {
    const size_t        d         = st->d_model;
    const size_t        n_v       = st->config.dn_n_v_heads;
    const size_t        key_dim   = st->config.dn_n_k_heads * st->config.dn_head_k;
    const size_t        value_dim = n_v * st->config.dn_head_v;
    const size_t        conv_dim  = 2 * key_dim + value_dim;
    char                name[64];
    const size_t        qz_rows[2] = {conv_dim, value_dim};
    struct geist_tensor qz[2]      = {};
    struct geist_weight qz_w[2]    = {};
    enum geist_status   s          = q4x_load_pair(
            st, gguf, L, d, qz_rows, "attn_qkv_gate", "attn_qkv", "attn_gate", qz, qz_w);
    if (s != GEIST_OK)
        return s;
    L->dn_qkv = qz[0], L->dn_qkv_w = qz_w[0], L->dn_z = qz[1], L->dn_z_w = qz_w[1];
    const size_t        ba_rows[2] = {n_v, n_v};
    struct geist_tensor ba[2]      = {};
    struct geist_weight ba_w[2]    = {};
    s = q4x_load_pair(st, gguf, L, d, ba_rows, "ssm_beta_alpha", "ssm_beta", "ssm_alpha", ba, ba_w);
    if (s != GEIST_OK)
        return s;
    L->dn_beta = ba[0], L->dn_beta_w = ba_w[0], L->dn_alpha = ba[1], L->dn_alpha_w = ba_w[1];
    const struct {
        const char          *suffix;
        size_t               n;
        struct geist_tensor *view;
    } vecs[] = {
            {"ssm_conv1d.weight", conv_dim * st->config.dn_conv_kernel, &L->dn_conv},
            {"ssm_a", n_v, &L->dn_a},
            {"ssm_dt.bias", n_v, &L->dn_dt_bias},
            {"ssm_norm.weight", st->config.dn_head_v, &L->dn_norm},
    };
    for (size_t i = 0; i < sizeof vecs / sizeof vecs[0] && s == GEIST_OK; i++) {
        snprintf(name, sizeof name, "blk.%d.%s", L->layer_idx, vecs[i].suffix);
        s = load_layer_norm(st, gguf, L, name, vecs[i].n, vecs[i].view);
    }
    if (s == GEIST_OK) {
        snprintf(name, sizeof name, "blk.%d.ssm_out.weight", L->layer_idx);
        s = load_layer_matrix(st, gguf, L, name, d, value_dim, false, &L->dn_out, &L->dn_out_w);
    }
    return s;
}

/* The n-gram layer's stage: blk.N.ple_*. */
[[nodiscard]] static enum geist_status q4x_wire_ngram(struct transformer_arch_state    *st,
                                                      struct gguf_ctx                  *gguf,
                                                      struct transformer_layer_weights *L) {
    const size_t d = st->d_model, wide = st->config.hc * d;
    const size_t in = (st->ngram.ngram - 1) * st->ngram.heads_per_gram * st->config.ngram_head_dim;
    char         name[64];
    snprintf(name, sizeof name, "blk.%d.ple_key.weight", L->layer_idx);
    enum geist_status s =
            load_layer_matrix(st, gguf, L, name, wide, in, false, &L->ple_key, &L->ple_key_w);
    if (s == GEIST_OK) {
        snprintf(name, sizeof name, "blk.%d.ple_value.weight", L->layer_idx);
        s = load_layer_matrix(st, gguf, L, name, d, in, false, &L->ple_value, &L->ple_value_w);
    }
    const struct {
        const char          *suffix;
        size_t               n;
        struct geist_tensor *view;
    } vecs[] = {
            {"ple_norm_key.weight", wide, &L->ple_norm_key},
            {"ple_norm_query.weight", wide, &L->ple_norm_query},
            {"ple_norm_conv.weight", wide, &L->ple_norm_conv},
            {"ple_conv1d.weight", wide * st->config.ngram_conv_kernel, &L->ple_conv},
    };
    for (size_t i = 0; i < sizeof vecs / sizeof vecs[0] && s == GEIST_OK; i++) {
        snprintf(name, sizeof name, "blk.%d.%s", L->layer_idx, vecs[i].suffix);
        s = load_layer_norm(st, gguf, L, name, vecs[i].n, vecs[i].view);
    }
    return s;
}

/* The head's mixer, loaded with the last layer (its buffers live as long). */
[[nodiscard]] static enum geist_status q4x_wire_head(struct transformer_arch_state    *st,
                                                     struct gguf_ctx                  *gguf,
                                                     struct transformer_layer_weights *L) {
    const size_t      wide = st->config.hc * st->d_model, rank = st->config.hc_rank;
    enum geist_status s =
            load_layer_norm(st, gguf, L, "output_hc_norm.weight", wide, &st->hc_head_norm);
    if (s == GEIST_OK)
        s = load_layer_matrix(st,
                              gguf,
                              L,
                              "output_hc_down.weight",
                              rank,
                              wide,
                              false,
                              &st->hc_head_down,
                              &st->hc_head_down_w);
    if (s == GEIST_OK)
        s = load_layer_matrix(st,
                              gguf,
                              L,
                              "output_hc_up.weight",
                              wide,
                              rank,
                              false,
                              &st->hc_head_up,
                              &st->hc_head_up_w);
    return s;
}

[[nodiscard]] static enum geist_status qwen4exp_wire_layer(struct transformer_arch_state    *st,
                                                           struct gguf_ctx                  *gguf,
                                                           struct transformer_layer_weights *L) {
    /* ponytail: "auto" keeps this family on the CPU. A session cannot
     * prefill on the card and decode on the CPU yet, and Metal's decode
     * step is under half the CPU's (12 against 27 tok/s, Bonsai-3 on an M1
     * Max). Naming the backend runs it there. Goes once a session can
     * change backend between the two. */
    if (st->backend->auto_cpu) {
        geist_backend_set_error(st->backend,
                                GEIST_E_UNSUPPORTED,
                                "qwen4exp: decode is faster on the CPU; name the backend to "
                                "run it on %s",
                                st->backend->desc->name);
        return GEIST_E_UNSUPPORTED;
    }
    enum geist_status s = q4x_wire_mixer(st, gguf, L, "attn", 0);
    if (s == GEIST_OK)
        s = q4x_wire_mixer(st, gguf, L, "ffn", 1);
    /* ponytail: the mixers replace attn_norm and ffn_norm, which the
     * generic loader would otherwise require; nothing reads these views
     * (the blocks run with block_only / x_prenormed). */
    L->attn_norm = L->hc_norm[0];
    L->ffn_norm  = L->hc_norm[1];
    if (s == GEIST_OK && L->mixer == GEIST_MIXER_DELTANET)
        s = q4x_wire_deltanet(st, gguf, L);
    if (s == GEIST_OK && L->mixer != GEIST_MIXER_DELTANET) {
        char name[64];
        snprintf(name, sizeof name, "blk.%d.attn_q.weight", L->layer_idx);
        s = load_layer_matrix(
                st, gguf, L, name, 2 * L->q_out, st->d_model, false, &L->q_proj, &L->q_proj_w);
    }
    if (s == GEIST_OK && L->layer_idx == st->config.ngram_layer)
        s = q4x_wire_ngram(st, gguf, L);
    if (s == GEIST_OK && (size_t) L->layer_idx + 1 == st->n_layers)
        s = q4x_wire_head(st, gguf, L);
    return s == GEIST_OK ? moe_wire_layer(st, gguf, L, "qwen4exp") : s;
}

[[nodiscard]] static enum geist_status
qwen4exp_session_alloc(struct transformer_arch_session *sess) {
    const struct transformer_arch_state *st = sess->model;
    struct geist_backend                *be = st->backend;
    const size_t                         m  = sess->m_max;
    const size_t                         hc = st->config.hc;
    const size_t                         d  = st->d_model;
    const size_t                         in_w =
            (st->ngram.ngram - 1) * st->ngram.heads_per_gram * st->config.ngram_head_dim;
    enum geist_status s = qwen35moe_session_alloc(sess);
    const struct {
        size_t                floats;
        struct geist_buffer **out;
    } bufs[] = {
            {m * hc * d, &sess->hc_res},
            {m * hc * d, &sess->hc_xn},
            {m * hc * d, &sess->hc_gate},
            {m * st->config.hc_rank, &sess->hc_lo},
            {m * hc, &sess->hc_inj},
            {m * in_w, &sess->ple_emb},
            {m * hc * d, &sess->ple_k},
            {m * d, &sess->ple_v},
            {m * d, &sess->block_zero},
    };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0] && s == GEIST_OK; i++)
        s = transformer_scratch_alloc(be, bufs[i].floats * sizeof(float), bufs[i].out);
    if (s != GEIST_OK)
        return s;
    /* ponytail: the conv history is a ring of the last 64 positions, so a
     * rewind of more than 64 - (kernel - 1) * ngram tokens is refused at the
     * next step (forward/qwen4exp.c); the DeltaNet-style state snapshot
     * comes when a caller needs it. */
    sess->ple_ring_n   = 64;
    sess->ple_ring     = heap_alloc_array_aligned(float, sess->ple_ring_n * hc * d);
    sess->ple_ring_pos = heap_alloc_array_aligned(int64_t, sess->ple_ring_n);
    if (sess->ple_ring == nullptr || sess->ple_ring_pos == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "qwen4exp: n-gram state alloc failed");
        return GEIST_E_OOM;
    }
    for (size_t i = 0; i < sess->ple_ring_n; i++)
        sess->ple_ring_pos[i] = -1;
    return GEIST_OK;
}

static void qwen4exp_session_free(struct transformer_arch_session *sess) {
    struct geist_backend *be     = sess->model->backend;
    struct geist_buffer **bufs[] = {&sess->hc_res,
                                    &sess->hc_xn,
                                    &sess->hc_gate,
                                    &sess->hc_lo,
                                    &sess->hc_inj,
                                    &sess->ple_emb,
                                    &sess->ple_k,
                                    &sess->ple_v,
                                    &sess->block_zero};
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        transformer_buffer_release(be, bufs[i]);
    qwen35moe_session_free(sess);
}

TRANSFORMER_FAMILY(qwen4exp,
                   populate_qwen4exp,
                   populate_layers_qwen4exp,
                   q4x_attention_block,
                   q4x_ffn_block,
                   .deltanet_block  = q4x_deltanet_block,
                   .wire_layer      = qwen4exp_wire_layer,
                   .session_alloc   = qwen4exp_session_alloc,
                   .session_free    = qwen4exp_session_free,
                   .kv_auto         = GEIST_KV_F16,
                   .kv_int4_instead = GEIST_KV_F16);
