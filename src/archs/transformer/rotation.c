/*
 * src/archs/transformer/rotation.c — prism.hadamard loader and the
 * forward-pass entry point. See rotation.h.
 */
#define GEIST_INTERNAL_ARCH_LAYER

#include "rotation.h"
#include "arch_family.h"

#include "checked.h"
#include "forward/internal.h"
#include "gguf_reader.h"
#include "hadamard.h"
#include "heap.h"

#include <geist_backend.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Folded-weight kinds the qwen35 forward pass rotates the input of: the
 * GGUF name suffix, the mixer whose layers carry it (MIXER_ANY = every
 * layer), and the weight whose n_in is the rotated width. One row per
 * kind, so a new kind is one line rather than an enum plus two switches.
 * The rows must stay in step with the transformer_rotate() call sites in
 * forward/ — that pairing is what check_weight_names enforces. */
constexpr enum transformer_mixer_kind MIXER_ANY = (enum transformer_mixer_kind) - 1;

static const struct {
    const char                 *name;
    enum transformer_mixer_kind mixer;
    size_t                      w_off; /* into struct transformer_layer_weights */
} ROT_KINDS[] = {
        {"attn_qkv", GEIST_MIXER_DELTANET, offsetof(struct transformer_layer_weights, dn_qkv_w)},
        {"attn_gate", GEIST_MIXER_DELTANET, offsetof(struct transformer_layer_weights, dn_z_w)},
        {"ssm_out", GEIST_MIXER_DELTANET, offsetof(struct transformer_layer_weights, dn_out_w)},
        {"attn_q", GEIST_MIXER_ATTN, offsetof(struct transformer_layer_weights, q_proj_w)},
        {"attn_k", GEIST_MIXER_ATTN, offsetof(struct transformer_layer_weights, k_proj_w)},
        {"attn_v", GEIST_MIXER_ATTN, offsetof(struct transformer_layer_weights, v_proj_w)},
        {"attn_output", GEIST_MIXER_ATTN, offsetof(struct transformer_layer_weights, o_proj_w)},
        {"ffn_gate", MIXER_ANY, offsetof(struct transformer_layer_weights, gate_proj_w)},
        {"ffn_up", MIXER_ANY, offsetof(struct transformer_layer_weights, up_proj_w)},
        {"ffn_down", MIXER_ANY, offsetof(struct transformer_layer_weights, down_proj_w)},
};

constexpr int ROT_KIND_COUNT = (int) (sizeof ROT_KINDS / sizeof ROT_KINDS[0]);

/* The other folded set (rotation.experts): a mixture of experts' routed
 * experts and nothing else, on every layer that has experts. gate and up
 * read the block's normed input, down the activation (blk_moe_ffn). */
static const char *const EXPERT_KINDS[] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};

constexpr int EXPERT_KIND_COUNT = (int) (sizeof EXPERT_KINDS / sizeof EXPERT_KINDS[0]);
static_assert(EXPERT_KIND_COUNT <= ROT_KIND_COUNT, "check_weight_names sizes seen[] by ROT_KINDS");

static bool kind_on_layer(size_t k, enum transformer_mixer_kind mixer) {
    return ROT_KINDS[k].mixer == MIXER_ANY || ROT_KINDS[k].mixer == mixer;
}

/* Whether layer L carries kind k of the state's folded set. */
static bool kind_expected(const struct transformer_arch_state    *st,
                          const struct transformer_layer_weights *L,
                          size_t                                  k) {
    return st->rotation.experts ? k < (size_t) EXPERT_KIND_COUNT && L->moe_gate_w != nullptr
                                : kind_on_layer(k, L->mixer);
}

static const char *kind_name(const struct transformer_arch_state *st, size_t k) {
    return st->rotation.experts ? EXPERT_KINDS[k] : ROT_KINDS[k].name;
}

/* The weight a kind names, for its input width. */
static const struct geist_weight *kind_weight(const struct transformer_layer_weights *L, size_t k) {
    return (const struct geist_weight *) ((const char *) L + ROT_KINDS[k].w_off);
}

[[nodiscard]] static enum geist_status fail(struct transformer_arch_state *st,
                                            enum geist_status              code,
                                            const char                    *what,
                                            const char                    *detail) {
    geist_backend_set_error(st->backend,
                            code,
                            "prism.hadamard: %s%s%s",
                            what,
                            detail != nullptr ? ": " : "",
                            detail != nullptr ? detail : "");
    return code;
}

static bool meta_str_is(struct gguf_ctx *g, const char *key, const char *want) {
    size_t      len = 0;
    const char *v   = gguf_get_meta_string(g, key, &len);
    return v != nullptr && len == strlen(want) && memcmp(v, want, len) == 0;
}

/* "blk.<i>.<kind>.weight" -> (i, kind), kind an index into the dense
 * kinds or, with `experts`, the expert kinds; false on anything else. */
static bool
parse_layer_name(bool experts, size_t len, const char s[static len], size_t *layer, size_t *kind) {
    static const char pre[] = "blk.";
    static const char suf[] = ".weight";
    if (len <= sizeof pre - 1 + sizeof suf - 1 || memcmp(s, pre, sizeof pre - 1) != 0 ||
        memcmp(s + len - (sizeof suf - 1), suf, sizeof suf - 1) != 0) {
        return false;
    }
    size_t i = sizeof pre - 1, idx = 0, digits = 0;
    while (i < len && s[i] >= '0' && s[i] <= '9' && digits < 6) {
        idx = idx * 10 + (size_t) (s[i] - '0');
        i++;
        digits++;
    }
    if (digits == 0 || i >= len || s[i] != '.') {
        return false;
    }
    i++;
    /* The digit loop can walk into the suffix ("blk.123456.weight"), so
     * the remainder is not a length until it is known to be one. */
    if (i + (sizeof suf - 1) > len) {
        return false;
    }
    const size_t kind_len = len - (sizeof suf - 1) - i;
    const size_t n_kinds  = (size_t) (experts ? EXPERT_KIND_COUNT : ROT_KIND_COUNT);
    for (size_t k = 0; k < n_kinds; k++) {
        const char *name = experts ? EXPERT_KINDS[k] : ROT_KINDS[k].name;
        if (strlen(name) == kind_len && memcmp(s + i, name, kind_len) == 0) {
            *layer = idx;
            *kind  = k;
            return true;
        }
    }
    return false;
}

static bool is_name(const char *s, size_t len, const char *want) {
    return len == strlen(want) && memcmp(s, want, len) == 0;
}

/* Exactly the folded set the forward pass rotates: every kind of every
 * layer's mixer, all three FFN projections, and output.weight — or, for
 * rotation.experts, the three expert tensors of every layer that has
 * experts — no more, no less, no duplicates. */
[[nodiscard]] static enum geist_status check_weight_names(struct transformer_arch_state *st,
                                                          struct gguf_ctx               *g) {
    uint32_t       vt = 0;
    uint64_t       n  = 0;
    const uint8_t *p  = nullptr;
    if (!gguf_get_meta_array_info(g, "prism.hadamard.weight_names", &vt, &n, &p) ||
        vt != GGUF_META_VT_STRING || n == 0) {
        return fail(st, GEIST_E_FORMAT, "weight_names missing or not a string array", nullptr);
    }
    size_t cells = 0;
    if (ckd_mul(&cells, st->n_layers, (size_t) ROT_KIND_COUNT)) {
        return fail(st, GEIST_E_FORMAT, "layer count overflows", nullptr);
    }
    if (ckd_add(&cells, cells, 1)) {
        return fail(st, GEIST_E_FORMAT, "layer count overflows", nullptr);
    }
    bool *seen = heap_calloc_aligned(cells, sizeof(bool), alignof(bool));
    if (seen == nullptr) {
        return fail(st, GEIST_E_OOM, "out of memory", nullptr);
    }
    bool                *seen_output = &seen[cells - 1];
    enum geist_status    s           = GEIST_OK;
    struct gguf_str_iter it          = {.p = p, .left = n};
    const char          *name        = nullptr;
    size_t               len         = 0;
    while (s == GEIST_OK && gguf_str_next(&it, &name, &len)) {
        size_t layer = 0;
        size_t kind  = (size_t) ROT_KIND_COUNT;
        bool  *slot  = nullptr;
        if (!st->rotation.experts && is_name(name, len, "output.weight")) {
            slot = seen_output;
        } else if (parse_layer_name(st->rotation.experts, len, name, &layer, &kind) &&
                   layer < st->n_layers && kind_expected(st, &st->layers[layer], kind)) {
            slot = &seen[layer * ROT_KIND_COUNT + kind];
        }
        if (slot == nullptr) {
            s = fail(st, GEIST_E_FORMAT, "weight is not on a rotated path", nullptr);
        } else if (*slot) {
            s = fail(st, GEIST_E_FORMAT, "duplicate weight name", nullptr);
        } else {
            *slot = true;
        }
    }
    for (size_t l = 0; s == GEIST_OK && l < st->n_layers; l++) {
        for (size_t k = 0; k < (size_t) ROT_KIND_COUNT; k++) {
            if (kind_expected(st, &st->layers[l], k) && !seen[l * ROT_KIND_COUNT + k]) {
                s = fail(st, GEIST_E_FORMAT, "layer only partially rotated", kind_name(st, k));
                break;
            }
        }
    }
    if (s == GEIST_OK && !st->rotation.experts && !*seen_output) {
        s = fail(st, GEIST_E_FORMAT, "output.weight not rotated", nullptr);
    }
    void *vp = seen;
    safe_free(&vp);
    return s;
}

/* Whether weight_names starts with an expert tensor: such a file folds its
 * experts alone, and check_weight_names holds every name to that set. */
static bool first_name_is_expert(struct gguf_ctx *g) {
    uint32_t       vt = 0;
    uint64_t       n  = 0;
    const uint8_t *p  = nullptr;
    if (!gguf_get_meta_array_info(g, "prism.hadamard.weight_names", &vt, &n, &p) ||
        vt != GGUF_META_VT_STRING) {
        return false;
    }
    struct gguf_str_iter it   = {.p = p, .left = n};
    const char          *name = nullptr;
    size_t               len = 0, layer = 0, kind = 0;
    return gguf_str_next(&it, &name, &len) && parse_layer_name(true, len, name, &layer, &kind);
}

[[nodiscard]] static enum geist_status check_inverse_names(struct transformer_arch_state *st,
                                                           struct gguf_ctx               *g) {
    uint32_t       vt = 0;
    uint64_t       n  = 0;
    const uint8_t *p  = nullptr;
    if (!gguf_get_meta_array_info(g, "prism.hadamard.inverse_weight_names", &vt, &n, &p)) {
        st->rotation.embed_inverse = false;
        return GEIST_OK;
    }
    struct gguf_str_iter it   = {.p = p, .left = n};
    const char          *name = nullptr;
    size_t               len  = 0;
    if (vt != GGUF_META_VT_STRING || n != 1 || !gguf_str_next(&it, &name, &len) ||
        !is_name(name, len, "token_embd.weight")) {
        return fail(
                st, GEIST_E_FORMAT, "inverse_weight_names must be [token_embd.weight]", nullptr);
    }
    st->rotation.embed_inverse = true;
    return GEIST_OK;
}

/* sign_widths / sign_values -> one F32 backend buffer per width. */
[[nodiscard]] static enum geist_status load_signs(struct transformer_arch_state *st,
                                                  struct gguf_ctx               *g) {
    uint32_t       wvt = 0, vvt = 0;
    uint64_t       nw = 0, nv = 0;
    const uint8_t *wp = nullptr, *vp = nullptr;
    if (!gguf_get_meta_array_info(g, "prism.hadamard.sign_widths", &wvt, &nw, &wp) ||
        !gguf_get_meta_array_info(g, "prism.hadamard.sign_values", &vvt, &nv, &vp) ||
        wvt != GGUF_META_VT_I32 || vvt != GGUF_META_VT_I32 || nw == 0) {
        return fail(st, GEIST_E_FORMAT, "explicit sign_mode needs I32 sign_widths/values", nullptr);
    }
    if (nw > sizeof st->rotation.signs / sizeof st->rotation.signs[0]) {
        return fail(st, GEIST_E_UNSUPPORTED, "too many sign widths", nullptr);
    }
    const struct geist_backend_vtbl *vt  = st->backend->desc->vtbl;
    uint64_t                         off = 0;
    for (size_t i = 0; i < (size_t) nw; i++) {
        int32_t w = 0;
        memcpy(&w, wp + i * sizeof w, sizeof w);
        if (w <= 0 || (size_t) w % st->rotation.block != 0 || (uint64_t) w > nv - off) {
            return fail(st, GEIST_E_FORMAT, "bad sign width", nullptr);
        }
        for (size_t j = 0; j < i; j++) {
            if (st->rotation.signs[j].width == (size_t) w) {
                return fail(st, GEIST_E_FORMAT, "duplicate sign width", nullptr);
            }
        }
        float *host = heap_alloc_array_aligned(float, (size_t) w);
        if (host == nullptr) {
            return fail(st, GEIST_E_OOM, "out of memory", nullptr);
        }
        bool ok = true;
        for (size_t j = 0; j < (size_t) w; j++) {
            int32_t v = 0;
            memcpy(&v, vp + (off + j) * sizeof v, sizeof v);
            ok      = ok && (v == 1 || v == -1);
            host[j] = (float) v;
        }
        enum geist_status    s   = ok ? GEIST_OK : GEIST_E_FORMAT;
        struct geist_buffer *buf = nullptr;
        if (s == GEIST_OK && st->rotation.experts) {
            /* The experts' rows are rotated on the host (blk_moe_ffn). */
            st->rotation.signs[st->rotation.n_signs].width = (size_t) w;
            st->rotation.signs[st->rotation.n_signs].host  = host;
            st->rotation.n_signs++;
            off += (uint64_t) w;
            continue;
        }
        if (s == GEIST_OK) {
            s = vt->buffer_create(st->backend,
                                  (size_t) w * sizeof(float),
                                  GEIST_BUFFER_WEIGHT,
                                  GEIST_MEMORY_AUTO,
                                  &buf);
        }
        if (s == GEIST_OK) {
            s = vt->buffer_upload(buf, (size_t) w * sizeof(float), (const uint8_t *) host);
        }
        void *hp = host;
        safe_free(&hp);
        if (buf != nullptr) {
            st->rotation.signs[st->rotation.n_signs].width = (size_t) w;
            st->rotation.signs[st->rotation.n_signs].buf   = buf;
            st->rotation.n_signs++;
        }
        if (s != GEIST_OK) {
            return fail(
                    st, s, ok ? "sign buffer upload failed" : "sign values must be +/-1", nullptr);
        }
        off += (uint64_t) w;
    }
    if (off != nv) {
        return fail(st, GEIST_E_FORMAT, "sign_values length mismatch", nullptr);
    }
    return GEIST_OK;
}

static struct geist_buffer *signs_for(const struct transformer_arch_state *st, size_t width) {
    for (size_t i = 0; i < st->rotation.n_signs; i++) {
        if (st->rotation.signs[i].width == width) {
            return st->rotation.signs[i].buf;
        }
    }
    return nullptr;
}

static const float *host_signs_for(const struct transformer_arch_state *st, size_t width) {
    for (size_t i = 0; i < st->rotation.n_signs; i++) {
        if (st->rotation.signs[i].width == width) {
            return st->rotation.signs[i].host;
        }
    }
    return nullptr;
}

/* Probe-and-bind for the one fused slot with no decomposed twin: the
 * backend must promise hadamard_rotate for this call shape at any row
 * count a forward pass passes, or the model does not load (#495). A
 * null probe or slot answers no. */
static bool backend_rotates(const struct transformer_arch_state *st,
                            size_t                               width,
                            bool                                 grouped_v,
                            bool                                 inverse) {
    struct geist_backend             *be    = st->backend;
    const struct geist_backend_fused *fused = geist_backend_fused_tbl(be);
    if (fused->supported == nullptr || fused->hadamard_rotate == nullptr) {
        return false;
    }
    const size_t                    nk = st->config.dn_n_k_heads;
    const struct geist_fusion_query q  = {
            .op       = GEIST_FUSED_HADAMARD_ROTATE,
            .m        = (be->desc->caps.max_m > 0) ? be->desc->caps.max_m : st->m_max,
            .width    = width,
            .block    = st->rotation.block,
            .perm_hd  = grouped_v ? st->config.dn_head_v : 0,
            .perm_nk  = grouped_v ? nk : 0,
            .perm_rep = grouped_v ? st->config.dn_n_v_heads / nk : 0,
            .inverse  = inverse,
    };
    return fused->supported(be, &q);
}

/* Every rotated input width is a whole number of blocks, in explicit
 * mode has its sign vector, and is one the backend rotates. */
[[nodiscard]] static enum geist_status check_width(struct transformer_arch_state *st,
                                                   size_t                         width,
                                                   bool                           explicit_signs,
                                                   bool                           grouped_v,
                                                   bool                           inverse) {
    if (width == 0 || width % st->rotation.block != 0) {
        return fail(st, GEIST_E_FORMAT, "block size does not divide an input width", nullptr);
    }
    if (explicit_signs && signs_for(st, width) == nullptr && host_signs_for(st, width) == nullptr) {
        return fail(st, GEIST_E_FORMAT, "no sign vector for an input width", nullptr);
    }
    if (st->rotation.experts) { /* on the host: geist_hadamard_rows' own bounds */
        return geist_hadamard_geometry_ok(width, st->rotation.block, 0, 0, 0, false)
                       ? GEIST_OK
                       : fail(st, GEIST_E_UNSUPPORTED, "unsupported block size", nullptr);
    }
    if (!backend_rotates(st, width, grouped_v, inverse)) {
        return fail(st,
                    GEIST_E_UNSUPPORTED,
                    "backend cannot rotate this geometry",
                    st->backend->desc->name);
    }
    return GEIST_OK;
}

enum geist_status transformer_rotation_load(struct transformer_arch_state *st) {
    st->rotation             = (struct transformer_rotation) {0};
    struct gguf_ctx *g       = (struct gguf_ctx *) st->gguf;
    uint32_t         version = 0;
    if (g == nullptr || !gguf_get_meta_u32(g, "prism.hadamard.version", &version)) {
        return GEIST_OK;
    }
    if (version != 1) {
        return fail(st, GEIST_E_UNSUPPORTED, "unsupported version", nullptr);
    }
    /* The experts' rotation is the shared MoE block's (blk_moe_ffn), for
     * any family; the dense call sites are a family's own. */
    const bool experts = first_name_is_expert(g);
    if (!experts && (st->family == nullptr || !st->family->rotation)) {
        return fail(st, GEIST_E_UNSUPPORTED, "not wired for this model family", nullptr);
    }
    if (st->n_mtp_layers != 0) {
        return fail(st, GEIST_E_UNSUPPORTED, "MTP layers are not rotated", nullptr);
    }
    if (!experts && st->output_table.buffer == st->embed_table.buffer) {
        return fail(st, GEIST_E_UNSUPPORTED, "tied lm_head", nullptr);
    }
    if (!meta_str_is(g, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")) {
        return fail(st, GEIST_E_UNSUPPORTED, "unsupported transform", nullptr);
    }
    if (!meta_str_is(g, "prism.hadamard.axis", "input-last-dimension")) {
        return fail(st, GEIST_E_UNSUPPORTED, "unsupported axis", nullptr);
    }
    const bool explicit_signs = meta_str_is(g, "prism.hadamard.sign_mode", "explicit");
    if (!explicit_signs && !meta_str_is(g, "prism.hadamard.sign_mode", "identity")) {
        return fail(st, GEIST_E_UNSUPPORTED, "unsupported sign_mode", nullptr);
    }
    uint32_t block = 0;
    if (!gguf_get_meta_u32(g, "prism.hadamard.block_size", &block) || block == 0 ||
        (block & (block - 1)) != 0) {
        return fail(st, GEIST_E_FORMAT, "block_size missing or not a power of two", nullptr);
    }
    st->rotation.block = block;
    /* Absent (or not a bool) = tiled order, as in the fork. */
    bool grouped = false;
    if (!gguf_get_meta_bool(g, "prism.hadamard.gdn_v_grouped", &grouped)) {
        grouped = false;
    }
    st->rotation.gdn_v_grouped = grouped;
    st->rotation.experts       = experts;

    enum geist_status s = check_weight_names(st, g);
    if (s == GEIST_OK) {
        s = check_inverse_names(st, g);
    }
    if (s == GEIST_OK && st->rotation.experts && (st->rotation.embed_inverse || grouped)) {
        s = fail(st, GEIST_E_FORMAT, "experts alone: no inverse, no grouped values", nullptr);
    }
    if (s == GEIST_OK && explicit_signs) {
        s = load_signs(st, g);
    }
    /* Experts alone: their input widths, the residual and the activation. */
    for (size_t l = 0; s == GEIST_OK && st->rotation.experts && l < st->n_layers; l++) {
        const struct transformer_layer_weights *L = &st->layers[l];
        if (L->moe_gate_w != nullptr) {
            s = check_width(st, st->d_model, explicit_signs, false, false);
            if (s == GEIST_OK) {
                s = check_width(st, L->intermediate, explicit_signs, false, false);
            }
        }
    }
    if (st->rotation.experts) {
        if (s != GEIST_OK) {
            transformer_rotation_release(st);
        }
        return s; /* active stays false: no dense call site rotates */
    }
    /* Widths: the residual stream (every normed input, the lm_head input,
     * the embedding rows) and each layer's mixer-output and FFN widths. */
    if (s == GEIST_OK) {
        s = check_width(st, st->d_model, explicit_signs, false, false);
    }
    if (s == GEIST_OK && st->rotation.embed_inverse) {
        s = check_width(st, st->d_model, explicit_signs, false, true);
    }
    for (size_t l = 0; s == GEIST_OK && l < st->n_layers; l++) {
        const struct transformer_layer_weights *L = &st->layers[l];
        for (size_t k = 0; s == GEIST_OK && k < (size_t) ROT_KIND_COUNT; k++) {
            if (kind_on_layer(k, L->mixer)) {
                s = check_width(st, (size_t) kind_weight(L, k)->n_in, explicit_signs, false, false);
            }
        }
        if (s == GEIST_OK && grouped && L->mixer == GEIST_MIXER_DELTANET) {
            const size_t nk = st->config.dn_n_k_heads, nv = st->config.dn_n_v_heads;
            if (nk == 0 || nv % nk != 0 || (size_t) L->dn_out_w.n_in != nv * st->config.dn_head_v) {
                s = fail(st, GEIST_E_FORMAT, "bad grouped-value head geometry", nullptr);
            } else {
                s = check_width(st, (size_t) L->dn_out_w.n_in, explicit_signs, true, false);
            }
        }
    }
    if (s != GEIST_OK) {
        transformer_rotation_release(st);
        return s;
    }
    st->rotation.active = true;
    return GEIST_OK;
}

void transformer_rotation_release(struct transformer_arch_state *st) {
    for (size_t i = 0; i < st->rotation.n_signs; i++) {
        if (st->rotation.signs[i].buf != nullptr) {
            st->backend->desc->vtbl->buffer_destroy(st->backend, st->rotation.signs[i].buf);
        }
        void *hp = st->rotation.signs[i].host;
        safe_free(&hp);
    }
    st->rotation = (struct transformer_rotation) {0};
}

enum geist_status transformer_rotate_expert_rows(const struct transformer_arch_state *st,
                                                 size_t                               rows,
                                                 size_t                               width,
                                                 float                               *x) {
    if (!st->rotation.experts || rows == 0) {
        return GEIST_OK;
    }
    return geist_hadamard_rows(
            rows, width, st->rotation.block, 0, 0, 0, false, x, host_signs_for(st, width), x);
}

enum geist_status transformer_rotate(const struct transformer_arch_state *st,
                                     size_t                               rows,
                                     size_t                               width,
                                     bool                                 grouped_v,
                                     bool                                 inverse,
                                     struct geist_buffer                 *x,
                                     struct geist_buffer                 *y) {
    if (!st->rotation.active || rows == 0) {
        return GEIST_OK;
    }
    struct geist_buffer             *sb   = signs_for(st, width);
    const struct geist_tensor        tx   = view_2d(x, (int64_t) rows, (int64_t) width);
    struct geist_tensor              ty   = view_2d(y, (int64_t) rows, (int64_t) width);
    const struct geist_tensor        ts   = view_1d(sb, (int64_t) width);
    const bool                       perm = grouped_v && st->rotation.gdn_v_grouped;
    const struct geist_hadamard_args args = {
            .x        = &tx,
            .signs    = sb != nullptr ? &ts : nullptr,
            .y        = &ty,
            .block    = st->rotation.block,
            .perm_hd  = perm ? st->config.dn_head_v : 0,
            .perm_nk  = perm ? st->config.dn_n_k_heads : 0,
            .perm_rep = perm ? st->config.dn_n_v_heads / st->config.dn_n_k_heads : 0,
            .inverse  = inverse,
    };
    return geist_backend_fused_tbl(st->backend)->hadamard_rotate(st->backend, &args);
}
