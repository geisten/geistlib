/*
 * geist_backend.h — extension API for backend authors.
 *
 * Include this in addition to <geist.h> when implementing a new backend
 * (cpu_neon, cpu_scalar, rknn-npu, etc.). Defines the three op tables a
 * backend exports, the descriptor tying them together, and the engine-side
 * registration mechanism.
 *
 * The surface is deliberately split into three tables plus a caps struct:
 *
 *   geist_backend_vtbl        — CORE: lifecycle, buffers, the load-time
 *                               weight resolver, thread regimes. Frozen.
 *   geist_backend_primitives  — the decomposed reference ops. A backend
 *                               implementing core + primitives runs every
 *                               model, just unfused.
 *   geist_backend_fused       — nullable fast paths. Optimizations only;
 *                               each has a decomposed twin in primitives.
 *   geist_backend_caps        — explicit capability bools. Never inferred
 *                               from slot presence or backend name.
 *
 * Adding backend functionality — where does it go?
 *   1. New dtype/layout for a linear path?
 *      → resolver case in resolve_weight. Never a new slot.
 *   2. New primitive (a new arch needs it for its DECOMPOSED path)?
 *      → geist_backend_primitives. Requires a cpu_scalar reference impl
 *        + a parity test. Expected to be rare.
 *   3. New fusion / fast path?
 *      → geist_backend_fused. Requires (a) the decomposed primitive path
 *        already produces the same result, (b) plan-level binding in the
 *        arch via `supported`, (c) a fused-vs-decomposed parity test.
 *   4. New capability signal?
 *      → a bool in geist_backend_caps, with its consumer named in the
 *        comment. Never name-sniffing, never slot-presence inference.
 *   5. The core vtbl is FROZEN. Additions need a reason no other bucket
 *      can absorb.
 *
 * @stability EXPERIMENTAL — table layout may evolve until 1.0.
 */
#ifndef GEIST_BACKEND_H
#define GEIST_BACKEND_H

#include <geist.h>

#include <pthread.h>
#include <geist_types.h> /* tensor / dtype types the tables speak in */
#include <geist_weight.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ====================================================================== */
/* Core vtable — lifecycle, memory, resolver, thread regimes.              */
/* ====================================================================== */

/* Execution phase the arch layer is about to enter. Backends may tune their
 * parallelism regime per phase (see parallel_region_begin). Prefill is
 * compute-bound and scales with cores; decode (m=1 GEMV) is memory-bound. */
enum geist_parallel_region : uint32_t {
    GEIST_REGION_PREFILL_BATCH,
    GEIST_REGION_DECODE_STEP,
};
static_assert(sizeof(enum geist_parallel_region) == sizeof(uint32_t));

/* Backends fill this in (statically) and reference it from their
 * descriptor. Engine dispatches through here.
 *
 * Required: destroy, buffer_create, buffer_destroy, buffer_create_aliased,
 * buffer_upload, buffer_download, buffer_map, buffer_unmap. Every other slot
 * is nullable and says what its absence means. The in-tree backends define
 * the table with GEIST_BACKEND_VTBL (src/backends/common/backend_tables.h),
 * which does not compile without a required slot. */
struct geist_backend_vtbl {
    /* ---- Lifecycle ---- */

    /* Optional create-time hook. Backend allocates per-instance state and
     * stashes it into geist_backend->state. Returns GEIST_OK on success.
     * If non-OK, engine reclaims geist_backend memory and propagates. */
    enum geist_status (*create)(struct geist_backend *be, const struct geist_backend_opts *opts);

    /* Required. Tear down per-instance state and any held buffers. */
    void (*destroy)(struct geist_backend *be);

    /* ---- Buffer ops ---- */

    /* Allocate a buffer of the given size and role. Backend may pick
     * device-local vs host-coherent based on memory_flags. */
    enum geist_status (*buffer_create)(struct geist_backend  *be,
                                       size_t                 bytes,
                                       enum geist_buffer_role role,
                                       unsigned int           memory_flags,
                                       struct geist_buffer  **out);

    void (*buffer_destroy)(struct geist_backend *be, struct geist_buffer *buf);

    /* Create a buffer that aliases an external host-resident region (e.g.
     * an mmap-backed weight tensor whose lifetime is bound to the GGUF
     * reader). The backend wraps host_ptr in a geist_buffer with the
     * GEIST_MEMORY_ALIASED bit set; buffer_destroy releases only the
     * buffer-handle struct and never frees host_ptr. CPU backends return
     * host_ptr unchanged from buffer_map; GPU backends MAY return nullptr
     * (caller must fall back). Required: the arch layer calls it without a
     * null check (scratch slices, KV views, weight views). */
    enum geist_status (*buffer_create_aliased)(struct geist_backend  *be,
                                               void                  *host_ptr,
                                               size_t                 n_bytes,
                                               enum geist_buffer_role role,
                                               struct geist_buffer  **out);

    /* Create a buffer that views bytes [offset, offset + n_bytes) of
     * `parent`, a buffer from buffer_create on this backend, WITHOUT a host
     * pointer: buffer_create_aliased can only slice a parent the host can
     * map, and a device-local (GEIST_MEMORY_DEVICE) parent has no host
     * address. The view shares the parent's storage and placement:
     * buffer_map returns parent's mapping + offset when the parent is
     * mappable and nullptr when it is not; buffer_upload / buffer_download /
     * buffer_copy address the view's bytes. buffer_destroy releases only the
     * view handle. The parent must outlive every view of it. Fails with
     * GEIST_E_INVALID_ARG when the range is empty or leaves the parent.
     * Consumer: transformer_session_alloc's device-local scratch pool.
     * nullable: the arch keeps its host-visible pool and slices it with
     * buffer_create_aliased. */
    enum geist_status (*buffer_create_view)(struct geist_backend  *be,
                                            struct geist_buffer   *parent,
                                            size_t                 offset,
                                            size_t                 n_bytes,
                                            enum geist_buffer_role role,
                                            struct geist_buffer  **out);

    /* Copy host bytes into the buffer. Caller-provided source array. */
    enum geist_status (*buffer_upload)(struct geist_buffer *buf,
                                       size_t               n_bytes,
                                       const uint8_t        src[GEIST_AT_LEAST(n_bytes)]);

    /* Copy buffer contents back to host. Caller-provided destination. */
    enum geist_status (*buffer_download)(size_t                     n_bytes,
                                         uint8_t                    dst[GEIST_AT_LEAST(n_bytes)],
                                         const struct geist_buffer *buf);

    /* CPU shortcut: returns a host pointer that aliases the buffer.
     * Returns nullptr if the backend cannot produce a host alias for this
     * buffer (e.g. device-only GPU memory). For CPU backends this is the
     * fast path; production code should call sparingly on GPU backends. */
    void *(*buffer_map)(struct geist_buffer *buf);

    /* Counterpart to buffer_map; no-op on CPU, sync on GPU. */
    void (*buffer_unmap)(struct geist_buffer *buf);

    /* Optional device-side buffer copy. Lets the arch layer move data
     * between two buffers of the same backend without mapping host
     * pointers, so batched-submit (GPU) backends keep the copy on-device
     * and avoid a pipeline flush. Both buffers must belong to this
     * backend. nullptr = arch falls back to buffer_map + memcpy. */
    enum geist_status (*buffer_copy)(struct geist_buffer       *dst,
                                     size_t                     dst_offset,
                                     const struct geist_buffer *src,
                                     size_t                     src_offset,
                                     size_t                     n_bytes);

    /* ---- Load-time weight resolver ----
     *
     * Inspect a weight tensor's dtype + shape and write direct function
     * pointers into `w->linear_m1` and `w->linear_mN`. Runs once per
     * weight at model load. Subsequent forward calls go through the
     * resolved pointers without per-call dispatch. Optionally allocate
     * `w->aux_fp32` via heap.h for pre-folded data (AWQ etc.). See
     * geist_weight.h for the full contract.
     *
     * nullable (as is a GEIST_E_UNSUPPORTED result): the weight then has no
     * host kernel and only fused->linear_t can run it. */
    enum geist_status (*resolve_weight)(struct geist_backend *be, struct geist_weight *w);

    /* Bytes of the backend's FAST host-visible memory still available for
     * per-session scratch (a GPU's BAR window: device-local and mappable, but
     * only 256 MB on a machine without resizable BAR). A scratch pool that does
     * not fit falls back to system memory read over PCIe (much slower), so
     * the arch sizes its default prefill chunk to what fits. SIZE_MAX =
     * unlimited. nullable: unlimited. */
    size_t (*fast_host_bytes)(struct geist_backend *be);

    /* ---- Optional parallelism-regime hooks ----
     *
     * Let the arch layer ask the backend to enter a thread regime tuned for
     * an execution phase, keeping host-threading details (OpenMP, thread
     * pools) out of arch code. parallel_region_begin returns an opaque token
     * that MUST be passed back to parallel_region_end to restore the prior
     * regime; the token is 0 when nothing was changed. Backends that don't
     * manage host parallelism (e.g. GPU) leave both slots null — the arch
     * layer then runs at the ambient setting. Both null or both set;
     * caps.manages_host_threads mirrors their presence. */
    int (*parallel_region_begin)(struct geist_backend *be, enum geist_parallel_region region);
    void (*parallel_region_end)(struct geist_backend *be, int token);
};

/* ====================================================================== */
/* Primitive ops — the decomposed reference path.                          */
/* ====================================================================== */

/* Required: rmsnorm, add, mul, gelu_tanh, silu, rope_apply, attention
 * (GEIST_BACKEND_PRIMS in src/backends/common/backend_tables.h refuses a
 * table without one); relu_squared, scale_f32, add_bias and layernorm are
 * nullable.
 *
 * Each op takes geist_tensor inputs/outputs whose .buffer was created via
 * this same backend. Return GEIST_OK on success; on error, set the backend
 * error slot via geist_backend_set_error.
 *
 * These are what the arch's fallback path is written against: a backend
 * implementing core + primitives runs every model, just unfused. Individual
 * slots may still be nullptr where an arch-side host fallback exists (the
 * comment on each slot says which).
 *
 * There is no linear primitive: linear layers go through resolve_weight
 * (geist_weight::linear_m1/_mN); a new linear path is a resolver case. */
struct geist_backend_primitives {
    /* y = x * w * rsqrt(mean(x^2) + eps). w broadcasts across feature dim.
     * All tensors are F32 DENSE. x and y can be the same tensor (in-place). */
    enum geist_status (*rmsnorm)(struct geist_backend      *be,
                                 const struct geist_tensor *x,
                                 const struct geist_tensor *w,
                                 float                      eps,
                                 struct geist_tensor       *y);

    /* y = a + b. All F32 DENSE, same shape. y can alias a or b. */
    enum geist_status (*add)(struct geist_backend      *be,
                             const struct geist_tensor *a,
                             const struct geist_tensor *b,
                             struct geist_tensor       *y);

    /* y = a * b (element-wise). All F32 DENSE, same shape. */
    enum geist_status (*mul)(struct geist_backend      *be,
                             const struct geist_tensor *a,
                             const struct geist_tensor *b,
                             struct geist_tensor       *y);

    /* y = gelu_tanh(x). F32 DENSE, x and y can be the same tensor. */
    enum geist_status (*gelu_tanh)(struct geist_backend      *be,
                                   const struct geist_tensor *x,
                                   struct geist_tensor       *y);

    /* y = silu(x) = x / (1 + exp(-x)). F32 DENSE, x and y can be the
     * same tensor. */
    enum geist_status (*silu)(struct geist_backend      *be,
                              const struct geist_tensor *x,
                              struct geist_tensor       *y);

    /* y = max(x, 0)^2 (BitNet b1.58 2B-4T FFN activation). F32 DENSE, x
     * and y can be the same tensor. May be nullptr; callers must check. */
    enum geist_status (*relu_squared)(struct geist_backend      *be,
                                      const struct geist_tensor *x,
                                      struct geist_tensor       *y);

    /* Rotary position embeddings, applied in place.
     *   x   shape [seq_len, n_heads, head_dim]   (F32 DENSE)
     *   cos shape [seq_len, head_dim]             (F32 DENSE)
     *   sin shape [seq_len, head_dim]             (F32 DENSE)
     * All shapes derived from tensor metadata. Rotates the first
     * n_rotated_dims columns of each head; n_rotated_dims is encoded as
     * cos->shape[-1] (typically == head_dim for full rotation). */
    enum geist_status (*rope_apply)(struct geist_backend      *be,
                                    struct geist_tensor       *x,
                                    const struct geist_tensor *cos,
                                    const struct geist_tensor *sin);

    /* Scaled dot-product attention with MQA broadcast and causal+window mask.
     *   q   shape [n_q,  n_q_heads,  head_dim]   (F32 DENSE)
     *   k   shape [n_kv, n_kv_heads, head_dim]   (F32 DENSE)
     *   v   shape [n_kv, n_kv_heads, head_dim]   (F32 DENSE)
     *   out shape [n_q,  n_q_heads,  head_dim]
     *
     *   q_offset       — position of q[0] in the absolute sequence;
     *                    causal mask permits q[t] → k[s] iff s <= q_offset + t.
     *   sliding_window — 0 = unbounded causal; >0 = additionally
     *                    s > q_offset + t - sliding_window. */
    enum geist_status (*attention)(struct geist_backend      *be,
                                   const struct geist_tensor *q,
                                   const struct geist_tensor *k,
                                   const struct geist_tensor *v,
                                   size_t                     q_offset,
                                   size_t                     sliding_window,
                                   struct geist_tensor       *out);

    /* y = x * scale (scalar). F32 DENSE; y may alias x. Keeps the
     * per-layer output scaling on-device for batched-submit backends.
     * nullptr = arch scales through a mapped host pointer. */
    enum geist_status (*scale_f32)(struct geist_backend      *be,
                                   const struct geist_tensor *x,
                                   float                      scale,
                                   struct geist_tensor       *y);

    /* y = x + b, b one row broadcast over the rows of x (a projection bias,
     * gpt-oss q/k/v/o: #492). x and y [rows, n], b [n] (or [1, n]); F32
     * DENSE, y may alias x. Each element is add's float add, so the result
     * is bit-identical to one add per row, in one dispatch instead of rows.
     * nullptr (or GEIST_E_UNSUPPORTED for a view the backend does not
     * take) = arch adds row by row through add. */
    enum geist_status (*add_bias)(struct geist_backend      *be,
                                  const struct geist_tensor *x,
                                  const struct geist_tensor *b,
                                  struct geist_tensor       *y);

    /* LayerNorm with bias (torch.nn.LayerNorm; Phi-MoE's norms, #523), per
     * row over the last dimension:
     *   y = (x - mean(x)) * rsqrt(var(x) + eps) * w + b
     * var the population variance (the sum over n, not n - 1). x and y
     * [rows, n], w and b [n]; F32 DENSE, y may alias x. nullptr = the
     * backend runs no model whose norms are LayerNorms: the arch refuses
     * such a model at load, it has no host fallback. */
    enum geist_status (*layernorm)(struct geist_backend      *be,
                                   const struct geist_tensor *x,
                                   const struct geist_tensor *w,
                                   const struct geist_tensor *b,
                                   float                      eps,
                                   struct geist_tensor       *y);
};

/* ====================================================================== */
/* Fused fast paths — all optional, all with decomposed twins.             */
/* ====================================================================== */

/* Fused-op identifiers for load-time probing (see `supported` below).
 * Only ops whose call sites are plan-bound have an id. */
enum geist_fused_op : uint32_t {
    GEIST_FUSED_GELU_TANH_MUL,
    GEIST_FUSED_SILU_MUL,
    GEIST_FUSED_GELU_TANH_MUL_SCALED,
    GEIST_FUSED_FFN_GATE_UP,
    GEIST_FUSED_FFN_NORM_GATE_UP,
    GEIST_FUSED_RMSNORM_ADD,
    GEIST_FUSED_ATTN_QKV_PREP,
    GEIST_FUSED_PLE_BLOCK,
    GEIST_FUSED_EMBEDDING_LOOKUP_SCALED,
    GEIST_FUSED_ARGMAX_F32,
    GEIST_FUSED_BITNET_ACT_QUANT,
    GEIST_FUSED_ATTN_KV_INT8,
    GEIST_FUSED_ATTN_KV_INT4,
    GEIST_FUSED_HADAMARD_ROTATE,
    GEIST_FUSED_DELTANET_MIX,
    GEIST_FUSED_RMSNORM_ADD_NORM,
    GEIST_FUSED_LINEAR_GROUPED,
    GEIST_FUSED_ROWS_WEIGHTED_SUM,
    GEIST_FUSED_FFN_GATE_UP_SILU,
    GEIST_FUSED_ATTN_ROPE_APPEND,
    GEIST_FUSED_ROWS_GATHER,
    GEIST_FUSED_MOE_DEVICE,
};
static_assert(sizeof(enum geist_fused_op) == sizeof(uint32_t));

/* Load-time capability probe for one fused op at one layer's geometry.
 * `m` carries the regime: 1 = decode; >1 = prefill, and a `true` answer
 * promises the op succeeds for ANY row count in [1, m]. The weight
 * pointers are the layer's RESOLVED weights (post resolve_weight, post
 * upload), so backends can check residency and layout, not just dtype;
 * fields an op doesn't use are nullptr/0. */
struct geist_fusion_query {
    enum geist_fused_op op;
    size_t              m;
    size_t              d_model;
    size_t              inter;
    size_t              head_dim;    /* attn_qkv_prep, attn_rope_append, attn_kv_int8/int4 */
    size_t              n_q_heads;   /* attn_qkv_prep, attn_rope_append, attn_kv_int8/int4 */
    size_t              n_kv_heads;  /* attn_qkv_prep, attn_rope_append, attn_kv_int8/int4 */
    uint16_t            table_dtype; /* embedding_lookup_scaled: geist_dtype
                                      * of the (tensor-typed) lookup table */
    const struct geist_weight *gate_w;
    const struct geist_weight *up_w;
    const struct geist_weight *down_w;
    /* hadamard_rotate: the geist_hadamard_args geometry of one call shape
     * (rows are `m`). */
    size_t width;
    size_t block;
    size_t perm_hd;
    size_t perm_nk;
    size_t perm_rep;
    bool   inverse;
    /* deltanet_mix: the geist_deltanet_mix_args head geometry (rows are
     * `m`). Probed at load; where the answer is no and the session state
     * is not host-mappable, the model refuses to load. */
    size_t dn_n_k_heads;
    size_t dn_n_v_heads;
    size_t dn_head_k;
    size_t dn_head_v;
    size_t dn_conv_kernel;
    /* moe_device (#376): the router the device route runs (its m is
     * ignored), or nullptr for the plain softmax router. */
    const struct geist_moe_route_args *moe_route;
};

/* Complete Gated-DeltaNet mixer after its four input projections. All
 * tensors are F32 DENSE backend views. qkv is [seq, conv_dim], z is
 * [seq, n_v_heads * head_v] and is overwritten with the mixer output,
 * beta/alpha are [seq, n_v_heads]. qkv is scratch: a backend may
 * overwrite it. conv_state and delta_state are
 * persistent, mutable session state. A backend fusion must advance both
 * state tensors exactly once for every input row before returning OK. */
struct geist_deltanet_mix_args {
    struct geist_tensor       *qkv;
    struct geist_tensor       *z;
    const struct geist_tensor *beta;
    const struct geist_tensor *alpha;
    const struct geist_tensor *conv_w;
    const struct geist_tensor *ssm_a;
    const struct geist_tensor *dt_bias;
    const struct geist_tensor *norm_w;
    struct geist_tensor       *conv_state;
    struct geist_tensor       *delta_state;
    size_t                     seq;
    size_t                     n_k_heads;
    size_t                     n_v_heads;
    size_t                     head_k;
    size_t                     head_v;
    size_t                     conv_kernel;
    float                      eps;
    /* Optional (#192, speculative verify): per-row state slots. When both
     * are set and the backend fills them, it sets *rows_written: row t <
     * seq - 1 leaves its conv state in slot t of row_conv_state
     * (slots x (conv_kernel - 1) x conv_dim) and its delta state in slot t of
     * row_delta_state (slots x n_v_heads x head_k x head_v), so a rejected
     * speculative suffix rolls back by one copy. A backend that cannot
     * leaves *rows_written alone. */
    struct geist_tensor *row_conv_state;
    struct geist_tensor *row_delta_state;
    bool                *rows_written;
    /* Optional (#590, a decode step the session may take back), both or
     * neither, seq 1, set only for a backend with fused->region_end_async:
     * views of the state's shape that receive the state after the row,
     * while conv_state and delta_state are read and left as they are. The
     * values are those of the in-place update. A backend that cannot
     * returns GEIST_E_UNSUPPORTED with every state unchanged. */
    struct geist_tensor *conv_state_out;
    struct geist_tensor *delta_state_out;
    /* The output gate is sigmoid(z) (qwen4exp), not silu(z). A backend
     * without it returns GEIST_E_UNSUPPORTED with every state unchanged. */
    bool gate_sigmoid;
};

/* Arguments for fused->attention_kv_int8 and attention_kv_int4 (the int4
 * cache layout is on that slot). attention_kv_int8: the INT8 KV cache
 * (GEIST_KV_INT8), masked as prims->attention is.
 *   q       F32 DENSE [n_q,  n_q_heads,  head_dim]
 *   k, v    I8  DENSE [n_kv, n_kv_heads, head_dim]
 *   k_scale F32 DENSE [n_kv, n_kv_heads]   row (s, h) of K is k * k_scale
 *   v_scale F32 DENSE [n_kv, n_kv_heads]
 *   out     F32 DENSE [n_q,  n_q_heads,  head_dim]
 * q[t] sits at position q_offset + t, which the cache must hold:
 * q_offset + n_q <= n_kv, or the kernel returns GEIST_E_INVALID_ARG, as
 * for views that do not match; a geometry its probe refuses returns
 * GEIST_E_UNSUPPORTED.
 * The scores are integer dots: each query head is quantized to int8 with
 * scale amax/127 (round to nearest) and dotted exactly against the int8 K
 * rows. The decomposed twin is therefore not prims->attention on
 * dequantized rows but the architecture's host loop over the same bytes
 * (attention_int8_via_buffers); a kernel agrees with it to fp32 rounding
 * and gives the same bits for any thread count. On a GPU, whose division
 * need not be correctly rounded, an element of the query on a rounding
 * boundary can land one step away. */
struct geist_attention_kv_args {
    const struct geist_tensor *q;
    const struct geist_tensor *k;
    const struct geist_tensor *k_scale;
    const struct geist_tensor *v;
    const struct geist_tensor *v_scale;
    struct geist_tensor       *out;
    size_t                     q_offset;
    size_t                     sliding_window;
};

/* Arguments for fused->kv_append_q8: rows [q_position, q_position + seq) of
 * the INT8 cache (GEIST_KV_INT8), or of the INT4 one, from the layer's K and
 * V rows.
 *   k_src, v_src F32 DENSE [seq,  n_kv_heads, head_dim]
 *   k            I8  DENSE [n_kv, n_kv_heads, head_dim]
 *   v            I8  DENSE [n_kv, n_kv_heads, head_dim], or
 *                U8  DENSE [n_kv, n_kv_heads, head_dim / 2]: the INT4
 *                packing of fused->attention_kv_int4
 *   k_scale, v_scale F32 DENSE [n_kv, n_kv_heads]
 * q_position + seq <= n_kv. A row (t, h) is quantized on its own, as the
 * architecture's host loop does it: rotated first where `rotate` is set
 * (the orthonormal Walsh-Hadamard transform over head_dim, a power of two),
 * scale = max|x| / den (1 for a zero row), each element x / scale rounded to
 * nearest even. den is 127 for INT8 and 7 for the packed V unless the
 * session simulates fewer bits. k_src and v_src are left as they were. */
struct geist_kv_append_q8_args {
    const struct geist_tensor *k_src;
    const struct geist_tensor *v_src;
    struct geist_tensor       *k;
    struct geist_tensor       *k_scale;
    struct geist_tensor       *v;
    struct geist_tensor       *v_scale;
    size_t                     q_position;
    float                      k_den;
    float                      v_den;
    bool                       rotate;
};

/* Arguments for fused->attention_sinks (#243): prims->attention's q, k, v,
 * out, q_offset and sliding_window (F32 or F16 K/V, as caps.kv_f16_attention
 * allows), plus sinks, F32 DENSE [n_q_heads]: head h's logit that joins
 * every softmax of that head with a zero value row,
 *   out[t, h] = sum_s e^{q.k_s} v_s / (e^{sinks[h]} + sum_s e^{q.k_s}),
 * the sum over the keys the causal and window mask lets q[t] see. */
struct geist_attention_sinks_args {
    const struct geist_tensor *q;
    const struct geist_tensor *k;
    const struct geist_tensor *v;
    const struct geist_tensor *sinks;
    struct geist_tensor       *out;
    size_t                     q_offset;
    size_t                     sliding_window;
};

/* Arguments for fused->hadamard_rotate. x and y are F32 DENSE
 * [rows, width] views; signs is an F32 [width] vector of +/-1 or nullptr
 * (all +1). Forward (inverse == false):
 *
 *     y = H_block( signs * P(x) )
 *
 * where P is the grouped-value permutation below and H_block the
 * orthonormal Sylvester Walsh-Hadamard matrix applied independently to
 * every contiguous run of `block` elements (block a power of two dividing
 * width). Inverse (inverse == true, no permutation allowed):
 *
 *     y = signs * H_block(x)
 *
 * P is the identity when perm_rep <= 1. Otherwise width must equal
 * perm_hd * perm_nk * perm_rep and P reorders a tiled [rep][nk][hd]
 * feature layout into grouped [nk][rep][hd]:
 *
 *     P(x)[d + hd*(r + rep*k)] = x[d + hd*(k + nk*r)]
 *
 * y may alias x only when there is no permutation. */
struct geist_hadamard_args {
    const struct geist_tensor *x;
    const struct geist_tensor *signs; /* nullable */
    struct geist_tensor       *y;
    size_t                     block;
    size_t                     perm_hd;
    size_t                     perm_nk;
    size_t                     perm_rep;
    bool                       inverse;
};

/* How fused->moe_route turns a row of router logits into weights (#373),
 * llama.cpp's expert_gating_func. The selection is the k largest (biased)
 * logits in all three.
 *   SOFTMAX         the selected ones' softmax probabilities over all n,
 *                   renormalised over the k when norm.
 *   SOFTMAX_WEIGHT  the softmax over the k selected logits alone (GPT-OSS).
 *   SIGMOID         the selected ones' sigmoid(logit) (DeepSeek-V3, #376),
 *                   renormalised over the k when norm.
 * @stability EXPERIMENTAL */
enum geist_moe_route_gating : uint32_t {
    GEIST_MOE_ROUTE_SOFTMAX        = 0,
    GEIST_MOE_ROUTE_SOFTMAX_WEIGHT = 1,
    GEIST_MOE_ROUTE_SIGMOID        = 2,
};
static_assert(sizeof(enum geist_moe_route_gating) == sizeof(uint32_t));

/* The router fused->moe_route runs: m rows of n logits, k picks per row.
 * bias, when not nullptr, is F32 DENSE [n], added to every row's logits
 * before anything else reads them (GPT-OSS's ffn_gate_inp.bias).
 *
 * DeepSeek-V3's router (#376), in llama.cpp's build_moe_ffn order (the
 * host's moe_route): the scores are the gating's (softmax over all n, the
 * sigmoid, or the logits for SOFTMAX_WEIGHT); sel_bias (nullable, F32
 * DENSE [n], exp_probs_b) is added to them for the selection alone; with
 * n_group > 1 the n experts form n_group equal groups, a group scores the
 * sum of its two best selection scores and only the topk_group best groups
 * stay eligible; the k best eligible selection scores are picked (ties:
 * the lower id; groups too). Their weights are the unbiased scores (the
 * softmax over the k for SOFTMAX_WEIGHT), divided by their sum, clamped
 * below at 2^-14, when norm, then times w_scale (0: 1). Without sel_bias,
 * groups and a scale this is the selection and weights above.
 *
 * A backend returns GEIST_E_UNSUPPORTED for a gating, bias or option it
 * does not run. @stability EXPERIMENTAL */
struct geist_moe_route_args {
    size_t                       m, n, k;
    enum geist_moe_route_gating  gating;
    bool                         norm;
    const struct geist_tensor   *bias;
    const struct geist_tensor   *sel_bias;
    float                        w_scale;
    size_t                       n_group, topk_group;
};

/* The gated linear unit fused->glu runs (#373): a = x + x_bias, b = z +
 * z_bias, then
 *   SILU        silu(a) * b (silu_mul's);
 *   SWIGLU_OAI  a' = min(a, limit), b' = clamp(b, -limit, limit),
 *               a' * sigmoid(alpha * a') * (b' + 1) (ggml_swiglu_oai;
 *               GPT-OSS: alpha 1.702, limit 7).
 * @stability EXPERIMENTAL */
enum geist_glu_act : uint32_t {
    GEIST_GLU_SILU       = 0,
    GEIST_GLU_SWIGLU_OAI = 1,
};
static_assert(sizeof(enum geist_glu_act) == sizeof(uint32_t));

/* x_bias / z_bias: nullptr, or F32 DENSE rows of the width of x, one per
 * expert: row r of x takes bias row ids[r] (uint32 at the start of `ids`,
 * written on the device earlier in the batch), or row 0 when ids is
 * nullptr (one expert's rows). @stability EXPERIMENTAL */
struct geist_glu_args {
    enum geist_glu_act         act;
    float                      alpha, limit;
    const struct geist_tensor *x_bias;
    const struct geist_tensor *z_bias;
    const struct geist_buffer *ids;
};

/* The routed experts' FFN of a mixture of experts, fused->moe_ffn_ids's
 * arguments (#486): n experts, m tokens of k routed slots each, ids the m *
 * k uint32 expert ids at the start of `ids` (moe_route's). w0 / experts:
 * gate, up and down as fused->linear_t_ids takes them (expert 0's weight,
 * resolved here; the n experts back to back). glu: the activation, its
 * x_bias the gate's and z_bias the up projection's biases, one row per
 * expert (its ids unused: a slot takes its own expert's row); nullptr:
 * silu(gate) * up, no biases. x F32 [m, n_in] (one row per token), g F32
 * [m * k, n_out of gate] (written: the activated rows), y F32 [m * k,
 * n_out of down], each with a row stride of at least its width.
 * @stability EXPERIMENTAL */
struct geist_moe_ffn_args {
    size_t                       n, m, k;
    const struct geist_glu_args *glu;
    const struct geist_weight   *w0[3];
    const struct geist_tensor   *experts[3];
    const struct geist_buffer   *ids;
    const struct geist_tensor   *x;
    struct geist_tensor         *g;
    struct geist_tensor         *y;
};

/* Every slot here is an OPTIMIZATION: the arch must be able to produce the
 * same result from core + primitives. nullptr = always decomposed; a
 * non-null slot may still return GEIST_E_UNSUPPORTED for geometries its
 * kernel doesn't cover, and the caller falls back. The one exception is
 * hadamard_rotate (see its comment): a model that needs it refuses to load
 * where the probe says no, rather than running a host round-trip per call.
 *
 * Probe-and-bind: plan-bound call sites consult `supported` once at
 * plan-build time; the others negotiate per call. The contract is
 * strict: if `supported` returns true for a query, the op MUST return
 * GEIST_OK (or a real error like OOM — never GEIST_E_UNSUPPORTED) for
 * every call matching that query. Probe and kernel live side by side in
 * the backend; test_fused_probe_agreement_unit checks the pairing. */
struct geist_backend_fused {
    /* Load-time probe backing the plan-bound call sites. nullptr = the
     * backend answers no to every probe (its fusions are then only
     * reachable through the remaining per-call negotiation sites). */
    bool (*supported)(struct geist_backend *be, const struct geist_fusion_query *q);

    /* y = gelu_tanh(x) * z. F32 DENSE. FFN fast path for GEGLU;
     * callers fall back to gelu_tanh + mul when nullptr. */
    enum geist_status (*gelu_tanh_mul)(struct geist_backend      *be,
                                       const struct geist_tensor *x,
                                       const struct geist_tensor *z,
                                       struct geist_tensor       *y);

    /* Fused y = silu(x) * z — the SwiGLU epilogue twin of
     * gelu_tanh_mul. Must match prims->silu + prims->mul bit-exactly
     * (same formula, one pass). nullptr = callers run the pair. */
    enum geist_status (*silu_mul)(struct geist_backend      *be,
                                  const struct geist_tensor *x,
                                  const struct geist_tensor *z,
                                  struct geist_tensor       *y);

    /* y = act(x + x_bias, z + z_bias) as geist_glu_args says, row by row:
     * the expert FFN's activation with its biases (#373). x, z and y F32
     * DENSE of one shape [rows, n]; y may alias x. Its decomposed twin is
     * the host's (moe_act_cols). nullptr = a mixture of experts whose
     * experts need it (biases, SWIGLU_OAI) keeps them off this device.
     * EXPERIMENTAL. */
    enum geist_status (*glu)(struct geist_backend         *be,
                             const struct geist_glu_args  *a,
                             const struct geist_tensor    *x,
                             const struct geist_tensor    *z,
                             struct geist_tensor          *y);

    /* y[t,j] = gelu_tanh(x[t,j]) * z[t,j] * scale[j].
     * GEGLU+AWQ fusion for transformer FFNs. scale is per-channel
     * across the last dimension. nullptr means callers use gelu_tanh_mul
     * and a separate scale pass. */
    enum geist_status (*gelu_tanh_mul_scaled)(struct geist_backend      *be,
                                              const struct geist_tensor *x,
                                              const struct geist_tensor *z,
                                              const float               *scale,
                                              struct geist_tensor       *y);

    /* Tensor-based linear for batched-submit (GPU) backends. The engine
     * passes the x/weight/y views it already builds alongside the
     * resolved weight, letting the backend encode the GEMM asynchronously
     * instead of receiving host pointers (which force a pipeline flush per
     * call). Return GEIST_E_UNSUPPORTED to fall back to the resolved
     * linear_m1/linear_mN host-pointer kernels. nullptr = resolved kernels
     * only. */
    enum geist_status (*linear_t)(struct geist_backend      *be,
                                  const struct geist_tensor *x,
                                  const struct geist_weight *w,
                                  const struct geist_tensor *t_w,
                                  size_t                     m,
                                  struct geist_tensor       *y);

    /* Fused two-weight linear: y0 = x·w0^T, y1 = x·w1^T with one pass
     * over the activations. w0/w1 must share dtype and shape (used for
     * the k/v projections). Backends may support only a subset (e.g.
     * seq==1, Q4_K) — GEIST_E_UNSUPPORTED falls back to two linear_t
     * calls. nullptr = always separate. */
    enum geist_status (*linear_t_pair)(struct geist_backend      *be,
                                       const struct geist_tensor *x,
                                       const struct geist_weight *w0,
                                       const struct geist_tensor *t_w0,
                                       const struct geist_weight *w1,
                                       const struct geist_tensor *t_w1,
                                       size_t                     m,
                                       struct geist_tensor       *y0,
                                       struct geist_tensor       *y1);

    /* Fused three-weight linear: y0 = x·w0^T, y1 = x·w1^T, y2 = x·w2^T in
     * one dispatch (the q/k/v projections, #17). Unlike linear_t_pair the
     * weights may differ in dtype and n_out; they share n_in. Not
     * plan-bound: backends support a subset (e.g. m == 1 and some dtype
     * triples) and return GEIST_E_UNSUPPORTED, before any work, for the
     * rest, which falls back to linear_t / linear_t_pair. nullptr = never
     * fused. */
    enum geist_status (*linear_t_triple)(struct geist_backend      *be,
                                         const struct geist_tensor *x,
                                         const struct geist_weight *w0,
                                         const struct geist_tensor *t_w0,
                                         const struct geist_weight *w1,
                                         const struct geist_tensor *t_w1,
                                         const struct geist_weight *w2,
                                         const struct geist_tensor *t_w2,
                                         size_t                     m,
                                         struct geist_tensor       *y0,
                                         struct geist_tensor       *y1,
                                         struct geist_tensor       *y2);

    /* Grouped linear (#78 phase 3): y[j] = x[j] · w[j]^T for j in [0, n),
     * one row each — the decode step of n mixture-of-experts experts in one
     * pass instead of n. The w[j] share dtype, n_in and n_out; x is
     * [n, n_in] and y [n, n_out], F32 DENSE. Its decomposed twin is n
     * linear_t calls, which GEIST_E_UNSUPPORTED (a dtype, a weight not
     * resident) falls back to. Plan-bound: supported(GEIST_FUSED_LINEAR_
     * GROUPED) with m = 1 and gate_w / up_w / down_w the weights to check.
     * nullptr = always separate. */
    enum geist_status (*linear_t_grouped)(struct geist_backend            *be,
                                          size_t                           n,
                                          const struct geist_weight *const w[GEIST_AT_LEAST(n)],
                                          const struct geist_tensor       *x,
                                          struct geist_tensor             *y);

    /* Start executing the work recorded so far without waiting for it, so
     * the host computes while the device works (#161: a decode step's hot
     * experts run while the CPU runs the cold ones). For batched-submit
     * backends; its decomposed twin is doing nothing — the work then runs
     * at the next wait. nullptr = nothing to start. */
    void (*submit)(struct geist_backend *be);

    /* out[t][c] = add[t][c] + sum_{k in [start[t], start[t+1])} w[k] *
     * y[rows[k]][c] for t in [0, m), c in [0, d): mixture-of-experts outputs,
     * weighted by the router, onto the partial sums the host made, one
     * output row per token (#161, #163). start, rows, w and add are HOST
     * memory, read during the call — work already started (submit) is not
     * waited for. y is [*, d] and out [m, d], F32 DENSE on this backend.
     * Its decomposed twin is the host loop over a mapped y. Plan-bound:
     * supported(GEIST_FUSED_ROWS_WEIGHTED_SUM) with m the most tokens.
     * nullptr = the host loop. */
    enum geist_status (*rows_weighted_sum)(struct geist_backend      *be,
                                           size_t                     m,
                                           size_t                     d,
                                           size_t                     n,
                                           const uint32_t             start[GEIST_AT_LEAST(m + 1)],
                                           const uint32_t             rows[GEIST_AT_LEAST(n)],
                                           const float                w[GEIST_AT_LEAST(n)],
                                           const float                add[GEIST_AT_LEAST(m * d)],
                                           const struct geist_tensor *y,
                                           struct geist_tensor       *out);

    /* out[i][c] = x[src[i]][c] for i in [0, n), c in [0, d): rows gathered
     * on the device, e.g. a mixture-of-experts layer's rows in its experts'
     * order (#163). src is HOST memory, read during the call, not waiting
     * for work already started. x is [*, d] and out [n, d], F32 DENSE.
     * Its decomposed twin is n buffer_copy calls. Plan-bound:
     * supported(GEIST_FUSED_ROWS_GATHER) with m the most rows. nullptr =
     * buffer_copy row by row. */
    enum geist_status (*rows_gather)(struct geist_backend      *be,
                                     size_t                     n,
                                     size_t                     d,
                                     const uint32_t             src[GEIST_AT_LEAST(n)],
                                     const struct geist_tensor *x,
                                     struct geist_tensor       *out);

    /* Fused out = embed_table[token_id, :] * scale.
     *   embed_table shape [vocab_size, d_model]
     *   out         shape [d_model] (1D) or [1, d_model] (2D)
     * Returns GEIST_E_INVALID_ARG if token_id is out of range. Batched-submit
     * backends keep the per-token embed/PLE-table lookups (and their
     * scaling) on-device instead of dequantizing through a mapped host
     * pointer. nullptr = arch dequantizes on the host. */
    enum geist_status (*embedding_lookup_scaled)(struct geist_backend      *be,
                                                 const struct geist_tensor *embed_table,
                                                 geist_token_t              token_id,
                                                 float                      scale,
                                                 struct geist_tensor       *out);

    /* Batched twin of embedding_lookup_scaled: one dispatch embeds
     * n_rows chunk tokens into out [n_rows, d_model]. Decomposed twin:
     * n_rows calls of embedding_lookup_scaled (the arch falls back to
     * that loop on nullptr or non-OK). Consumer: the prefill chunk
     * loop, which otherwise pays one tiny dispatch per token. */
    enum geist_status (*embedding_lookup_scaled_rows)(
            struct geist_backend      *be,
            size_t                     n_rows,
            const struct geist_tensor *embed_table,
            const geist_token_t        ids[GEIST_AT_LEAST(n_rows)],
            float                      scale,
            struct geist_tensor       *out);

    /* Fused f32→f16 KV-cache append: convert k_src/v_src (F32 DENSE
     * [seq, kv_heads, head_dim]) and store them at row q_position of the
     * F16 caches (F16 DENSE 3D views onto the cache buffers). Whether the
     * backend's attention accepts F16 K/V is signalled by
     * caps.kv_f16_attention, NOT by this slot's presence. nullptr = FP32
     * KV cache only. */
    enum geist_status (*kv_append_f16)(struct geist_backend      *be,
                                       const struct geist_tensor *k_src,
                                       const struct geist_tensor *v_src,
                                       size_t                     q_position,
                                       struct geist_tensor       *k_cache,
                                       struct geist_tensor       *v_cache);

    /* Device greedy argmax over a [1, n] F32 logits row. The backend
     * flushes its pending pipeline for a 4-byte index read instead of the
     * arch mapping the whole logits row. Tie-break = lowest index
     * (matches geist_sampler_argmax). GEIST_E_UNSUPPORTED = arch scans on
     * the host. nullptr = always host. */
    enum geist_status (*argmax_f32)(struct geist_backend      *be,
                                    const struct geist_tensor *logits,
                                    int32_t                   *out_index);

    /* A decode step that is not waited for (#590). The four slots come
     * together or not at all; the consumer is the transformer's decode
     * step, which commits the forward of the token it has just returned and
     * the next one behind it while that runs, the next input token being
     * the argmax the device has not handed to the host yet.
     *
     * argmax_f32_ids: argmax_f32 over the row, the index written as a
     * uint32 to slot `slot` of `ids` (a host-visible buffer of uint32)
     * inside the open region, without the flush and the read. The caller
     * maps `ids` once and keeps the mapping: a slot is read through it
     * after async_wait of the region that wrote it, because a map at that
     * point would wait for the regions submitted since as well.
     * embedding_lookup_scaled_ids: embedding_lookup_scaled of the token id
     * in that slot, read on the device when the kernel runs; the same
     * values as embedding_lookup_scaled of that id. Both return
     * GEIST_E_UNSUPPORTED outside a region. */
    enum geist_status (*argmax_f32_ids)(struct geist_backend      *be,
                                        const struct geist_tensor *logits,
                                        struct geist_buffer       *ids,
                                        size_t                     slot);
    enum geist_status (*embedding_lookup_scaled_ids)(struct geist_backend      *be,
                                                     const struct geist_tensor *embed_table,
                                                     struct geist_buffer       *ids,
                                                     size_t                     slot,
                                                     float                      scale,
                                                     struct geist_tensor       *out);

    /* region_end_async: parallel_region_end for a region opened with
     * parallel_region_begin (token as there, not 0), but the work is
     * submitted and not waited for. *out_ticket names it for async_wait;
     * 0 means the backend waited after all (nothing is in flight). Work
     * submitted later runs after it. The backend waits for everything in
     * flight before any host access to buffer contents (map, upload,
     * download), so only the session state the in-flight work writes needs
     * the caller's care.
     * async_wait: returns once the ticket's work has run, with its status;
     * each ticket is waited for exactly once, 0 is a no-op. */
    enum geist_status (*region_end_async)(struct geist_backend *be,
                                          int                   token,
                                          uint64_t             *out_ticket);
    enum geist_status (*async_wait)(struct geist_backend *be, uint64_t ticket);

    /* BitNet activation fake-quant, in place: per row, scale = 127 / max(
     * absmax, 1e-5), q = clamp(round-half-away(x * scale), -128, 127), x =
     * q / scale (HF 1bitLLM utils_quant.py). x [rows, n] F32 DENSE. nullptr =
     * the arch runs the same loop on the host. */
    enum geist_status (*bitnet_act_quant)(struct geist_backend *be, struct geist_tensor *x);

    /* Fused FFN gate+up matvec with GeGLU epilogue:
     *   y = gelu_tanh(x · gate_w^T) * (x · up_w^T)
     * One kernel reads x once for both weights and applies the activation
     * in the epilogue. x [rows, d_in], gate_w/up_w resolved weight
     * tensors [inter, d_in] (same dtype and shape), y [rows, inter]. Backends may support only a
     * subset (e.g. rows==1, Q4_K) — GEIST_E_UNSUPPORTED falls back to the decomposed ops. nullptr =
     * always decomposed. */
    enum geist_status (*ffn_gate_up)(struct geist_backend      *be,
                                     const struct geist_tensor *x,
                                     const struct geist_tensor *gate_w,
                                     const struct geist_tensor *up_w,
                                     struct geist_tensor       *y);

    /* ffn_gate_up with the SwiGLU epilogue (#17):
     *   y = silu(x · gate_w^T) * (x · up_w^T)
     * Same contract as ffn_gate_up otherwise; plan-bound through
     * GEIST_FUSED_FFN_GATE_UP_SILU. nullptr = always decomposed. */
    enum geist_status (*ffn_gate_up_silu)(struct geist_backend      *be,
                                          const struct geist_tensor *x,
                                          const struct geist_tensor *gate_w,
                                          const struct geist_tensor *up_w,
                                          struct geist_tensor       *y);

    /* ffn_gate_up with the pre-FFN rmsnorm folded in:
     *   xn = rmsnorm(x) * norm_w;  y = gelu_tanh(xn·gate_w^T) * (xn·up_w^T)
     * Each workgroup recomputes the row's inverse RMS from x — cheaper
     * than a separate norm dispatch on the serial decode chain. Same
     * contract as ffn_gate_up otherwise; GEIST_E_UNSUPPORTED falls back
     * to the decomposed rmsnorm + FFN front. nullptr = always decomposed. */
    enum geist_status (*ffn_norm_gate_up)(struct geist_backend      *be,
                                          const struct geist_tensor *x,
                                          const struct geist_tensor *norm_w,
                                          float                      eps,
                                          const struct geist_tensor *gate_w,
                                          const struct geist_tensor *up_w,
                                          struct geist_tensor       *y);

    /* Fused gemma attention q/k/v prep:
     *   q: per-head rmsnorm(q)*q_norm_w, then RoPE — in place.
     *   k (when non-null): per-head rmsnorm*k_norm_w + RoPE, written back
     *      AND appended at row q_position of k_cache.
     *   v (when non-null): per-head rmsnorm*v_norm_w, written back AND
     *      appended to v_cache.
     * q [seq, n_q_heads, hd], k/v [seq, n_kv_heads, hd], norm weights
     * [hd], cos/sin [seq, hd] views already positioned at q_position,
     * caches F32 or F16 DENSE 3D views. Half-split (non-interleaved)
     * RoPE only. GEIST_E_UNSUPPORTED = arch falls back to the decomposed
     * ops. nullptr = always decomposed. */
    enum geist_status (*attn_qkv_prep)(struct geist_backend      *be,
                                       struct geist_tensor       *q,
                                       struct geist_tensor       *k,
                                       struct geist_tensor       *v,
                                       const struct geist_tensor *q_norm_w,
                                       const struct geist_tensor *k_norm_w,
                                       const struct geist_tensor *v_norm_w,
                                       const struct geist_tensor *cos,
                                       const struct geist_tensor *sin,
                                       float                      eps,
                                       size_t                     q_position,
                                       struct geist_tensor       *k_cache,
                                       struct geist_tensor       *v_cache);

    /* Fused Llama / Qwen3 attention prep, attn_qkv_prep's twin (#17):
     *   q: per-head rmsnorm(q)*q_norm_w when q_norm_w is non-null, RoPE,
     *      then * q_scale — in place.
     *   k: per-head rmsnorm(k)*k_norm_w when k_norm_w is non-null, RoPE —
     *      written back AND appended at row q_position of k_cache.
     *   v: appended at row q_position of v_cache, unchanged.
     * q [seq, n_q_heads, hd], k/v [seq, n_kv_heads, hd], norm weights
     * [hd], cos/sin [seq, n_rot] (n_rot <= hd, even) positioned at
     * q_position, caches F32 or F16 DENSE 3D views. Half-split RoPE over
     * the first n_rot elements. Plan-bound through
     * GEIST_FUSED_ATTN_ROPE_APPEND. nullptr = always decomposed. */
    enum geist_status (*attn_rope_append)(struct geist_backend      *be,
                                          struct geist_tensor       *q,
                                          struct geist_tensor       *k,
                                          const struct geist_tensor *v,
                                          const struct geist_tensor *q_norm_w,
                                          const struct geist_tensor *k_norm_w,
                                          const struct geist_tensor *cos,
                                          const struct geist_tensor *sin,
                                          float                      eps,
                                          float                      q_scale,
                                          size_t                     q_position,
                                          struct geist_tensor       *k_cache,
                                          struct geist_tensor       *v_cache);

    /* Fused gemma-3n PLE block:
     *   gate = gelu_tanh(x · gate_w^T) * ple_in
     *   y    = res + rmsnorm(gate · proj_w^T) * norm_w
     * x [rows, d_in], gate_w [hpl, d_in], ple_in [rows, hpl] (row stride
     * may exceed hpl — slab views), proj_w [d_model, hpl], res/y
     * [rows, d_model], norm_w [d_model]; weights are resolved tensors.
     * gate_scratch [rows, hpl] and proj_scratch [rows, d_model] hold the
     * intermediates. Backends may support only a subset (e.g. rows==1,
     * F32 weights) — anything else returns GEIST_E_UNSUPPORTED and the
     * arch runs the decomposed ops. nullptr = always decomposed.
     * norm_w nullptr, on a backend that answers GEIST_FUSED_RMSNORM_ADD_NORM:
     * the block stops at proj_scratch (gate · proj_w^T) and leaves y alone,
     * for the arch to finish with rmsnorm_add_norm. */
    enum geist_status (*ple_block)(struct geist_backend      *be,
                                   const struct geist_tensor *x,
                                   const struct geist_tensor *gate_w,
                                   const struct geist_tensor *ple_in,
                                   const struct geist_tensor *proj_w,
                                   const struct geist_tensor *res,
                                   const struct geist_tensor *norm_w,
                                   float                      eps,
                                   struct geist_tensor       *gate_scratch,
                                   struct geist_tensor       *proj_scratch,
                                   struct geist_tensor       *y);

    /* Fused y = res + rmsnorm(x) * w — the post-norm residual step. Same
     * contract as rmsnorm followed by add; all F32 DENSE with matching
     * shapes, y may alias res or x. nullptr = arch issues separate
     * rmsnorm + add ops. */
    enum geist_status (*rmsnorm_add)(struct geist_backend      *be,
                                     const struct geist_tensor *res,
                                     const struct geist_tensor *x,
                                     const struct geist_tensor *w,
                                     float                      eps,
                                     struct geist_tensor       *y);

    /* Gated-DeltaNet's causal depthwise convolution, q/k normalization,
     * gated delta-rule recurrence, per-head RMSNorm and SiLU output gate.
     * See geist_deltanet_mix_args. This is a stateful fusion: OK means z
     * contains the mixer output and both recurrent state tensors have
     * advanced; GEIST_E_UNSUPPORTED guarantees neither state was changed
     * and lets the architecture run its host reference implementation. */
    enum geist_status (*deltanet_mix)(struct geist_backend                 *be,
                                      const struct geist_deltanet_mix_args *args);

    /* Split qwen35's joint per-head [query | output-gate] projection into
     * dense query and gate rows without a host gather. joint is
     * [rows, heads * 2 * head_dim], q/gate are [rows, heads * head_dim]. */
    enum geist_status (*attn_qgate_split)(struct geist_backend      *be,
                                          const struct geist_tensor *joint,
                                          size_t                     heads,
                                          size_t                     head_dim,
                                          struct geist_tensor       *q,
                                          struct geist_tensor       *gate);

    /* y = x * sigmoid(gate), elementwise over matching F32 DENSE rows.
     * y may alias x; nullptr leaves the architecture's mapped fallback. */
    enum geist_status (*sigmoid_mul)(struct geist_backend      *be,
                                     const struct geist_tensor *x,
                                     const struct geist_tensor *gate,
                                     struct geist_tensor       *y);

    /* Blockwise Walsh-Hadamard activation transform for models whose
     * weights were stored in a rotated basis (prism.hadamard GGUF keys).
     * See geist_hadamard_args. The one slot without a decomposed
     * fallback: a model that needs it refuses to load unless `supported`
     * answers yes for GEIST_FUSED_HADAMARD_ROTATE at every rotated width,
     * instead of running a host round-trip per call. The probe covers
     * geometry only: a kernel that fails to build on the device (a Metal
     * shader compile error) still surfaces at the first call. */
    enum geist_status (*hadamard_rotate)(struct geist_backend             *be,
                                         const struct geist_hadamard_args *args);

    /* Attention over the INT8 KV cache. See geist_attention_kv_args.
     * Plan-bound per layer: GEIST_FUSED_ATTN_KV_INT8 with head_dim and the
     * head counts; nullptr (or a probe that says no) leaves the
     * architecture's host loop. */
    enum geist_status (*attention_kv_int8)(struct geist_backend                 *be,
                                           const struct geist_attention_kv_args *args);

    /* Attention over the INT4 KV cache (GEIST_KV_INT4), with
     * geist_attention_kv_args as for attention_kv_int8 except V (K stays
     * I8 [n_kv, n_kv_heads, head_dim]: a 4-bit K breaks QK-norm models,
     * #53):
     *   v       U8 DENSE [n_kv, n_kv_heads, head_dim / 2]   two signed 4-bit
     *           values per byte, element 2i in the low nibble and 2i + 1 in
     *           the high one, two's complement (the cache holds [-7, 7])
     * head_dim is even. Everything else, the query quantization, the checks
     * and the codes they return included, is attention_kv_int8's; its
     * decomposed twin is the architecture's attention_int4_via_buffers.
     * Plan-bound per layer like attention_kv_int8, with
     * GEIST_FUSED_ATTN_KV_INT4. */
    enum geist_status (*attention_kv_int4)(struct geist_backend                 *be,
                                           const struct geist_attention_kv_args *args);

    /* The quantizing append of the INT8 and INT4 KV caches, for a backend
     * whose attention_kv_int8 / attention_kv_int4 read the cache where the
     * host cannot write it cheaply. See geist_kv_append_q8_args. The
     * architecture calls it on the layers whose plan binds one of those two
     * kernels, with their probe's geometry; nullptr leaves its host loop. */
    enum geist_status (*kv_append_q8)(struct geist_backend                 *be,
                                      const struct geist_kv_append_q8_args *args);

    /* A residual step and the pre-norm that reads its result, one pass:
     *   y = (res + rmsnorm(x) * w) * scale      (w nullptr: res + x)
     *   z = rmsnorm(y) * z_w
     * i.e. rmsnorm_add (or add), scale_f32 and rmsnorm in that order, and
     * bit-identical to them on the same backend. All F32 DENSE rows of
     * one shape, w and z_w [cols]; y may alias res or x, z aliases none of
     * them. Plan-bound with GEIST_FUSED_RMSNORM_ADD_NORM (any m up to the
     * probed one). nullptr = the arch issues the separate ops. */
    enum geist_status (*rmsnorm_add_norm)(struct geist_backend      *be,
                                          float                      eps,
                                          float                      scale,
                                          const struct geist_tensor *res,
                                          const struct geist_tensor *x,
                                          const struct geist_tensor *w,
                                          const struct geist_tensor *z_w,
                                          struct geist_tensor       *y,
                                          struct geist_tensor       *z);

    /* Mixture-of-experts decode on the device (#201): with every routed
     * expert of a layer resolved here, the layer's routing, experts and
     * weighted sum run without the host. EXPERIMENTAL.
     *
     * moe_route: for t in [0, a->m), the a->k largest of row t's a->n
     * logits plus a->bias -- ranked by (logit descending, id ascending),
     * the host's moe_route -- as uint32 ids[t * k + j] at the start of
     * `ids`, and their weights as a->gating says as w[t * k + j] (F32
     * DENSE [m * k]). A row with a non-finite (biased) logit sets the
     * uint32 at byte flag_offset of `ids` to 1 (never cleared here) and
     * still writes k ids < n. logits is F32 [m, n] (row stride >= n).
     *
     * linear_t_ids: y[s] = W_e x[r] for s in [0, m * k), e = ids[s], r = s
     * (x_per_slot) or s / k. `experts` holds the n experts' weights back to
     * back -- expert e's [n_out, n_in] from byte e * w0->raw_nbytes of it,
     * each laid out as w0 (expert 0's weight, resolved here) -- x is F32
     * [m or m * k, n_in], y F32 [m * k, n_out], each with a row stride of
     * at least its width (#376: per-head slices of a wider row).
     *
     * moe_weighted_sum: out[t][c] = add[t][c] + sum_{j < k} w[t * k + j] *
     * (y[t * k + j][c] + bias[ids[t * k + j]][c]) for t in [0, m), c in
     * [0, d), the sum in j order. w F32 [m * k], y F32 [m * k, d], add and
     * out F32 [m, d]; out may alias add. bias (the experts' output biases,
     * F32 DENSE [n, d]) and ids may be nullptr: no bias.
     *
     * Plan-bound: supported(GEIST_FUSED_MOE_DEVICE) with m the most tokens,
     * gate_w / up_w / down_w expert 0's weights and moe_route the router
     * (nullptr: plain softmax) answers for all three. nullptr = the host
     * routes. */
    enum geist_status (*moe_route)(struct geist_backend              *be,
                                   const struct geist_moe_route_args *a,
                                   const struct geist_tensor         *logits,
                                   struct geist_buffer       *ids,
                                   size_t                     flag_offset,
                                   struct geist_tensor       *w);
    enum geist_status (*linear_t_ids)(struct geist_backend      *be,
                                      size_t                     n,
                                      size_t                     m,
                                      size_t                     k,
                                      bool                       x_per_slot,
                                      const struct geist_weight *w0,
                                      const struct geist_tensor *experts,
                                      const struct geist_buffer *ids,
                                      const struct geist_tensor *x,
                                      struct geist_tensor       *y);
    enum geist_status (*moe_weighted_sum)(struct geist_backend      *be,
                                          size_t                     m,
                                          size_t                     k,
                                          size_t                     d,
                                          const struct geist_tensor *w,
                                          const struct geist_tensor *y,
                                          const struct geist_tensor *add,
                                          const struct geist_tensor *bias,
                                          const struct geist_buffer *ids,
                                          struct geist_tensor       *out);

    /* The experts' FFN of a prefill chunk in one call (#486):
     *   g[s] = act(gate_e x[s / k] + gate bias[e], up_e x[s / k] + up bias[e])
     *   y[s] = down_e g[s]
     * for s in [0, a->m * a->k), e = ids[s] -- linear_t_ids for gate and up,
     * glu (silu_mul without a->glu) and linear_t_ids for down, within the
     * GEMMs' rounding of them, with the slots bucketed by expert once for
     * the three. GEIST_E_UNSUPPORTED (nothing recorded): those four calls
     * instead -- the backend's kernel does not cover the geometry (a decode
     * step's rows, gate and up of different dtypes). nullptr = always
     * those. EXPERIMENTAL. */
    enum geist_status (*moe_ffn_ids)(struct geist_backend             *be,
                                     const struct geist_moe_ffn_args *a);

    /* Mixture-of-experts decode with the experts split between a GPU and
     * the CPU (#162): the device routes (moe_route) and starts the experts
     * it holds before the host has seen the router. EXPERIMENTAL.
     *
     * linear_t_sel: y[s] = W_e x[s * x_per_slot] for s in [0, k) with
     * e = ids[s] (uint32 at the start of `ids`, written by the
     * device earlier in the batch) and w[e] != nullptr; a slot whose expert
     * has no weight here (w[e] == nullptr) is skipped, its y row left as it
     * was. w[0, n) are resolved here and share dtype, n_in and n_out; the
     * array and its weights stay unchanged while their copies here live (the
     * backend may keep what it derived from the array, keyed by its
     * address). x is F32 [1 or k, n_in], y F32 [k, n_out].
     *
     * submit_mark: starts the work recorded so far, as submit, and returns
     * a mark for it (0: none, the work already waited for).
     * map_marked: waits until the work up to `mark` is done -- not for work
     * started after it -- and returns the host pointer of `buf` (a
     * GEIST_BUFFER_IO buffer), or nullptr (a failed batch: the backend
     * error). One mark is outstanding at a time.
     *
     * Plan-bound: supported(GEIST_FUSED_LINEAR_GROUPED) for the experts'
     * weights answers for linear_t_sel. nullptr = the host routes. */
    enum geist_status (*linear_t_sel)(struct geist_backend            *be,
                                      size_t                           n,
                                      const struct geist_weight *const w[GEIST_AT_LEAST(n)],
                                      size_t                           k,
                                      bool                             x_per_slot,
                                      const struct geist_buffer       *ids,
                                      const struct geist_tensor       *x,
                                      struct geist_tensor             *y);
    uint64_t (*submit_mark)(struct geist_backend *be);
    void *(*map_marked)(struct geist_backend *be, uint64_t mark, struct geist_buffer *buf);

    /* Optional (#26, batched decode): deltanet_mix for n independent
     * sessions, one row each, in one call. args describes the n rows (seq =
     * n) as for deltanet_mix; its conv_state / delta_state are ignored: row
     * t reads and advances conv_states[t] and delta_states[t], each a
     * session's own state with the geometry deltanet_mix requires. Same
     * math, in the same order, as n deltanet_mix calls of one row each.
     * GEIST_E_UNSUPPORTED guarantees no state changed. nullptr = one
     * deltanet_mix call per session. */
    enum geist_status (*deltanet_mix_states)(struct geist_backend                 *be,
                                             size_t                                n,
                                             const struct geist_deltanet_mix_args *args,
                                             struct geist_tensor *const conv_states[GEIST_AT_LEAST(n)],
                                             struct geist_tensor *const delta_states[GEIST_AT_LEAST(n)]);

    /* Mixture-of-experts prefill with cold experts copied to the device
     * (#239). EXPERIMENTAL.
     *
     * stage_reserve: makes n_slots device slots, each big enough for any
     * weight of this backend's layout shaped like one of like[0, n_like)
     * (dtype, n_in, n_out); a call asking no more than what exists keeps
     * them. Called at load, never per step.
     *
     * stage_weights: copies the weights w[0, n), each resolved on this
     * backend with GEIST_W_HOST (held in host memory), into the slots.
     * Until the next call, linear_t binds a weight's slot instead of its
     * host copy. The copies run beside the work already recorded (on a
     * transfer queue where the device has one, else in the batch); the
     * first linear_t that reads a staged weight waits for them on the
     * device, the host never waits for them. They start only after the work
     * that read the previous weights is done. GEIST_E_UNSUPPORTED (nothing
     * staged, the previous weights no longer bound): n above n_slots, a
     * weight twice, a weight that is not a host-held weight of this
     * backend, or bigger than a slot.
     *
     * nullptr = no staging: cold experts stay on the CPU. */
    enum geist_status (*stage_reserve)(struct geist_backend            *be,
                                       size_t                           n_slots,
                                       size_t                           n_like,
                                       const struct geist_weight *const like[GEIST_AT_LEAST(n_like)]);
    enum geist_status (*stage_weights)(struct geist_backend            *be,
                                       size_t                           n,
                                       const struct geist_weight *const w[GEIST_AT_LEAST(n)]);

    /* Optional (#243, GPT-OSS): attention with a sink logit per head, see
     * geist_attention_sinks_args. GEIST_E_UNSUPPORTED (nothing written):
     * the architecture runs its host twin over mapped buffers instead.
     * nullptr = that twin. EXPERIMENTAL. */
    enum geist_status (*attention_sinks)(struct geist_backend                    *be,
                                         const struct geist_attention_sinks_args *args);

    /* qwen4exp's hyper-connections: hc residual streams of d per token,
     * F32 DENSE contiguous rows. nullptr or GEIST_E_UNSUPPORTED (nothing
     * dispatched): the architecture's host path.
     *
     * grouped_rmsnorm: x, y [m, groups * d], w [groups * d]; every d-slice
     * of a row normalized on its own, times its slice of w. y may alias x.
     * hc_collapse: x, gate [m, hc * d], y [m, d];
     *   y[t, c] = (1/hc) sum_s x[t, s*d + c] * sigmoid(gate[t, s*d + c]).
     * hc_scatter: inj [m, hc] (nullptr: every weight 1), o [m, d],
     *   r [m, hc * d]; r[t, s*d + c] = (accumulate ? r[t, s*d + c] : 0) +
     *   2 * sigmoid(scale * inj[t, s]) * o[t, c]. */
    enum geist_status (*grouped_rmsnorm)(struct geist_backend      *be,
                                         size_t                     groups,
                                         float                      eps,
                                         const struct geist_tensor *x,
                                         const struct geist_tensor *w,
                                         struct geist_tensor       *y);
    enum geist_status (*hc_collapse)(struct geist_backend      *be,
                                     size_t                     hc,
                                     const struct geist_tensor *x,
                                     const struct geist_tensor *gate,
                                     struct geist_tensor       *y);
    enum geist_status (*hc_scatter)(struct geist_backend      *be,
                                    size_t                     hc,
                                    float                      scale,
                                    bool                       accumulate,
                                    const struct geist_tensor *inj,
                                    const struct geist_tensor *o,
                                    struct geist_tensor       *r);
};

/* ====================================================================== */
/* Capability bits — explicit, never inferred.                             */
/* ====================================================================== */

/* Plain bools, embedded by value in the descriptor (zero-init = none).
 * Each names its consumer; a bit nobody reads gets deleted. */
struct geist_backend_caps {
    /* attention() reads F16 K/V views. Consumer: KV-mode resolution —
     * GEIST_KV_AUTO may pick an F16 cache (env GEIST_KV_F16=0 forces
     * FP32). Requires fused->kv_append_f16 to be usable. */
    bool kv_f16_attention;

    /* GEIST_KV_AUTO turns an FP32 cache into F16 on its own (the GPUs).
     * A backend that reads F16 K/V without this bit gives F16 only to a
     * session or a model family that asks for it (#48). Consumer:
     * KV-mode resolution. */
    bool kv_f16_by_default;

    /* Batched-submit pipeline (GPU): host round-trips stall it.
     * Consumers: spec head disables itself; weight loading prefers the
     * backend-arena mode over mmap-alias; KV-mode resolution defaults to
     * FP32; session m_max cap is raised. */
    bool batched_submit;

    /* parallel_region_begin/end are implemented and meaningful.
     * Consumer: documentation/asserts only — callers still null-check
     * the hooks themselves. */
    bool manages_host_threads;

    /* Weights must live inside backend buffers (buffer_create + upload);
     * host-mmap'd GGUF pages cannot be bound by the device. Consumer:
     * weight loading disables the mmap-alias default (backend-arena
     * mode). Unified-memory GPUs (metal) leave this false. */
    bool weights_need_backend_arena;

    /* resolve_weight uploads the matrices into private device buffers, so
     * the host-side copy of those matrices is dead once the model is
     * loaded. Consumer: weight loading leaves every matrix it resolves out
     * of the backend arena (read straight from the GGUF mmap at resolve
     * time and keeps the mmap open) — otherwise a model needs its size
     * twice; lookup-only tables (an untied token_embd, the PLE table) are
     * not resolved and their rows are gathered on the host. Only
     * meaningful together with weights_need_backend_arena. */
    bool weights_device_copy;

    /* A dispatch makes every buffer it binds resident in full, and host
     * writes land in memory the device reads in place (unified memory).
     * A lookup-only table — the PLE table, an untied token_embd — then
     * costs its whole size in RAM when looked up on the device, but only
     * the rows a step reads when the host gathers them straight out of the
     * mmap. Consumer: exec_plan's model-level lookup decisions. Set by
     * metal. */
    bool lookup_tables_on_host;

    /* resolve_weight's GEIST_E_UNSUPPORTED is final: no other path
     * (fused->linear_t, a host fallback) runs a matrix it refused.
     * Consumer: weight loading refuses such a model at load with
     * GEIST_E_UNSUPPORTED, naming the tensor, instead of at the first
     * prefill — so "auto" can fall back to the CPU. Set by metal, whose
     * linear_t covers exactly the resolver's dtypes. */
    bool resolve_weight_complete;

    /* Bumped by the backend whenever kernel performance character
     * changes enough to invalidate measured calibrations without any
     * tunable being renamed (the "faster kernel, same knob" case).
     * Feeds the opaque calibration key. */
    uint32_t calibration_generation;

    /* deltanet_mix() sub-chunks long sequences internally (the O(C²)
     * chunk recipe runs at its own optimal granularity regardless of
     * the caller's m). Consumer: state_create skips the DN m_max cap,
     * so the surrounding GEMMs keep their occupancy-friendly batch.
     * Opt-in after measuring: set by metal and the CPU backends (whose
     * host path sub-chunks); vulkan runs the same host path but is
     * unmeasured and keeps the cap. */
    bool dn_subchunk;

    /* Preferred prefill batch size (m_max) measured for this backend;
     * 0 = use the arch default. Consumer: state_create's m_max default. */
    size_t preferred_m_max;

    /* Largest batch (rows) the backend's kernels accept per call;
     * 0 = uncapped. Every backend with per-call row limits MUST set
     * this (CPU quant kernels size stack arrays from it). Consumers:
     * session_alloc's m_max validation, the GEIST_M_MAX env clamp,
     * exec_plan's prefill-regime probes. */
    size_t max_m;

    /* KV-cache dtype default under GEIST_KV_AUTO (opts and GEIST_KV_*
     * env overrides win; see resolve_kv_mode). GEIST_KV_AUTO (= 0 =
     * zero-init) means no preference — the arch falls back to FP32.
     * Platform-specific compilands (cpu_neon/cpu_scalar) set this per
     * their own build target; the arch layer never sniffs platforms. */
    enum geist_kv_mode preferred_kv_mode;

    /* Allocate a layer's INT8/INT4 KV cache as one buffer with K and V as
     * aliased slices, V offset half a row (at most half a page) from K, so
     * K and V rows do not map to the same CPU cache sets. Needs
     * buffer_create_aliased on a GEIST_MEMORY_MAPPED buffer. Consumer:
     * session allocation. Opt-in after measuring: cpu_x86. */
    bool kv_q8_block;

    /* The same for the dense (FP32/F16) KV cache, with V offset one KV
     * head's slice (rounded up to 64 bytes); not applied with a single KV
     * head. The dense caches then live in host memory, so only for backends
     * whose attention reads them there. Consumer: session allocation.
     * Opt-in after measuring: cpu_x86. */
    bool kv_dense_block;

    /* deepseek2's latent attention runs on the device (#376): scale_f32 on
     * row views, fused->linear_t_ids on per-head row views with a stride,
     * attention at the absorbed MLA's 520-576-dim head. Consumer:
     * deepseek2's mla_device; without it a GPU refuses the absorbed layout
     * and assembles the decompressed one on the host. Set by metal and
     * vulkan (#504). */
    bool mla_device;
};

/* ====================================================================== */
/* Calibration — measured per-machine tuning (EXPERIMENTAL)                */
/* ====================================================================== */

/* One measurable tuning knob a backend exposes to the calibration
 * driver. `name` doubles as the blob line key and matches the knob's
 * GEIST_* env override (documented per backend). `measure` runs the
 * backend-specific A/B or sweep for THIS machine and writes the best
 * value; budget_ns is a target, not a deadline. The driver owns
 * everything around it (repeats, variance notes, serialization). */
enum geist_tunable_kind : uint32_t {
    GEIST_TUNABLE_BOOL, /* value 0 / 1 */
    GEIST_TUNABLE_SIZE, /* positive size-class value */
};
static_assert(sizeof(enum geist_tunable_kind) == sizeof(uint32_t));

struct geist_tunable {
    const char             *name;
    enum geist_tunable_kind kind;
    enum geist_status (*measure)(struct geist_backend *be, uint64_t budget_ns, int64_t *out_value);
};

/* ====================================================================== */
/* Backend Descriptor                                                      */
/* ====================================================================== */

/* Each backend exports one of these as a `const` extern. The engine's
 * registry array points at descriptors of compiled-in backends. */
struct geist_backend_resources;
struct geist_backend_memory;
struct geist_backend_descriptor {
    const char *name;

    /* Core table. Required. */
    const struct geist_backend_vtbl *vtbl;

    /* Primitive ops. Required (relu_squared, scale_f32, add_bias and layernorm
     * may be nullptr, see the table). name, vtbl and prims are the descriptor's required
     * members (GEIST_BACKEND_DESCRIPTOR, backend_tables.h). */
    const struct geist_backend_primitives *prims;

    /* Fused fast paths. nullptr = backend has no fusions at all. */
    const struct geist_backend_fused *fused;

    /* Measurable tuning knobs for geist_backend_calibrate(). nullptr =
     * backend has no calibrated tunables (seeds + env only). */
    const struct geist_tunable *(*tunables)(size_t *out_count);

    /* Optional observational provider, independent of frozen compute ops.
     * Consumer: geist_backend_resources_snapshot. nullptr means unsupported;
     * the public status is the capability result, never inferred from name. */
    enum geist_status (*resources_snapshot)(const struct geist_backend     *be,
                                            struct geist_backend_resources *out);

    /* Optional, observational: the device memory the backend allocates from.
     * Consumer: geist_backend_memory_info (a runtime sizing the context
     * window on a GPU). nullptr = unsupported (CPU backends). */
    enum geist_status (*memory_info)(const struct geist_backend  *be,
                                     struct geist_backend_memory *out);

    /* Explicit capability bits (by value; zero-init = none). */
    struct geist_backend_caps caps;
};

/* ====================================================================== */
/* Engine-Side Internals Visible to Backends                               */
/* ====================================================================== */

/* The full struct geist_backend definition. Backends need read access to
 * .alloc (for routing internal allocations through the user-provided
 * allocator) and to the error slot (for setting detailed messages). */
struct geist_backend {
    const struct geist_backend_descriptor *desc;
    struct geist_allocator                 alloc;

    /* Backend-private state, set during create(). */
    void *state;

    /* Error slot — DIAGNOSTIC DETAIL ONLY. Control flow runs through
     * enum geist_status returns; code that reads geist_backend_errcode
     * to decide WHETHER something failed is a bug. Set via
     * geist_backend_set_error; writes are guarded by err_mu so concurrent
     * sessions can't interleave messages; reads (geist_backend_errmsg) return a pointer into the
     * slot and are last-writer-wins across sessions — read it after a
     * failing call on your own session. */
    enum geist_status err_code;
    char              err_msg[512];
    pthread_mutex_t   err_mu;

    /* Applied calibration values (EXPERIMENTAL). Written only by
     * geist_backend_apply_calibration before the first resolve_weight;
     * `locked` is set by the weight-load path and freezes the store.
     * Backends consult it via geist_calibration_lookup when building
     * their kernel policy. */
    struct geist_calibration_state {
        bool   locked;
        size_t n_values;
        struct geist_calibration_value {
            char    name[48];
            int64_t value;
        } values[32];
    } calibration;

    /* Engine-owned. Set when the name "auto" picked this GPU backend and a
     * CPU backend is compiled in: a model load this backend refuses for
     * its weight formats (GEIST_E_UNSUPPORTED) or its memory budget
     * (GEIST_E_OOM) retries on that CPU backend (docs/API_CONTRACT.md).
     * Explicit names never set it. */
    bool auto_cpu;
    /* Set by the load this backend refused with GEIST_E_UNSUPPORTED when
     * auto_cpu is set and the model wants the CPU backend with this one as
     * its prefill twins (GEIST_SPLIT_PREFILL); the engine's retry reads
     * and clears it. */
    bool auto_twins;
    /* The opts this backend was created with (zeroed for nullptr, which
     * every backend reads the same), for that CPU backend. */
    struct geist_backend_opts opts;
};

/* ====================================================================== */
/* Calibration API (EXPERIMENTAL)                                          */
/* ====================================================================== */

/* Measures all tunables of the backend and serializes the result into a
 * portable UTF-8 text blob owned by the caller. budget_ns is a target
 * budget, not a hard deadline. If buf is nullptr or buf_size is
 * insufficient, *required_size receives the needed size (including the
 * terminating NUL) and the call returns GEIST_E_INVALID_ARG without
 * measuring. The library performs no persistence — consumers decide
 * whether and where the blob is cached (key it via
 * geist_backend_calibration_key). @stability EXPERIMENTAL */
enum geist_status geist_backend_calibrate(struct geist_backend *be,
                                          uint64_t              budget_ns,
                                          char                 *buf,
                                          size_t                buf_size,
                                          size_t               *required_size);

/* Applies a caller-supplied calibration blob. Accepted only if the
 * blob's key exactly matches this backend's current execution
 * environment (otherwise GEIST_E_STALE_CALIBRATION) and only before the
 * first weight resolve (otherwise GEIST_E_INVALID_STATE). Atomic: on
 * any validation error the backend is unchanged. Effective precedence
 * per tunable: env override ?? calibration ?? built-in seed.
 * @stability EXPERIMENTAL */
enum geist_status
geist_backend_apply_calibration(struct geist_backend *be, const char *blob, size_t blob_size);

/* Writes the opaque calibration key for this backend's execution
 * environment (same required_size contract as calibrate). The key's
 * contents are implementation-defined; consumers may use it verbatim as
 * a cache-lookup key. @stability EXPERIMENTAL */
enum geist_status geist_backend_calibration_key(const struct geist_backend *be,
                                                char                       *buf,
                                                size_t                      buf_size,
                                                size_t                     *required_size);

/* Backend-side helper: the applied calibration value for `name`, or
 * false when none was applied (use the seed). */
bool geist_calibration_lookup(const struct geist_backend *be, const char *name, int64_t *out);

/* The fused table, or a shared all-null table when the backend has none —
 * lets callers null-check slots without null-checking the table. */
extern const struct geist_backend_fused geist_backend_no_fused;
static inline const struct geist_backend_fused *
geist_backend_fused_tbl(const struct geist_backend *be) {
    return be->desc->fused != nullptr ? be->desc->fused : &geist_backend_no_fused;
}

/* Helpers backends call to record an error. The format attribute checks
 * every call's arguments against its format string (#343). */
[[gnu::format(printf, 3, 4)]] void geist_backend_set_error(struct geist_backend *be,
                             enum geist_status     code,
                             const char           *fmt,
                             ...);

/* Allocator convenience: route a backend allocation through be->alloc. */
[[nodiscard]] void *geist_backend_alloc(struct geist_backend *be, size_t bytes, size_t alignment);
void                geist_backend_free(struct geist_backend *be, void *ptr);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* GEIST_BACKEND_H */
