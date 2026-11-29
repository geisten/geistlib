/*
 * src/backends/cpu_xtensa/backend.c — backend for the Xtensa LX7 of the
 * ESP32-S3.
 *
 * Layer: BACKEND.
 *
 * cpu_scalar's tables under a name of its own (docs/ESP32S3.md), in the way
 * cpu_x86 started from cpu_scalar (#441), with four kernels of its own: an
 * I2_S weight (BitNet b1.58) runs on int8 activations through a PIE kernel
 * that reads the weight as stored (linear_i2s.c, pie_i2s.S), a dense F16
 * weight is copied once to int8 or FP32 (linear_f16.c, pie_q8.S), rmsnorm
 * sums in float (elementwise.c), and attention over an FP32 KV cache runs
 * four keys at a time (attention.c).
 *
 * It is portable C apart from the pie_*.S kernels, which only the firmware
 * build assembles and which have a C twin each, so it builds and runs on
 * every host; that is how its tables are checked before a board is involved.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "internal.h"

#include "../cpu_scalar/internal.h"

#include <geist.h>
#include <geist_backend.h>
#include <geist_weight.h>
#include "backend_tables.h"

#include "clock.h"
#include "host_ops.h"
#include "quant.h"

/* Borrowed from cpu_scalar (exported there; mk/backend-cpu_xtensa.mk
 * compiles its units into a build without BACKENDS=cpu_scalar too). */
extern const struct geist_backend_fused cpu_scalar_fused;

/* ---------- Lifecycle: the backend has no state ---------- */

[[nodiscard]] static enum geist_status cpu_xtensa_create(struct geist_backend            *be,
                                                         const struct geist_backend_opts *opts) {
    (void) be;
    (void) opts;
    cpu_xtensa_profile_init();
    return GEIST_OK;
}

static void cpu_xtensa_destroy(struct geist_backend *be) {
    (void) be;
}

/* ---------- Weights ---------- */

/* cpu_scalar's mapping first: it validates the weight and binds every
 * dtype (and, for a borrower, no pair, triple or row-range kernel). Then
 * the kernels of this backend replace cpu_scalar's where they fit: W2A8 for
 * I2_S (linear_i2s.c), an int8 or FP32 copy for dense F16 (linear_f16.c). */
[[nodiscard]] static enum geist_status cpu_xtensa_resolve_weight(struct geist_backend *be,
                                                                 struct geist_weight  *w) {
    const enum geist_status st = cpu_scalar_resolve_weight(be, w);
    if (st != GEIST_OK) {
        return st;
    }
    if (w->dtype == (uint16_t) GEIST_DTYPE_I2_S) {
        cpu_xtensa_linear_i2s_bind(w);
    } else if (w->dtype == (uint16_t) GEIST_DTYPE_F16) {
        cpu_xtensa_linear_f16_bind(w);
    }
    return GEIST_OK;
}

/* ---------- Tables ---------- */

static const struct geist_backend_vtbl cpu_xtensa_vtbl =
        GEIST_BACKEND_VTBL(cpu_xtensa_destroy,
                           geist_host_buffer_create,
                           geist_host_buffer_destroy,
                           geist_host_buffer_create_aliased,
                           geist_host_buffer_upload,
                           geist_host_buffer_download,
                           geist_host_buffer_map,
                           geist_host_buffer_unmap,
                           .create         = cpu_xtensa_create,
                           .resolve_weight = cpu_xtensa_resolve_weight);

/* ---------- Primitives, counted when the profile is on ---------- */

#define XT_TIMED(slot, call)                                    \
    do {                                                        \
        if (!cpu_xtensa_profile_on) {                           \
            return (call);                                      \
        }                                                       \
        const uint64_t          xt_t0 = geist_now_ns();         \
        const enum geist_status xt_st = (call);                 \
        cpu_xtensa_profile_add((slot), geist_now_ns() - xt_t0); \
        return xt_st;                                           \
    } while (0)

[[nodiscard]] static enum geist_status xt_rmsnorm(struct geist_backend      *be,
                                                  const struct geist_tensor *x,
                                                  const struct geist_tensor *w,
                                                  float                      eps,
                                                  struct geist_tensor       *y) {
    XT_TIMED(CPU_XTENSA_PROF_RMSNORM, cpu_xtensa_rmsnorm(be, x, w, eps, y));
}

[[nodiscard]] static enum geist_status xt_add(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    XT_TIMED(CPU_XTENSA_PROF_ADD, cpu_scalar_add(be, a, b, y));
}

[[nodiscard]] static enum geist_status xt_mul(struct geist_backend      *be,
                                              const struct geist_tensor *a,
                                              const struct geist_tensor *b,
                                              struct geist_tensor       *y) {
    XT_TIMED(CPU_XTENSA_PROF_MUL, cpu_scalar_mul(be, a, b, y));
}

[[nodiscard]] static enum geist_status
xt_relu_squared(struct geist_backend *be, const struct geist_tensor *x, struct geist_tensor *y) {
    XT_TIMED(CPU_XTENSA_PROF_RELU_SQUARED, cpu_scalar_relu_squared(be, x, y));
}

[[nodiscard]] static enum geist_status xt_rope_apply(struct geist_backend      *be,
                                                     struct geist_tensor       *x,
                                                     const struct geist_tensor *cos,
                                                     const struct geist_tensor *sin) {
    XT_TIMED(CPU_XTENSA_PROF_ROPE, cpu_scalar_rope_apply(be, x, cos, sin));
}

[[nodiscard]] static enum geist_status xt_attention(struct geist_backend      *be,
                                                    const struct geist_tensor *q,
                                                    const struct geist_tensor *k,
                                                    const struct geist_tensor *v,
                                                    size_t                     q_offset,
                                                    size_t                     sliding_window,
                                                    struct geist_tensor       *out) {
    struct geist_host_attn a;
    if (geist_host_attn_views(be, q, k, v, out, &a) != GEIST_OK || a.f16 || a.n_kv == 0) {
        XT_TIMED(CPU_XTENSA_PROF_ATTENTION,
                 cpu_scalar_attention(be, q, k, v, q_offset, sliding_window, out));
    }
    const uint64_t t0 = cpu_xtensa_profile_on ? geist_now_ns() : 0;
    cpu_xtensa_attention_f32(a.n_q,
                             a.n_kv,
                             q_offset,
                             a.n_q_heads,
                             a.n_kv_heads,
                             a.head_dim,
                             sliding_window,
                             a.q,
                             (const float *) a.k,
                             (const float *) a.v,
                             a.out);
    if (cpu_xtensa_profile_on) {
        cpu_xtensa_profile_add(CPU_XTENSA_PROF_ATTENTION, geist_now_ns() - t0);
    }
    return GEIST_OK;
}

/* cpu_scalar's primitives, except rmsnorm (elementwise.c) and attention over
 * an FP32 KV cache (attention.c). */
static const struct geist_backend_primitives cpu_xtensa_prims =
        GEIST_BACKEND_PRIMS(xt_rmsnorm,
                            xt_add,
                            xt_mul,
                            cpu_scalar_gelu_tanh,
                            cpu_scalar_silu,
                            xt_rope_apply,
                            xt_attention,
                            .relu_squared = xt_relu_squared,
                            .add_bias     = geist_host_add_bias,
                            .layernorm    = geist_host_layernorm);

const struct geist_backend_descriptor geist_backend_cpu_xtensa =
        GEIST_BACKEND_DESCRIPTOR("cpu_xtensa",
                                 cpu_xtensa_vtbl,
                                 cpu_xtensa_prims,
                                 .fused = &cpu_scalar_fused,
                                 .caps  = {
                                         .max_m            = GEIST_QUANT_M_CAP,
                                         .dn_subchunk      = true,
                                         .kv_f16_attention = true,
                                         /* FP32: faster than the int8 cache on the chip at
                                          * the contexts measured (docs/ESP32S3.md, "KV
                                          * cache"); four times its bytes. */
                                         .preferred_kv_mode = GEIST_KV_FP32,
                                 });
