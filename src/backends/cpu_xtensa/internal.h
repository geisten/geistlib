/*
 * src/backends/cpu_xtensa/internal.h — the Xtensa LX7 (ESP32-S3) backend.
 *
 * Layer: BACKEND.
 */
#ifndef GEIST_INTERNAL_BACKEND_CPU_XTENSA_INTERNAL_H
#define GEIST_INTERNAL_BACKEND_CPU_XTENSA_INTERNAL_H

#ifndef GEIST_INTERNAL_BACKEND_LAYER
#error "cpu_xtensa/internal.h is internal to the backend layer."
#endif

#include <geist.h>

#include <stddef.h>
#include <stdint.h>

/* ---- I2_S (BitNet b1.58) on int8 activations (linear_i2s.c) ----
 *
 * I2_S stores 128 weights per 32 bytes, already striped: byte bb holds the
 * codes of weights bb, bb+32, bb+64 and bb+96 in bits 6-7, 4-5, 2-3 and
 * 0-1. The kernel therefore reads the weight exactly as it is stored, from
 * the mapped file, without a repack and without a byte of RAM for it. */

struct geist_weight;

/* Bind the W2A8 kernels to an I2_S weight the resolver's precheck has
 * passed (n_in is then a multiple of 256). Nothing changes, and cpu_scalar's
 * binding stays, when raw is not 16-byte aligned. */
void cpu_xtensa_linear_i2s_bind(struct geist_weight *w);

/* Per-row symmetric int8: xq[i] = round(x[i] * 127 / max|x|), the rule of
 * the other backends' W2A8 paths. Returns max|x| / 127 and sum(xq). */
[[nodiscard]] float
cpu_xtensa_quantize_act_row(size_t n_in, const float *x, int8_t *xq, int32_t *sum_out);

/* sum(code[i] * xq[i]) for one I2_S row of `n_in` weights; subtract
 * sum(xq) for sum(weight[i] * xq[i]). `row` and `xq` are 16-byte aligned,
 * n_in is a multiple of 128, and 16 readable bytes follow xq[n_in - 1]. */
[[nodiscard]] int32_t cpu_xtensa_i2s_row_dot(size_t n_in, const uint8_t *row, const int8_t *xq);

/* ---- Profile of the backend's entry points (profile.c) ---- */

enum cpu_xtensa_prof : uint32_t {
    CPU_XTENSA_PROF_RMSNORM,
    CPU_XTENSA_PROF_ADD,
    CPU_XTENSA_PROF_MUL,
    CPU_XTENSA_PROF_RELU_SQUARED,
    CPU_XTENSA_PROF_ROPE,
    CPU_XTENSA_PROF_ATTENTION,
    CPU_XTENSA_PROF_I2S_QUANT,
    CPU_XTENSA_PROF_I2S_DOT,
    CPU_XTENSA_PROF_F16,
    CPU_XTENSA_PROF_Q8,
    CPU_XTENSA_PROF_COUNT,
};

extern bool cpu_xtensa_profile_on;

/* Reads GEIST_PROFILE_FORWARD; called when a backend is created. */
void cpu_xtensa_profile_init(void);
/* One call of `slot` that took `ns` (clock.h, geist_now_ns). */
void cpu_xtensa_profile_add(enum cpu_xtensa_prof slot, uint64_t ns);

/* Prints the counters to stderr and, with `reset`, starts them again. Does
 * nothing while the profile is off. A firmware calls it; a process that
 * exits can call it from the same place it prints the arch profile. */
void cpu_xtensa_profile_report(bool reset);

/* ---- Primitives of its own (elementwise.c) ---- */

struct geist_backend;
struct geist_tensor;

/* rmsnorm with a float sum of squares; cpu_scalar's is in double. */
[[nodiscard]] enum geist_status cpu_xtensa_rmsnorm(struct geist_backend      *be,
                                                   const struct geist_tensor *x,
                                                   const struct geist_tensor *w,
                                                   float                      eps,
                                                   struct geist_tensor       *y);

/* ---- Dense F16, copied once to int8 or FP32 (linear_f16.c) ----
 *
 * Bind the W8A8 kernels to an F16 weight the resolver's precheck has passed,
 * with the int8 copy in aux_fp32; the FP32 kernels and an FP32 copy when
 * n_in is not a multiple of 32 or GEIST_Q8_LMHEAD=0. Nothing changes, and
 * cpu_scalar's binding stays, when the copy cannot be allocated or the
 * weight must not be repacked. */
void cpu_xtensa_linear_f16_bind(struct geist_weight *w);

/* sum(w[i] * x[i]) of the int8 head (linear_f16.c). w and x 16-byte
 * aligned, n_in a multiple of 32, 16 readable bytes after x[n_in - 1]. */
[[nodiscard]] int32_t cpu_xtensa_q8_row_dot(size_t n_in, const int8_t *w, const int8_t *x);

/* Causal attention over an FP32 KV cache, bit-identical to the shared
 * reference (attention.c). Shapes as in struct geist_host_attn. */
void cpu_xtensa_attention_f32(size_t       n_q,
                              size_t       n_kv,
                              size_t       q_offset,
                              size_t       n_q_heads,
                              size_t       n_kv_heads,
                              size_t       head_dim,
                              size_t       sliding_window,
                              const float *q,
                              const float *k,
                              const float *v,
                              float       *out);

#if defined(__XTENSA__)
/* pie_q8.S: cpu_xtensa_q8_row_dot's sum over `pairs` 32-byte pairs. */
int32_t cpu_xtensa_pie_q8_dot32(const int8_t *w, const int8_t *x, int pairs);

/* pie_i2s.S: cpu_xtensa_i2s_row_dot's sum over `groups` 32-byte groups. */
int32_t
cpu_xtensa_pie_i2s_dot128(const uint8_t *row, const int8_t *xq, int groups, const uint32_t *mask03);
#endif

#endif /* GEIST_INTERNAL_BACKEND_CPU_XTENSA_INTERNAL_H */
