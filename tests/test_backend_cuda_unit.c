/* The CUDA backend on a real device:
 *
 *   - buffer upload/download round trips in VRAM (KV_CACHE role) and in
 *     host-visible memory (the default), the latter also through map;
 *   - a view at an offset reads and writes its parent's bytes;
 *   - buffer_copy device to device, and between aliased host memory and
 *     the device;
 *   - memory_info: 0 < free <= total, not unified;
 *   - prims->add on 1, 1000 and 1<<20 elements, in VRAM and in place,
 *     bit-identical to the host's float add;
 *   - every other primitive (mul, silu, gelu_tanh, scale_f32, add_bias,
 *     rmsnorm, rope_apply, attention incl. GQA, a window and more keys than
 *     one score block) against cpu_scalar's;
 *   - linear for each resolved dtype (F32, F16, Q8_0, Q4_0, Q5_0, Q4_K,
 *     Q5_K, Q6_K) at m = 1 and m = 11, through fused->linear_t on device
 *     views and through the staged host-pointer kernel, against the
 *     src/quant dequantization in double;
 *   - argmax_f32: the lowest index of the maximum;
 *   - a dtype without a kernel is refused by resolve_weight.
 *
 * SKIPs (exit 77) when the build has no cuda backend or the machine no
 * NVIDIA driver/device. */
#include "test_helpers.h"

#include "quant.h"

#include <geist.h>
#include <geist_backend.h>
#include <geist_util.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
#define check(ok, what) (g_fail |= geist_expect((ok), (what)))

static struct geist_backend *g_be;

static struct geist_buffer *buf_new(size_t bytes, enum geist_buffer_role role) {
    struct geist_buffer *b = nullptr;
    return g_be->desc->vtbl->buffer_create(g_be, bytes, role, GEIST_MEMORY_AUTO, &b) == GEIST_OK
                   ? b
                   : nullptr;
}

static void test_buffers(void) {
    const struct geist_backend_vtbl *v   = g_be->desc->vtbl;
    constexpr size_t                 N   = 4096;
    uint8_t                         *src = malloc(N), *got = malloc(N);
    for (size_t i = 0; i < N; i++) {
        src[i] = (uint8_t) (i * 131u + 7u);
    }
    /* VRAM and host-visible round trips */
    struct geist_buffer *dev  = buf_new(N, GEIST_BUFFER_KV_CACHE);
    struct geist_buffer *host = buf_new(N, GEIST_BUFFER_SCRATCH);
    check(dev != nullptr && host != nullptr, "buffer_create");
    check(v->buffer_map(dev) == nullptr, "VRAM has no host mapping");
    check(v->buffer_upload(dev, N, src) == GEIST_OK, "upload VRAM");
    memset(got, 0, N);
    check(v->buffer_download(N, got, dev) == GEIST_OK && memcmp(got, src, N) == 0,
          "VRAM round trip");
    check(v->buffer_upload(host, N, src) == GEIST_OK, "upload host-visible");
    const uint8_t *m = v->buffer_map(host);
    check(m != nullptr && memcmp(m, src, N) == 0, "host-visible map sees the upload");
    v->buffer_unmap(host);

    /* a view at an offset */
    struct geist_buffer *view = nullptr;
    check(v->buffer_create_view(g_be, dev, 1000, 96, GEIST_BUFFER_KV_CACHE, &view) == GEIST_OK,
          "buffer_create_view");
    check(v->buffer_create_view(
                  g_be, dev, N - 8, 9, GEIST_BUFFER_KV_CACHE, &(struct geist_buffer *) {nullptr}) ==
                  GEIST_E_INVALID_ARG,
          "a view past its parent is refused");
    memset(got, 0, N);
    check(v->buffer_download(96, got, view) == GEIST_OK && memcmp(got, src + 1000, 96) == 0,
          "view reads its parent at the offset");
    uint8_t ones[96];
    memset(ones, 0xA5, sizeof ones);
    check(v->buffer_upload(view, sizeof ones, ones) == GEIST_OK, "upload into the view");
    check(v->buffer_download(N, got, dev) == GEIST_OK && memcmp(got + 1000, ones, 96) == 0 &&
                  memcmp(got, src, 1000) == 0 && memcmp(got + 1096, src + 1096, N - 1096) == 0,
          "the view wrote its range only");

    /* device to device, aliased host <-> device */
    struct geist_buffer *dev2 = buf_new(N, GEIST_BUFFER_KV_CACHE);
    check(dev2 != nullptr && v->buffer_copy(dev2, 0, dev, 0, N) == GEIST_OK, "copy DtoD");
    memset(got, 0, N);
    check(v->buffer_download(N, got, dev2) == GEIST_OK && memcmp(got + 1000, ones, 96) == 0 &&
                  memcmp(got, src, 1000) == 0,
          "DtoD copied every byte");
    uint8_t             *ext   = malloc(N);
    struct geist_buffer *alias = nullptr;
    check(v->buffer_create_aliased(g_be, ext, N, GEIST_BUFFER_WEIGHT, &alias) == GEIST_OK,
          "buffer_create_aliased");
    check(v->buffer_map(alias) == ext, "aliased map is the host pointer");
    check(v->buffer_copy(alias, 0, dev2, 0, N) == GEIST_OK && memcmp(ext, got, N) == 0,
          "copy device -> aliased host");
    ext[0] ^= 0xFF;
    check(v->buffer_copy(dev2, 0, alias, 0, 1) == GEIST_OK &&
                  v->buffer_download(1, got, dev2) == GEIST_OK && got[0] == ext[0],
          "copy aliased host -> device");
    check(v->buffer_copy(dev2, N - 4, dev, 0, 5) == GEIST_E_INVALID_ARG,
          "a copy past the end is refused");

    struct geist_backend_memory mem;
    check(geist_backend_memory_info(g_be, &mem) == GEIST_OK, "memory_info");
    printf("  memory: %.2f of %.2f GiB free\n",
           (double) mem.free_bytes / (1u << 30),
           (double) mem.total_bytes / (1u << 30));
    check(mem.total_bytes > 0 && mem.free_bytes > 0 && mem.free_bytes <= mem.total_bytes &&
                  !mem.unified_memory,
          "memory_info is sane");

    v->buffer_destroy(g_be, alias);
    v->buffer_destroy(g_be, view);
    v->buffer_destroy(g_be, dev2);
    v->buffer_destroy(g_be, host);
    v->buffer_destroy(g_be, dev);
    free(ext);
    free(src);
    free(got);
}

/* y = a + b in VRAM, then a += b in place in host-visible memory. */
static void test_add(size_t n) {
    const struct geist_backend_vtbl *v   = g_be->desc->vtbl;
    float                           *a   = geist_test_fill(n, 0.37f, 0.3f, 3.0f, 0.5f);
    float                           *b   = geist_test_fill(n, 0.11f, 1.1f, 2.0f, -0.25f);
    float                           *ref = malloc(n * sizeof(float));
    float                           *got = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        ref[i] = a[i] + b[i];
    }
    const size_t         bytes = n * sizeof(float);
    struct geist_buffer *ba    = buf_new(bytes, GEIST_BUFFER_KV_CACHE),
                        *bb    = buf_new(bytes, GEIST_BUFFER_KV_CACHE),
                        *by    = buf_new(bytes, GEIST_BUFFER_KV_CACHE),
                        *bh    = buf_new(bytes, GEIST_BUFFER_ACTIVATION);
    check(ba != nullptr && bb != nullptr && by != nullptr && bh != nullptr, "add buffers");
    check(v->buffer_upload(ba, bytes, (const uint8_t *) a) == GEIST_OK &&
                  v->buffer_upload(bb, bytes, (const uint8_t *) b) == GEIST_OK &&
                  v->buffer_upload(bh, bytes, (const uint8_t *) a) == GEIST_OK,
          "add uploads");
    struct geist_tensor ta = geist_test_tensor_f32(ba, 1, (int64_t) n, 0, 0);
    struct geist_tensor tb = geist_test_tensor_f32(bb, 1, (int64_t) n, 0, 0);
    struct geist_tensor ty = geist_test_tensor_f32(by, 1, (int64_t) n, 0, 0);
    struct geist_tensor th = geist_test_tensor_f32(bh, 1, (int64_t) n, 0, 0);
    check(g_be->desc->prims->add(g_be, &ta, &tb, &ty) == GEIST_OK, "add dispatch (VRAM)");
    check(v->buffer_download(bytes, (uint8_t *) got, by) == GEIST_OK, "add download");
    const bool same = memcmp(got, ref, bytes) == 0;
    check(g_be->desc->prims->add(g_be, &th, &tb, &th) == GEIST_OK, "add dispatch (in place)");
    const float *h      = v->buffer_map(bh);
    const bool   same_h = h != nullptr && memcmp(h, ref, bytes) == 0;
    printf("  add n=%-8zu VRAM %s, in place host-visible %s\n",
           n,
           same ? "exact" : "DIFFERS",
           same_h ? "exact" : "DIFFERS");
    check(same, "add in VRAM is the host's float add");
    check(same_h, "add in place is the host's float add");
    struct geist_tensor bad = ty;
    bad.shape[0]            = (int64_t) n + 1;
    check(g_be->desc->prims->add(g_be, &ta, &tb, &bad) == GEIST_E_INVALID_ARG,
          "add refuses a view past its buffer");
    v->buffer_destroy(g_be, ba);
    v->buffer_destroy(g_be, bb);
    v->buffer_destroy(g_be, by);
    v->buffer_destroy(g_be, bh);
    free(a);
    free(b);
    free(ref);
    free(got);
}

/* ---- primitives vs cpu_scalar ------------------------------------------- */

static struct geist_backend *g_ref; /* cpu_scalar */

/* A host-visible buffer on `be` holding n floats of `src` (or zeros). */
static struct geist_buffer *f32_buf(struct geist_backend *be, size_t n, const float *src) {
    struct geist_buffer *b = nullptr;
    if (be->desc->vtbl->buffer_create(
                be, n * sizeof(float), GEIST_BUFFER_ACTIVATION, GEIST_MEMORY_AUTO, &b) !=
        GEIST_OK) {
        return nullptr;
    }
    float *m = be->desc->vtbl->buffer_map(b);
    if (m != nullptr) {
        if (src != nullptr) {
            memcpy(m, src, n * sizeof(float));
        } else {
            memset(m, 0, n * sizeof(float));
        }
    }
    be->desc->vtbl->buffer_unmap(b);
    return b;
}

static struct geist_tensor t3(struct geist_buffer *b, int64_t d0, int64_t d1, int64_t d2) {
    return geist_test_tensor_f32(b, 3, d0, d1, d2);
}

/* max |a - b| / max(1, |b|) over n. */
static double rel_err(size_t n, const float *a, const float *b) {
    double e = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double) a[i] - (double) b[i]) / fmax(1.0, fabs((double) b[i]));
        e              = d > e || isnan(d) ? d : e;
    }
    return e;
}

/* One op on both backends: in[k] are the inputs (n[k] floats each), the
 * output n_out floats; run() builds the tensors from the buffers. */
struct op_case {
    const char  *name;
    size_t       n_in;
    size_t       n[4];
    const float *in[4];
    size_t       n_out;
    double       tol;
    enum geist_status (*run)(struct geist_backend *be,
                             struct geist_buffer  *in[4],
                             struct geist_buffer  *out,
                             const void           *arg);
    const void *arg;
};

static void op_check(const struct op_case *c) {
    struct geist_backend *bes[2] = {g_be, g_ref};
    float                *res[2] = {nullptr, nullptr};
    bool                  ok     = true;
    for (int b = 0; b < 2 && ok; b++) {
        struct geist_buffer *in[4] = {nullptr};
        for (size_t k = 0; k < c->n_in; k++) {
            in[k] = f32_buf(bes[b], c->n[k], c->in[k]);
            ok    = ok && in[k] != nullptr;
        }
        struct geist_buffer *out = f32_buf(bes[b], c->n_out, nullptr);
        ok     = ok && out != nullptr && c->run(bes[b], in, out, c->arg) == GEIST_OK;
        res[b] = malloc(c->n_out * sizeof(float));
        ok     = ok && bes[b]->desc->vtbl->buffer_download(
                               c->n_out * sizeof(float), (uint8_t *) res[b], out) == GEIST_OK;
        for (size_t k = 0; k < c->n_in; k++) {
            if (in[k] != nullptr) {
                bes[b]->desc->vtbl->buffer_destroy(bes[b], in[k]);
            }
        }
        if (out != nullptr) {
            bes[b]->desc->vtbl->buffer_destroy(bes[b], out);
        }
    }
    const double e = ok ? rel_err(c->n_out, res[0], res[1]) : INFINITY;
    printf("  %-28s rel err %.2e (tol %.0e)\n", c->name, e, c->tol);
    check(ok && e <= c->tol, c->name);
    free(res[0]);
    free(res[1]);
}

struct ew_arg {
    size_t rows, cols;
    float  s;
};

static enum geist_status run_mul(struct geist_backend *be,
                                 struct geist_buffer  *in[4],
                                 struct geist_buffer  *out,
                                 const void           *arg) {
    const struct ew_arg *a = arg;
    struct geist_tensor  x =
            geist_test_tensor_f32(in[0], 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    struct geist_tensor z =
            geist_test_tensor_f32(in[1], 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    struct geist_tensor y = geist_test_tensor_f32(out, 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    return be->desc->prims->mul(be, &x, &z, &y);
}

static enum geist_status run_silu(struct geist_backend *be,
                                  struct geist_buffer  *in[4],
                                  struct geist_buffer  *out,
                                  const void           *arg) {
    const struct ew_arg *a = arg;
    struct geist_tensor  x =
            geist_test_tensor_f32(in[0], 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    struct geist_tensor y = geist_test_tensor_f32(out, 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    return be->desc->prims->silu(be, &x, &y);
}

static enum geist_status run_gelu(struct geist_backend *be,
                                  struct geist_buffer  *in[4],
                                  struct geist_buffer  *out,
                                  const void           *arg) {
    const struct ew_arg *a = arg;
    struct geist_tensor  x =
            geist_test_tensor_f32(in[0], 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    struct geist_tensor y = geist_test_tensor_f32(out, 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    return be->desc->prims->gelu_tanh(be, &x, &y);
}

static enum geist_status run_scale(struct geist_backend *be,
                                   struct geist_buffer  *in[4],
                                   struct geist_buffer  *out,
                                   const void           *arg) {
    const struct ew_arg *a = arg;
    struct geist_tensor  x =
            geist_test_tensor_f32(in[0], 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    struct geist_tensor y = geist_test_tensor_f32(out, 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    if (be->desc->prims->scale_f32 == nullptr) { /* cpu_scalar: the host loop */
        float *xp = be->desc->vtbl->buffer_map(in[0]), *yp = be->desc->vtbl->buffer_map(out);
        for (size_t i = 0; i < a->rows * a->cols; i++) {
            yp[i] = xp[i] * a->s;
        }
        return GEIST_OK;
    }
    return be->desc->prims->scale_f32(be, &x, a->s, &y);
}

static enum geist_status run_add_bias(struct geist_backend *be,
                                      struct geist_buffer  *in[4],
                                      struct geist_buffer  *out,
                                      const void           *arg) {
    const struct ew_arg *a = arg;
    struct geist_tensor  x =
            geist_test_tensor_f32(in[0], 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    struct geist_tensor b = geist_test_tensor_f32(in[1], 1, (int64_t) a->cols, 0, 0);
    struct geist_tensor y = geist_test_tensor_f32(out, 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    if (be->desc->prims->add_bias == nullptr) { /* row by row through add, as the arch */
        const float *xp = be->desc->vtbl->buffer_map(in[0]),
                    *bp = be->desc->vtbl->buffer_map(in[1]);
        float *yp       = be->desc->vtbl->buffer_map(out);
        for (size_t i = 0; i < a->rows * a->cols; i++) {
            yp[i] = xp[i] + bp[i % a->cols];
        }
        return GEIST_OK;
    }
    return be->desc->prims->add_bias(be, &x, &b, &y);
}

static enum geist_status run_rmsnorm(struct geist_backend *be,
                                     struct geist_buffer  *in[4],
                                     struct geist_buffer  *out,
                                     const void           *arg) {
    const struct ew_arg *a = arg;
    struct geist_tensor  x =
            geist_test_tensor_f32(in[0], 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    struct geist_tensor w = geist_test_tensor_f32(in[1], 1, (int64_t) a->cols, 0, 0);
    struct geist_tensor y = geist_test_tensor_f32(out, 2, (int64_t) a->rows, (int64_t) a->cols, 0);
    return be->desc->prims->rmsnorm(be, &x, &w, a->s, &y);
}

struct rope_arg {
    size_t seq, heads, hd, n_rot;
};

/* rope in place on a copy of x in `out`. */
static enum geist_status run_rope(struct geist_backend *be,
                                  struct geist_buffer  *in[4],
                                  struct geist_buffer  *out,
                                  const void           *arg) {
    const struct rope_arg *a = arg;
    const size_t           n = a->seq * a->heads * a->hd;
    enum geist_status s = be->desc->vtbl->buffer_copy != nullptr
                                  ? be->desc->vtbl->buffer_copy(out, 0, in[0], 0, n * sizeof(float))
                                  : GEIST_E_UNSUPPORTED;
    if (s == GEIST_E_UNSUPPORTED) {
        memcpy(be->desc->vtbl->buffer_map(out),
               be->desc->vtbl->buffer_map(in[0]),
               n * sizeof(float));
        s = GEIST_OK;
    }
    struct geist_tensor x = t3(out, (int64_t) a->seq, (int64_t) a->heads, (int64_t) a->hd);
    struct geist_tensor c =
            geist_test_tensor_f32(in[1], 2, (int64_t) a->seq, (int64_t) a->n_rot, 0);
    struct geist_tensor z =
            geist_test_tensor_f32(in[2], 2, (int64_t) a->seq, (int64_t) a->n_rot, 0);
    return s == GEIST_OK ? be->desc->prims->rope_apply(be, &x, &c, &z) : s;
}

struct attn_arg {
    size_t n_q, n_kv, hq, hkv, d, q_offset, window;
};

static enum geist_status run_attn(struct geist_backend *be,
                                  struct geist_buffer  *in[4],
                                  struct geist_buffer  *out,
                                  const void           *arg) {
    const struct attn_arg *a = arg;
    struct geist_tensor    q = t3(in[0], (int64_t) a->n_q, (int64_t) a->hq, (int64_t) a->d);
    struct geist_tensor    k = t3(in[1], (int64_t) a->n_kv, (int64_t) a->hkv, (int64_t) a->d);
    struct geist_tensor    v = t3(in[2], (int64_t) a->n_kv, (int64_t) a->hkv, (int64_t) a->d);
    struct geist_tensor    o = t3(out, (int64_t) a->n_q, (int64_t) a->hq, (int64_t) a->d);
    return be->desc->prims->attention(be, &q, &k, &v, a->q_offset, a->window, &o);
}

static void test_prims(void) {
    constexpr size_t R           = 7;
    constexpr size_t C           = 1000;
    float           *x           = geist_test_fill(R * C, 0.37f, 0.3f, 12.0f, 0.5f);
    float           *z           = geist_test_fill(R * C, 0.11f, 1.1f, 2.0f, -0.25f);
    float           *w           = geist_test_fill(C, 0.05f, 0.7f, 1.0f, 1.0f);
    x[3]                         = -95.0f; /* silu's overflow-safe branch */
    const struct ew_arg  ew      = {.rows = R, .cols = C, .s = 0.125f};
    const struct ew_arg  rn      = {.rows = R, .cols = C, .s = 1e-6f};
    const struct ew_arg  rns     = {.rows = R * 5, .cols = C / 5, .s = 1e-6f}; /* warp per row */
    const struct op_case cases[] = {
            {"mul", 2, {R * C, R * C}, {x, z}, R * C, 0.0, run_mul, &ew},
            {"silu", 1, {R * C}, {x}, R * C, 1e-6, run_silu, &ew},
            {"gelu_tanh", 1, {R * C}, {x}, R * C, 1e-6, run_gelu, &ew},
            {"scale_f32", 1, {R * C}, {x}, R * C, 0.0, run_scale, &ew},
            {"add_bias", 2, {R * C, C}, {x, w}, R * C, 0.0, run_add_bias, &ew},
            {"rmsnorm", 2, {R * C, C}, {x, w}, R * C, 1e-6, run_rmsnorm, &rn},
            {"rmsnorm short", 2, {R * C, C / 5}, {x, w}, R * C, 1e-6, run_rmsnorm, &rns},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        op_check(&cases[i]);
    }

    /* rope: partial rotation (n_rot 64 of 128) and full */
    for (size_t r = 0; r < 2; r++) {
        const struct rope_arg ra = {.seq = 5, .heads = 6, .hd = 128, .n_rot = r == 0 ? 64 : 128};
        float *rx = geist_test_fill(ra.seq * ra.heads * ra.hd, 0.21f, 0.4f, 3.0f, 0.0f);
        float *rc = geist_test_fill(ra.seq * ra.n_rot, 0.03f, 0.1f, 1.0f, 0.0f);
        float *rs = geist_test_fill(ra.seq * ra.n_rot, 0.03f, 1.6f, 1.0f, 0.0f);
        const struct op_case c = {r == 0 ? "rope_apply (64 of 128)" : "rope_apply (128)",
                                  3,
                                  {ra.seq * ra.heads * ra.hd, ra.seq * ra.n_rot, ra.seq * ra.n_rot},
                                  {rx, rc, rs},
                                  ra.seq * ra.heads * ra.hd,
                                  1e-6,
                                  run_rope,
                                  &ra};
        op_check(&c);
        free(rx);
        free(rc);
        free(rs);
    }

    /* attention: GQA 8/2, 700 keys (two score blocks), decode and prefill
     * rows, with and without a window; the first three split the keys
     * (few row-heads), q20 and the prefill cases run tiled */
    const struct attn_arg aa[] = {
            {.n_q = 1, .n_kv = 700, .hq = 8, .hkv = 2, .d = 128, .q_offset = 699, .window = 0},
            {.n_q = 4, .n_kv = 700, .hq = 8, .hkv = 2, .d = 128, .q_offset = 696, .window = 0},
            {.n_q = 3, .n_kv = 700, .hq = 8, .hkv = 2, .d = 128, .q_offset = 697, .window = 100},
            {.n_q = 2, .n_kv = 40, .hq = 4, .hkv = 4, .d = 256, .q_offset = 10, .window = 0},
            {.n_q = 20, .n_kv = 700, .hq = 8, .hkv = 2, .d = 128, .q_offset = 680, .window = 0},
            /* prefill: the tiled kernel (>= 16 rows, head_dim 64/128) */
            {.n_q = 64, .n_kv = 64, .hq = 8, .hkv = 2, .d = 64, .q_offset = 0, .window = 0},
            {.n_q = 70, .n_kv = 300, .hq = 4, .hkv = 4, .d = 128, .q_offset = 230, .window = 40},
            {.n_q = 150, .n_kv = 150, .hq = 4, .hkv = 1, .d = 128, .q_offset = 0, .window = 0},
    };
    for (size_t i = 0; i < sizeof aa / sizeof aa[0]; i++) {
        const struct attn_arg *a  = &aa[i];
        const size_t           nq = a->n_q * a->hq * a->d, nk = a->n_kv * a->hkv * a->d;
        float                 *q = geist_test_fill(nq, 0.13f, 0.2f, 0.4f, 0.0f);
        float                 *k = geist_test_fill(nk, 0.07f, 0.9f, 0.5f, 0.0f);
        float                 *v = geist_test_fill(nk, 0.17f, 2.1f, 1.0f, 0.1f);
        char                   name[64];
        snprintf(name,
                 sizeof name,
                 "attention q%zu kv%zu w%zu d%zu",
                 a->n_q,
                 a->n_kv,
                 a->window,
                 a->d);
        const struct op_case c = {name, 3, {nq, nk, nk}, {q, k, v}, nq, 1e-5, run_attn, a};
        op_check(&c);
        free(q);
        free(k);
        free(v);
    }
    free(x);
    free(z);
    free(w);
}

/* ---- linear ---------------------------------------------------------------- */

/* Random blocks of `dtype` for n_out rows of n_in, every fp16 field a sane
 * scale (random bytes there would be NaN or huge). */
static uint8_t *weight_bytes(enum geist_dtype dtype, size_t n_in, size_t n_out, size_t *out_bytes) {
    /* (dtype, block elems, block bytes); a table, since -Wswitch-enum
     * wants every dtype named */
    static const size_t geo[][3] = {
            {GEIST_DTYPE_F32, 1, 4},
            {GEIST_DTYPE_F16, 1, 2},
            {GEIST_DTYPE_Q8_0, Q8_0_BLOCK_ELEMS, Q8_0_BLOCK_BYTES},
            {GEIST_DTYPE_Q4_0, Q4_0_BLOCK_ELEMS, Q4_0_BLOCK_BYTES},
            {GEIST_DTYPE_Q5_0, Q5_0_BLOCK_ELEMS, Q5_0_BLOCK_BYTES},
            {GEIST_DTYPE_Q4_K, Q4_K_BLOCK_ELEMS, Q4_K_BLOCK_BYTES},
            {GEIST_DTYPE_Q5_K, Q5_K_BLOCK_ELEMS, Q5_K_BLOCK_BYTES},
            {GEIST_DTYPE_Q6_K, Q6_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES},
    };
    size_t be = 0, bb = 0;
    for (size_t i = 0; i < sizeof geo / sizeof geo[0]; i++) {
        if (geo[i][0] == (size_t) dtype) {
            be = geo[i][1];
            bb = geo[i][2];
        }
    }
    if (be == 0) {
        return nullptr;
    }
    const size_t nb = n_out * (n_in / be), bytes = nb * bb;
    uint8_t     *p = malloc(bytes);
    uint32_t     r = 12345u;
    for (size_t i = 0; i < bytes; i++) {
        r    = r * 1664525u + 1013904223u;
        p[i] = (uint8_t) (r >> 24);
    }
    /* fp16 in [0.0039, 0.0625] with a random sign where signed: exponent
     * 7..11, so no field is NaN, inf or huge */
#define SANE16(ptr, sgn)                                                                     \
    do {                                                                                     \
        r                = r * 1664525u + 1013904223u;                                       \
        const uint16_t h = (uint16_t) (((sgn) ? (r >> 31) << 15 : 0) |                       \
                                       ((7u + (r >> 8) % 5u) << 10) | ((r >> 13) & 0x3FFu)); \
        (ptr)[0] = (uint8_t) h, (ptr)[1] = (uint8_t) (h >> 8);                               \
    } while (0)
    for (size_t b = 0; b < nb; b++) {
        uint8_t *blk = p + b * bb;
        if (dtype == GEIST_DTYPE_F32) {
            r             = r * 1664525u + 1013904223u;
            const float f = ((float) (r >> 8) / 16777216.0f - 0.5f) * 2.0f;
            memcpy(blk, &f, 4);
        } else if (dtype == GEIST_DTYPE_Q4_K || dtype == GEIST_DTYPE_Q5_K) {
            SANE16(blk, 0);
            SANE16(blk + 2, 0);
        } else if (dtype == GEIST_DTYPE_Q6_K) {
            SANE16(blk + 208, 1);
        } else { /* F16, Q8_0, Q4_0, Q5_0: a signed scale first */
            SANE16(blk, 1);
        }
    }
#undef SANE16
    *out_bytes = bytes;
    return p;
}

static void dequant_row(enum geist_dtype dtype, size_t n_in, const uint8_t *row, float *out) {
    if (dtype == GEIST_DTYPE_F32) {
        memcpy(out, row, n_in * sizeof(float));
    } else if (dtype == GEIST_DTYPE_F16) {
        for (size_t j = 0; j < n_in; j++) {
            out[j] = fp16_to_fp32((uint16_t) (row[2 * j] | (row[2 * j + 1] << 8)));
        }
    } else if (dtype == GEIST_DTYPE_Q8_0) {
        dequant_q8_0_row(n_in, row, out);
    } else if (dtype == GEIST_DTYPE_Q4_0) {
        dequant_q4_0_row(n_in, row, out);
    } else if (dtype == GEIST_DTYPE_Q5_0) {
        dequant_q5_0_row(n_in, row, out);
    } else if (dtype == GEIST_DTYPE_Q4_K) {
        dequant_q4_K_row(n_in, row, out);
    } else if (dtype == GEIST_DTYPE_Q5_K) {
        dequant_q5_K_row(n_in, row, out);
    } else if (dtype == GEIST_DTYPE_Q6_K) {
        dequant_q6_K_row(n_in, row, out);
    }
}

static void test_linear(enum geist_dtype dtype, const char *name) {
    const struct geist_backend_vtbl  *v     = g_be->desc->vtbl;
    const struct geist_backend_fused *fused = g_be->desc->fused;
    const size_t                      n_in = 512, n_out = 77, m = 200;
    size_t                            bytes = 0;
    uint8_t                          *wb    = weight_bytes(dtype, n_in, n_out, &bytes);
    float                            *x     = geist_test_fill(m * n_in, 0.19f, 0.6f, 1.0f, 0.05f);
    float                            *ref   = malloc(m * n_out * sizeof(float));
    float                            *row   = malloc(n_in * sizeof(float));
    double                           *mag   = calloc(m * n_out, sizeof(double));
    const size_t                      rb    = bytes / n_out;
    for (size_t o = 0; o < n_out; o++) {
        dequant_row(dtype, n_in, wb + o * rb, row);
        for (size_t r = 0; r < m; r++) {
            double acc = 0.0;
            for (size_t j = 0; j < n_in; j++) {
                acc += (double) x[r * n_in + j] * (double) row[j];
                mag[r * n_out + o] += fabs((double) x[r * n_in + j] * (double) row[j]);
            }
            ref[r * n_out + o] = (float) acc;
        }
    }
    struct geist_weight w = {.raw        = wb,
                             .raw_nbytes = bytes,
                             .n_in       = (int32_t) n_in,
                             .n_out      = (int32_t) n_out,
                             .dtype      = (uint16_t) dtype};
    check(v->resolve_weight(g_be, &w) == GEIST_OK && w.linear_mN != nullptr, "resolve_weight");
    struct geist_buffer *bx = f32_buf(g_be, m * n_in, x), *by = f32_buf(g_be, m * n_out, nullptr);
    float               *got = malloc(m * n_out * sizeof(float));
    /* Tolerances by path (#625): the quantized types quantize x to int8
     * (one scale per 32, as cpu_x86 does per 256) for the dp4a GEMV and
     * the int8 MMQ; F32/F16 stay in f32 at m <= 8 and run the f16
     * tensor-core GEMM above. */
    const bool quant = dtype != GEIST_DTYPE_F32 && dtype != GEIST_DTYPE_F16;
    for (size_t pass = 0; pass < 5; pass++) {
        const size_t mm  = pass == 0 ? 1 : pass == 1 ? 4 : pass == 2 ? 11 : m;
        const double tol = quant ? 2e-3 : mm > 8 ? 5e-4 : 1e-5;
        bool         ok  = true;
        if (pass < 4) { /* fused->linear_t on device views */
            struct geist_tensor tx = geist_test_tensor_f32(bx, 2, (int64_t) mm, (int64_t) n_in, 0);
            struct geist_tensor ty = geist_test_tensor_f32(by, 2, (int64_t) mm, (int64_t) n_out, 0);
            ok = fused->linear_t(g_be, &tx, &w, &tx, mm, &ty) == GEIST_OK &&
                 v->buffer_download(mm * n_out * sizeof(float), (uint8_t *) got, by) == GEIST_OK;
        } else { /* the staged host-pointer kernel on plain host memory */
            w.linear_mN(mm, x, &w, g_be, got);
        }
        double e = 0.0;
        for (size_t i = 0; ok && i < mm * n_out; i++) {
            const double d = fabs((double) got[i] - (double) ref[i]) / fmax(1e-3, mag[i]);
            e              = d > e || isnan(d) ? d : e;
        }
        printf("  linear %-5s m=%-2zu %-10s err %.2e\n",
               name,
               mm,
               pass < 4 ? "linear_t" : "staged",
               e);
        check(ok && e <= tol, name);
    }
    v->buffer_destroy(g_be, bx);
    v->buffer_destroy(g_be, by);
    free(wb);
    free(x);
    free(ref);
    free(row);
    free(mag);
    free(got);
}

static void test_argmax(void) {
    constexpr size_t N       = 151936;
    float           *l       = geist_test_fill(N, 0.0007f, 0.3f, 5.0f, 0.0f);
    l[1234]                  = 50.0f;
    l[99999]                 = 50.0f; /* a tie: the lower index wins */
    l[7]                     = NAN;   /* never the answer */
    struct geist_buffer *b   = f32_buf(g_be, N, l);
    struct geist_tensor  t   = geist_test_tensor_f32(b, 2, 1, (int64_t) N, 0);
    int32_t              idx = -1;
    check(g_be->desc->fused->argmax_f32(g_be, &t, &idx) == GEIST_OK && idx == 1234,
          "argmax: the lowest index of the maximum");
    printf("  argmax %d (want 1234)\n", idx);
    g_be->desc->vtbl->buffer_destroy(g_be, b);
    free(l);
}

static void test_refusals(void) {
    uint8_t             blob[110 * 4] = {0};
    struct geist_weight w             = {.raw        = blob,
                                         .raw_nbytes = sizeof blob,
                                         .n_in       = 256,
                                         .n_out      = 4,
                                         .dtype      = GEIST_DTYPE_Q3_K};
    check(g_be->desc->vtbl->resolve_weight(g_be, &w) == GEIST_E_UNSUPPORTED,
          "a dtype without a kernel is refused");
}

int main(void) {
    enum geist_status s = geist_backend_create("cuda", nullptr, nullptr, &g_be);
    if (s == GEIST_E_NOT_FOUND || s == GEIST_E_UNSUPPORTED) {
        printf("  (%s)\n", geist_last_create_error());
        GEIST_SKIP("CUDA backend unavailable");
    }
    if (s != GEIST_OK || g_be == nullptr) {
        fprintf(stderr, "FAIL: CUDA create: %s\n", geist_last_create_error());
        return GEIST_TEST_FAIL;
    }
    test_buffers();
    test_add(1);
    test_add(1000);
    test_add((size_t) 1 << 20);
    if (geist_backend_create("cpu_scalar", nullptr, nullptr, &g_ref) != GEIST_OK) {
        fprintf(stderr, "FAIL: cpu_scalar create: %s\n", geist_last_create_error());
        geist_backend_destroy(g_be);
        return GEIST_TEST_FAIL;
    }
    test_prims();
    const struct {
        enum geist_dtype dt;
        const char      *name;
    } lin[] = {{GEIST_DTYPE_F32, "f32"},
               {GEIST_DTYPE_F16, "f16"},
               {GEIST_DTYPE_Q8_0, "q8_0"},
               {GEIST_DTYPE_Q4_0, "q4_0"},
               {GEIST_DTYPE_Q5_0, "q5_0"},
               {GEIST_DTYPE_Q4_K, "q4_K"},
               {GEIST_DTYPE_Q5_K, "q5_K"},
               {GEIST_DTYPE_Q6_K, "q6_K"}};
    for (size_t i = 0; i < sizeof lin / sizeof lin[0]; i++) {
        test_linear(lin[i].dt, lin[i].name);
    }
    test_argmax();
    test_refusals();
    geist_backend_destroy(g_ref);
    geist_backend_destroy(g_be);
    if (g_fail == 0) {
        printf("PASS: cuda backend\n");
    }
    return g_fail != 0 ? GEIST_TEST_FAIL : GEIST_TEST_PASS;
}
