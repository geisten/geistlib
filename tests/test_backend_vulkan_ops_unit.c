/* Vulkan elementwise / layout ops of the qwen35 family, each compared
 * with the host reference formula:
 *
 *   - rope_apply with a rotated prefix narrower than head_dim (partial
 *     rotary, 64 of 256) and with full rotation (regression);
 *   - silu, fused silu_mul (SwiGLU epilogue, in place), sigmoid_mul (the
 *     attention output gate, in place) and attn_qgate_split;
 *   - rmsnorm and scale_f32 on row views of wider rows, in place and into
 *     another view or a contiguous tensor, the bytes between the rows left
 *     alone (#504: deepseek2's latent norm and strided K/V/q assembly);
 *   - attention at the MLA heads (#504): 192 (DeepSeek-V2-Lite
 *     decompressed) and 576 (absorbed: 16 or 32 q heads on one KV head whose
 *     V is K), prefill on the tensor-core kernels and decode on the split-KV
 *     kernels, from F16 and from F32 caches.
 *
 * Every operand lives in a KV_CACHE-role buffer, which this backend keeps in
 * VRAM without a host mapping: an op that silently fell back to a host loop
 * would fail with "bad inputs" instead of passing by accident.
 *
 * SKIPs (exit 77) when no Vulkan runtime/device is present. */
#include "test_helpers.h"

#include "hadamard.h"
#include "quant.h"

#include "gemma4_kernels.h"

#include <geist.h>
#include <geist_backend.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
#define check(ok, what) (g_fail |= geist_expect((ok), (what)))

static struct geist_backend *g_be;

static struct geist_buffer *dev_buf(const float *src, size_t n) {
    const struct geist_backend_vtbl *v = g_be->desc->vtbl;
    struct geist_buffer             *b = nullptr;
    if (v->buffer_create(g_be, n * sizeof(float), GEIST_BUFFER_KV_CACHE, GEIST_MEMORY_AUTO, &b) !=
                GEIST_OK ||
        (src != nullptr &&
         v->buffer_upload(b, n * sizeof(float), (const uint8_t *) src) != GEIST_OK)) {
        return nullptr;
    }
    return b;
}

static bool download(struct geist_buffer *b, float *dst, size_t n) {
    return g_be->desc->vtbl->buffer_download(n * sizeof(float), (uint8_t *) dst, b) == GEIST_OK;
}

/* relu(x)^2 on the device, in place (VRAM-only buffer: a host fallback fails). */
static void test_relu2(size_t n) {
    float *x   = geist_test_fill(n, 0.37f, 0.3f, 3.0f, 0.0f);
    float *ref = malloc(n * sizeof(float));
    float *got = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        const float v = x[i] > 0.0f ? x[i] : 0.0f;
        ref[i]        = v * v;
    }
    struct geist_buffer *bx = dev_buf(x, n);
    check(bx != nullptr, "relu2 buffer");
    struct geist_tensor tx = geist_test_tensor_f32(bx, 1, (int64_t) n, 0, 0);
    check(g_be->desc->prims->relu_squared(g_be, &tx, &tx) == GEIST_OK, "relu2 dispatch");
    check(download(bx, got, n), "relu2 download");
    const double e = geist_test_max_abs(n, got, ref);
    printf("  relu2 n=%-6zu max_abs %.2e\n", n, e);
    check(e < 1e-6, "relu2");
    free(x);
    free(ref);
    free(got);
}

/* BitNet activation fake-quant: the device rows against the host formula. The
 * float ops differ in the last ulp between compilers, which can flip a value
 * sitting exactly on a rounding boundary by one quantum — so the bound is one
 * quantum (absmax/127) and flips must be rare. */
static void test_act_quant(size_t rows, size_t n) {
    float *x   = geist_test_fill(rows * n, 0.29f, 0.3f, 2.0f, 0.0f);
    float *ref = malloc(rows * n * sizeof(float));
    float *got = malloc(rows * n * sizeof(float));
    memcpy(ref, x, rows * n * sizeof(float));
    double quantum = 0.0;
    for (size_t t = 0; t < rows; t++) {
        float *row = ref + t * n, mx = 1e-5f;
        for (size_t j = 0; j < n; j++) {
            mx = fabsf(row[j]) > mx ? fabsf(row[j]) : mx;
        }
        const float sc = 127.0f / mx, inv = 1.0f / sc;
        quantum = mx / 127.0 > quantum ? mx / 127.0 : quantum;
        for (size_t j = 0; j < n; j++) {
            float q = row[j] * sc;
            q       = q > 127.0f ? 127.0f : (q < -128.0f ? -128.0f : q);
            int qi  = (int) (q < 0.0f ? q - 0.5f : q + 0.5f);
            row[j]  = (float) qi * inv;
        }
    }
    struct geist_buffer *bx = dev_buf(x, rows * n);
    check(bx != nullptr, "act_quant buffer");
    struct geist_tensor tx = geist_test_tensor_f32(bx, 2, (int64_t) rows, (int64_t) n, 0);
    check(g_be->desc->fused->bitnet_act_quant != nullptr, "act_quant entry");
    check(g_be->desc->fused->bitnet_act_quant(g_be, &tx) == GEIST_OK, "act_quant dispatch");
    check(download(bx, got, rows * n), "act_quant download");
    size_t flips = 0;
    for (size_t i = 0; i < rows * n; i++) {
        flips += got[i] != ref[i];
    }
    const double e = geist_test_max_abs(rows * n, got, ref);
    printf("  act_quant %zux%zu max_abs %.2e (quantum %.2e) flips %zu\n",
           rows,
           n,
           e,
           quantum,
           flips);
    check(e <= quantum * 1.01, "act_quant within one quantum");
    check(flips * 200 <= rows * n, "act_quant flips rare");
    free(x);
    free(ref);
    free(got);
}

/* fused->embedding_lookup_scaled on a PQ2_0 table (repacked struct-of-arrays
 * on the device) against the host row dequant. The op never resolves a
 * table itself (#468): an unresolved one is declined, and the table runs on
 * the device once resolve_weight has copied it, as a tied lm_head is at
 * load. */
static uint8_t *test_embed_pq2_0(size_t vocab, size_t d, int32_t token) {
    const size_t nb = d / PQ2_0_BLOCK_ELEMS, row_bytes = nb * PQ2_0_BLOCK_BYTES;
    uint8_t     *blob = malloc(vocab * row_bytes);
    for (size_t i = 0; i < vocab * nb; i++) {
        uint8_t *blk = blob + i * PQ2_0_BLOCK_BYTES;
        for (size_t j = 0; j < PQ2_0_BLOCK_BYTES; j++) {
            blk[j] = (uint8_t) ((i * 131u + j * 17u + (i >> 3)) * 2654435761u >> 24);
        }
        blk[0] = 0x00; /* d = fp16(0.75) */
        blk[1] = 0x3A;
    }
    float *ref = malloc(d * sizeof(float)), *got = malloc(d * sizeof(float));
    dequant_pq2_0_row(d, blob + (size_t) token * row_bytes, ref);
    const float scale = 2.0f;
    for (size_t k = 0; k < d; k++) {
        ref[k] *= scale;
    }
    struct geist_buffer *tb = nullptr;
    check(g_be->desc->vtbl->buffer_create_aliased(
                  g_be, blob, vocab * row_bytes, GEIST_BUFFER_WEIGHT, &tb) == GEIST_OK,
          "embed table buffer");
    struct geist_tensor table = geist_test_tensor_f32(tb, 2, (int64_t) vocab, (int64_t) d, 0);
    table.dtype               = GEIST_DTYPE_PQ2_0;
    table.layout              = GEIST_LAYOUT_BLOCK_QUANTIZED;
    struct geist_buffer *bo   = dev_buf(nullptr, d);
    check(bo != nullptr, "embed out buffer");
    struct geist_tensor out = geist_test_tensor_f32(bo, 1, (int64_t) d, 0, 0);
    check(g_be->desc->fused->embedding_lookup_scaled != nullptr, "embed entry");
    check(g_be->desc->fused->embedding_lookup_scaled(g_be, &table, token, scale, &out) != GEIST_OK,
          "embed declines an unresolved table");
    struct geist_weight w = {.raw        = blob,
                             .raw_nbytes = vocab * row_bytes,
                             .n_in       = (int32_t) d,
                             .n_out      = (int32_t) vocab,
                             .dtype      = (uint16_t) GEIST_DTYPE_PQ2_0};
    check(g_be->desc->vtbl->resolve_weight(g_be, &w) == GEIST_OK, "embed table resolve");
    check(g_be->desc->fused->embedding_lookup_scaled(g_be, &table, token, scale, &out) == GEIST_OK,
          "embed dispatch");
    check(download(bo, got, d), "embed download");
    const double e = geist_test_max_abs(d, got, ref);
    printf("  embed pq2_0 %zux%zu tok %d max_abs %.2e\n", vocab, d, (int) token, e);
    check(e < 1e-6, "embed pq2_0");
    free(ref);
    free(got);
    /* The device copy stays registered under the table's address, so the
     * table outlives the remaining cases: a reused address would look
     * resolved. */
    return blob;
}

/* fused->hadamard_rotate on VRAM-only buffers against the host implementation
 * (geist_hadamard_rows): same butterfly order and the same float scale, so the
 * result must be bit-identical. */
static void test_hadamard(size_t      rows,
                          size_t      width,
                          size_t      block,
                          bool        signed_,
                          bool        inverse,
                          size_t      hd,
                          size_t      nk,
                          size_t      rep,
                          bool        in_place,
                          const char *name) {
    const size_t n   = rows * width;
    float       *x   = geist_test_fill(n, 0.23f, 0.3f, 1.5f, 0.0f);
    float       *sg  = malloc(width * sizeof(float));
    float       *ref = malloc(n * sizeof(float));
    float       *got = malloc(n * sizeof(float));
    for (size_t i = 0; i < width; i++) {
        sg[i] = ((i * 2654435761u) >> 13) & 1u ? -1.0f : 1.0f;
    }
    check(geist_hadamard_rows(
                  rows, width, block, hd, nk, rep, inverse, x, signed_ ? sg : nullptr, ref) ==
                  GEIST_OK,
          "hadamard host reference");
    struct geist_buffer *bx = dev_buf(x, n), *bs = signed_ ? dev_buf(sg, width) : nullptr,
                        *by = in_place ? bx : dev_buf(nullptr, n);
    check(bx && by && (!signed_ || bs), "hadamard buffers");
    struct geist_tensor tx = geist_test_tensor_f32(bx, 2, (int64_t) rows, (int64_t) width, 0),
                        ty = geist_test_tensor_f32(by, 2, (int64_t) rows, (int64_t) width, 0),
                        ts = geist_test_tensor_f32(bs, 1, (int64_t) width, 0, 0);
    const struct geist_hadamard_args args = {.x        = &tx,
                                             .signs    = signed_ ? &ts : nullptr,
                                             .y        = &ty,
                                             .block    = block,
                                             .perm_hd  = hd,
                                             .perm_nk  = nk,
                                             .perm_rep = rep,
                                             .inverse  = inverse};
    check(g_be->desc->fused->hadamard_rotate != nullptr, "hadamard entry");
    check(g_be->desc->fused->hadamard_rotate(g_be, &args) == GEIST_OK, "hadamard dispatch");
    check(download(by, got, n), "hadamard download");
    const double e = geist_test_max_abs(n, got, ref);
    printf("  hadamard %-26s max_abs %.2e\n", name, e);
    check(e == 0.0, name);
    free(x);
    free(sg);
    free(ref);
    free(got);
}

static void test_rope(size_t seq, size_t heads, size_t hd, size_t rot, const char *name) {
    float *x   = geist_test_fill(seq * heads * hd, 0.21f, 0.3f, 1.0f, 0.0f);
    float *cs  = geist_test_fill(seq * rot, 0.13f, 0.3f, 1.0f, 0.0f);
    float *sn  = geist_test_fill(seq * rot, 0.17f, 0.3f, 1.0f, 0.0f);
    float *ref = malloc(seq * heads * hd * sizeof(float));
    float *got = malloc(seq * heads * hd * sizeof(float));
    memcpy(ref, x, seq * heads * hd * sizeof(float));
    rope_apply(seq, heads, hd, rot, ref, cs, sn);

    struct geist_buffer *bx = dev_buf(x, seq * heads * hd), *bc = dev_buf(cs, seq * rot),
                        *bs = dev_buf(sn, seq * rot);
    check(bx && bc && bs, "rope buffers");
    struct geist_tensor tx =
            geist_test_tensor_f32(bx, 3, (int64_t) seq, (int64_t) heads, (int64_t) hd);
    struct geist_tensor     tc = geist_test_tensor_f32(bc, 2, (int64_t) seq, (int64_t) rot, 0);
    struct geist_tensor     ts = geist_test_tensor_f32(bs, 2, (int64_t) seq, (int64_t) rot, 0);
    const enum geist_status s  = g_be->desc->prims->rope_apply(g_be, &tx, &tc, &ts);
    check(s == GEIST_OK, "rope_apply dispatch");
    check(download(bx, got, seq * heads * hd), "rope download");
    const double e = geist_test_max_abs(seq * heads * hd, got, ref);
    printf("  rope %-22s max_abs %.2e\n", name, e);
    check(e < 2e-6, name);
    free(x);
    free(cs);
    free(sn);
    free(ref);
    free(got);
}

static void test_elementwise(size_t rows, size_t cols) {
    const size_t n = rows * cols;
    float       *a = geist_test_fill(n, 0.19f, 0.3f, 6.0f, 0.0f),
          *b = geist_test_fill(n, 0.11f, 0.3f, 3.0f, 0.0f), *got = malloc(n * sizeof(float));
    float *ref = malloc(n * sizeof(float));

    struct geist_buffer *ba = dev_buf(a, n), *bb = dev_buf(b, n), *by = dev_buf(nullptr, n);
    check(ba && bb && by, "ew buffers");
    struct geist_tensor ta = geist_test_tensor_f32(ba, 2, (int64_t) rows, (int64_t) cols, 0),
                        tb = geist_test_tensor_f32(bb, 2, (int64_t) rows, (int64_t) cols, 0),
                        ty = geist_test_tensor_f32(by, 2, (int64_t) rows, (int64_t) cols, 0);

    /* silu (out of place) */
    for (size_t i = 0; i < n; i++) {
        ref[i] = geist_test_silu(a[i]);
    }
    check(g_be->desc->prims->silu(g_be, &ta, &ty) == GEIST_OK, "silu dispatch");
    check(download(by, got, n), "silu download");
    double e = geist_test_max_abs(n, got, ref);
    printf("  silu        %zux%zu  max_abs %.2e\n", rows, cols, e);
    check(e < 2e-6, "silu");

    /* silu_mul, in place over a */
    const struct geist_backend_fused *f = geist_backend_fused_tbl(g_be);
    check(f->silu_mul != nullptr, "silu_mul present");
    for (size_t i = 0; i < n; i++) {
        ref[i] = geist_test_silu(a[i]) * b[i];
    }
    check(f->silu_mul(g_be, &ta, &tb, &ta) == GEIST_OK, "silu_mul dispatch");
    check(download(ba, got, n), "silu_mul download");
    e = geist_test_max_abs(n, got, ref);
    printf("  silu_mul    %zux%zu  max_abs %.2e (in place)\n", rows, cols, e);
    check(e < 2e-5, "silu_mul");

    /* sigmoid_mul, in place over a (re-upload the original a) */
    check(g_be->desc->vtbl->buffer_upload(ba, n * sizeof(float), (const uint8_t *) a) == GEIST_OK,
          "re-upload");
    check(f->sigmoid_mul != nullptr, "sigmoid_mul present");
    for (size_t i = 0; i < n; i++) {
        ref[i] = a[i] * (1.0f / (1.0f + expf(-b[i])));
    }
    check(f->sigmoid_mul(g_be, &ta, &tb, &ta) == GEIST_OK, "sigmoid_mul dispatch");
    check(download(ba, got, n), "sigmoid_mul download");
    e = geist_test_max_abs(n, got, ref);
    printf("  sigmoid_mul %zux%zu  max_abs %.2e (in place)\n", rows, cols, e);
    check(e < 2e-6, "sigmoid_mul");

    g_be->desc->vtbl->buffer_destroy(g_be, ba);
    g_be->desc->vtbl->buffer_destroy(g_be, bb);
    g_be->desc->vtbl->buffer_destroy(g_be, by);
    free(a);
    free(b);
    free(got);
    free(ref);
}

static struct geist_tensor
dense3(struct geist_buffer *b, int dtype, size_t d0, size_t d1, size_t d2) {
    return (struct geist_tensor) {.buffer = b,
                                  .dtype  = dtype,
                                  .layout = GEIST_LAYOUT_DENSE,
                                  .ndim   = 3,
                                  .shape  = {(int64_t) d0, (int64_t) d1, (int64_t) d2},
                                  .stride = {(int64_t) (d1 * d2), (int64_t) d2, 1}};
}

/* The largest |a - b| of n values, F16 when f16 (raw halves). */
static double cache_diff(const uint8_t *a, const uint8_t *b, size_t n, bool f16) {
    double e = 0.0;
    for (size_t i = 0; i < n; i++) {
        float x, y;
        if (f16) {
            uint16_t ha, hb;
            memcpy(&ha, a + 2 * i, 2);
            memcpy(&hb, b + 2 * i, 2);
            x = fp16_to_fp32(ha);
            y = fp16_to_fp32(hb);
        } else {
            memcpy(&x, a + 4 * i, 4);
            memcpy(&y, b + 4 * i, 4);
        }
        e = fmax(e, fabs((double) x - (double) y));
    }
    return e;
}

/* attn_rope_append (#514) against the Vulkan ops it replaces: per-head
 * rmsnorm (with_norm), rope_apply over n_rot, scale_f32 and the F16 or F32
 * KV append at row qp. The same arithmetic in the same order; the driver
 * may contract differently, so within 1e-6 of the scale, not bit for bit. */
static void test_rope_append(size_t rows,
                             size_t qh,
                             size_t kvh,
                             size_t hd,
                             size_t n_rot,
                             size_t qp,
                             bool   with_norm,
                             bool   f16) {
    const struct geist_backend_vtbl  *v  = g_be->desc->vtbl;
    const struct geist_backend_fused *f  = geist_backend_fused_tbl(g_be);
    const size_t                      nq = rows * qh * hd, nk = rows * kvh * hd;
    const size_t                      crow = qp + rows, ncach = crow * kvh * hd;
    const size_t                      cfl   = f16 ? (ncach + 1) / 2 : ncach; /* floats */
    const float                       scale = 0.08838835f;
    float                            *q     = geist_test_fill(nq, 0.37f, 0.3f, 4.0f, 0.0f),
          *k                                = geist_test_fill(nk, 0.29f, 0.3f, 3.0f, 0.0f),
          *vv                               = geist_test_fill(nk, 0.17f, 0.3f, 2.0f, 0.0f),
          *qw                               = geist_test_fill(hd, 0.13f, 0.3f, 1.5f, 1.0f),
          *kw = geist_test_fill(hd, 0.11f, 0.3f, 1.5f, 1.0f), *co = malloc(rows * n_rot * 4),
          *si = malloc(rows * n_rot * 4), *zero = calloc(cfl, sizeof(float));
    for (size_t i = 0; i < rows * n_rot; i++) {
        const float a = (float) (qp + i / n_rot) * 0.37f / (float) (1u + i % n_rot);
        co[i]         = cosf(a);
        si[i]         = sinf(a);
    }
    struct geist_buffer *bq[2] = {dev_buf(q, nq), dev_buf(q, nq)},
                        *bk[2] = {dev_buf(k, nk), dev_buf(k, nk)}, *bv = dev_buf(vv, nk),
                        *bqw = dev_buf(qw, hd), *bkw = dev_buf(kw, hd),
                        *bc = dev_buf(co, rows * n_rot), *bs = dev_buf(si, rows * n_rot),
                        *bkc[2] = {dev_buf(zero, cfl), dev_buf(zero, cfl)},
                        *bvc[2] = {dev_buf(zero, cfl), dev_buf(zero, cfl)};
    check(bq[0] && bq[1] && bk[0] && bk[1] && bv && bqw && bkw && bc && bs && bkc[0] && bkc[1] &&
                  bvc[0] && bvc[1] && f->attn_rope_append != nullptr,
          "rope_append buffers");
    const int           cdt = f16 ? GEIST_DTYPE_F16 : GEIST_DTYPE_F32;
    struct geist_tensor tq  = dense3(bq[0], GEIST_DTYPE_F32, rows, qh, hd),
                        tk  = dense3(bk[0], GEIST_DTYPE_F32, rows, kvh, hd),
                        tv  = dense3(bv, GEIST_DTYPE_F32, rows, kvh, hd),
                        tkc = dense3(bkc[0], cdt, crow, kvh, hd),
                        tvc = dense3(bvc[0], cdt, crow, kvh, hd),
                        tqw = geist_test_tensor_f32(bqw, 1, (int64_t) hd, 0, 0),
                        tkw = geist_test_tensor_f32(bkw, 1, (int64_t) hd, 0, 0),
                        tc  = geist_test_tensor_f32(bc, 2, (int64_t) rows, (int64_t) n_rot, 0),
                        ts  = geist_test_tensor_f32(bs, 2, (int64_t) rows, (int64_t) n_rot, 0);
    enum geist_status   st  = f->attn_rope_append(g_be,
                                                  &tq,
                                                  &tk,
                                                  &tv,
                                                  with_norm ? &tqw : nullptr,
                                                  with_norm ? &tkw : nullptr,
                                                  &tc,
                                                  &ts,
                                                  1e-6f,
                                                  scale,
                                                  qp,
                                                  &tkc,
                                                  &tvc);
    check(st == GEIST_OK, "rope_append dispatch");
    /* the separate ops on the copies */
    struct geist_tensor
            tq2  = dense3(bq[1], GEIST_DTYPE_F32, rows, qh, hd),
            tk2  = dense3(bk[1], GEIST_DTYPE_F32, rows, kvh, hd),
            qh2  = geist_test_tensor_f32(bq[1], 2, (int64_t) (rows * qh), (int64_t) hd, 0),
            kh2  = geist_test_tensor_f32(bk[1], 2, (int64_t) (rows * kvh), (int64_t) hd, 0),
            qrow = geist_test_tensor_f32(bq[1], 2, (int64_t) rows, (int64_t) (qh * hd), 0),
            tkc2 = dense3(bkc[1], cdt, crow, kvh, hd), tvc2 = dense3(bvc[1], cdt, crow, kvh, hd);
    const struct geist_backend_primitives *p = g_be->desc->prims;
    st                                       = GEIST_OK;
    if (with_norm)
        st = p->rmsnorm(g_be, &qh2, &tqw, 1e-6f, &qh2);
    if (st == GEIST_OK)
        st = p->rope_apply(g_be, &tq2, &tc, &ts);
    if (st == GEIST_OK)
        st = p->scale_f32(g_be, &qrow, scale, &qrow);
    if (st == GEIST_OK && with_norm)
        st = p->rmsnorm(g_be, &kh2, &tkw, 1e-6f, &kh2);
    if (st == GEIST_OK)
        st = p->rope_apply(g_be, &tk2, &tc, &ts);
    if (st == GEIST_OK && f16) {
        st = f->kv_append_f16(g_be, &tk2, &tv, qp, &tkc2, &tvc2);
    } else if (st == GEIST_OK) {
        const size_t row_bytes = kvh * hd * sizeof(float);
        st                     = v->buffer_copy(bkc[1], qp * row_bytes, bk[1], 0, rows * row_bytes);
        if (st == GEIST_OK)
            st = v->buffer_copy(bvc[1], qp * row_bytes, bv, 0, rows * row_bytes);
    }
    check(st == GEIST_OK, "rope_append reference ops");
    float   *g[4] = {malloc(nq * 4), malloc(nq * 4), malloc(nk * 4), malloc(nk * 4)};
    uint8_t *c[4] = {malloc(cfl * 4), malloc(cfl * 4), malloc(cfl * 4), malloc(cfl * 4)};
    check(download(bq[0], g[0], nq) && download(bq[1], g[1], nq) && download(bk[0], g[2], nk) &&
                  download(bk[1], g[3], nk) && download(bkc[0], (float *) c[0], cfl) &&
                  download(bkc[1], (float *) c[1], cfl) && download(bvc[0], (float *) c[2], cfl) &&
                  download(bvc[1], (float *) c[3], cfl),
          "rope_append download");
    const double eq = geist_test_max_abs(nq, g[0], g[1]), ek = geist_test_max_abs(nk, g[2], g[3]);
    const double ekc = cache_diff(c[0], c[1], ncach, f16), evc = cache_diff(c[2], c[3], ncach, f16);
    printf("  rope_append %zux%zu/%zux%zu rot %zu qp %zu%s%s  q %.1e k %.1e kc %.1e vc %.1e\n",
           rows,
           qh,
           kvh,
           hd,
           n_rot,
           qp,
           with_norm ? " norm" : "",
           f16 ? " f16" : " f32",
           eq,
           ek,
           ekc,
           evc);
    /* q, k: values below 8, so at most one f16 ulp (2^-8 * 2) in the cache */
    check(eq < 1e-5 && ek < 1e-5 && ekc < (f16 ? 8e-3 : 1e-5) && evc == 0.0, "rope_append");
    for (size_t i = 0; i < 4; i++) {
        free(g[i]);
        free(c[i]);
    }
    struct geist_buffer *all[] = {
            bq[0], bq[1], bk[0], bk[1], bv, bqw, bkw, bc, bs, bkc[0], bkc[1], bvc[0], bvc[1]};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        if (all[i] != nullptr)
            v->buffer_destroy(g_be, all[i]);
    }
    free(q);
    free(k);
    free(vv);
    free(qw);
    free(kw);
    free(co);
    free(si);
    free(zero);
}

/* rmsnorm and rmsnorm_add on VRAM-only buffers, against a double-precision
 * host reference. Both shaders reduce with one shared slot per subgroup, so
 * the 8-lane llvmpipe (and Intel's 8/16) must not overrun an array sized
 * for 32-lane subgroups. */
static void test_rmsnorm(size_t rows, size_t feat) {
    const size_t n  = rows * feat;
    float       *x  = geist_test_fill(n, 0.13f, 0.3f, 4.0f, 0.0f),
          *r        = geist_test_fill(n, 0.07f, 0.3f, 2.0f, 0.0f),
          *w        = geist_test_fill(feat, 0.05f, 0.3f, 1.5f, 0.0f);
    float      *got = malloc(n * sizeof(float)), *ref = malloc(n * sizeof(float));
    const float eps = 1e-6f;
    for (size_t row = 0; row < rows; row++) {
        double ss = 0.0;
        for (size_t i = 0; i < feat; i++) {
            ss += (double) x[row * feat + i] * (double) x[row * feat + i];
        }
        const double inv = 1.0 / sqrt(ss / (double) feat + (double) eps);
        for (size_t i = 0; i < feat; i++) {
            ref[row * feat + i] = (float) ((double) x[row * feat + i] * inv * (double) w[i]);
        }
    }
    struct geist_buffer *bx = dev_buf(x, n), *br = dev_buf(r, n), *bw = dev_buf(w, feat),
                        *by = dev_buf(nullptr, n);
    check(bx && br && bw && by, "rmsnorm buffers");
    struct geist_tensor tx = geist_test_tensor_f32(bx, 2, (int64_t) rows, (int64_t) feat, 0),
                        tr = geist_test_tensor_f32(br, 2, (int64_t) rows, (int64_t) feat, 0),
                        tw = geist_test_tensor_f32(bw, 1, (int64_t) feat, 0, 0),
                        ty = geist_test_tensor_f32(by, 2, (int64_t) rows, (int64_t) feat, 0);

    check(g_be->desc->prims->rmsnorm(g_be, &tx, &tw, eps, &ty) == GEIST_OK, "rmsnorm dispatch");
    check(download(by, got, n), "rmsnorm download");
    double e = geist_test_max_abs(n, got, ref);
    printf("  rmsnorm     %zux%zu  max_abs %.2e\n", rows, feat, e);
    check(e < 1e-5, "rmsnorm");

    const struct geist_backend_fused *f = geist_backend_fused_tbl(g_be);
    check(f->rmsnorm_add != nullptr, "rmsnorm_add present");
    for (size_t i = 0; i < n; i++) {
        ref[i] += r[i];
    }
    check(f->rmsnorm_add(g_be, &tr, &tx, &tw, eps, &ty) == GEIST_OK, "rmsnorm_add dispatch");
    check(download(by, got, n), "rmsnorm_add download");
    e = geist_test_max_abs(n, got, ref);
    printf("  rmsnorm_add %zux%zu  max_abs %.2e\n", rows, feat, e);
    check(e < 1e-5, "rmsnorm_add");

    g_be->desc->vtbl->buffer_destroy(g_be, bx);
    g_be->desc->vtbl->buffer_destroy(g_be, br);
    g_be->desc->vtbl->buffer_destroy(g_be, bw);
    g_be->desc->vtbl->buffer_destroy(g_be, by);
    free(x);
    free(r);
    free(w);
    free(got);
    free(ref);
}

/* rmsnorm and scale_f32 on [rows, cols] views at float `off` of rows
 * `stride` wide (#504): in place and into a second view; scale into a
 * contiguous tensor, and by 0. Everything outside the views must keep its
 * bytes: a kernel that read the view as contiguous rows writes there. */
static void test_row_views(size_t rows, size_t cols, size_t off, size_t stride) {
    const size_t n           = rows * stride;
    float       *x           = geist_test_fill(n, 0.11f, 0.2f, 3.0f, 0.1f),
          *w                 = geist_test_fill(cols, 0.05f, 0.3f, 1.5f, 0.0f);
    float               *got = malloc(n * sizeof(float)), *ref = malloc(n * sizeof(float));
    float               *cont = malloc(rows * cols * sizeof(float));
    const float          eps  = 1e-6f;
    struct geist_buffer *bx = dev_buf(x, n), *by = dev_buf(x, n), *bw = dev_buf(w, cols),
                        *bc = dev_buf(nullptr, rows * cols);
    check(bx && by && bw && bc, "row view buffers");
    const struct geist_tensor view = {.buffer = bx,
                                      .offset = (int64_t) (off * sizeof(float)),
                                      .dtype  = GEIST_DTYPE_F32,
                                      .layout = GEIST_LAYOUT_DENSE,
                                      .ndim   = 2,
                                      .shape  = {(int64_t) rows, (int64_t) cols},
                                      .stride = {(int64_t) stride, 1}};
    struct geist_tensor       tx = view, ty = view, tc;
    ty.buffer              = by;
    ty.offset              = 0; /* y's rows from float 0 of the same stride */
    tc                     = geist_test_tensor_f32(bc, 2, (int64_t) rows, (int64_t) cols, 0);
    struct geist_tensor tw = geist_test_tensor_f32(bw, 1, (int64_t) cols, 0, 0);

    /* rmsnorm in place on the view */
    memcpy(ref, x, n * sizeof(float));
    for (size_t r = 0; r < rows; r++) {
        const float *xr = x + r * stride + off;
        double       ss = 0.0;
        for (size_t i = 0; i < cols; i++)
            ss += (double) xr[i] * xr[i];
        const double inv = 1.0 / sqrt(ss / (double) cols + (double) eps);
        for (size_t i = 0; i < cols; i++)
            ref[r * stride + off + i] = (float) ((double) xr[i] * inv * (double) w[i]);
    }
    check(g_be->desc->prims->rmsnorm(g_be, &tx, &tw, eps, &tx) == GEIST_OK,
          "rmsnorm on a row view");
    check(download(bx, got, n), "rmsnorm view download");
    double e = geist_test_max_abs(n, got, ref);
    printf("  rmsnorm view %zux%zu @%zu/%zu  max_abs %.2e\n", rows, cols, off, stride, e);
    check(e < 1e-5, "rmsnorm on a row view, the gaps untouched");

    /* scale: the normed view (the device's bytes) into y's view (offset 0),
     * then y's view into a contiguous tensor, then zeros into y's view */
    float *yref = malloc(n * sizeof(float));
    memcpy(yref, x, n * sizeof(float));
    for (size_t r = 0; r < rows; r++)
        for (size_t i = 0; i < cols; i++)
            yref[r * stride + i] = got[r * stride + off + i] * 0.5f;
    check(g_be->desc->prims->scale_f32(g_be, &tx, 0.5f, &ty) == GEIST_OK, "scale view -> view");
    check(download(by, got, n), "scale download");
    e = geist_test_max_abs(n, got, yref);
    printf("  scale view -> view            max_abs %.2e\n", e);
    check(e == 0.0, "scale_f32 between row views is exact, the gaps untouched");
    for (size_t r = 0; r < rows; r++)
        for (size_t i = 0; i < cols; i++)
            cont[r * cols + i] = yref[r * stride + i] * 2.0f;
    check(g_be->desc->prims->scale_f32(g_be, &ty, 2.0f, &tc) == GEIST_OK,
          "scale view -> contiguous");
    check(download(bc, got, rows * cols), "scale contiguous download");
    e = geist_test_max_abs(rows * cols, got, cont);
    printf("  scale view -> contiguous      max_abs %.2e\n", e);
    check(e == 0.0, "scale_f32 from a row view into contiguous rows is exact");
    check(g_be->desc->prims->scale_f32(g_be, &tc, 0.0f, &ty) == GEIST_OK, "scale by 0");
    check(download(by, got, n), "scale by 0 download");
    for (size_t r = 0; r < rows; r++)
        for (size_t i = 0; i < cols; i++)
            yref[r * stride + i] = 0.0f;
    e = geist_test_max_abs(n, got, yref);
    check(e == 0.0, "scale_f32 by 0 writes zeros into the view only");

    g_be->desc->vtbl->buffer_destroy(g_be, bx);
    g_be->desc->vtbl->buffer_destroy(g_be, by);
    g_be->desc->vtbl->buffer_destroy(g_be, bw);
    g_be->desc->vtbl->buffer_destroy(g_be, bc);
    free(x);
    free(w);
    free(got);
    free(ref);
    free(yref);
    free(cont);
}

static void test_qgate(size_t rows, size_t heads, size_t hd) {
    const size_t q_out = heads * hd;
    float       *joint = geist_test_fill(rows * 2 * q_out, 0.07f, 0.3f, 2.0f, 0.0f);
    float       *q_ref = malloc(rows * q_out * sizeof(float)),
          *g_ref       = malloc(rows * q_out * sizeof(float));
    float *q_got       = malloc(rows * q_out * sizeof(float)),
          *g_got       = malloc(rows * q_out * sizeof(float));
    for (size_t t = 0; t < rows; t++) {
        for (size_t h = 0; h < heads; h++) {
            const float *src = joint + t * 2 * q_out + h * 2 * hd;
            memcpy(q_ref + t * q_out + h * hd, src, hd * sizeof(float));
            memcpy(g_ref + t * q_out + h * hd, src + hd, hd * sizeof(float));
        }
    }
    struct geist_buffer *bj = dev_buf(joint, rows * 2 * q_out),
                        *bq = dev_buf(nullptr, rows * q_out), *bg = dev_buf(nullptr, rows * q_out);
    check(bj && bq && bg, "qgate buffers");
    struct geist_tensor tj = geist_test_tensor_f32(bj, 2, (int64_t) rows, (int64_t) (2 * q_out), 0);
    struct geist_tensor tq = geist_test_tensor_f32(bq, 2, (int64_t) rows, (int64_t) q_out, 0);
    struct geist_tensor tg = geist_test_tensor_f32(bg, 2, (int64_t) rows, (int64_t) q_out, 0);
    const struct geist_backend_fused *f = geist_backend_fused_tbl(g_be);
    check(f->attn_qgate_split != nullptr, "attn_qgate_split present");
    check(f->attn_qgate_split(g_be, &tj, heads, hd, &tq, &tg) == GEIST_OK, "qgate dispatch");
    check(download(bq, q_got, rows * q_out) && download(bg, g_got, rows * q_out), "qgate download");
    const double eq = geist_test_max_abs(rows * q_out, q_got, q_ref),
                 eg = geist_test_max_abs(rows * q_out, g_got, g_ref);
    printf("  qgate_split %zu rows x %zu heads x %zu  q %.2e gate %.2e\n", rows, heads, hd, eq, eg);
    check(eq == 0.0 && eg == 0.0, "qgate_split is an exact copy");
    g_be->desc->vtbl->buffer_destroy(g_be, bj);
    g_be->desc->vtbl->buffer_destroy(g_be, bq);
    g_be->desc->vtbl->buffer_destroy(g_be, bg);
    free(joint);
    free(q_ref);
    free(g_ref);
    free(q_got);
    free(g_got);
}

/* prims->attention against the host reference attention_mqa_causal_kv, F32
 * KV. Shapes mirror the transformer families that use the generic (non
 * gemma) attention path. */
/* Absorbed MLA (#504): the K cache serves as V (kv_store_attention), so
 * the tests pass one buffer for both. */
static bool g_v_is_k = false;

static void test_attention(size_t      n_q,
                           size_t      n_kv,
                           size_t      q_off,
                           size_t      qh,
                           size_t      kvh,
                           size_t      hd,
                           size_t      sliding,
                           const char *name) {
    float *q = geist_test_fill(n_q * qh * hd, 0.031f, 0.3f, 0.6f, 0.0f),
          *k = geist_test_fill(n_kv * kvh * hd, 0.023f, 0.3f, 0.6f, 0.0f);
    float *v = geist_test_fill(n_kv * kvh * hd, 0.017f, 0.3f, 1.0f, 0.0f);
    if (g_v_is_k)
        memcpy(v, k, n_kv * kvh * hd * sizeof(float));
    float *ref = malloc(n_q * qh * hd * sizeof(float)),
          *got = malloc(n_q * qh * hd * sizeof(float));
    attention_mqa_causal_kv(n_q, n_kv, q_off, qh, kvh, hd, sliding, q, k, v, ref);
    struct geist_buffer *bq = dev_buf(q, n_q * qh * hd), *bk = dev_buf(k, n_kv * kvh * hd),
                        *bv = dev_buf(v, n_kv * kvh * hd), *bo = dev_buf(nullptr, n_q * qh * hd);
    check(bq && bk && bv && bo, "attention buffers");
    struct geist_tensor tq =
            geist_test_tensor_f32(bq, 3, (int64_t) n_q, (int64_t) qh, (int64_t) hd);
    struct geist_tensor tk =
            geist_test_tensor_f32(bk, 3, (int64_t) n_kv, (int64_t) kvh, (int64_t) hd);
    struct geist_tensor tv = geist_test_tensor_f32(
            g_v_is_k ? bk : bv, 3, (int64_t) n_kv, (int64_t) kvh, (int64_t) hd);
    struct geist_tensor to =
            geist_test_tensor_f32(bo, 3, (int64_t) n_q, (int64_t) qh, (int64_t) hd);
    check(g_be->desc->prims->attention(g_be, &tq, &tk, &tv, q_off, sliding, &to) == GEIST_OK,
          "attention dispatch");
    check(download(bo, got, n_q * qh * hd), "attention download");
    const double e = geist_test_max_abs(n_q * qh * hd, got, ref);
    printf("  attention %-28s max_abs %.2e\n", name, e);
    check(e < 1e-4, name);
    g_be->desc->vtbl->buffer_destroy(g_be, bq);
    g_be->desc->vtbl->buffer_destroy(g_be, bk);
    g_be->desc->vtbl->buffer_destroy(g_be, bv);
    g_be->desc->vtbl->buffer_destroy(g_be, bo);
    free(q);
    free(k);
    free(v);
    free(ref);
    free(got);
}

/* The same with F16 K/V, the KV-cache dtype the GPU path uses, so prefill
 * (n_q > 1) takes the tensor-core kernel for head_dim 96 / 128 / 192 / 256 /
 * 512 / 576 and sliding windows (#475). The reference sees the f16-rounded
 * Q/K/V; the kernel also rounds P to f16, hence the looser bound. With
 * g_kv32 the cache is F32 holding the same f16-representable values (the
 * 576 tensor-core kernel rounds an F32 cache to half in its tiles, #504),
 * with g_v_is_k V is K's buffer. */
static bool g_kv32 = false;

static void test_attention_f16(size_t      n_q,
                               size_t      n_kv,
                               size_t      q_off,
                               size_t      qh,
                               size_t      kvh,
                               size_t      hd,
                               size_t      sliding,
                               float       q_amp,
                               const char *name) {
    const size_t nq = n_q * qh * hd, nk = n_kv * kvh * hd;
    float       *q = geist_test_fill(nq, 0.031f, 0.3f, q_amp, 0.0f),
          *k       = geist_test_fill(nk, 0.023f, 0.3f, 0.6f, 0.0f);
    float    *v    = geist_test_fill(nk, 0.017f, 0.3f, 1.0f, 0.0f);
    float    *ref = malloc(nq * sizeof(float)), *got = malloc(nq * sizeof(float));
    _Float16 *k16 = malloc(nk * sizeof(_Float16)), *v16 = malloc(nk * sizeof(_Float16));
    for (size_t i = 0; i < nq; i++) {
        q[i] = (float) (_Float16) q[i];
    }
    for (size_t i = 0; i < nk; i++) {
        k16[i] = (_Float16) k[i];
        v16[i] = g_v_is_k ? k16[i] : (_Float16) v[i];
        k[i]   = (float) k16[i];
        v[i]   = (float) v16[i];
    }
    attention_mqa_causal_kv(n_q, n_kv, q_off, qh, kvh, hd, sliding, q, k, v, ref);
    const struct geist_backend_vtbl *vt = g_be->desc->vtbl;
    struct geist_buffer             *bq = dev_buf(q, nq), *bo = dev_buf(nullptr, nq), *bk = nullptr,
                        *bv = nullptr;
    const size_t es         = g_kv32 ? sizeof(float) : sizeof(_Float16);
    check(bq && bo &&
                  vt->buffer_create(g_be, nk * es, GEIST_BUFFER_KV_CACHE, GEIST_MEMORY_AUTO, &bk) ==
                          GEIST_OK &&
                  vt->buffer_create(g_be, nk * es, GEIST_BUFFER_KV_CACHE, GEIST_MEMORY_AUTO, &bv) ==
                          GEIST_OK &&
                  vt->buffer_upload(
                          bk, nk * es, g_kv32 ? (const uint8_t *) k : (const uint8_t *) k16) ==
                          GEIST_OK &&
                  vt->buffer_upload(
                          bv, nk * es, g_kv32 ? (const uint8_t *) v : (const uint8_t *) v16) ==
                          GEIST_OK,
          "attention f16 buffers");
    struct geist_tensor tq =
            geist_test_tensor_f32(bq, 3, (int64_t) n_q, (int64_t) qh, (int64_t) hd);
    struct geist_tensor tk =
            geist_test_tensor_f32(bk, 3, (int64_t) n_kv, (int64_t) kvh, (int64_t) hd);
    struct geist_tensor tv =
            geist_test_tensor_f32(bv, 3, (int64_t) n_kv, (int64_t) kvh, (int64_t) hd);
    struct geist_tensor to =
            geist_test_tensor_f32(bo, 3, (int64_t) n_q, (int64_t) qh, (int64_t) hd);
    tk.dtype = g_kv32 ? GEIST_DTYPE_F32 : GEIST_DTYPE_F16;
    tv.dtype = tk.dtype;
    if (g_v_is_k)
        tv.buffer = bk;
    check(g_be->desc->prims->attention(g_be, &tq, &tk, &tv, q_off, sliding, &to) == GEIST_OK,
          "attention f16 dispatch");
    check(download(bo, got, nq), "attention f16 download");
    const double e = geist_test_max_abs(nq, got, ref);
    printf("  attention %s %-24s max_abs %.2e\n", g_kv32 ? "f32" : "f16", name, e);
    check(e < 1e-3, name);
    vt->buffer_destroy(g_be, bq);
    vt->buffer_destroy(g_be, bk);
    vt->buffer_destroy(g_be, bv);
    vt->buffer_destroy(g_be, bo);
    free(q);
    free(k);
    free(v);
    free(k16);
    free(v16);
    free(ref);
    free(got);
}

/* qwen4exp's hyper-connection ops against their definitions in double. */
static void test_hc(size_t m, size_t hc, size_t d) {
    const struct geist_backend_fused *f    = g_be->desc->fused;
    const size_t                      w    = hc * d;
    float                            *x    = geist_test_fill(m * w, 0.31f, 0.2f, 2.0f, 0.0f);
    float                            *g    = geist_test_fill(w, 0.17f, 0.9f, 0.4f, 0.0f);
    float                            *gate = geist_test_fill(m * w, 0.23f, 0.1f, 3.0f, 0.0f);
    float                            *o    = geist_test_fill(m * d, 0.41f, 0.0f, 1.5f, 0.0f);
    float                            *inj  = geist_test_fill(m * hc, 0.53f, 0.0f, 4.0f, 0.0f);
    float                            *r0   = geist_test_fill(m * w, 0.11f, 0.3f, 1.0f, 0.0f);
    float               *ref = malloc(m * w * sizeof(float)), *got = malloc(m * w * sizeof(float));
    struct geist_buffer *bx = dev_buf(x, m * w), *bg = dev_buf(g, w), *by = dev_buf(nullptr, m * w);
    struct geist_buffer *bgt = dev_buf(gate, m * w), *bo = dev_buf(o, m * d);
    struct geist_buffer *bi = dev_buf(inj, m * hc), *br = dev_buf(r0, m * w);
    check(bx && bg && by && bgt && bo && bi && br, "hc buffers");
    check(f->grouped_rmsnorm && f->hc_collapse && f->hc_scatter, "hc entries");
    struct geist_tensor tx  = geist_test_tensor_f32(bx, 2, (int64_t) m, (int64_t) w, 0);
    struct geist_tensor tg  = geist_test_tensor_f32(bg, 1, (int64_t) w, 0, 0);
    struct geist_tensor ty  = geist_test_tensor_f32(by, 2, (int64_t) m, (int64_t) w, 0);
    struct geist_tensor tgt = geist_test_tensor_f32(bgt, 2, (int64_t) m, (int64_t) w, 0);
    struct geist_tensor to  = geist_test_tensor_f32(bo, 2, (int64_t) m, (int64_t) d, 0);
    struct geist_tensor ti  = geist_test_tensor_f32(bi, 2, (int64_t) m, (int64_t) hc, 0);
    struct geist_tensor tr  = geist_test_tensor_f32(br, 2, (int64_t) m, (int64_t) w, 0);

    /* grouped_rmsnorm */
    for (size_t v = 0; v < m * hc; v++) {
        double ss = 0.0;
        for (size_t j = 0; j < d; j++)
            ss += (double) x[v * d + j] * x[v * d + j];
        const double inv = 1.0 / sqrt(ss / (double) d + 1e-6);
        for (size_t j = 0; j < d; j++)
            ref[v * d + j] = (float) (x[v * d + j] * inv * g[(v % hc) * d + j]);
    }
    check(f->grouped_rmsnorm(g_be, hc, 1e-6f, &tx, &tg, &ty) == GEIST_OK,
          "grouped_rmsnorm dispatch");
    check(download(by, got, m * w), "grouped_rmsnorm download");
    double e = geist_test_max_abs(m * w, got, ref);
    printf("  grouped_rmsnorm %zux%zux%zu max_abs %.2e\n", m, hc, d, e);
    check(e < 1e-5, "grouped_rmsnorm");

    /* hc_collapse: x, gate -> y [m, d] (in by's first m*d floats) */
    for (size_t t = 0; t < m; t++)
        for (size_t c = 0; c < d; c++) {
            double acc = 0.0;
            for (size_t k = 0; k < hc; k++) {
                const size_t i = t * w + k * d + c;
                acc += x[i] / (1.0 + exp(-(double) gate[i]));
            }
            ref[t * d + c] = (float) (acc / (double) hc);
        }
    struct geist_tensor tyd = geist_test_tensor_f32(by, 2, (int64_t) m, (int64_t) d, 0);
    check(f->hc_collapse(g_be, hc, &tx, &tgt, &tyd) == GEIST_OK, "hc_collapse dispatch");
    check(download(by, got, m * d), "hc_collapse download");
    e = geist_test_max_abs(m * d, got, ref);
    printf("  hc_collapse     %zux%zux%zu max_abs %.2e\n", m, hc, d, e);
    check(e < 1e-5, "hc_collapse");

    /* hc_scatter, accumulating with inj, then initializing without */
    for (size_t t = 0; t < m; t++)
        for (size_t k = 0; k < hc; k++)
            for (size_t c = 0; c < d; c++) {
                const double wt        = 2.0 / (1.0 + exp(-0.25 * inj[t * hc + k]));
                ref[t * w + k * d + c] = (float) (r0[t * w + k * d + c] + wt * o[t * d + c]);
            }
    check(f->hc_scatter(g_be, hc, 0.25f, true, &ti, &to, &tr) == GEIST_OK, "hc_scatter dispatch");
    check(download(br, got, m * w), "hc_scatter download");
    e = geist_test_max_abs(m * w, got, ref);
    printf("  hc_scatter      %zux%zux%zu max_abs %.2e\n", m, hc, d, e);
    check(e < 1e-5, "hc_scatter");
    for (size_t t = 0; t < m; t++)
        for (size_t k = 0; k < hc; k++)
            for (size_t c = 0; c < d; c++)
                ref[t * w + k * d + c] = o[t * d + c];
    check(f->hc_scatter(g_be, hc, 0.0f, false, nullptr, &to, &tr) == GEIST_OK, "hc_scatter init");
    check(download(br, got, m * w), "hc_scatter init download");
    check(geist_test_max_abs(m * w, got, ref) == 0.0, "hc_scatter init is a copy");

    struct geist_buffer *all[] = {bx, bg, by, bgt, bo, bi, br};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++)
        g_be->desc->vtbl->buffer_destroy(g_be, all[i]);
    float *frees[] = {x, g, gate, o, inj, r0, ref, got};
    for (size_t i = 0; i < sizeof frees / sizeof frees[0]; i++)
        free(frees[i]);
}

int main(void) {
    enum geist_status s = geist_backend_create("vulkan", nullptr, nullptr, &g_be);
    if (s == GEIST_E_NOT_FOUND || s == GEIST_E_UNSUPPORTED) {
        GEIST_SKIP("Vulkan backend unavailable");
    }
    if (s != GEIST_OK || g_be == nullptr) {
        fprintf(stderr, "FAIL: Vulkan create: %s\n", geist_last_create_error());
        return GEIST_TEST_FAIL;
    }
    test_rope(5, 3, 256, 64, "partial 64/256");
    test_rope(4, 2, 128, 128, "full 128/128");
    test_rope(3, 2, 96, 32, "partial 32/96");
    uint8_t *tables[3] = {test_embed_pq2_0(37, 384, 0),
                          test_embed_pq2_0(37, 384, 36),
                          test_embed_pq2_0(64, 1024, 17)};
    test_hadamard(3, 5120, 1024, true, false, 0, 0, 0, false, "fwd 5120/1024 signs");
    test_hadamard(3, 5120, 1024, true, true, 0, 0, 0, false, "inv 5120/1024 signs");
    test_hadamard(2, 6144, 1024, true, false, 128, 16, 3, false, "fwd 6144 grouped-v perm");
    test_hadamard(4, 17408, 1024, true, false, 0, 0, 0, true, "fwd 17408/1024 in place");
    test_hadamard(5, 384, 128, false, false, 0, 0, 0, true, "fwd 384/128 no signs");
    test_hadamard(2, 1536, 512, true, true, 0, 0, 0, false, "inv 1536/512 (inexact scale)");
    test_relu2(1000);
    test_relu2(4096 * 3);
    test_act_quant(5, 1536);
    test_act_quant(1, 4096);
    test_act_quant(9, 100);
    test_elementwise(7, 129);
    test_rmsnorm(3, 2048);
    test_rmsnorm(1, 1000);
    test_hc(1, 4, 2048); /* Qwen4-35B-A3B decode */
    test_hc(5, 4, 2048);
    test_hc(3, 2, 300);
    /* OLMoE decode (16x128 MHA, whole-row norms upstream), Llama GQA prefill,
     * Qwen3 with per-head norms, a partial rotation, hd 512, F32 caches */
    test_rope_append(1, 16, 16, 128, 128, 37, false, true);
    test_rope_append(7, 24, 8, 128, 128, 0, false, true);
    test_rope_append(3, 16, 8, 128, 128, 5, true, true);
    test_rope_append(2, 8, 2, 256, 64, 9, true, false);
    test_rope_append(2, 4, 1, 512, 512, 3, true, true);
    test_rope_append(1, 6, 2, 96, 96, 300, false, false);
    test_row_views(7, 512, 64, 576);  /* the latent of kv_a / K rows (#504) */
    test_row_views(33, 128, 64, 192); /* q_nope of V2-Lite's q heads */
    test_row_views(1, 100, 4, 300);
    test_elementwise(1, 4096);
    test_qgate(5, 4, 64);
    test_qgate(1, 24, 256);
    test_attention(22, 22, 0, 8, 2, 256, 0, "qwen35 prefill 22 (8/2x256)");
    test_attention(1, 23, 22, 8, 2, 256, 0, "qwen35 decode kv=23");
    test_attention(9, 40, 31, 8, 2, 256, 0, "chunked prefill q_off=31");
    test_attention(16, 16, 0, 16, 16, 128, 0, "MHA 16x128");
    test_attention(1, 300, 299, 8, 2, 256, 0, "decode kv=300 (flash path)");
    test_attention_f16(37, 37, 0, 8, 2, 256, 0, 0.6f, "prefill 37 (8/2x256)");
    test_attention_f16(37, 37, 0, 16, 8, 128, 0, 0.6f, "prefill 37 (16/8x128)");
    test_attention_f16(37, 37, 0, 8, 1, 512, 0, 0.6f, "prefill 37 (8/1x512)");
    test_attention_f16(70, 100, 30, 8, 2, 256, 32, 0.6f, "chunk q_off=30, window 32");
    test_attention_f16(70, 100, 30, 8, 1, 512, 20, 0.6f, "x512 q_off=30, window 20");
    test_attention_f16(40, 40, 0, 16, 8, 128, 7, 0.6f, "x128 window 7 (< tile)");
    test_attention_f16(1, 50, 49, 8, 2, 256, 16, 0.6f, "decode kv=50, window 16");
    /* longer prefills: several 64-key steps, the n_kv tail, GQA 1/2/8 */
    test_attention_f16(200, 200, 0, 8, 8, 128, 0, 0.6f, "prefill 200 MHA x128");
    test_attention_f16(200, 200, 0, 8, 4, 256, 0, 0.6f, "prefill 200 GQA2 x256");
    test_attention_f16(200, 200, 0, 8, 1, 512, 0, 0.6f, "prefill 200 GQA8 x512");
    test_attention_f16(600, 700, 100, 8, 1, 256, 0, 0.6f, "600 q_off=100 GQA8 x256");
    test_attention_f16(600, 700, 100, 16, 8, 128, 0, 0.6f, "600 q_off=100 GQA2 x128");
    test_attention_f16(600, 650, 50, 4, 1, 512, 128, 0.6f, "600 q_off=50 x512 win 128");
    test_attention_f16(300, 300, 0, 8, 2, 256, 5, 0.6f, "300 x256 window 5 (< tile)");
    test_attention_f16(300, 340, 40, 8, 1, 256, 100, 0.6f, "300 q_off=40 window 100");
    /* larger logits: the running row max moves by more than the online
     * softmax's rescale threshold between key steps */
    test_attention_f16(300, 300, 0, 8, 2, 256, 0, 4.0f, "300 x256 large logits");
    test_attention_f16(260, 300, 40, 8, 1, 512, 0, 3.0f, "260 x512 large logits");
    test_attention_f16(260, 260, 0, 16, 8, 128, 64, 6.0f, "260 x128 win 64 large");
    /* head_dim 96 (BitNet b1.58-large, #739): the one-subgroup tensor-core
     * kernel with six O accumulators */
    test_attention_f16(37, 37, 0, 16, 16, 96, 0, 0.6f, "prefill 37 MHA x96");
    test_attention_f16(600, 700, 100, 16, 4, 96, 0, 0.6f, "600 q_off=100 GQA4 x96");
    test_attention_f16(300, 300, 0, 8, 2, 96, 40, 4.0f, "300 x96 win 40 large");
    /* without cooperative matrices (#588) the batches above run 16 rows per
     * workgroup up to head_dim 256 (attention_f16_rt.comp). Its other lane
     * layouts: head_dim 64 and 32 (4 and 8 lanes share a value slice; 192
     * with 48 of 64 lanes is below), a batch of 2 rows, and a window that
     * ends inside a 64-key step */
    test_attention_f16(70, 100, 30, 8, 4, 64, 0, 0.6f, "70 q_off=30 GQA2 x64");
    test_attention_f16(130, 130, 0, 4, 4, 32, 50, 3.0f, "130 x32 win 50 large");
    test_attention_f16(2, 150, 148, 8, 2, 128, 0, 0.6f, "2 after 148 (8/2x128)");
    test_attention_f16(17, 200, 183, 8, 2, 256, 70, 0.6f, "17 after 183 window 70");
    /* decode (n_q == 1, kv > 192): the flash-decoding partial/combine path
     * (#475). One workgroup serves up to 4 q-heads of a GQA group (groups of
     * 1, 2, 3 and 4 in one batch; 8 and 16 in batches of 4); key spans start
     * at the window's first key and walk 16-, 32- or 64-key tiles, so the
     * cases put the range ends on and off tile and span boundaries, with
     * head_dim 64 / 96 / 128 / 256 / 512. */
    test_attention_f16(1, 300, 299, 8, 8, 64, 0, 0.6f, "decode kv=300 MHA x64");
    test_attention_f16(1, 512, 511, 16, 8, 128, 0, 0.6f, "decode kv=512 GQA2 x128");
    test_attention_f16(1, 513, 512, 16, 8, 128, 0, 0.6f, "decode kv=513 GQA2 x128");
    test_attention_f16(1, 1025, 1024, 24, 8, 96, 0, 0.6f, "decode kv=1025 GQA3 x96");
    test_attention_f16(1, 2049, 2048, 8, 1, 512, 0, 0.6f, "decode kv=2049 GQA8 x512");
    test_attention_f16(1, 2049, 2048, 8, 1, 256, 512, 0.6f, "decode 2049 GQA8 x256 w512");
    test_attention_f16(1, 700, 699, 8, 1, 256, 100, 3.0f, "decode 700 GQA8 w100 large");
    test_attention_f16(1, 1000, 999, 16, 1, 128, 0, 4.0f, "decode 1000 GQA16 large");
    test_attention_f16(1, 333, 332, 16, 4, 256, 17, 0.6f, "decode 333 GQA4 w17");
    test_attention_f16(1, 400, 250, 8, 2, 128, 0, 0.6f, "decode kv=400 q_off=250");
    test_attention_f16(1, 3072, 3071, 16, 8, 128, 0, 6.0f, "decode 3072 GQA2 large");
    /* MLA heads (#504). 192: DeepSeek-V2-Lite's decompressed heads (16 x
     * 192, MHA), prefill on the tensor-core kernel. 576: the absorbed form's
     * one KV head, V = K's buffer, 32 (GigaChat3) or 16 (V2-Lite) q heads:
     * prefill on the multi-subgroup kernel with the q heads folded into the
     * tile rows (F16 cache) or the one-subgroup kernel in thirds (F32
     * cache), decode on the split-KV _mla kernels, from an F16 and from the
     * F32 cache; the generic kernels at 576 (short decode, F32 exact). The
     * last four prefill cases walk the folded tiles: several 64-key steps,
     * a second KV head, a group of 3 (a tile spans tokens) and a window. */
    test_attention_f16(37, 37, 0, 16, 16, 192, 0, 0.6f, "prefill 37 MHA x192");
    test_attention_f16(300, 340, 40, 16, 16, 192, 0, 3.0f, "300 q_off=40 x192 large");
    g_v_is_k = true;
    test_attention(1, 100, 99, 32, 1, 576, 0, "MLA decode kv=100 x576");
    test_attention(1, 700, 699, 32, 1, 576, 0, "MLA decode kv=700 x576 (split)");
    test_attention(3, 3, 0, 16, 1, 520, 0, "MLA prefill 3 x520");
    for (int f32 = 0; f32 < 2; f32++) {
        g_kv32 = f32 != 0;
        test_attention_f16(37, 37, 0, 32, 1, 576, 0, 0.6f, "MLA prefill 37 x576");
        test_attention_f16(131, 131, 0, 32, 1, 576, 0, 3.0f, "MLA prefill 131 large");
        test_attention_f16(77, 477, 400, 16, 1, 576, 0, 0.6f, "MLA chunk 77 after 400");
        test_attention_f16(1, 300, 299, 32, 1, 576, 0, 0.6f, "MLA decode kv=300");
        test_attention_f16(1, 2049, 2048, 32, 1, 576, 0, 3.0f, "MLA decode 2049 large");
        test_attention_f16(1, 1000, 999, 16, 1, 576, 0, 0.6f, "MLA decode 1000 x16");
        test_attention_f16(1, 600, 599, 16, 1, 520, 0, 0.6f, "MLA decode 600 x520");
        test_attention_f16(9, 9, 0, 16, 1, 520, 0, 0.6f, "MLA prefill 9 x520");
        test_attention_f16(300, 300, 0, 16, 1, 576, 0, 3.0f, "MLA prefill 300 large");
        test_attention_f16(40, 90, 50, 32, 2, 576, 0, 0.6f, "MLA 40 after 50, 2 KV heads");
        test_attention_f16(33, 50, 17, 6, 2, 576, 0, 0.6f, "x576 group 3, 33 after 17");
        test_attention_f16(70, 100, 30, 16, 1, 576, 20, 0.6f, "MLA 70 q_off=30 window 20");
    }
    g_kv32   = false;
    g_v_is_k = false;
    geist_backend_destroy(g_be);
    for (size_t i = 0; i < sizeof tables / sizeof tables[0]; i++) {
        free(tables[i]);
    }
    if (g_fail == 0) {
        printf("PASS: Vulkan qwen35 ops (partial and interleaved rope, hadamard, PQ2_0 embed, "
               "relu2, "
               "act_quant, rmsnorm, rmsnorm_add, row views, MLA attention, silu, "
               "silu_mul, "
               "sigmoid_mul, "
               "qgate_split)\n");
    }
    return g_fail == 0 ? GEIST_TEST_PASS : GEIST_TEST_FAIL;
}
