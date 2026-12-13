/*
 * src/backends/cuda/kernels/linear.cu — y = x W^T over the weight dtypes the
 * CUDA backend keeps in VRAM. `make cuda-kernels` compiles this file to
 * PTX (linear_ptx.h); extern "C": the backend looks the kernels up by name.
 *
 * The weight is the GGUF's own bytes, uploaded verbatim (row r at
 * r * row_bytes); each element is dequantized where it is read, by the
 * formulas of src/formats/gguf/<dtype>.c (same operations, same order), and
 * accumulated in f32.
 *
 * geist_linear_<t> (m <= LIN_ROWS, decode): one warp per output row; a lane
 * dequantizes a whole 32-element chunk (deq32) and dots it with every
 * activation row, x and the accumulators in f32.
 * geist_gemm_<t> (m > LIN_ROWS, prefill): 64 rows x 64 outputs per block
 * on the tensor cores (wmma 16x16x16, f16 in, f32 accumulate); each
 * 32-wide k step dequantizes the weight tile into shared memory.
 * ponytail: f16 activations in the GEMM (|x| > 65504 would overflow) and no
 * int8 dp4a/MMQ; both measured against the parity gate of #625.
 */
#include <cuda_fp16.h>
#include <mma.h>

typedef unsigned long long u64;
typedef unsigned char      u8;

#define LIN_WARPS 4 /* output rows per block */
#define LIN_ROWS 8  /* activation rows per block row */

__device__ __forceinline__ float h2f(const u8 *p) {
    const unsigned short u = (unsigned short) (p[0] | (p[1] << 8));
    return __half2float(__ushort_as_half(u));
}

/* get_scale_min_k4 (quant_blocks.h). */
__device__ __forceinline__ void scale_min_k4(int j, const u8 *q, int *d, int *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

enum { W_F32, W_F16, W_Q8_0, W_Q4_0, W_Q5_0, W_Q4_K, W_Q5_K, W_Q6_K };

/* The 32 elements [32c, 32c + 32) of a weight row; F32/F16 rows may end
 * inside the chunk (n_in), the quantized types never do. */
template <int T> __device__ __forceinline__ void deq32(const u8 *row, unsigned c, unsigned n_in,
                                                       float v[32]);

template <> __device__ __forceinline__ void deq32<W_F32>(const u8 *row, unsigned c, unsigned n_in,
                                                         float v[32]) {
    const float *p = (const float *) row + 32u * c;
    for (unsigned i = 0; i < 32u; i++)
        v[i] = 32u * c + i < n_in ? p[i] : 0.0f;
}

template <> __device__ __forceinline__ void deq32<W_F16>(const u8 *row, unsigned c, unsigned n_in,
                                                         float v[32]) {
    const u8 *p = row + 64u * c;
    for (unsigned i = 0; i < 32u; i++)
        v[i] = 32u * c + i < n_in ? h2f(p + 2u * i) : 0.0f;
}

template <> __device__ __forceinline__ void deq32<W_Q8_0>(const u8 *row, unsigned c, unsigned,
                                                          float v[32]) {
    const u8   *b = row + c * 34u;
    const float d = h2f(b);
    for (unsigned i = 0; i < 32u; i++)
        v[i] = d * (float) (signed char) b[2 + i];
}

template <> __device__ __forceinline__ void deq32<W_Q4_0>(const u8 *row, unsigned c, unsigned,
                                                          float v[32]) {
    const u8   *b = row + c * 18u;
    const float d = h2f(b);
    for (unsigned i = 0; i < 16u; i++) {
        v[i]      = d * (float) ((b[2 + i] & 0x0F) - 8);
        v[i + 16] = d * (float) ((b[2 + i] >> 4) - 8);
    }
}

template <> __device__ __forceinline__ void deq32<W_Q5_0>(const u8 *row, unsigned c, unsigned,
                                                          float v[32]) {
    const u8      *b  = row + c * 22u;
    const float    d  = h2f(b);
    const unsigned qh = (unsigned) b[2] | ((unsigned) b[3] << 8) | ((unsigned) b[4] << 16) |
                        ((unsigned) b[5] << 24);
    for (unsigned i = 0; i < 16u; i++) {
        v[i]      = d * (float) ((int) ((b[6 + i] & 0x0Fu) | (((qh >> i) & 1u) << 4)) - 16);
        v[i + 16] = d * (float) ((int) ((b[6 + i] >> 4) | (((qh >> (i + 16u)) & 1u) << 4)) - 16);
    }
}

template <> __device__ __forceinline__ void deq32<W_Q4_K>(const u8 *row, unsigned c, unsigned,
                                                          float v[32]) {
    const u8      *b  = row + (c / 8u) * 144u;
    const unsigned k  = c % 8u, sb = k / 2u, hi = k % 2u;
    int            sc, m;
    scale_min_k4((int) k, b + 4, &sc, &m);
    const float d1 = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
    const u8   *q  = b + 16 + sb * 32u;
    for (unsigned i = 0; i < 32u; i++)
        v[i] = d1 * (float) (hi ? (q[i] >> 4) : (q[i] & 0xF)) - m1;
}

template <> __device__ __forceinline__ void deq32<W_Q5_K>(const u8 *row, unsigned c, unsigned,
                                                          float v[32]) {
    const u8      *b  = row + (c / 8u) * 176u;
    const unsigned k  = c % 8u, sb = k / 2u, hi = k % 2u;
    int            sc, m;
    scale_min_k4((int) k, b + 4, &sc, &m);
    const float    d1  = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
    const u8      *ql  = b + 48 + sb * 32u, *qh = b + 16;
    const unsigned bit = 1u << k;
    for (unsigned i = 0; i < 32u; i++)
        v[i] = d1 * (float) ((hi ? (ql[i] >> 4) : (ql[i] & 0x0F)) + ((qh[i] & bit) ? 16 : 0)) -
               m1;
}

template <> __device__ __forceinline__ void deq32<W_Q6_K>(const u8 *row, unsigned c, unsigned,
                                                          float v[32]) {
    const u8          *b = row + (c / 8u) * 210u;
    const unsigned     k = c % 8u, half = k / 4u, quarter = k % 4u;
    const u8          *ql = b + half * 64u + (quarter & 1u ? 32u : 0u);
    const u8          *qh = b + 128 + half * 32u;
    const signed char *sc = (const signed char *) (b + 192 + half * 8u);
    const float        d  = h2f(b + 208);
    const float        s0 = d * (float) sc[2u * quarter], s1 = d * (float) sc[1u + 2u * quarter];
    for (unsigned i = 0; i < 32u; i++) {
        const int nib = quarter < 2u ? (ql[i] & 0xF) : (ql[i] >> 4);
        const int q   = (int) (signed char) (nib | (((qh[i] >> (2u * quarter)) & 3) << 4)) - 32;
        v[i]          = (i < 16u ? s0 : s1) * (float) q;
    }
}

/* The 8 elements [e0, e0 + 8) of chunk c (e0 a multiple of 8): the GEMV's
 * share per lane, so neighbouring lanes read neighbouring bytes. */
template <int T> __device__ __forceinline__ void deq8(const u8 *__restrict__ row, unsigned c, unsigned e0,
                                                      unsigned n_in, float v[8]);

template <> __device__ __forceinline__ void deq8<W_F32>(const u8 *row, unsigned c, unsigned e0,
                                                        unsigned n_in, float v[8]) {
    const unsigned j = 32u * c + e0;
    const float   *p = (const float *) row + j;
    for (unsigned i = 0; i < 8u; i++)
        v[i] = j + i < n_in ? p[i] : 0.0f;
}

template <> __device__ __forceinline__ void deq8<W_F16>(const u8 *row, unsigned c, unsigned e0,
                                                        unsigned n_in, float v[8]) {
    const unsigned j = 32u * c + e0;
    for (unsigned i = 0; i < 8u; i++)
        v[i] = j + i < n_in ? h2f(row + 2u * (j + i)) : 0.0f;
}

template <> __device__ __forceinline__ void deq8<W_Q8_0>(const u8 *row, unsigned c, unsigned e0,
                                                         unsigned, float v[8]) {
    const u8   *b = row + c * 34u;
    const float d = h2f(b);
    for (unsigned i = 0; i < 8u; i++)
        v[i] = d * (float) (signed char) b[2 + e0 + i];
}

template <> __device__ __forceinline__ void deq8<W_Q4_0>(const u8 *row, unsigned c, unsigned e0,
                                                         unsigned, float v[8]) {
    const u8   *b = row + c * 18u;
    const float d = h2f(b);
    for (unsigned i = 0; i < 8u; i++) {
        const unsigned l = e0 + i;
        const u8       q = b[2 + l % 16u];
        v[i]             = d * (float) ((l < 16u ? (q & 0x0F) : (q >> 4)) - 8);
    }
}

template <> __device__ __forceinline__ void deq8<W_Q5_0>(const u8 *row, unsigned c, unsigned e0,
                                                         unsigned, float v[8]) {
    const u8      *b  = row + c * 22u;
    const float    d  = h2f(b);
    const unsigned qh = (unsigned) b[2] | ((unsigned) b[3] << 8) | ((unsigned) b[4] << 16) |
                        ((unsigned) b[5] << 24);
    for (unsigned i = 0; i < 8u; i++) {
        const unsigned l  = e0 + i;
        const u8       q  = b[6 + l % 16u];
        const unsigned lo = l < 16u ? (q & 0x0Fu) : (unsigned) (q >> 4);
        v[i]              = d * (float) ((int) (lo | (((qh >> l) & 1u) << 4)) - 16);
    }
}

template <> __device__ __forceinline__ void deq8<W_Q4_K>(const u8 *row, unsigned c, unsigned e0,
                                                         unsigned, float v[8]) {
    const u8      *b = row + (c / 8u) * 144u;
    const unsigned k = c % 8u;
    int            sc, m;
    scale_min_k4((int) k, b + 4, &sc, &m);
    const float d1 = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
    const u8   *q  = b + 16 + (k / 2u) * 32u + e0;
    for (unsigned i = 0; i < 8u; i++)
        v[i] = d1 * (float) ((k & 1u) ? (q[i] >> 4) : (q[i] & 0xF)) - m1;
}

template <> __device__ __forceinline__ void deq8<W_Q5_K>(const u8 *row, unsigned c, unsigned e0,
                                                         unsigned, float v[8]) {
    const u8      *b = row + (c / 8u) * 176u;
    const unsigned k = c % 8u;
    int            sc, m;
    scale_min_k4((int) k, b + 4, &sc, &m);
    const float    d1  = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
    const u8      *ql  = b + 48 + (k / 2u) * 32u + e0, *qh = b + 16 + e0;
    const unsigned bit = 1u << k;
    for (unsigned i = 0; i < 8u; i++)
        v[i] = d1 * (float) (((k & 1u) ? (ql[i] >> 4) : (ql[i] & 0x0F)) + ((qh[i] & bit) ? 16 : 0)) -
               m1;
}

template <> __device__ __forceinline__ void deq8<W_Q6_K>(const u8 *row, unsigned c, unsigned e0,
                                                         unsigned, float v[8]) {
    const u8          *b = row + (c / 8u) * 210u;
    const unsigned     k = c % 8u, half = k / 4u, quarter = k % 4u;
    const u8          *ql = b + half * 64u + (quarter & 1u ? 32u : 0u) + e0;
    const u8          *qh = b + 128 + half * 32u + e0;
    const signed char *sc = (const signed char *) (b + 192 + half * 8u);
    const float        s  = h2f(b + 208) * (float) sc[2u * quarter + (e0 >= 16u ? 1u : 0u)];
    for (unsigned i = 0; i < 8u; i++) {
        const int nib = quarter < 2u ? (ql[i] & 0xF) : (ql[i] >> 4);
        v[i] = s * (float) ((int) (signed char) (nib | (((qh[i] >> (2u * quarter)) & 3) << 4)) - 32);
    }
}

/* y[r * y_stride + o] = sum_j x[r * x_stride + j] * W[o][j], r < m <= LIN_ROWS.
 * A warp step covers 8 chunks (256 elements): lane l takes chunk l / 4,
 * elements 8 (l % 4) to 8 (l % 4) + 8. */
template <int T>
__device__ void gemv_body(const float *__restrict__ x, const u8 *__restrict__ w,
                          float *__restrict__ y, u64 n_in, u64 n_out, u64 m, u64 row_bytes,
                          u64 x_stride, u64 y_stride) {
    const unsigned lane = threadIdx.x & 31u;
    const u64      o    = (u64) blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    if (o >= n_out)
        return;
    const u8      *row = w + o * row_bytes;
    const unsigned nc  = (unsigned) ((n_in + 31u) / 32u);
    const unsigned e0  = 8u * (lane % 4u);
    float          acc[LIN_ROWS];
    for (int r = 0; r < LIN_ROWS; r++)
        acc[r] = 0.0f;
    /* Unrolled so a warp has several chunks' loads in flight: one at a
     * time left the decode GEMV latency-bound (~10x off bandwidth). */
#pragma unroll 4
    for (unsigned c = lane / 4u; c < nc; c += 8u) {
        float v[8];
        deq8<T>(row, c, e0, (unsigned) n_in, v);
        const u64 j = 32u * (u64) c + e0;
        for (int r = 0; r < LIN_ROWS; r++) {
            if ((u64) r < m) {
                const float *xr = x + (u64) r * x_stride + j;
                float        a  = 0.0f;
                for (unsigned i = 0; i < 8u; i++)
                    if (j + i < n_in)
                        a += xr[i] * v[i];
                acc[r] += a;
            }
        }
    }
    for (int r = 0; r < LIN_ROWS; r++) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && (u64) r < m)
            y[(u64) r * y_stride + o] = a;
    }
}

/* ---- int8 activations (decode) -------------------------------------
 * geist_quant_q8 turns x into int8 with one scale per 32 elements (finer
 * than cpu_x86's Q8_K, one per 256); geist_gemvq_<t> then dots each lane's
 * 8 weights with dp4a. Row r of qx/dx is row r of x; n_in % 32 == 0. */

/* One warp per 32-element chunk: d = amax / 127, q = rint(x / d). */
extern "C" __global__ void geist_quant_q8(const float *__restrict__ x, signed char *__restrict__ qx,
                                          float *__restrict__ dx, u64 n_in, u64 m, u64 x_stride) {
    const unsigned lane = threadIdx.x & 31u;
    const u64      nc   = n_in / 32u;
    const u64      g    = (u64) blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    if (g >= nc * m)
        return;
    const u64   r = g / nc, c = g % nc;
    const float v = x[r * x_stride + 32u * c + lane];
    float       a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    const float d             = a / 127.0f;
    qx[r * n_in + 32u * c + lane] = (signed char) (d > 0.0f ? rintf(v / d) : 0.0f);
    if (lane == 0)
        dx[r * nc + c] = d;
}

/* 4 bytes at a 2-aligned p as one int: two aligned words and a funnel
 * shift (the weight buffer has 16 bytes of tail for the second word). */
__device__ __forceinline__ int pack4(const u8 *p) {
    const unsigned *a = (const unsigned *) ((unsigned long long) p & ~3ull);
    return (int) __funnelshift_r(a[0], a[1], 8u * (unsigned) ((unsigned long long) p & 3ull));
}

/* scale_min_k4 on the 12 scale bytes as aligned words (no byte loads, no
 * indexed array): the 6-bit scale and min of sub-block j. */
__device__ __forceinline__ void kscale_i(const u8 *b, unsigned j, unsigned *sc, unsigned *mn) {
    const unsigned s0 = *(const unsigned *) (b + 4), s1 = *(const unsigned *) (b + 8);
    const unsigned sh = 8u * (j & 3u);
    if (j < 4u) {
        *sc = (s0 >> sh) & 63u;
        *mn = (s1 >> sh) & 63u;
    } else {
        const unsigned e = (*(const unsigned *) (b + 12) >> sh) & 255u;
        *sc              = (e & 0xFu) | (((s0 >> sh) >> 6 & 3u) << 4);
        *mn              = (e >> 4) | (((s1 >> sh) >> 6 & 3u) << 4);
    }
}

/* ... times the superblock's fp16 d and dmin (one word at b). */
__device__ __forceinline__ void kscale(const u8 *b, unsigned j, float *d, float *m) {
    const unsigned dd = *(const unsigned *) b;
    unsigned       sc, mn;
    kscale_i(b, j, &sc, &mn);
    *d = __half2float(__ushort_as_half((unsigned short) (dd & 0xFFFFu))) * (float) sc;
    *m = __half2float(__ushort_as_half((unsigned short) (dd >> 16))) * (float) mn;
}

/* Weights [8k, 8k + 8) of chunk c as two words of int8 (w0 the first four),
 * with the chunk's scale and min: element = scale * q - min. */
template <int T> __device__ __forceinline__ void wq8(const u8 *__restrict__ row, unsigned c,
                                                     unsigned k, int *w0, int *w1, float *sc,
                                                     float *mn);

template <> __device__ __forceinline__ void wq8<W_Q8_0>(const u8 *__restrict__ row, unsigned c,
                                                        unsigned k, int *w0, int *w1, float *sc,
                                                        float *mn) {
    const u8 *b = row + c * 34u;
    *w0         = pack4(b + 2 + 8u * k);
    *w1         = pack4(b + 6 + 8u * k);
    *sc         = h2f(b);
    *mn         = 0.0f;
}

/* Nibbles of 4 bytes (lo or hi) minus `bias`, as int8 lanes. */
__device__ __forceinline__ int nib4(int word, bool hi, int bias) {
    const unsigned n = (hi ? ((unsigned) word >> 4) : (unsigned) word) & 0x0F0F0F0Fu;
    return __vsub4((int) n, bias * 0x01010101);
}

template <> __device__ __forceinline__ void wq8<W_Q4_0>(const u8 *__restrict__ row, unsigned c,
                                                        unsigned k, int *w0, int *w1, float *sc,
                                                        float *mn) {
    const u8  *b  = row + c * 18u;
    const bool hi = k >= 2u;
    const u8  *q  = b + 2 + 8u * (k % 2u);
    *w0           = nib4(pack4(q), hi, 8);
    *w1           = nib4(pack4(q + 4), hi, 8);
    *sc           = h2f(b);
    *mn           = 0.0f;
}

/* The fifth bits of elements e..e+3 (bits e..e+3 of qh) into bit 4 of
 * each byte. */
__device__ __forceinline__ int qh4(unsigned qh, unsigned e) {
    const unsigned b = qh >> e;
    return (int) (((b & 1u) << 4) | ((b & 2u) << 11) | ((b & 4u) << 18) | ((b & 8u) << 25));
}

template <> __device__ __forceinline__ void wq8<W_Q5_0>(const u8 *__restrict__ row, unsigned c,
                                                        unsigned k, int *w0, int *w1, float *sc,
                                                        float *mn) {
    const u8      *b  = row + c * 22u;
    const unsigned qh = (unsigned) pack4(b + 2);
    const bool     hi = k >= 2u;
    const u8      *q  = b + 6 + 8u * (k % 2u);
    const unsigned e  = 8u * k;
    *w0 = __vsub4(nib4(pack4(q), hi, 0) | qh4(qh, e), 16 * 0x01010101);
    *w1 = __vsub4(nib4(pack4(q + 4), hi, 0) | qh4(qh, e + 4u), 16 * 0x01010101);
    *sc = h2f(b);
    *mn = 0.0f;
}

template <> __device__ __forceinline__ void wq8<W_Q4_K>(const u8 *__restrict__ row, unsigned c,
                                                        unsigned k, int *w0, int *w1, float *sc,
                                                        float *mn) {
    const u8      *b = row + (c / 8u) * 144u;
    const unsigned j = c % 8u;
    kscale(b, j, sc, mn);
    const uint2 q = *(const uint2 *) (b + 16 + (j / 2u) * 32u + 8u * k);
    *w0           = nib4((int) q.x, j & 1u, 0);
    *w1           = nib4((int) q.y, j & 1u, 0);
}

template <> __device__ __forceinline__ void wq8<W_Q5_K>(const u8 *__restrict__ row, unsigned c,
                                                        unsigned k, int *w0, int *w1, float *sc,
                                                        float *mn) {
    const u8      *b = row + (c / 8u) * 176u;
    const unsigned j = c % 8u;
    kscale(b, j, sc, mn);
    const uint2 q  = *(const uint2 *) (b + 48 + (j / 2u) * 32u + 8u * k);
    const uint2 qh = *(const uint2 *) (b + 16 + 8u * k);
    *w0            = nib4((int) q.x, j & 1u, 0) | (int) (((qh.x >> j) & 0x01010101u) << 4);
    *w1            = nib4((int) q.y, j & 1u, 0) | (int) (((qh.y >> j) & 0x01010101u) << 4);
}

template <> __device__ __forceinline__ void wq8<W_Q6_K>(const u8 *__restrict__ row, unsigned c,
                                                        unsigned k, int *w0, int *w1, float *sc,
                                                        float *mn) {
    const u8          *b  = row + (c / 8u) * 210u;
    const unsigned     j  = c % 8u, half = j / 4u, quarter = j % 4u;
    const u8          *ql = b + half * 64u + (quarter & 1u ? 32u : 0u) + 8u * k;
    const u8          *qh = b + 128 + half * 32u + 8u * k;
    const signed char *s  = (const signed char *) (b + 192 + half * 8u);
    const unsigned     h0 = (unsigned) pack4(qh), h1 = (unsigned) pack4(qh + 4);
    const unsigned     sh = 2u * quarter;
    *w0 = __vsub4(nib4(pack4(ql), quarter >= 2u, 0) | (int) (((h0 >> sh) & 0x03030303u) << 4),
                  32 * 0x01010101);
    *w1 = __vsub4(nib4(pack4(ql + 4), quarter >= 2u, 0) | (int) (((h1 >> sh) & 0x03030303u) << 4),
                  32 * 0x01010101);
    *sc = h2f(b + 208) * (float) s[2u * quarter + (k >= 2u ? 1u : 0u)];
    *mn = 0.0f;
}

/* y = x W^T for m <= LIN_ROWS on qx/dx: a warp step covers 8 chunks; lane
 * l takes chunk l / 4, elements 8 (l % 4) .. + 8. */
template <int T>
__device__ void gemvq_body(const signed char *__restrict__ qx, const float *__restrict__ dx,
                           const u8 *__restrict__ w, float *__restrict__ y, u64 n_in, u64 n_out,
                           u64 m, u64 row_bytes, u64 y_stride) {
    const unsigned lane = threadIdx.x & 31u;
    const u64      o    = (u64) blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    if (o >= n_out)
        return;
    const u8      *row = w + o * row_bytes;
    const unsigned nc = (unsigned) (n_in / 32u), k = lane % 4u;
    float          acc[LIN_ROWS];
    for (int r = 0; r < LIN_ROWS; r++)
        acc[r] = 0.0f;
#pragma unroll 4
    for (unsigned c = lane / 4u; c < nc; c += 8u) {
        int   w0, w1;
        float sc, mn;
        wq8<T>(row, c, k, &w0, &w1, &sc, &mn);
        for (int r = 0; r < LIN_ROWS; r++) {
            if ((u64) r < m) {
                const int2  xv = *(const int2 *) (qx + (u64) r * n_in + 32u * c + 8u * k);
                const float d  = dx[(u64) r * nc + c];
                const int   p  = __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0));
                const int   sx = __dp4a(0x01010101, xv.y, __dp4a(0x01010101, xv.x, 0));
                acc[r] += d * (sc * (float) p - mn * (float) sx);
            }
        }
    }
    for (int r = 0; r < LIN_ROWS; r++) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && (u64) r < m)
            y[(u64) r * y_stride + o] = a;
    }
}

#define GQ_WARPS 2

/* m == 1: GQ_WARPS warps per output row (llama.cpp's shape), a warp step
 * 8 chunks as above; more loads in flight per row than one warp's sweep
 * (Q4_K 5120x5120: 414 vs 281 GB/s on the 2080 Ti). */
template <int T>
__device__ void gemvq_row_body(const signed char *__restrict__ qx, const float *__restrict__ dx,
                               const u8 *__restrict__ w, float *__restrict__ y, u64 n_in,
                               u64 n_out, u64 row_bytes) {
    __shared__ float red[GQ_WARPS];
    const unsigned   lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const u64        o    = blockIdx.x;
    const u8        *row  = w + o * row_bytes;
    const unsigned   nc = (unsigned) (n_in / 32u), k = lane % 4u;
    float            acc = 0.0f;
#pragma unroll 2
    for (unsigned c = warp * 8u + lane / 4u; c < nc; c += 8u * GQ_WARPS) {
        int   w0, w1;
        float sc, mn;
        wq8<T>(row, c, k, &w0, &w1, &sc, &mn);
        const int2  xv = *(const int2 *) (qx + 32u * c + 8u * k);
        const float d  = dx[c];
        const int   p  = __dp4a(w1, xv.y, __dp4a(w0, xv.x, 0));
        const int   sx = __dp4a(0x01010101, xv.y, __dp4a(0x01010101, xv.x, 0));
        acc += d * (sc * (float) p - mn * (float) sx);
    }
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0)
        red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float a2 = 0.0f;
        for (int i = 0; i < GQ_WARPS; i++)
            a2 += red[i];
        y[o] = a2;
    }
}
/* ---- prefill MMQ: int8 tensor cores (#625) -------------------------------
 * y = x W^T for m > LIN_ROWS. For the K-quants x is int8 with one scale
 * per 256 elements (geist_quant_q8k, cpu_x86's Q8_K), so within a
 * superblock their integer sub-block scales fold into int32 sums on the INT
 * pipe -- S += sc * c, and the min term sum_j m_j * sum(x_j) at its end --
 * and the f32 work is once per superblock: acc += dx * (d * S - dmin *
 * Smin). Q8_0/Q4_0/Q5_0 (fp16 scale per 32) take x with one scale per 32
 * (geist_quant_q8, as cpu_x86 pairs them; per 256 moved qwen3-0.6b Q8_0's
 * logits by 0.4) and scale in f32 per 32. A block
 * computes MQ_M rows x MQ_N outputs on MQ_WR x MQ_WO warps, each TI x TJ
 * tiles of mma.m8n8k16.s8, k = MQ_K per shared-memory step; n_in % 256 ==
 * 0. mma.m8n8k16 fragments: A row and B column = lane / 4, k = 4 (lane %
 * 4) .. + 3; C row = lane / 4, columns 2 (lane % 4) and + 1.
 * ponytail: one shared-memory stage, no double buffering. */
#ifndef MQ_M
#define MQ_M 128
#endif
#ifndef MQ_N
#define MQ_N 64
#endif
#ifndef MQ_WR
#define MQ_WR 4
#endif
#ifndef MQ_WO
#define MQ_WO 2
#endif
#ifndef MQ_K
#define MQ_K 128
#endif
#ifndef MQ_MINB
#define MQ_MINB 1
#endif
#define MQ_P 16
#define MQ_T (32 * MQ_WR * MQ_WO)
#define MQ_TI (MQ_M / MQ_WR / 8)
#define MQ_TJ (MQ_N / MQ_WO / 8)
#define MQ_CH (MQ_K / 32)

/* One warp per 256-element block of a row: d = amax / 127, q = rint(x /
 * d); lane l takes elements l, l + 32, ... (coalesced). */
extern "C" __global__ void geist_quant_q8k(const float *__restrict__ x,
                                           signed char *__restrict__ qx, float *__restrict__ dx,
                                           u64 n_in, u64 m, u64 x_stride) {
    const unsigned lane = threadIdx.x & 31u;
    const u64      nb   = n_in / 256u;
    const u64      g    = (u64) blockIdx.x * (blockDim.x / 32u) + (threadIdx.x >> 5);
    if (g >= nb * m)
        return;
    const u64    r = g / nb, b = g % nb;
    const float *xr = x + r * x_stride + 256u * b;
    float        v[8], a = 0.0f;
    for (int i = 0; i < 8; i++) {
        v[i] = xr[lane + 32u * i];
        a    = fmaxf(a, fabsf(v[i]));
    }
    for (int off = 16; off > 0; off >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    const float  d  = a / 127.0f;
    signed char *qr = qx + r * n_in + 256u * b;
    for (int i = 0; i < 8; i++)
        qr[lane + 32u * i] = (signed char) (d > 0.0f ? rintf(v[i] / d) : 0.0f);
    if (lane == 0)
        dx[r * nb + b] = d;
}

/* int32 -> f32 without I2F (quarter rate on Turing): exact for |c| <
 * 2^22; a 32-element product stays below 32 * 127 * 127. */
__device__ __forceinline__ float i2f_fast(int c) {
    return __int_as_float(c + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ void mma8816(int &c0, int &c1, int a, int b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
}

template <int T>
__device__ void mmq_body(const signed char *__restrict__ qx, const float *__restrict__ dx,
                         const u8 *__restrict__ w, float *__restrict__ y, u64 n_in, u64 n_out,
                         u64 m, u64 row_bytes, u64 y_stride) {
    /* KQ: integer sub-block scales (Q4_K, Q5_K: per 32 with a min; Q6_K:
     * int8 per 16). SG: elements per weight scale. */
    constexpr bool     KQ  = T == W_Q4_K || T == W_Q5_K || T == W_Q6_K;
    constexpr bool     MIN = T == W_Q4_K || T == W_Q5_K;
    constexpr unsigned SG  = T == W_Q6_K ? 16u : 32u;
    __shared__ __align__(16) signed char xs[MQ_M][MQ_K + MQ_P];
    __shared__ __align__(16) signed char ws[MQ_N][MQ_K + MQ_P];
    __shared__ int                       xsum[MQ_M][16]; /* MIN: the superblock's per-16 sums */
    __shared__ float                     xdx[MQ_M];             /* this superblock's x scale */
    __shared__ int                       wsc[MQ_N][16];         /* KQ: the superblock's scales */
    __shared__ int                       wmn[MQ_N][8];          /* MIN: its mins */
    __shared__ float2                    wdd[MQ_N];             /* KQ: d, dmin */
    __shared__ float                     wf[MQ_N][MQ_CH];       /* !KQ: per-32 scales */
    __shared__ float                     xd[MQ_M][MQ_CH];       /* !KQ: x's per-32 scales */
    const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u, g = lane >> 2, q4 = lane & 3u;
    /* Rows vary fastest across blocks: the blocks of one weight tile run
     * together and share it in L2. */
    const u64      r0 = (u64) blockIdx.x * MQ_M, o0 = (u64) blockIdx.y * MQ_N;
    const unsigned wr = (warp / MQ_WO) * (8u * MQ_TI), wo = (warp % MQ_WO) * (8u * MQ_TJ);
    const unsigned nc = (unsigned) (n_in / 32u), nb = nc / 8u;
    float          acc[MQ_TI][MQ_TJ][2];
    int            si[MQ_TI][MQ_TJ][2];
    for (int i = 0; i < MQ_TI; i++)
        for (int j = 0; j < MQ_TJ; j++)
            for (int e = 0; e < 2; e++) {
                acc[i][j][e] = 0.0f;
                si[i][j][e]                = 0;
            }
    for (unsigned c0 = 0; c0 < nc; c0 += MQ_CH) {
        const unsigned sb = c0 / 8u, cs = c0 % 8u; /* superblock, its first chunk here */
        if (!KQ) {
            for (unsigned v = t; v < MQ_M * MQ_CH; v += MQ_T) {
                const unsigned ri = v / MQ_CH, ch = v % MQ_CH;
                xd[ri][ch]        = r0 + ri < m ? dx[(r0 + ri) * nc + c0 + ch] : 0.0f;
            }
        }
        if (KQ && cs == 0u) { /* a new superblock: its scales */
            for (unsigned v = t; v < MQ_M; v += MQ_T)
                xdx[v] = r0 + v < m ? dx[(r0 + v) * nb + sb] : 0.0f;
            {
                for (unsigned v = t; v < MQ_N * 16u; v += MQ_T) {
                    const unsigned oi = v / 16u, n = v % 16u;
                    if (o0 + oi >= n_out) {
                        wsc[oi][n] = 0;
                        if (n < 8u)
                            wmn[oi][n] = 0;
                        if (n == 0u)
                            wdd[oi] = make_float2(0.0f, 0.0f);
                        continue;
                    }
                    const u8 *bk = w + (o0 + oi) * row_bytes + sb * (T == W_Q6_K ? 210u : T == W_Q5_K ? 176u : 144u);
                    if (T == W_Q6_K) {
                        wsc[oi][n] = (int) (signed char) bk[192u + n];
                        if (n == 0u)
                            wdd[oi] = make_float2(h2f(bk + 208), 0.0f);
                    } else if (n < 8u) {
                        unsigned sc, mn;
                        kscale_i(bk, n, &sc, &mn);
                        wsc[oi][n] = (int) sc;
                        wmn[oi][n] = (int) mn;
                        if (n == 0u)
                            wdd[oi] = make_float2(h2f(bk), h2f(bk + 2));
                    }
                }
            }
        }
        /* x as 16-byte vectors, with the sum of each 16 (the min term). */
        for (unsigned v = t; v < MQ_M * (MQ_K / 16u); v += MQ_T) {
            const unsigned ri = v / (MQ_K / 16u), kk = 16u * (v % (MQ_K / 16u));
            uint4          val = make_uint4(0u, 0u, 0u, 0u);
            if (r0 + ri < m)
                val = *(const uint4 *) (qx + (r0 + ri) * n_in + 32u * c0 + kk);
            *(uint4 *) &xs[ri][kk] = val;
            if (MIN) {
                int s4 = __dp4a((int) val.x, 0x01010101, 0);
                s4     = __dp4a((int) val.y, 0x01010101, s4);
                s4     = __dp4a((int) val.z, 0x01010101, s4);
                xsum[ri][2u * cs + kk / 16u] = __dp4a((int) val.w, 0x01010101, s4);
            }
        }
        /* w: 4 parts of 8 per (output, chunk); neighbouring threads take
         * neighbouring parts of one chunk. */
        for (unsigned v = t; v < MQ_N * (MQ_K / 8u); v += MQ_T) {
            const unsigned oi = v / (MQ_K / 8u), ch = (v / 4u) % MQ_CH, k = v % 4u;
            int            w0 = 0, w1 = 0;
            float          sc = 0.0f, mn = 0.0f;
            if (o0 + oi < n_out)
                wq8<T>(w + (o0 + oi) * row_bytes, c0 + ch, k, &w0, &w1, &sc, &mn);
            *(int2 *) &ws[oi][32u * ch + 8u * k] = make_int2(w0, w1);
            if (!KQ && k == 0u)
                wf[oi][ch] = sc;
        }
        __syncthreads();
#pragma unroll 1
        for (unsigned gi = 0; gi < MQ_K / SG; gi++) {
            const unsigned h0 = gi * (SG / 16u), ch = h0 / 2u;
            /* the scale index in the superblock: Q6_K per 16, else per 32 */
            const unsigned ns = T == W_Q6_K ? 2u * cs + h0 : cs + ch;
            int            b[SG / 16u][MQ_TJ];
            int            isc[MQ_TJ][2];
            float          fsc[MQ_TJ][2];
#pragma unroll
            for (unsigned hh = 0; hh < SG / 16u; hh++)
#pragma unroll
                for (int j = 0; j < MQ_TJ; j++)
                    b[hh][j] = *(const int *) &ws[wo + 8u * j + g][16u * (h0 + hh) + 4u * q4];
#pragma unroll
            for (int j = 0; j < MQ_TJ; j++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const unsigned o = wo + 8u * j + 2u * q4 + e;
                    isc[j][e]        = KQ ? wsc[o][ns] : 0;
                    fsc[j][e]        = KQ ? 0.0f : wf[o][ch];
                }
#pragma unroll
            for (int i = 0; i < MQ_TI; i++) {
                const unsigned row = wr + 8u * i + g;
                int            c[MQ_TJ][2];
#pragma unroll
                for (int j = 0; j < MQ_TJ; j++)
                    c[j][0] = c[j][1] = 0;
#pragma unroll
                for (unsigned hh = 0; hh < SG / 16u; hh++) {
                    const int a = *(const int *) &xs[row][16u * (h0 + hh) + 4u * q4];
#pragma unroll
                    for (int j = 0; j < MQ_TJ; j++)
                        mma8816(c[j][0], c[j][1], a, b[hh][j]);
                }
#pragma unroll
                for (int j = 0; j < MQ_TJ; j++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        if (KQ)
                            si[i][j][e] += isc[j][e] * c[j][e];
                        else
                            acc[i][j][e] += xd[row][ch] * fsc[j][e] * i2f_fast(c[j][e]);
                    }
            }
        }
        if (KQ && (c0 + MQ_CH) % 8u == 0u) { /* the superblock is done: into f32 */
#pragma unroll
            for (int i = 0; i < MQ_TI; i++) {
                const unsigned row = wr + 8u * i + g;
                const float    d   = xdx[row];
                /* MIN: sum_j m_j * xsum_j here, once per superblock, keeps
                 * a second accumulator array out of the registers. */
                int xs[8];
#pragma unroll
                for (int q = 0; q < 8; q++)
                    xs[q] = MIN ? xsum[row][2 * q] + xsum[row][2 * q + 1] : 0;
#pragma unroll
                for (int j = 0; j < MQ_TJ; j++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const unsigned o = wo + 8u * j + 2u * q4 + e;
                        float          v = wdd[o].x * (float) si[i][j][e];
                        if (MIN) {
                            int mn = 0;
#pragma unroll
                            for (int q = 0; q < 8; q++)
                                mn += wmn[o][q] * xs[q];
                            v -= wdd[o].y * (float) mn;
                        }
                        acc[i][j][e] += d * v;
                        si[i][j][e] = 0;
                    }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < MQ_TI; i++)
        for (int j = 0; j < MQ_TJ; j++)
            for (int e = 0; e < 2; e++) {
                const u64 r = r0 + wr + 8u * i + g, o = o0 + wo + 8u * j + 2u * q4 + e;
                if (r < m && o < n_out)
                    y[r * y_stride + o] = acc[i][j][e];
            }
}

#define GEMVQ_KERNEL(name, T)                                                                  \
    extern "C" __global__ void __launch_bounds__(LIN_WARPS * 32)                               \
            geist_gemvq_##name(const signed char *qx, const float *dx, const u8 *w, float *y,  \
                               u64 n_in, u64 n_out, u64 m, u64 row_bytes, u64 y_stride) {      \
        gemvq_body<T>(qx, dx, w, y, n_in, n_out, m, row_bytes, y_stride);                      \
    }                                                                                          \
    extern "C" __global__ void __launch_bounds__(GQ_WARPS * 32)                                \
            geist_gemvq1_##name(const signed char *qx, const float *dx, const u8 *w, float *y, \
                                u64 n_in, u64 n_out, u64 m, u64 row_bytes, u64 y_stride) {     \
        gemvq_row_body<T>(qx, dx, w, y, n_in, n_out, row_bytes);                               \
    }                                                                                         \
    extern "C" __global__ void __launch_bounds__(MQ_T, MQ_MINB)                                \
            geist_mmq_##name(const signed char *qx, const float *dx, const u8 *w, float *y,    \
                             u64 n_in, u64 n_out, u64 m, u64 row_bytes, u64 y_stride) {        \
        mmq_body<T>(qx, dx, w, y, n_in, n_out, m, row_bytes, y_stride);                        \
    }

GEMVQ_KERNEL(q8_0, W_Q8_0)
GEMVQ_KERNEL(q4_0, W_Q4_0)
GEMVQ_KERNEL(q5_0, W_Q5_0)
GEMVQ_KERNEL(q4_K, W_Q4_K)
GEMVQ_KERNEL(q5_K, W_Q5_K)
GEMVQ_KERNEL(q6_K, W_Q6_K)

#define GM 64 /* activation rows per block */
#define GN 64 /* outputs per block */
#define GK 32 /* k per step: one deq32 chunk */
#define GPAD 8

/* The same y for m > LIN_ROWS on the tensor cores: 4 warps, each 32 rows x
 * 32 outputs (2 x 2 fragments). */
template <int T>
__device__ void gemm_body(const float *x, const u8 *w, float *y, u64 n_in, u64 n_out, u64 m,
                          u64 row_bytes, u64 x_stride, u64 y_stride) {
    using namespace nvcuda;
    __shared__ __half xs[GM][GK + GPAD];
    __shared__ __half ws[GN][GK + GPAD];
    __shared__ float  cs[GM][GN + 4];
    const unsigned    t = threadIdx.x, warp = t >> 5;
    const u64         r0 = (u64) blockIdx.y * GM, o0 = (u64) blockIdx.x * GN;
    const unsigned    wr = (warp / 2u) * 32u, wo = (warp % 2u) * 32u;
    const unsigned    nc = (unsigned) ((n_in + GK - 1) / GK);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);
    for (unsigned c = 0; c < nc; c++) {
        /* 64 output rows' chunks, two threads each (lo/hi 16). */
        {
            const unsigned oi = t / 2u, part = t % 2u;
            float          v[32];
            if (o0 + oi < n_out)
                deq32<T>(w + (o0 + oi) * row_bytes, c, (unsigned) n_in, v);
            else
                for (unsigned i = 0; i < 32u; i++)
                    v[i] = 0.0f;
            for (unsigned i = 0; i < 16u; i++)
                ws[oi][part * 16u + i] = __float2half(v[part * 16u + i]);
        }
        for (unsigned e = t; e < GM * GK; e += 128u) {
            const unsigned ri = e / GK, k = e % GK;
            const u64      j  = (u64) c * GK + k;
            const float    xv = (r0 + ri < m && j < n_in) ? x[(r0 + ri) * x_stride + j] : 0.0f;
            xs[ri][k]         = __float2half(xv);
        }
        __syncthreads();
        for (unsigned kk = 0; kk < GK; kk += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
            for (int i = 0; i < 2; i++)
                wmma::load_matrix_sync(a[i], &xs[wr + 16u * i][kk], GK + GPAD);
            for (int j = 0; j < 2; j++)
                wmma::load_matrix_sync(b[j], &ws[wo + 16u * j][kk], GK + GPAD);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(&cs[wr + 16u * i][wo + 16u * j], acc[i][j], GN + 4,
                                    wmma::mem_row_major);
    __syncthreads();
    for (unsigned e = t; e < GM * GN; e += 128u) {
        const unsigned ri = e / GN, oi = e % GN;
        if (r0 + ri < m && o0 + oi < n_out)
            y[(r0 + ri) * y_stride + o0 + oi] = cs[ri][oi];
    }
}

/* ---- prefill GEMM v2 --------------------------------------------------
 * x converted to f16 once per call (geist_x_f16); a block computes 128 rows
 * x 64 outputs on 8 warps (4 x 2, each 32 x 32), k = 64 per step. The
 * weight tile is dequantized with deq8 (4 threads per 32-element chunk, so
 * neighbouring threads read neighbouring bytes), x arrives as 16-byte
 * vectors. Needs n_in % 8 == 0. */
#define G2M 128
#define G2N 64
#define G2K 64
#define G2P 8

extern "C" __global__ void geist_x_f16(const float *__restrict__ x, __half *__restrict__ xh,
                                       u64 n_in, u64 m, u64 x_stride) {
    const u64 i = (u64) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_in * m)
        xh[i] = __float2half(x[(i / n_in) * x_stride + i % n_in]);
}

template <int T>
__device__ void gemm2_body(const __half *__restrict__ xh, const u8 *__restrict__ w,
                           float *__restrict__ y, u64 n_in, u64 n_out, u64 m, u64 row_bytes,
                           u64 y_stride) {
    using namespace nvcuda;
    __shared__ __align__(16) __half xs[G2M][G2K + G2P];
    __shared__ __align__(16) __half ws[G2N][G2K + G2P];
    __shared__ __align__(16) float  stage[8][16][16 + 4];
    const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const u64      r0 = (u64) blockIdx.y * G2M, o0 = (u64) blockIdx.x * G2N;
    const unsigned wr = (warp / 2u) * 32u, wo = (warp % 2u) * 32u;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(acc[i][j], 0.0f);
    for (u64 k0 = 0; k0 < n_in; k0 += G2K) {
        /* x: 128 rows x 64 halves = 1024 vectors of 8; 4 per thread. */
        for (unsigned v = t; v < G2M * (G2K / 8u); v += 256u) {
            const unsigned ri = v / (G2K / 8u), kk = 8u * (v % (G2K / 8u));
            uint4          val = make_uint4(0u, 0u, 0u, 0u);
            if (r0 + ri < m && k0 + kk < n_in)
                val = *(const uint4 *) (xh + (r0 + ri) * n_in + k0 + kk);
            *(uint4 *) &xs[ri][kk] = val;
        }
        /* w: 64 outputs x 2 chunks x 4 parts = 512 deq8; 2 per thread. */
        for (unsigned v = t; v < G2N * 8u; v += 256u) {
            const unsigned oi = v / 8u, part = v % 8u, ch = part / 4u, e0 = 8u * (part % 4u);
            const u64      c  = k0 / 32u + ch;
            float          f[8];
            if (o0 + oi < n_out && 32u * c < n_in)
                deq8<T>(w + (o0 + oi) * row_bytes, (unsigned) c, e0, (unsigned) n_in, f);
            else
                for (int i = 0; i < 8; i++)
                    f[i] = 0.0f;
            __half2 *dst = (__half2 *) &ws[oi][32u * ch + e0];
            for (int i = 0; i < 4; i++)
                dst[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
        }
        __syncthreads();
        for (unsigned kk = 0; kk < G2K; kk += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
            for (int i = 0; i < 2; i++)
                wmma::load_matrix_sync(fa[i], &xs[wr + 16u * i][kk], G2K + G2P);
            for (int j = 0; j < 2; j++)
                wmma::load_matrix_sync(fb[j], &ws[wo + 16u * j][kk], G2K + G2P);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(&stage[warp][0][0], acc[i][j], 16 + 4, wmma::mem_row_major);
            __syncwarp();
            for (unsigned e = lane; e < 256u; e += 32u) {
                const u64 r = r0 + wr + 16u * i + e / 16u, o = o0 + wo + 16u * j + e % 16u;
                if (r < m && o < n_out)
                    y[r * y_stride + o] = stage[warp][e / 16u][e % 16u];
            }
            __syncwarp();
        }
}

#define LINEAR_KERNEL(name, T)                                                                \
    extern "C" __global__ void geist_linear_##name(const float *x, const u8 *w, float *y,     \
                                                   u64 n_in, u64 n_out, u64 m, u64 row_bytes, \
                                                   u64 x_stride, u64 y_stride) {              \
        gemv_body<T>(x, w, y, n_in, n_out, m, row_bytes, x_stride, y_stride);                 \
    }                                                                                         \
    extern "C" __global__ void __launch_bounds__(128)                                         \
            geist_gemm_##name(const float *x, const u8 *w, float *y, u64 n_in, u64 n_out,     \
                              u64 m, u64 row_bytes, u64 x_stride, u64 y_stride) {             \
        gemm_body<T>(x, w, y, n_in, n_out, m, row_bytes, x_stride, y_stride);                 \
    }                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                         \
            geist_gemm2_##name(const __half *xh, const u8 *w, float *y, u64 n_in, u64 n_out,  \
                               u64 m, u64 row_bytes, u64 y_stride) {                          \
        gemm2_body<T>(xh, w, y, n_in, n_out, m, row_bytes, y_stride);                         \
    }

LINEAR_KERNEL(f32, W_F32)
LINEAR_KERNEL(f16, W_F16)
LINEAR_KERNEL(q8_0, W_Q8_0)
LINEAR_KERNEL(q4_0, W_Q4_0)
LINEAR_KERNEL(q5_0, W_Q5_0)
LINEAR_KERNEL(q4_K, W_Q4_K)
LINEAR_KERNEL(q5_K, W_Q5_K)
LINEAR_KERNEL(q6_K, W_Q6_K)
