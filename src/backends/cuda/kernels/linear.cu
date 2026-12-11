/*
 * src/backends/cuda/kernels/linear.cu — y = x W^T over the weight dtypes the
 * CUDA backend keeps in VRAM. `make cuda-kernels` compiles this file to
 * PTX (linear_ptx.h); extern "C": the backend looks the kernels up by name.
 *
 * The weight is the GGUF's own bytes, uploaded verbatim (row r at
 * r * row_bytes); each element is dequantized where it is read, by the
 * formulas of src/formats/gguf/<dtype>.c (same operations, same order), and
 * accumulated in f32. One warp per output row, a chunk of LIN_ROWS
 * activation rows per block row (blockIdx.y), each dequantized weight
 * element used for all of them.
 * ponytail: element-wise dequant, no shared-memory tiling or dp4a; the
 * int8 MMQ / dp4a kernels are phase 2b of #625, measured against this.
 */
#include <cuda_fp16.h>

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

/* Element j of a weight row. */
template <int T> __device__ __forceinline__ float wval(const u8 *row, unsigned j);

template <> __device__ __forceinline__ float wval<W_F32>(const u8 *row, unsigned j) {
    return ((const float *) row)[j];
}

template <> __device__ __forceinline__ float wval<W_F16>(const u8 *row, unsigned j) {
    return h2f(row + 2u * j);
}

template <> __device__ __forceinline__ float wval<W_Q8_0>(const u8 *row, unsigned j) {
    const u8 *b = row + (j / 32u) * 34u;
    return h2f(b) * (float) (signed char) b[2 + j % 32u];
}

template <> __device__ __forceinline__ float wval<W_Q4_0>(const u8 *row, unsigned j) {
    const u8      *b  = row + (j / 32u) * 18u;
    const unsigned l  = j % 32u;
    const u8       bb = b[2 + l % 16u];
    const int      q  = (l < 16u ? (bb & 0x0F) : (bb >> 4)) - 8;
    return h2f(b) * (float) q;
}

template <> __device__ __forceinline__ float wval<W_Q5_0>(const u8 *row, unsigned j) {
    const u8      *b  = row + (j / 32u) * 22u;
    const unsigned l  = j % 32u;
    const unsigned qh = (unsigned) b[2] | ((unsigned) b[3] << 8) | ((unsigned) b[4] << 16) |
                        ((unsigned) b[5] << 24);
    const u8  bb = b[6 + l % 16u];
    const int lo = l < 16u ? (bb & 0x0F) : (bb >> 4);
    const int q  = (int) ((unsigned) lo | (((qh >> l) & 1u) << 4)) - 16;
    return h2f(b) * (float) q;
}

/* Q4_K: d, dmin, scales[12], qs[128]; 4 groups of 64, 32 low then 32 high
 * nibbles. */
template <> __device__ __forceinline__ float wval<W_Q4_K>(const u8 *row, unsigned j) {
    const u8      *b  = row + (j / 256u) * 144u;
    const unsigned l  = j % 256u;
    const unsigned sb = l / 64u, within = l % 64u;
    int            sc, m;
    scale_min_k4((int) (2u * sb + (within >= 32u)), b + 4, &sc, &m);
    const u8    qb = b[16 + sb * 32u + within % 32u];
    const int   q  = within < 32u ? (qb & 0xF) : (qb >> 4);
    const float d1 = h2f(b) * (float) sc;
    const float m1 = h2f(b + 2) * (float) m;
    return d1 * (float) q - m1;
}

/* Q5_K: d, dmin, scales[12], qh[32], qs[128]. */
template <> __device__ __forceinline__ float wval<W_Q5_K>(const u8 *row, unsigned j) {
    const u8      *b  = row + (j / 256u) * 176u;
    const unsigned l  = j % 256u;
    const unsigned sb = l / 64u, within = l % 64u, hi = within >= 32u;
    int            sc, m;
    scale_min_k4((int) (2u * sb + hi), b + 4, &sc, &m);
    const u8    ql = b[48 + sb * 32u + within % 32u];
    const u8    qh = b[16 + within % 32u];
    const int   q  = (hi ? (ql >> 4) : (ql & 0x0F)) + ((qh & (1u << (2u * sb + hi))) ? 16 : 0);
    const float d1 = h2f(b) * (float) sc;
    const float m1 = h2f(b + 2) * (float) m;
    return d1 * (float) q - m1;
}

/* Q6_K: ql[128], qh[64], scales[16] (int8), d; two halves of 128, each four
 * quarters of 32. */
template <> __device__ __forceinline__ float wval<W_Q6_K>(const u8 *row, unsigned j) {
    const u8       *b    = row + (j / 256u) * 210u;
    const unsigned  l    = j % 256u;
    const unsigned  half = l / 128u, r = l % 128u, quarter = r / 32u, ll = r % 32u;
    const u8       *ql   = b + half * 64u;
    const u8       *qh   = b + 128 + half * 32u;
    const signed char *sc = (const signed char *) (b + 192 + half * 8u);
    const unsigned  is   = ll / 16u;
    const u8        lo   = quarter & 1u ? ql[ll + 32] : ql[ll];
    const int       nib  = quarter < 2u ? (lo & 0xF) : (lo >> 4);
    const int       q    = (int) (signed char) (nib | (((qh[ll] >> (2u * quarter)) & 3) << 4)) - 32;
    return h2f(b + 208) * (float) sc[is + 2u * quarter] * (float) q;
}

/* y[r * y_stride + o] = sum_j x[r * x_stride + j] * W[o][j], r < m, o < n_out. */
template <int T>
__device__ void linear_body(const float *x, const u8 *w, float *y, u64 n_in, u64 n_out, u64 m,
                            u64 row_bytes, u64 x_stride, u64 y_stride) {
    const unsigned lane = threadIdx.x & 31u;
    const u64      o    = (u64) blockIdx.x * LIN_WARPS + (threadIdx.x >> 5);
    const u64      r0   = (u64) blockIdx.y * LIN_ROWS;
    if (o >= n_out) {
        return;
    }
    const u8 *row = w + o * row_bytes;
    float     acc[LIN_ROWS];
    for (int r = 0; r < LIN_ROWS; r++) {
        acc[r] = 0.0f;
    }
    for (u64 j = lane; j < n_in; j += 32) {
        const float wv = wval<T>(row, (unsigned) j);
        for (int r = 0; r < LIN_ROWS; r++) {
            if (r0 + r < m) {
                acc[r] += x[(r0 + r) * x_stride + j] * wv;
            }
        }
    }
    for (int r = 0; r < LIN_ROWS; r++) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0 && r0 + r < m) {
            y[(r0 + r) * y_stride + o] = a;
        }
    }
}

#define LINEAR_KERNEL(name, T)                                                                \
    extern "C" __global__ void name(const float *x, const u8 *w, float *y, u64 n_in,          \
                                    u64 n_out, u64 m, u64 row_bytes, u64 x_stride,             \
                                    u64 y_stride) {                                           \
        linear_body<T>(x, w, y, n_in, n_out, m, row_bytes, x_stride, y_stride);               \
    }

LINEAR_KERNEL(geist_linear_f32, W_F32)
LINEAR_KERNEL(geist_linear_f16, W_F16)
LINEAR_KERNEL(geist_linear_q8_0, W_Q8_0)
LINEAR_KERNEL(geist_linear_q4_0, W_Q4_0)
LINEAR_KERNEL(geist_linear_q5_0, W_Q5_0)
LINEAR_KERNEL(geist_linear_q4_K, W_Q4_K)
LINEAR_KERNEL(geist_linear_q5_K, W_Q5_K)
LINEAR_KERNEL(geist_linear_q6_K, W_Q6_K)
