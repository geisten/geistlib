/*
 * src/backends/cuda/kernels/ops.cu — the CUDA backend's primitives:
 * elementwise ops, rmsnorm, rope, attention and argmax. `make
 * cuda-kernels` compiles this file to PTX (ops_ptx.h); extern "C": the
 * backend looks the kernels up by name.
 *
 * Numerics follow cpu_scalar's (src/backends/cpu_scalar,
 * src/backends/common/gemma4_kernels.c): the same formulas in the same
 * order where an element is computed by one thread (silu's overflow-safe
 * form, gelu_tanh with tanhf, rmsnorm's double sum, the attention's
 * blocked online softmax with its exp floor). Reductions run in a
 * different order, so sums differ in the last bits. No -use_fast_math.
 */
#include <cuda_fp16.h>

typedef unsigned long long u64;

/* Grid-stride loop over n elements. */
#define GRID_LOOP(i, n)                                                              \
    for (u64 i = (u64) blockIdx.x * blockDim.x + threadIdx.x; i < (n);               \
         i += (u64) gridDim.x * blockDim.x)

extern "C" __global__ void geist_mul_f32(const float *a, const float *b, float *y, u64 n) {
    GRID_LOOP(i, n) {
        y[i] = a[i] * b[i];
    }
}

extern "C" __global__ void geist_scale_f32(const float *x, float s, float *y, u64 n) {
    GRID_LOOP(i, n) {
        y[i] = x[i] * s;
    }
}

/* y[i] = x[i] + b[i % cols]: a bias row over every row of x. */
extern "C" __global__ void geist_add_bias_f32(const float *x, const float *b, float *y, u64 n,
                                              u64 cols) {
    GRID_LOOP(i, n) {
        y[i] = x[i] + b[i % cols];
    }
}

/* silu_fp32_ooo's overflow-safe form (#275). */
extern "C" __global__ void geist_silu_f32(const float *x, float *y, u64 n) {
    GRID_LOOP(i, n) {
        const float xi = x[i];
        const float e  = expf(-fabsf(xi));
        y[i]           = xi >= 0.0f ? xi / (1.0f + e) : (xi * e) / (1.0f + e);
    }
}

/* silu(x) * z: geist_silu_f32's formula, then geist_mul_f32's product. */
extern "C" __global__ void geist_silu_mul_f32(const float *x, const float *z, float *y, u64 n) {
    GRID_LOOP(i, n) {
        const float xi = x[i];
        const float e  = expf(-fabsf(xi));
        const float si = xi >= 0.0f ? xi / (1.0f + e) : (xi * e) / (1.0f + e);
        y[i]           = si * z[i];
    }
}

extern "C" __global__ void geist_gelu_tanh_f32(const float *x, float *y, u64 n) {
    const float K0 = 0.7978845608028654f; /* sqrt(2/pi) */
    const float K1 = 0.044715f;
    GRID_LOOP(i, n) {
        const float v = x[i];
        const float u = K0 * (v + K1 * v * v * v);
        y[i]          = 0.5f * v * (1.0f + tanhf(u));
    }
}

/* ---- Block reductions (blockDim.x a multiple of 32, at most 1024) ------- */

__device__ double block_sum_d(double v, double *red) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, o);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < nw ? red[lane] : 0.0;
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, o);
        }
        if (lane == 0) {
            red[0] = v;
        }
    }
    __syncthreads();
    const double r = red[0];
    __syncthreads();
    return r;
}

__device__ float block_max_f(float v, float *red) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < nw ? red[lane] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
        }
        if (lane == 0) {
            red[0] = v;
        }
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

/* sum x[i]^2 over i = i0, i0 + step, ...: four squares in f32 (error
 * ~2^-24 each), their sums in double. FP64 runs at 1/32 rate on Turing;
 * one double add per four elements instead of a convert and DFMA each
 * took the qk-norm from FP64-bound to memory-bound. */
__device__ double sq4_d(const float *xr, u64 feat, u64 i0, u64 step) {
    double s = 0.0;
    u64    i = i0;
    for (; i + 3u * step < feat; i += 4u * step) {
        const float a = xr[i], b = xr[i + step], c = xr[i + 2u * step], d = xr[i + 3u * step];
        s += (double) fmaf(a, a, fmaf(b, b, fmaf(c, c, d * d)));
    }
    for (; i < feat; i += step)
        s += (double) (xr[i] * xr[i]);
    return s;
}

/* y = x * w * rsqrt(mean(x^2) + eps), one block per row of `feat`
 * elements; the sum of squares in double (sq4_d), as cpu_scalar. y may
 * alias x. */
extern "C" __global__ void geist_rmsnorm_f32(const float *x, const float *w, float *y, u64 feat,
                                             float eps) {
    __shared__ double red[32];
    const float      *xr = x + blockIdx.x * feat;
    float            *yr = y + blockIdx.x * feat;
    double            s  = sq4_d(xr, feat, threadIdx.x, blockDim.x);
    s                    = block_sum_d(s, red);
    const float inv = (float) (1.0 / sqrt(s / (double) feat + (double) eps));
    for (u64 i = threadIdx.x; i < feat; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

/* geist_rmsnorm_f32 for short rows (qk-norm: head_dim 128): a warp per row,
 * 8 rows a block, no barriers; same double sum. */
extern "C" __global__ void geist_rmsnorm_rows_f32(const float *x, const float *w, float *y,
                                                  u64 feat, float eps, u64 rows) {
    const u64 r = (u64) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const float   *xr   = x + r * feat;
    float         *yr   = y + r * feat;
    double         s    = sq4_d(xr, feat, lane, 32u);
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    const float inv = (float) (1.0 / sqrt(s / (double) feat + (double) eps));
    for (u64 i = lane; i < feat; i += 32u)
        yr[i] = xr[i] * inv * w[i];
}

/* rope_apply in place: x [seq, heads, head_dim], cos/sin [seq, n_rot]; the
 * pairs (i, i + n_rot / 2) of each head's first n_rot dims rotate. */
extern "C" __global__ void geist_rope_f32(float *x, const float *cs, const float *sn, u64 seq,
                                          u64 heads, u64 head_dim, u64 n_rot) {
    const u64 half = n_rot / 2;
    GRID_LOOP(idx, seq * heads * half) {
        const u64    i     = idx % half;
        const u64    sh    = idx / half; /* s * heads + h */
        const u64    s     = sh / heads;
        float       *xh    = x + sh * head_dim;
        const float *cos_s = cs + s * n_rot;
        const float *sin_s = sn + s * n_rot;
        const float  a     = xh[i];
        const float  b     = xh[i + half];
        xh[i]              = a * cos_s[i] - b * sin_s[i];
        xh[i + half]       = b * cos_s[i + half] + a * sin_s[i + half];
    }
}

/* ---- Attention ----------------------------------------------------------- */

/* Keys per block of scores (gemma4_kernels.h ATTN_F32_BLOCK) and the exp
 * floor (ATTN_EXP_FLOOR). */
#define ATTN_BLOCK 512
#define ATTN_EXP_FLOOR (-60.0f)
/* Head dims per thread: blockDim.x * ATTN_DPT >= head_dim. */
#define ATTN_DPT 4

/* One block per (query row t, query head h): q [n_q, hq, d], k and v
 * [n_kv, hkv, d] (F32, or F16 when f16 != 0), out [n_q, hq, d]. Causal,
 * with an optional sliding window, scale 1 (the arch pre-scales q). The
 * blocked online softmax of attention_kv_rows: scores a block at a time,
 * the running max and sum carried, the output accumulated unnormalized
 * and divided by the sum last. Each warp scores keys, each thread owns
 * head dims tid, tid + blockDim.x, ... */
/* Split-K (flash decoding, #625 phase 3): with gridDim.y > 1 block y
 * covers keys [s_lo + y * chunk, s_lo + (y + 1) * chunk) of its row and
 * writes acc, max and sum unnormalized to part[(t * hq + h) * gridDim.y +
 * y] (d + 2 floats each); geist_attention_combine merges them. */
extern "C" __global__ void geist_attention(const float *q, const void *k, const void *v,
                                           float *out, u64 n_kv, u64 q_offset, u64 hq, u64 hkv,
                                           u64 d, u64 window, int f16, float *part, u64 chunk) {
    __shared__ float  scores[ATTN_BLOCK];
    __shared__ float  redf[32];
    __shared__ double redd[32];
    const u64         t     = blockIdx.x / hq;
    const u64         h     = blockIdx.x % hq;
    const u64         kv_h  = h / (hq / hkv);
    const u64         q_pos = q_offset + t;
    const float      *qv    = q + (t * hq + h) * d;
    float            *outv  = out + (t * hq + h) * d;
    const int         lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float             acc[ATTN_DPT];
    for (int r = 0; r < ATTN_DPT; r++) {
        acc[r] = 0.0f;
    }
    const bool split = gridDim.y > 1;
    float     *pv    = split ? part + ((t * hq + h) * gridDim.y + blockIdx.y) * (d + 2) : nullptr;
    u64        s_lo  = window > 0 && q_pos + 1 > window ? q_pos + 1 - window : 0;
    u64        s_hi  = n_kv == 0 ? 0 : q_pos < n_kv - 1 ? q_pos : n_kv - 1; /* inclusive */
    if (split) {
        const u64 lo = s_lo + blockIdx.y * chunk;
        s_hi         = lo + chunk - 1 < s_hi ? lo + chunk - 1 : s_hi;
        s_lo         = lo;
    }
    if (n_kv == 0 || s_lo > s_hi) {
        for (u64 i = threadIdx.x; i < d; i += blockDim.x) {
            (split ? pv : outv)[i] = 0.0f;
        }
        if (split && threadIdx.x == 0) {
            pv[d]     = -INFINITY;
            pv[d + 1] = 0.0f;
        }
        return;
    }
    float     max_score = 0.0f;
    double    sum_exp   = 0.0;
    for (u64 b0 = s_lo; b0 <= s_hi; b0 += ATTN_BLOCK) {
        const u64 n = s_hi - b0 < ATTN_BLOCK ? s_hi - b0 + 1 : ATTN_BLOCK;
        for (u64 j = warp; j < n; j += nw) {
            const u64 row = ((b0 + j) * hkv + kv_h) * d;
            float     dot = 0.0f;
            for (u64 i = lane; i < d; i += 32) {
                const float kk = f16 ? __half2float(((const __half *) k)[row + i])
                                     : ((const float *) k)[row + i];
                dot += qv[i] * kk;
            }
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, o);
            }
            if (lane == 0) {
                scores[j] = dot;
            }
        }
        __syncthreads();
        float bm = -INFINITY;
        for (u64 j = threadIdx.x; j < n; j += blockDim.x) {
            bm = fmaxf(bm, scores[j]);
        }
        const float block_max = block_max_f(bm, redf);
        if (b0 == s_lo) {
            max_score = block_max;
        } else if (block_max > max_score) {
            const float dd = max_score - block_max;
            const float c  = dd < ATTN_EXP_FLOOR ? 0.0f : expf(dd);
            sum_exp *= c;
            for (int r = 0; r < ATTN_DPT; r++) {
                acc[r] *= c;
            }
            max_score = block_max;
        }
        double ps = 0.0;
        for (u64 j = threadIdx.x; j < n; j += blockDim.x) {
            const float e = expf(fmaxf(scores[j] - max_score, ATTN_EXP_FLOOR));
            scores[j]     = e;
            ps += e;
        }
        sum_exp += block_sum_d(ps, redd); /* also orders the scores writes */
        for (int r = 0; r < ATTN_DPT; r++) {
            const u64 i = threadIdx.x + (u64) r * blockDim.x;
            if (i >= d) {
                break;
            }
            float a = acc[r];
            for (u64 j = 0; j < n; j++) {
                const u64   row = ((b0 + j) * hkv + kv_h) * d;
                const float vv  = f16 ? __half2float(((const __half *) v)[row + i])
                                      : ((const float *) v)[row + i];
                a += scores[j] * vv;
            }
            acc[r] = a;
        }
        __syncthreads(); /* the next block's scores overwrite these */
    }
    if (split) {
        for (int r = 0; r < ATTN_DPT; r++) {
            const u64 i = threadIdx.x + (u64) r * blockDim.x;
            if (i < d) {
                pv[i] = acc[r];
            }
        }
        if (threadIdx.x == 0) {
            pv[d]     = max_score;
            pv[d + 1] = (float) sum_exp;
        }
        return;
    }
    const float inv = sum_exp > 0.0 ? (float) (1.0 / sum_exp) : 0.0f;
    for (int r = 0; r < ATTN_DPT; r++) {
        const u64 i = threadIdx.x + (u64) r * blockDim.x;
        if (i < d) {
            outv[i] = sum_exp > 0.0 ? acc[r] * inv : 0.0f;
        }
    }
}

/* One block per (row, head): out = sum_y acc_y e^(m_y - M) / sum_y s_y
 * e^(m_y - M) over the n_split partials, M their max. */
extern "C" __global__ void geist_attention_combine(const float *part, float *out, u64 n_split,
                                                   u64 d) {
    const float *p = part + (u64) blockIdx.x * n_split * (d + 2);
    float        m = -INFINITY;
    for (u64 y = 0; y < n_split; y++) {
        m = fmaxf(m, p[y * (d + 2) + d]);
    }
    double sum = 0.0;
    for (u64 y = 0; y < n_split; y++) {
        const float *py = p + y * (d + 2);
        if (py[d + 1] > 0.0f) {
            sum += (double) py[d + 1] * (double) expf(fmaxf(py[d] - m, ATTN_EXP_FLOOR));
        }
    }
    const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
    for (u64 i = threadIdx.x; i < d; i += blockDim.x) {
        float a = 0.0f;
        for (u64 y = 0; y < n_split; y++) {
            const float *py = p + y * (d + 2);
            if (py[d + 1] > 0.0f) {
                a += py[i] * expf(fmaxf(py[d] - m, ATTN_EXP_FLOOR));
            }
        }
        out[(u64) blockIdx.x * d + i] = a * inv;
    }
}

/* ---- Prefill attention: tiled (flash) ----------------------------------
 * #625: a block of FA_Q = 64 query rows of one head walks the key range in
 * tiles of FA_K = 32 keys (K, then V, through shared memory); f32
 * throughout, the same blocked online softmax and exp floor as
 * geist_attention (blocks of 32 keys instead of 512). 256 threads as 16 x
 * 16: thread (ty, tx) scores rows 4 ty .. + 3 against keys 2 tx, 2 tx + 1
 * (32 FMA per six 16-byte shared loads) and accumulates those rows' output
 * dims 4 tx .. + 3 (+ 64): the probabilities come from the half-warp of its
 * rows by shuffle. Dynamic shared memory (64 + 32) x (D + 4) floats: 50 KB
 * at D 128, past the 48 KB static limit (cu_attention opts in).
 * ponytail: f32 FMA, no tensor cores (f16 Q/K would move the scores); one
 * block per q head, GQA's shared K/V tiles come from L2. */
#define FA_Q 64
#define FA_K 32

template <int D>
__device__ __forceinline__ float4 fa_ld4(const void *p, u64 at, int f16) {
    if (f16) {
        const uint2   u  = *(const uint2 *) ((const __half *) p + at);
        const float2 lo = __half22float2(*(const __half2 *) &u.x);
        const float2 hi = __half22float2(*(const __half2 *) &u.y);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    return *(const float4 *) ((const float *) p + at);
}

template <int D>
__device__ void fa_body(const float *__restrict__ q, const void *__restrict__ k,
                        const void *__restrict__ v, float *__restrict__ out, u64 n_q, u64 n_kv,
                        u64 q_offset, u64 hq, u64 hkv, u64 window, int f16) {
    constexpr unsigned P = D + 4, NG = D / 64; /* row pitch; float4 groups per thread */
    extern __shared__ __align__(16) float fa_sm[];
    float(*qs)[P]    = (float(*)[P]) fa_sm;            /* [FA_Q][P] */
    float(*kv)[P]    = (float(*)[P]) (fa_sm + FA_Q * P); /* [FA_K][P] */
    const unsigned t = threadIdx.x, ty = t >> 4, tx = t & 15u, lane = t & 31u;
    const unsigned half = lane & 16u;
    const u64      h = blockIdx.y, kvh = h / (hq / hkv), t0 = (u64) blockIdx.x * FA_Q;
    for (unsigned i = t; i < FA_Q * (D / 4); i += blockDim.x) {
        const unsigned r = i / (D / 4), dd = 4u * (i % (D / 4));
        *(float4 *) &qs[r][dd] = t0 + r < n_q
                                         ? *(const float4 *) &q[((t0 + r) * hq + h) * D + dd]
                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const u64 t_last = (t0 + FA_Q < n_q ? t0 + FA_Q : n_q) - 1;
    const u64 p_last = q_offset + t_last, p_first = q_offset + t0;
    const u64 k_hi   = n_kv == 0 ? 0 : p_last < n_kv - 1 ? p_last : n_kv - 1;
    const u64 k_lo   = window > 0 && p_first + 1 > window ? p_first + 1 - window : 0;
    float     m[4], l[4], o[4][NG][4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
#pragma unroll
        for (int g = 0; g < NG; g++)
            o[r][g][0] = o[r][g][1] = o[r][g][2] = o[r][g][3] = 0.0f;
    }
    for (u64 kb = k_lo; n_kv > 0 && kb <= k_hi; kb += FA_K) {
        __syncthreads(); /* qs written; the last tile's V read */
        for (unsigned i = t; i < FA_K * (D / 4); i += blockDim.x) {
            const unsigned j = i / (D / 4), dd = 4u * (i % (D / 4));
            const u64      key = kb + j;
            *(float4 *) &kv[j][dd] = key <= k_hi ? fa_ld4<D>(k, (key * hkv + kvh) * D + dd, f16)
                                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();
        float s[4][2] = {};
#pragma unroll 4
        for (unsigned dd = 0; dd < D; dd += 4u) {
            const float4 k0 = *(const float4 *) &kv[2u * tx][dd];
            const float4 k1 = *(const float4 *) &kv[2u * tx + 1u][dd];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const float4 qv = *(const float4 *) &qs[4u * ty + r][dd];
                s[r][0] += qv.x * k0.x + qv.y * k0.y + qv.z * k0.z + qv.w * k0.w;
                s[r][1] += qv.x * k1.x + qv.y * k1.y + qv.z * k1.z + qv.w * k1.w;
            }
        }
        float p[4][2];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const u64 tr = t0 + 4u * ty + r, pos = q_offset + tr;
            float     bm = -INFINITY;
            bool      ok[2];
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const u64 key = kb + 2u * tx + c;
                ok[c]         = tr < n_q && key <= k_hi && key <= pos &&
                        (window == 0 || key + window > pos);
                bm = fmaxf(bm, ok[c] ? s[r][c] : -INFINITY);
            }
            for (int off = 8; off > 0; off >>= 1) /* the 16 threads of these rows */
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
            p[r][0] = p[r][1] = 0.0f;
            if (bm != -INFINITY) {
                if (bm > m[r]) {
                    const float dm = m[r] - bm; /* -inf on the row's first keys */
                    const float cf = dm < ATTN_EXP_FLOOR ? 0.0f : expf(dm);
                    l[r] *= cf;
#pragma unroll
                    for (int g = 0; g < NG; g++) {
                        o[r][g][0] *= cf;
                        o[r][g][1] *= cf;
                        o[r][g][2] *= cf;
                        o[r][g][3] *= cf;
                    }
                    m[r] = bm;
                }
#pragma unroll
                for (int c = 0; c < 2; c++)
                    p[r][c] = ok[c] ? expf(fmaxf(s[r][c] - m[r], ATTN_EXP_FLOOR)) : 0.0f;
            }
            /* outside the branch: the warp's two row groups may differ */
            float ls = p[r][0] + p[r][1];
            for (int off = 8; off > 0; off >>= 1)
                ls += __shfl_xor_sync(0xffffffffu, ls, off);
            l[r] += ls;
        }
        __syncthreads(); /* every thread done with K */
        for (unsigned i = t; i < FA_K * (D / 4); i += blockDim.x) {
            const unsigned j = i / (D / 4), dd = 4u * (i % (D / 4));
            const u64      key = kb + j;
            *(float4 *) &kv[j][dd] = key <= k_hi ? fa_ld4<D>(v, (key * hkv + kvh) * D + dd, f16)
                                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();
#pragma unroll 2
        for (unsigned j = 0; j < FA_K; j += 2u) {
#pragma unroll
            for (unsigned c = 0; c < 2u; c++) {
                float4 vv[NG];
#pragma unroll
                for (int g = 0; g < NG; g++)
                    vv[g] = *(const float4 *) &kv[j + c][4u * tx + 64u * g];
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const float pj = __shfl_sync(0xffffffffu, p[r][c], half | (j / 2u));
#pragma unroll
                    for (int g = 0; g < NG; g++) {
                        o[r][g][0] += pj * vv[g].x;
                        o[r][g][1] += pj * vv[g].y;
                        o[r][g][2] += pj * vv[g].z;
                        o[r][g][3] += pj * vv[g].w;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const u64 tr = t0 + 4u * ty + r;
        if (tr >= n_q)
            continue;
        const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
#pragma unroll
        for (int g = 0; g < NG; g++)
            *(float4 *) &out[(tr * hq + h) * D + 4u * tx + 64u * g] =
                    make_float4(o[r][g][0] * inv, o[r][g][1] * inv, o[r][g][2] * inv,
                                o[r][g][3] * inv);
    }
}

#define FA_KERNEL(d)                                                                           \
    extern "C" __global__ void __launch_bounds__(256)                                          \
            geist_attention_fa##d(const float *q, const void *k, const void *v, float *out,    \
                                  u64 n_q, u64 n_kv, u64 q_offset, u64 hq, u64 hkv,            \
                                  u64 window, int f16) {                                       \
        fa_body<d>(q, k, v, out, n_q, n_kv, q_offset, hq, hkv, window, f16);                   \
    }
FA_KERNEL(64)
FA_KERNEL(128)

/* ---- argmax -------------------------------------------------------------- */

/* One block: the lowest index of the row's maximum (geist_sampler_argmax:
 * fmaxf, so a NaN never wins), written to *out. */
extern "C" __global__ void geist_argmax_f32(const float *x, u64 n, int *out) {
    __shared__ float redf[32];
    __shared__ u64   best_i[32];
    float            m = -INFINITY;
    for (u64 i = threadIdx.x; i < n; i += blockDim.x) {
        m = fmaxf(m, x[i]);
    }
    m = block_max_f(m, redf);
    if (m == -INFINITY && n > 0) {
        m = x[0]; /* all NaN or -inf: the scan's start value */
    }
    u64 bi = n;
    for (u64 i = threadIdx.x; i < n && bi == n; i += blockDim.x) {
        if (x[i] == m) {
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const u64 other = __shfl_down_sync(0xffffffffu, bi, o);
        bi              = other < bi ? other : bi;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) {
        best_i[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 r = n;
        for (int w = 0; w < nw; w++) {
            r = best_i[w] < r ? best_i[w] : r;
        }
        *out = r < n ? (int) r : 0;
    }
}
