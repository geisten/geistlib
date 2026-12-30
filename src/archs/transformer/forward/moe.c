/*
 * src/archs/transformer/forward/moe.c - the mixture-of-experts FFN block.
 *
 * Layer: ARCHITECTURE (transformer forward). Contract: blocks.h.
 *
 * Per token a router scores every expert; the moe_n_used best each run a
 * SwiGLU FFN and their outputs are summed, weighted by the router's
 * probabilities (#48):
 *
 *   p      = softmax(router(x))                 over all n_experts
 *   S      = the n_used largest p (ties: lower expert id first)
 *   w_e    = p_e, or p_e / sum_{S} p when moe_norm_topk
 *   h_out  = h_post_attn + sum_{e in S} w_e * down_e(silu(gate_e(x)) * up_e(x)),
 *   x      = rmsnorm(h_post_attn)
 *
 * A shared expert (moe_n_shared = 1, qwen35moe) is one more selection per
 * token, slot moe_n_experts, weighted sigmoid(x . moe_shexp_gate).
 *
 * The routing runs on the host. The rows routed to one expert are gathered
 * into one [m, d_model] block, so the expert's projections run as one
 * m-row linear (the prefill kernels) instead of m single-row ones.
 *
 * Which experts are resident is a loader matter: the arithmetic here is
 * the same for every placement.
 */
#define GEIST_INTERNAL_ARCH_LAYER

#include "blocks.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>

#include "../moe_gpu.h"
#include "../moe_profile.h"
#include "../rotation.h"
#include "heap.h"
#include "par.h"
#include "profile.h"

/* Finite by the bits: the build's -ffast-math lets the compiler assume no
 * NaN or Inf, so isfinite() may fold to true on exactly the input this
 * check exists for. */
static bool finite_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return (u & 0x7f800000u) != 0x7f800000u;
}

bool moe_route_topk(
        size_t n, size_t k, bool norm, const float logits[static n], uint32_t *ids, float *w) {
    if (k == 0 || k > n) {
        return false;
    }
    float mx = logits[0];
    for (size_t i = 0; i < n; i++) {
        if (!finite_bits(logits[i])) {
            return false;
        }
        if (logits[i] > mx) {
            mx = logits[i];
        }
    }
    /* Softmax is monotonic, so the k largest probabilities are the k
     * largest logits. Ranked by (logit descending, id ascending): the next
     * pick is the best candidate strictly after the previous one in that
     * order, which keeps ties deterministic without a taken-set. */
    float    last    = INFINITY;
    uint32_t last_id = 0;
    for (size_t j = 0; j < k; j++) {
        size_t best = n;
        for (size_t i = 0; i < n; i++) {
            const bool after = logits[i] < last || (logits[i] == last && i > last_id);
            if (j > 0 && !after) {
                continue;
            }
            if (best == n || logits[i] > logits[best]) {
                best = i;
            }
        }
        ids[j]  = (uint32_t) best;
        last    = logits[best];
        last_id = (uint32_t) best;
    }
    double denom = 0.0;
    for (size_t i = 0; i < n; i++) {
        denom += exp((double) (logits[i] - mx));
    }
    double sel = 0.0;
    for (size_t j = 0; j < k; j++) {
        w[j] = (float) (exp((double) (logits[ids[j]] - mx)) / denom);
        sel += w[j];
    }
    if (norm) {
        for (size_t j = 0; j < k; j++) {
            w[j] = (float) (w[j] / sel);
        }
    }
    return true;
}

/* SparseMixer at inference (GEIST_MOE_GATING_SPARSEMIXER, arch_config.h):
 * ids by (logit descending, id ascending); pick j's weight is its softmax
 * over the candidates not picked before whose logit is within the jitter
 * band of it. The band test is the reference's (top - s) / max(|s|, top) >
 * 2 * jitter without the division, so a zero denominator masks nothing. */
static void route_sparsemixer(size_t      n,
                              const float logits[static n],
                              uint32_t    ids[static 2],
                              float       w[static 2]) {
    size_t first = n;
    for (size_t j = 0; j < 2; j++) {
        size_t best = n;
        for (size_t i = 0; i < n; i++) {
            if (i != first && (best == n || logits[i] > logits[best]))
                best = i;
        }
        const double top = logits[best];
        double       z   = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double s      = logits[i];
            const double factor = fabs(s) > top ? fabs(s) : top;
            if (i != first && top - s <= 2.0 * GEIST_SPARSEMIXER_JITTER * factor)
                z += exp(s - top);
        }
        ids[j] = (uint32_t) best;
        w[j]   = (float) (1.0 / z); /* z >= 1: best is its own candidate */
        first  = j == 0 ? best : first;
    }
}

bool moe_route(size_t                   n,
               size_t                   k,
               const struct moe_router *r,
               const float              logits[static n],
               uint32_t                *ids,
               float                   *w) {
    if (n == 0 || n > GEIST_MOE_MAX_EXPERTS || k == 0 || k > n) {
        return false;
    }
    float biased[GEIST_MOE_MAX_EXPERTS];
    if (r->bias != nullptr) {
        for (size_t i = 0; i < n; i++)
            biased[i] = logits[i] + r->bias[i];
        logits = biased;
    }
    if (r->gating == GEIST_MOE_GATING_SPARSEMIXER) {
        for (size_t i = 0; i < n; i++) {
            if (!finite_bits(logits[i]))
                return false;
        }
        if (k != 2)
            return false;
        route_sparsemixer(n, logits, ids, w);
        return true;
    }
    const bool grouped = r->n_group > 1;
    const bool plain =
            r->sel_bias == nullptr && !grouped && (r->w_scale == 0.0f || r->w_scale == 1.0f);
    if (plain && r->gating != GEIST_MOE_GATING_SIGMOID &&
        r->gating != GEIST_MOE_GATING_SOFTMAX_WEIGHT) {
        return moe_route_topk(n, k, r->norm, logits, ids, w);
    }
    for (size_t i = 0; i < n; i++) {
        if (!finite_bits(logits[i]))
            return false;
    }
    /* 2. scores, in double for the softmax's sum. */
    double score[GEIST_MOE_MAX_EXPERTS];
    if (r->gating == GEIST_MOE_GATING_SIGMOID) {
        for (size_t i = 0; i < n; i++)
            score[i] = 1.0 / (1.0 + exp(-(double) logits[i]));
    } else if (r->gating == GEIST_MOE_GATING_SOFTMAX_WEIGHT) {
        for (size_t i = 0; i < n; i++)
            score[i] = logits[i];
    } else {
        float mx = logits[0];
        for (size_t i = 1; i < n; i++)
            mx = logits[i] > mx ? logits[i] : mx;
        double z = 0.0;
        for (size_t i = 0; i < n; i++)
            z += exp((double) (logits[i] - mx));
        for (size_t i = 0; i < n; i++)
            score[i] = exp((double) (logits[i] - mx)) / z;
    }
    /* 3.-4. selection scores; the experts of groups left out are not
     * eligible. No infinities: the build's -ffast-math assumes none. */
    float sel[GEIST_MOE_MAX_EXPERTS];
    bool  ok[GEIST_MOE_MAX_EXPERTS];
    for (size_t i = 0; i < n; i++) {
        sel[i] = (float) score[i] + (r->sel_bias != nullptr ? r->sel_bias[i] : 0.0f);
        ok[i]  = true;
    }
    if (grouped) {
        const size_t g = r->n_group, per = n / g;
        if (n % g != 0 || per < 2 || r->topk_group == 0 || r->topk_group > g)
            return false;
        float gs[GEIST_MOE_MAX_EXPERTS];
        for (size_t q = 0; q < g; q++) {
            const float *x = sel + q * per; /* the group's best two */
            float        a = x[0] > x[1] ? x[0] : x[1], b = x[0] > x[1] ? x[1] : x[0];
            for (size_t i = 2; i < per; i++) {
                if (x[i] > a) {
                    b = a;
                    a = x[i];
                } else if (x[i] > b) {
                    b = x[i];
                }
            }
            gs[q] = a + b;
        }
        uint32_t keep[GEIST_MOE_MAX_EXPERTS];
        float    unused[GEIST_MOE_MAX_EXPERTS];
        if (!moe_route_topk(g, r->topk_group, false, gs, keep, unused))
            return false;
        bool kept[GEIST_MOE_MAX_EXPERTS] = {false};
        for (size_t j = 0; j < r->topk_group; j++)
            kept[keep[j]] = true;
        for (size_t i = 0; i < n; i++)
            ok[i] = kept[i / per];
    }
    /* 5. the k best eligible, (score descending, id ascending). */
    for (size_t j = 0; j < k; j++) {
        size_t best = n;
        for (size_t i = 0; i < n; i++) {
            if (!ok[i])
                continue;
            if (best == n || sel[i] > sel[best])
                best = i;
        }
        if (best == n)
            return false; /* fewer eligible experts than k */
        ids[j]   = (uint32_t) best;
        ok[best] = false;
    }
    /* 6. weights. */
    double wd[GEIST_MOE_MAX_EXPERTS], sum = 0.0;
    if (r->gating == GEIST_MOE_GATING_SOFTMAX_WEIGHT) {
        double mx = score[ids[0]];
        for (size_t j = 1; j < k; j++)
            mx = score[ids[j]] > mx ? score[ids[j]] : mx;
        double z = 0.0;
        for (size_t j = 0; j < k; j++)
            z += exp(score[ids[j]] - mx);
        for (size_t j = 0; j < k; j++)
            wd[j] = exp(score[ids[j]] - mx) / z;
    } else {
        for (size_t j = 0; j < k; j++)
            wd[j] = score[ids[j]];
    }
    for (size_t j = 0; j < k; j++)
        sum += wd[j];
    const double scale = r->w_scale != 0.0f ? (double) r->w_scale : 1.0;
    const double den   = r->norm ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : 1.0;
    for (size_t j = 0; j < k; j++)
        w[j] = (float) (wd[j] / den * scale);
    return true;
}

/* Bucket each row's selections by expert (counting sort, rows in order):
 * expert e's selections are rows[start[e] .. start[e + 1]), each a flat
 * index row * k + slot into ids / wts. */
static void moe_bucket(size_t         n_exp,
                       size_t         n_sel,
                       const uint32_t ids[static n_sel],
                       uint32_t       rows[static n_sel],
                       size_t         start[static n_exp + 1]) {
    memset(start, 0, (n_exp + 1) * sizeof start[0]);
    for (size_t i = 0; i < n_sel; i++) {
        start[ids[i] + 1]++;
    }
    for (size_t e = 0; e < n_exp; e++) {
        start[e + 1] += start[e];
    }
    /* start[e] doubles as the fill cursor; shift it back afterwards. */
    for (size_t i = 0; i < n_sel; i++) {
        rows[start[ids[i]]++] = (uint32_t) i;
    }
    for (size_t e = n_exp; e > 0; e--) {
        start[e] = start[e - 1];
    }
    start[0] = 0;
}

/* GEIST_MOE_TRACE=<path>: append one record per routed row — int32 layer,
 * int32 position, the k chosen expert ids (uint32, ascending) and the
 * router-logit margin between the k-th choice and the best one left out
 * (float). A diagnostic for comparing routing across backends and engines
 * (#48). The variable is read once per process; without it a layer pays
 * one branch. */
static char           g_moe_trace_path[4096];
static pthread_once_t g_moe_trace_once = PTHREAD_ONCE_INIT;

static void moe_trace_init(void) {
    const char *path = getenv("GEIST_MOE_TRACE");
    /* A path that does not fit is not opened rather than truncated. */
    if (path != nullptr && strlen(path) < sizeof g_moe_trace_path)
        memcpy(g_moe_trace_path, path, strlen(path) + 1);
}

static void moe_trace(int             layer,
                      size_t          pos0,
                      size_t          rows,
                      size_t          n_exp,
                      size_t          k,
                      size_t          stride,
                      const float    *lg,
                      const uint32_t *ids) {
    (void) pthread_once(&g_moe_trace_once, moe_trace_init);
    if (g_moe_trace_path[0] == '\0')
        return;
    FILE *f = fopen(g_moe_trace_path, "ab");
    if (f == nullptr)
        return;
    for (size_t r = 0; r < rows; r++) {
        const float    *l  = lg + r * n_exp;
        const uint32_t *id = ids + r * stride;
        uint32_t        sorted[GEIST_MOE_MAX_EXPERTS];
        float           kth = l[id[k - 1]], out = -INFINITY;
        memcpy(sorted, id, k * sizeof sorted[0]);
        for (size_t a = 1; a < k; a++)
            for (size_t b = a; b > 0 && sorted[b - 1] > sorted[b]; b--) {
                const uint32_t t = sorted[b];
                sorted[b]        = sorted[b - 1];
                sorted[b - 1]    = t;
            }
        for (size_t i = 0, j = 0; i < n_exp; i++) {
            if (j < k && sorted[j] == i)
                j++;
            else if (l[i] > out)
                out = l[i];
        }
        const int32_t hdr[2] = {layer, (int32_t) (pos0 + r)};
        const float   margin = kth - out;
        fwrite(hdr, sizeof hdr, 1, f);
        fwrite(sorted, sizeof sorted[0], k, f);
        fwrite(&margin, sizeof margin, 1, f);
    }
    fclose(f);
}

/* The experts of one layer, shared by the workers of one parallel region. */
struct moe_job {
    const struct transformer_layer_weights *L;
    struct transformer_arch_session        *sess;
    struct geist_backend                   *be;
    size_t                                  d, inter, n_exp, n_routed;
    enum geist_moe_act                      act;
    uint32_t                                active[GEIST_MOE_MAX_EXPERTS]; /* on the CPU */
    size_t                                  n_active;
    uint32_t                                hot[GEIST_MOE_MAX_EXPERTS]; /* on the GPU (#78) */
    size_t                                  n_hot;
    size_t            n_res; /* hot[0, n_res) resident, the rest staged (#239) */
    size_t            layer;
    bool              decode_rows; /* a batched decode's rows (#245): each row its own matvec */
    bool              prefill;     /* a prefill chunk: every expert on the M>1 kernels (#527) */
    pthread_t         caller;      /* the only thread that runs the GPU's batch */
    _Atomic bool      gpu_taken;
    _Atomic size_t    next;
    _Atomic bool      failed;
    enum geist_status gpu_status;
};

/* The rows one kernel call of `be` takes of m (caps.max_m, 0 = any). The
 * experts' CPU backend under a model on a GPU gets the GPU's chunk, which
 * can be past its kernels' row limit; there they compute by the reference
 * (a 512-row prefill chunk on Metal: the shared expert took 10x as long). */
static size_t moe_m_cap(const struct geist_backend *be, size_t m) {
    const size_t cap = be->desc->caps.max_m;
    return cap > 0 && cap < m ? cap : m;
}

/* One projection of m rows: the M=1 kernel for a decode step's row, the
 * M>1 kernel otherwise. In a prefill chunk an expert's m is how many of
 * the chunk's tokens chose it, so it changes with the chunking; there one
 * row takes the M>1 kernel too, which gives a row the same bits for every
 * m, where a backend's M=1 decode GEMV may sum in another order (#527). */
static void moe_linear(size_t                     m,
                       bool                       prefill,
                       const float               *x,
                       const struct geist_weight *w,
                       struct geist_backend      *be,
                       float                     *y,
                       bool                      *ok) {
    const bool m1 = m == 1 && (!prefill || w->linear_mN == nullptr);
    if (m1 && w->linear_m1 != nullptr)
        w->linear_m1(x, w, be, y);
    else if (!m1 && w->linear_mN != nullptr) {
        const size_t cap = moe_m_cap(be, m);
        for (size_t r = 0; r < m; r += cap)
            w->linear_mN(m - r < cap ? m - r : cap,
                         x + r * (size_t) w->n_in,
                         w,
                         be,
                         y + r * (size_t) w->n_out);
    } else
        *ok = false;
}

/* Expert e over its m gathered rows from row0 of the bucketed host
 * buffers, all on the calling thread (the kernels' own geist_par_for runs
 * inline inside a parallel region): y = down(silu(gate(x)) * up(x)). */
/* The routed expert e's biases where the layer has them (not the shared
 * expert's slot, e == n_routed): gate / up [inter], down [d]. */
static const float *moe_bias(const struct moe_job *j, const float *b, size_t e, size_t n) {
    return e < j->n_routed && b != nullptr ? b + e * n : nullptr;
}

/* v * sigmoid(t) with the exp argument never above 0, silu_fp32_ooo's form
 * (#275). v / (1 + expf(-t)) divides by infinity once expf overflows
 * (t < -88.72), and gcc's -ffast-math on x86 vectorizes a float division
 * as rcpps and a Newton-Raphson step, r * (2 - d * r): for d = inf that is
 * 0 * inf = NaN where the division gives 0. GPT-OSS's gates go below
 * -88.72 / alpha = -52.13 (#522). */
static inline float sigmoid_mul(float v, float t) {
    const float e = expf(-fabsf(t));
    return t >= 0.0f ? v / (1.0f + e) : v * e / (1.0f + e);
}

/* g[lo, hi) = act(g + gate bias, u + up bias) over one row of the
 * intermediate (gb / ub nullptr: none). */
static void moe_act_cols(enum geist_moe_act act,
                         size_t             lo,
                         size_t             hi,
                         const float       *gb,
                         const float       *ub,
                         float             *g,
                         float             *u) {
    for (size_t i = lo; gb != nullptr && i < hi; i++)
        g[i] += gb[i];
    for (size_t i = lo; ub != nullptr && i < hi; i++)
        u[i] += ub[i];
    if (act == GEIST_MOE_ACT_SWIGLU_OAI) {
        /* llama.cpp's ggml_swiglu_oai, alpha 1.702, limit 7. */
        constexpr float alpha = GEIST_SWIGLU_OAI_ALPHA;
        constexpr float limit = GEIST_SWIGLU_OAI_LIMIT;
        for (size_t i = lo; i < hi; i++) {
            const float gc = g[i] < limit ? g[i] : limit;
            const float uc = u[i] < -limit ? -limit : u[i] > limit ? limit : u[i];
            g[i]           = sigmoid_mul(gc, alpha * gc) * (uc + 1.0f);
        }
    } else {
        for (size_t i = lo; i < hi; i++)
            g[i] = sigmoid_mul(g[i], g[i]) * u[i];
    }
}

/* silu(g) * u over rows [row, row + m), columns [lo, hi), on the backend's
 * own kernel, the one the layer plan gives the dense FFN (blk_silu_mul):
 * a host silu rounds differently (cpu_x86's is a Cephes exp in AVX2), and
 * an expert that matches a dense FFN must give its bits (#479). False if
 * the backend fails; the caller then reports the expert failed. */
static bool moe_silu_mul_be(const struct moe_job *j, size_t row, size_t m, size_t lo, size_t hi) {
    struct transformer_arch_session          *sess  = j->sess;
    const struct transformer_arch_state      *st    = sess->model;
    const struct transformer_layer_exec_plan *P     = &st->layer_plans[j->layer];
    const struct geist_backend_primitives    *prims = j->be->desc->prims;
    const struct geist_backend_fused         *fused = geist_backend_fused_tbl(j->be);
    const size_t                              inter = j->inter;
    /* One view over whole rows; a column slice row by row (moe_split's
     * are one row). */
    const size_t rows = hi - lo == inter ? m : 1;
    for (size_t r = 0; r < m; r += rows) {
        const size_t        off = ((row + r) * inter + lo) * sizeof(float);
        struct geist_tensor t_g =
                view_2d_at(sess->moe_g_buf, off, (int64_t) rows, (int64_t) (hi - lo));
        struct geist_tensor t_u =
                view_2d_at(sess->moe_u_buf, off, (int64_t) rows, (int64_t) (hi - lo));
        enum geist_status s;
        if (P->fuse_silu_mul)
            s = fused->silu_mul(j->be, &t_g, &t_u, &t_g);
        else {
            s = prims->silu(j->be, &t_g, &t_g);
            if (s == GEIST_OK)
                s = prims->mul(j->be, &t_g, &t_u, &t_g);
        }
        if (s != GEIST_OK)
            return false;
    }
    return true;
}

/* The experts' activation over rows [row, row + m), columns [lo, hi):
 * biases, then SwiGLU on the backend where it runs the dense FFN's, else
 * on the host. */
static bool moe_act(const struct moe_job *j,
                    size_t                row,
                    size_t                m,
                    size_t                lo,
                    size_t                hi,
                    const float          *gb,
                    const float          *ub) {
    struct transformer_arch_session *sess = j->sess;
    const bool on_be = j->act == GEIST_MOE_ACT_SWIGLU && sess->moe_g_buf != nullptr &&
                       sess->model->model_fusions.prim_silu;
    for (size_t r = 0; r < m; r++) {
        float *g = sess->moe_g + (row + r) * j->inter, *u = sess->moe_u + (row + r) * j->inter;
        if (on_be) {
            for (size_t i = lo; gb != nullptr && i < hi; i++)
                g[i] += gb[i];
            for (size_t i = lo; ub != nullptr && i < hi; i++)
                u[i] += ub[i];
        } else
            moe_act_cols(j->act, lo, hi, gb, ub, g, u);
    }
    return !on_be || moe_silu_mul_be(j, row, m, lo, hi);
}

static bool moe_expert_rows(const struct moe_job *j, size_t e, size_t row0, size_t m) {
    struct transformer_arch_session *sess = j->sess;
    const float                     *x    = sess->moe_xg + row0 * j->d;
    float                           *g    = sess->moe_g + row0 * j->inter;
    float                           *u    = sess->moe_u + row0 * j->inter;
    float                           *y    = sess->moe_y + row0 * j->d;
    const struct geist_weight       *wg = &j->L->moe_gate_w[e], *wu = &j->L->moe_up_w[e];
    bool                             ok = true;

    /* gate and up read the same x: one pair kernel where the backend has
     * it, on the M=1 side only for a decode step's row (moe_linear). */
    const bool m1 = m == 1 && !j->prefill;
    const bool pair =
            wg->n_in == wu->n_in &&
            (m1 ? wg->linear_pair_m1 != nullptr && wg->linear_pair_m1 == wu->linear_pair_m1
                : wg->linear_pair_mN != nullptr && wg->linear_pair_mN == wu->linear_pair_mN);
    if (pair && m1)
        wg->linear_pair_m1(x, wg, wu, j->be, g, u);
    else if (pair) {
        const size_t cap = moe_m_cap(j->be, m);
        for (size_t r = 0; r < m; r += cap)
            wg->linear_pair_mN(m - r < cap ? m - r : cap,
                               x + r * j->d,
                               wg,
                               wu,
                               j->be,
                               g + r * j->inter,
                               u + r * j->inter);
    } else {
        moe_linear(m, j->prefill, x, wg, j->be, g, &ok);
        moe_linear(m, j->prefill, x, wu, j->be, u, &ok);
    }
    if (!ok)
        return false;
    const size_t inter = j->inter;
    const float *gb    = moe_bias(j, j->L->moe_gate_b, e, inter);
    const float *ub    = moe_bias(j, j->L->moe_up_b, e, inter);
    const float *db    = moe_bias(j, j->L->moe_down_b, e, j->d);
    ok                 = moe_act(j, row0, m, 0, inter, gb, ub);
    /* prism.hadamard, experts alone: a routed expert's down is folded. */
    if (ok && e < j->n_routed)
        ok = transformer_rotate_expert_rows(sess->model, m, inter, g) == GEIST_OK;
    if (ok)
        moe_linear(m, j->prefill, g, &j->L->moe_down_w[e], j->be, y, &ok);
    for (size_t r = 0; ok && db != nullptr && r < m; r++)
        for (size_t c = 0; c < j->d; c++)
            y[r * j->d + c] += db[c];
    return ok;
}

/* Rows [r0, r1) of w as a weight of their own, for a decode step that
 * splits an expert's rows over threads. Only a weight in the file's own
 * row-major blocks qualifies: a repacked or backend-owned layout is not
 * addressable by rows (its backend may offer linear_m1_rows instead). */
static bool
weight_rows(const struct geist_weight *w, size_t r0, size_t r1, struct geist_weight *out) {
    constexpr uint16_t repacked = GEIST_W_BACKEND_OWNS | GEIST_W_AUX_BACKEND_REPACK |
                                  GEIST_W_RAW_COLD | GEIST_W_HAS_AWQ_INV;
    if (w->backend_layout != GEIST_W_LAYOUT_SOURCE || (w->flags & repacked) != 0 || w->n_out <= 0 ||
        w->raw_nbytes % (size_t) w->n_out != 0 || r0 >= r1 || r1 > (size_t) w->n_out) {
        return false;
    }
    const size_t row = w->raw_nbytes / (size_t) w->n_out;
    *out             = *w;
    out->raw         = (const uint8_t *) w->raw + r0 * row;
    out->raw_nbytes  = (r1 - r0) * row;
    out->n_out       = (int32_t) (r1 - r0);
    return true;
}

/* Whether rows [lo, hi) of w can be computed on their own: a row view
 * (weight_rows) or the backend's row-range entry at its granularity, for a
 * repacked layout (cpu_x86's Q4_Kx8, #374). */
static bool rows_ok(const struct geist_weight *w, size_t lo, size_t hi) {
    struct geist_weight probe;
    if (w->linear_m1 == nullptr)
        return false;
    if (weight_rows(w, lo, hi, &probe))
        return true;
    const size_t n = w->n_out > 0 ? (size_t) w->n_out : 0, a = w->linear_m1_rows_align;
    return w->linear_m1_rows != nullptr && a > 0 && lo < hi && hi <= n && lo % a == 0 &&
           (hi % a == 0 || hi == n);
}

/* y[0, hi - lo) = rows [lo, hi) of w x, one activation row: through a row
 * view where the layout allows, else the backend's row-range entry. Each
 * element is the dot product linear_m1 computes for that row. */
static bool moe_rows_m1(const struct geist_weight *w,
                        size_t                     lo,
                        size_t                     hi,
                        const float               *x,
                        struct geist_backend      *be,
                        float                     *y) {
    struct geist_weight v;
    bool                ok = true;
    if (weight_rows(w, lo, hi, &v))
        moe_linear(1, false, x, &v, be, y, &ok);
    else if (rows_ok(w, lo, hi))
        w->linear_m1_rows(lo, hi, x, w, be, y);
    else
        ok = false;
    return ok;
}

/* A decode step whose active experts are fewer than the threads (#243:
 * GPT-OSS runs 4 of 32 on 8 threads): instead of one thread per
 * expert, each expert's rows split into `parts` slices, one task each, in
 * two passes -- gate / up / activation over a slice of the intermediate,
 * then down over a slice of the output, which needs the whole activation.
 * Each output element is the same dot product the unsplit expert computes. */
struct moe_split {
    const struct moe_job *j;
    size_t                parts;
    int                   pass;
    _Atomic bool          failed;
};

/* The [lo, hi) slice of n for part p of parts, 32-row aligned. */
static void moe_split_range(size_t n, size_t parts, size_t p, size_t *lo, size_t *hi) {
    const size_t chunk = ((n + parts - 1) / parts + 31) / 32 * 32;
    *lo                = p * chunk < n ? p * chunk : n;
    *hi                = *lo + chunk < n ? *lo + chunk : n;
}

static void moe_split_worker(void *ctx, size_t begin, size_t end) {
    struct moe_split     *sp = ctx;
    const struct moe_job *j  = sp->j;
    for (size_t t = begin; t < end; t++) {
        const size_t e    = j->active[t / sp->parts];
        const size_t row0 = j->sess->moe_row_start[e];
        size_t       lo, hi;
        moe_split_range(sp->pass == 0 ? j->inter : j->d, sp->parts, t % sp->parts, &lo, &hi);
        if (lo >= hi)
            continue;
        struct geist_weight a, b;
        bool                ok = true;
        if (sp->pass == 0) {
            const float               *x  = j->sess->moe_xg + row0 * j->d;
            float                     *g  = j->sess->moe_g + row0 * j->inter;
            float                     *u  = j->sess->moe_u + row0 * j->inter;
            const struct geist_weight *wg = &j->L->moe_gate_w[e], *wu = &j->L->moe_up_w[e];
            if (weight_rows(wg, lo, hi, &a) && weight_rows(wu, lo, hi, &b) &&
                a.linear_pair_m1 != nullptr && a.linear_pair_m1 == b.linear_pair_m1)
                a.linear_pair_m1(x, &a, &b, j->be, g + lo, u + lo);
            else
                ok = moe_rows_m1(wg, lo, hi, x, j->be, g + lo) &&
                     moe_rows_m1(wu, lo, hi, x, j->be, u + lo);
            if (ok)
                ok = moe_act(j,
                             row0,
                             1,
                             lo,
                             hi,
                             moe_bias(j, j->L->moe_gate_b, e, j->inter),
                             moe_bias(j, j->L->moe_up_b, e, j->inter));
        } else {
            const float *g  = j->sess->moe_g + row0 * j->inter;
            float       *y  = j->sess->moe_y + row0 * j->d;
            const float *db = moe_bias(j, j->L->moe_down_b, e, j->d);
            ok              = moe_rows_m1(&j->L->moe_down_w[e], lo, hi, g, j->be, y + lo);
            for (size_t c = lo; ok && db != nullptr && c < hi; c++)
                y[c] += db[c];
        }
        if (!ok)
            atomic_store_explicit(&sp->failed, true, memory_order_relaxed);
    }
}

/* Whether j's active experts take moe_split, and into how many slices
 * each: a decode step of one sequence, rows addressable as slices. The
 * slices of all experts fill the threads evenly: threads / gcd(n_active,
 * threads) per expert, so their count is a multiple of the threads
 * (DeepSeek-V2-Lite's 6 of 16: 8 each, 48 tasks, where 16 / 6 = 2 left 4
 * threads idle, #374). None when that is one (as many experts as threads,
 * or a multiple): one per worker already fills them. */
static size_t moe_split_parts(const struct moe_job *j, size_t seq, size_t threads) {
    /* GEIST_MOE_SPLIT=0: one thread per expert as before (A/B runs). Read
     * per call (once per layer and step), so a test can flip it. */
    const char *v = getenv("GEIST_MOE_SPLIT");
    size_t      g = j->n_active, t = threads;
    while (t != 0) {
        const size_t r = g % t;
        g              = t;
        t              = r;
    }
    const size_t parts = g != 0 ? threads / g : 0; /* g = gcd(n_active, threads) */
    if (seq != 1 || j->decode_rows || j->n_active == 0 || parts < 2 ||
        (v != nullptr && v[0] == '0'))
        return 0;
    for (size_t a = 0; a < j->n_active; a++) {
        const size_t               e    = j->active[a];
        const struct geist_weight *w[3] = {
                &j->L->moe_gate_w[e], &j->L->moe_up_w[e], &j->L->moe_down_w[e]};
        /* moe_split_range's slices start at multiples of 32 and end at one
         * or at n_out, so the first slice's answer holds for all. */
        for (size_t i = 0; i < 3; i++) {
            const size_t n = w[i]->n_out > 0 ? (size_t) w[i]->n_out : 0;
            if (!rows_ok(w[i], 0, n < 32 ? n : 32))
                return 0;
        }
    }
    return parts;
}

/* Expert e over its rows: as one m-row block, or, for a batched decode's
 * rows (#245), row by row, so that a row's result does not depend on how
 * many other rows chose e. */
static bool moe_expert(const struct moe_job *j, size_t e) {
    const size_t row0 = j->sess->moe_row_start[e];
    const size_t m    = j->sess->moe_row_start[e + 1] - row0;
    if (!j->decode_rows)
        return moe_expert_rows(j, e, row0, m);
    bool ok = true;
    for (size_t r = 0; r < m && ok; r++)
        ok = moe_expert_rows(j, e, row0 + r, 1);
    return ok;
}

/* The GPU's batch, once, on the thread that called blk_moe_ffn: a backend
 * may tie its open command sequence to that thread (Metal's seq_lock). */
static void moe_gpu_task(struct moe_job *j) {
    if (j->n_hot == 0 || atomic_exchange_explicit(&j->gpu_taken, true, memory_order_relaxed))
        return;
    j->gpu_status = moe_gpu_run(j->sess, j->layer, j->n_hot, j->hot);
    if (j->gpu_status != GEIST_OK)
        atomic_store_explicit(&j->failed, true, memory_order_relaxed);
}

/* A worker: takes the next CPU expert until none is left, so experts with
 * many rows and experts with one even out across the threads. The calling
 * thread first runs the GPU's batch and waits for it while the others run
 * the CPU's experts. */
static void moe_worker(void *ctx, size_t begin, size_t end) {
    struct moe_job *j = ctx;
    (void) begin;
    (void) end;
    if (pthread_equal(pthread_self(), j->caller))
        moe_gpu_task(j);
    for (size_t a;
         (a = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < j->n_active;) {
        if (!moe_expert(j, j->active[a]))
            atomic_store_explicit(&j->failed, true, memory_order_relaxed);
    }
}

/* #374: a prefill chunk's CPU experts, largest first. One whose rows are
 * more than a thread's share of the chunk's (m * threads > rows) would be
 * the critical path on one thread: those run one after another on the
 * calling thread, each projection split over the team by the kernel's own
 * geist_par_for; the others then one per worker, largest first. Returns
 * how many lead j->active (the wide ones). Each output element is the same
 * dot product either way, so the result does not depend on the split.
 * A decode step's experts all go wide when they would keep fewer than
 * half the threads busy (below). GEIST_MOE_WIDE=0: off (A/B runs); =N: a
 * prefill chunk's experts wide from N rows on, every decode step's (tests). */
static size_t moe_order_wide(struct moe_job *j, size_t seq, size_t threads) {
    /* Read per call (once per layer and chunk), so a test can flip it. */
    const char *s = getenv("GEIST_MOE_WIDE");
    const long  v = s != nullptr && s[0] != '\0' ? strtol(s, nullptr, 10) : -1;
    if (v == 0 || threads < 2)
        return 0;
    /* A decode step that moe_split did not take (a repacked weight without
     * a row-range entry, or GEIST_MOE_SPLIT=0) with experts for fewer than half
     * the threads: one per worker leaves most of them idle (DeepSeek-V2-
     * Lite: 6 of 16 on the 9950X, decode -12 %), so each runs on the whole
     * team instead. From half on, one per worker is faster: Qwen3-30B-A3B's
     * 8 of 16 took +10 % on the team, one after another (#374 run 3445). */
    if (seq == 1)
        return v > 0 || j->n_active * 2 < threads ? j->n_active : 0;
    if (j->n_active < 2)
        return 0;
    const size_t *rs   = j->sess->moe_row_start;
    size_t        rows = 0;
    for (size_t a = 0; a < j->n_active; a++)
        rows += rs[j->active[a] + 1] - rs[j->active[a]];
    /* Insertion sort, rows descending, ties by expert id (n_active <=
     * GEIST_MOE_MAX_EXPERTS, once per layer and chunk). */
    for (size_t a = 1; a < j->n_active; a++) {
        const uint32_t e  = j->active[a];
        const size_t   me = rs[e + 1] - rs[e];
        size_t         b  = a;
        for (; b > 0; b--) {
            const uint32_t p  = j->active[b - 1];
            const size_t   mp = rs[p + 1] - rs[p];
            if (mp > me || (mp == me && p < e))
                break;
            j->active[b] = p;
        }
        j->active[b] = e;
    }
    size_t wide = 0;
    while (wide < j->n_active) {
        const size_t m = rs[j->active[wide] + 1] - rs[j->active[wide]];
        if (v > 0 ? m < (size_t) v : m * threads <= rows)
            break;
        wide++;
    }
    return wide;
}

/* #239: of the n staged candidates, keep the cap with the most rows (ties:
 * the lower expert id) and hand the others to the CPU (j->active); the
 * kept ones stay in expert order. */
static void moe_stage_pick(
        const size_t *row_start, size_t cap, size_t *n, uint32_t *staged, struct moe_job *j) {
    while (*n > cap) {
        size_t worst = 0;
        for (size_t i = 1; i < *n; i++) {
            const size_t mi = row_start[staged[i] + 1] - row_start[staged[i]];
            const size_t mw = row_start[staged[worst] + 1] - row_start[staged[worst]];
            if (mi < mw || (mi == mw && staged[i] > staged[worst]))
                worst = i;
        }
        j->active[j->n_active++] = staged[worst];
        memmove(staged + worst, staged + worst + 1, (*n - worst - 1) * sizeof *staged);
        (*n)--;
    }
}

enum moe_profile_stage : uint32_t {
    MOE_PROFILE_NORM = 0,
    MOE_PROFILE_ROUTER,
    MOE_PROFILE_ROUTE,
    MOE_PROFILE_GATHER,
    MOE_PROFILE_EXPERTS,
    MOE_PROFILE_SUM,
    MOE_PROFILE_COUNT,
};
static_assert(sizeof(enum moe_profile_stage) == sizeof(uint32_t));

TRANSFORMER_PROFILE_DEFINE(g_moe_profile,
                           "transformer moe ffn",
                           MOE_PROFILE_COUNT,
                           "norm",
                           "router",
                           "route",
                           "gather",
                           "experts",
                           "sum");

/* Close stage `stage` and start the next one at now (GEIST_PROFILE_FORWARD). */
static inline void moe_profile_mark(size_t stage, uint64_t *t0) {
    if (*t0 != 0) {
        transformer_profile_add(&g_moe_profile, stage, *t0);
        *t0 = geist_now_ns();
    }
}

enum geist_status blk_moe_ffn(struct transformer_layer_forward_ctx *ctx) {
    struct transformer_arch_state    *st    = ctx->st;
    struct transformer_arch_session  *sess  = ctx->sess;
    struct transformer_layer_weights *L     = ctx->L;
    const struct geist_backend_vtbl  *v     = ctx->v;
    const size_t                      d     = st->d_model;
    const size_t                      n_exp = st->config.moe_n_experts;
    const size_t                      n_rt  = st->config.moe_n_used;
    const size_t                      k     = moe_k(&st->config); /* selections per token */
    const size_t                      slots = moe_slots(&st->config);
    const size_t                      seq   = ctx->seq;
    const size_t                      n_sel = seq * k;
    struct geist_buffer              *x     = sess->scratch_pre_ff;

    uint64_t          t0 = transformer_profile_enabled(&g_moe_profile) ? geist_now_ns() : 0;
    enum geist_status s =
            ctx->block_only
                    ? GEIST_OK
                    : blk_norm(ctx, d, sess->scratch_h_post_attn, &L->ffn_norm, &L->ffn_norm_b, x);
    moe_profile_mark(MOE_PROFILE_NORM, &t0);
    if (s == GEIST_OK) {
        struct geist_tensor t_x = view_2d(x, ctx->SEQ, (int64_t) d);
        struct geist_tensor t_l = view_2d(sess->moe_logits, ctx->SEQ, (int64_t) n_exp);
        s                       = linear_w_or_legacy(
                ctx->be, v, x, sess->moe_logits, &L->moe_router_w, seq, &t_x, &L->moe_router, &t_l);
    }
    if (s != GEIST_OK) {
        return s;
    }
    /* #201: a decode step routes and runs its experts on the device; so do
     * the rows of a batched decode (#245). */
    if ((!ctx->block_only || sess->block_zero != nullptr) &&
        moe_gpu_device(sess, (size_t) ctx->layer_idx, seq, ctx->decode_rows)) {
        s = ctx->block_only ? moe_gpu_device_ffn(sess,
                                                 (size_t) ctx->layer_idx,
                                                 seq,
                                                 x,
                                                 sess->block_zero,
                                                 sess->moe_acc)
                            : moe_gpu_device_ffn(sess,
                                                 (size_t) ctx->layer_idx,
                                                 seq,
                                                 x,
                                                 sess->scratch_h_post_attn,
                                                 ctx->h_out_buf);
        moe_profile_mark(MOE_PROFILE_EXPERTS, &t0);
        return s;
    }
    /* On a GPU x rides along with the router's batch: one wait for both. */
    if (sess->moe_x_io != nullptr) {
        s = v->buffer_copy(sess->moe_x_io, 0, x, 0, seq * d * sizeof(float));
        if (s != GEIST_OK)
            return s;
    }
    /* #162: the device routes and starts the hot experts; the host waits
     * for the router alone (the mark) and reads what it wrote. */
    const bool                        routed = moe_gpu_routed(sess, (size_t) ctx->layer_idx, seq);
    struct geist_backend             *rbe    = routed ? st->moe_gpu->be : nullptr;
    const struct geist_backend_fused *rgf    = routed ? rbe->desc->fused : nullptr;
    uint64_t                          mark   = 0;
    if (routed) {
        mark = moe_gpu_route_launch(sess, (size_t) ctx->layer_idx, &s);
        if (s != GEIST_OK) {
            geist_backend_set_error(ctx->be,
                                    s,
                                    "moe: layer %d: routing on the GPU failed: %s",
                                    ctx->layer_idx,
                                    geist_backend_errmsg(rbe));
            return s;
        }
    }
    moe_profile_mark(MOE_PROFILE_ROUTER, &t0);

    /* Route on the host. */
    const float *lg = (const float *) (routed ? rgf->map_marked(rbe, mark, sess->moe_logits)
                                              : v->buffer_map(sess->moe_logits));
    if (lg == nullptr) {
        return GEIST_E_BACKEND;
    }
    bool                    routed_ok = true;
    const struct moe_router router    = {.gating     = st->config.moe_gating,
                                         .norm       = st->config.moe_norm_topk,
                                         .bias       = L->moe_router_b,
                                         .sel_bias   = L->moe_sel_b,
                                         .w_scale    = st->config.moe_w_scale,
                                         .n_group    = st->config.moe_n_group,
                                         .topk_group = st->config.moe_topk_group};
    for (size_t r = 0; r < seq && routed_ok; r++) {
        routed_ok = moe_route(
                n_exp, n_rt, &router, lg + r * n_exp, sess->moe_ids + r * k, sess->moe_wts + r * k);
    }
    for (size_t r = 0; r < seq && k > n_rt; r++)
        sess->moe_ids[r * k + n_rt] = (uint32_t) n_exp; /* the shared expert */
    if (routed_ok) {
        moe_trace(ctx->layer_idx, ctx->q_position, seq, n_exp, n_rt, k, lg, sess->moe_ids);
        moe_profile_count(st->moe_prof, (size_t) ctx->layer_idx, seq, k, n_rt, sess->moe_ids);
    }
    v->buffer_unmap(sess->moe_logits);
    if (!routed_ok) {
        geist_backend_set_error(ctx->be,
                                GEIST_E_BACKEND,
                                "moe: layer %d router logits are not finite",
                                ctx->layer_idx);
        return GEIST_E_BACKEND;
    }
    moe_bucket(slots, n_sel, sess->moe_ids, sess->moe_rows, sess->moe_row_start);
    /* A prefill chunk's rows per expert: what staging would take (#239). */
    if (seq > 1 && !ctx->decode_rows)
        moe_profile_count_chunk(st->moe_prof, (size_t) ctx->layer_idx, n_exp, sess->moe_row_start);
    moe_profile_mark(MOE_PROFILE_ROUTE, &t0);

    /* Gather each expert's rows into its slice of the bucketed buffer. A
     * GPU's device-local x is copied down first. */
    struct geist_buffer *xb = sess->moe_x_io != nullptr ? sess->moe_x_io : x;
    const float *xs = (const float *) (routed ? rgf->map_marked(rbe, mark, xb) : v->buffer_map(xb));
    if (xs == nullptr) {
        if (v->buffer_download(seq * d * sizeof(float), (uint8_t *) sess->moe_x_host, x) !=
            GEIST_OK)
            return GEIST_E_BACKEND;
        xs = sess->moe_x_host;
    }
    for (size_t i = 0; i < n_sel; i++) {
        memcpy(sess->moe_xg + i * d, xs + (sess->moe_rows[i] / k) * d, d * sizeof(float));
    }
    /* Llama 4 (#244): the weight scales the expert's input row; the output
     * is then summed with weight 1. */
    for (size_t i = 0; i < n_sel && st->config.moe_weight_before; i++) {
        const uint32_t sel = sess->moe_rows[i];
        if (sel % k >= n_rt)
            continue; /* a shared expert's slot */
        const float wt = sess->moe_wts[sel];
        for (size_t c = 0; c < d; c++)
            sess->moe_xg[i * d + c] *= wt;
    }
    for (size_t r = 0; r < seq * k && st->config.moe_weight_before; r++)
        if (r % k < n_rt)
            sess->moe_wts[r] = 1.0f;
    /* The shared expert's weight: sigmoid of x against its gate vector. */
    for (size_t r = 0; r < seq && k > n_rt; r++) {
        double dot = 0.0;
        for (size_t c = 0; c < d; c++)
            dot += (double) xs[r * d + c] * (double) L->moe_shexp_gate[c];
        sess->moe_wts[r * k + n_rt] = (float) (1.0 / (1.0 + exp(-dot)));
    }
    if (xs != sess->moe_x_host)
        v->buffer_unmap(xb);
    /* prism.hadamard, experts alone: the routed experts' gate and up are
     * folded, so their rows are rotated; the shared expert's, bucketed
     * last, are not, and neither was the router's input. */
    s = transformer_rotate_expert_rows(st, sess->moe_row_start[n_exp], d, sess->moe_xg);
    if (s != GEIST_OK)
        return s;
    moe_profile_mark(MOE_PROFILE_GATHER, &t0);

    /* Every active expert in one parallel region. */
    struct moe_job  job = {0};
    struct moe_job *j   = &job;
    j->L                = L;
    j->sess             = sess;
    j->be               = st->moe_cpu != nullptr ? st->moe_cpu : ctx->be; /* the CPU experts' */
    j->d                = d;
    j->inter            = ctx->inter;
    j->n_exp            = slots;
    j->n_routed         = n_exp;
    j->act              = st->config.moe_act;
    j->n_active         = 0;
    j->n_hot            = 0;
    j->layer            = (size_t) ctx->layer_idx;
    j->decode_rows      = ctx->decode_rows;
    j->prefill          = seq > 1 && !ctx->decode_rows;
    j->gpu_status       = GEIST_OK;
    size_t rows_gpu     = 0;
    /* #239: a prefill step on the model's GPU copies the cold experts with
     * the most rows there, from mg->stage_m_min rows on. */
    const bool stage = seq > 1 && !ctx->decode_rows && !routed && st->moe_gpu != nullptr &&
                       st->moe_gpu->stage_m_min > 0 && st->moe_gpu->one_wait;
    uint32_t   staged[GEIST_MOE_MAX_EXPERTS];
    size_t     n_staged = 0;
    for (size_t e = 0; e < slots; e++) {
        const size_t m = sess->moe_row_start[e + 1] - sess->moe_row_start[e];
        if (m == 0)
            continue;
        if (stage && !moe_gpu_hot(sess, j->layer, e) && moe_gpu_stageable(sess, j->layer, e, m)) {
            staged[n_staged++] = (uint32_t) e;
            continue;
        }
        /* ponytail: with the model on the CPU, hot experts at decode only.
         * A prefill step's experts have many rows each; run one by one on
         * the GPU they took longer than the CPU for all of them (run 1669:
         * 139 vs 185 tok/s). A grouped GEMM would bring prefill in. With
         * the model on the GPU (moe_cpu set) the GPU is busy anyway. */
        if ((seq == 1 || st->moe_cpu != nullptr) && moe_gpu_hot(sess, j->layer, e)) {
            j->hot[j->n_hot++] = (uint32_t) e;
            rows_gpu += m;
        } else
            j->active[j->n_active++] = (uint32_t) e;
    }
    j->n_res = j->n_hot;
    if (n_staged > 0) {
        moe_stage_pick(sess->moe_row_start, st->moe_gpu->stage_max, &n_staged, staged, j);
        if (moe_gpu_stage(sess, j->layer, n_staged, staged) == GEIST_OK) {
            for (size_t i = 0; i < n_staged; i++) {
                j->hot[j->n_hot++] = staged[i];
                rows_gpu += sess->moe_row_start[staged[i] + 1] - sess->moe_row_start[staged[i]];
            }
        } else {
            for (size_t i = 0; i < n_staged; i++)
                j->active[j->n_active++] = staged[i];
        }
    }
    if (st->moe_gpu != nullptr)
        atomic_fetch_add_explicit(&st->moe_gpu->rows_cpu, n_sel - rows_gpu, memory_order_relaxed);
    /* One wait per layer (#161): a decode step with the model on the GPU
     * starts its hot experts now and does not wait for them; the CPU runs
     * the cold ones meanwhile and the GPU adds the hot outputs onto their
     * sum. GEIST_E_UNSUPPORTED (a weight not resident): the batch below. */
    bool launched = routed; /* its hot experts run already */
    if (!routed && j->n_hot > 0 && j->n_hot <= GEIST_MOE_MAX_EXPERTS && st->moe_gpu->one_wait &&
        sess->moe_x_io != nullptr) {
        s = moe_gpu_launch(sess, j->layer, seq, j->decode_rows, j->n_res, j->n_hot, j->hot);
        if (s != GEIST_OK && s != GEIST_E_UNSUPPORTED) {
            j->gpu_status = s;
            goto gpu_fail;
        }
        launched = s == GEIST_OK;
        s        = GEIST_OK;
    }
    j->caller = pthread_self();
    atomic_store_explicit(&j->gpu_taken, launched, memory_order_relaxed);
    atomic_store_explicit(&j->next, 0, memory_order_relaxed);
    atomic_store_explicit(&j->failed, false, memory_order_relaxed);
    const size_t tasks   = (j->n_hot > 0 && !launched) + j->n_active;
    const size_t threads = geist_par_max_threads();
    const size_t parts   = j->n_hot == 0 ? moe_split_parts(j, seq, threads) : 0;
    if (parts > 0) {
        struct moe_split sp = {.j = j, .parts = parts, .pass = 0};
        atomic_init(&sp.failed, false);
        geist_par_for(j->n_active * parts, moe_split_worker, &sp);
        /* prism.hadamard, experts alone: the routed experts' activations,
         * whole rows, between the passes (moe_expert_rows' place). */
        if (transformer_rotate_expert_rows(st, sess->moe_row_start[n_exp], j->inter, sess->moe_g) !=
            GEIST_OK)
            atomic_store_explicit(&sp.failed, true, memory_order_relaxed);
        sp.pass = 1;
        geist_par_for(j->n_active * parts, moe_split_worker, &sp);
        if (atomic_load_explicit(&sp.failed, memory_order_relaxed))
            atomic_store_explicit(&j->failed, true, memory_order_relaxed);
    } else {
        /* #374: a prefill chunk without a GPU batch for the caller: the
         * wide experts on the whole team first, then the rest. */
        const size_t wide = !j->decode_rows && (j->n_hot == 0 || launched)
                                    ? moe_order_wide(j, seq, threads)
                                    : 0;
        for (size_t a = 0; a < wide; a++)
            if (!moe_expert(j, j->active[a]))
                atomic_store_explicit(&j->failed, true, memory_order_relaxed);
        atomic_store_explicit(&j->next, wide, memory_order_relaxed);
        const size_t left = tasks - wide;
        geist_par_for(left < threads ? left : threads, moe_worker, j);
    }
    moe_gpu_task(j); /* a thread library that gave the caller no range */
    moe_profile_mark(MOE_PROFILE_EXPERTS, &t0);
    if (j->gpu_status != GEIST_OK) {
    gpu_fail:
        geist_backend_set_error(ctx->be,
                                j->gpu_status,
                                "moe: layer %d: the GPU experts failed: %s",
                                ctx->layer_idx,
                                geist_backend_errmsg(st->moe_gpu->be));
        return j->gpu_status;
    }
    if (atomic_load_explicit(&j->failed, memory_order_relaxed)) {
        geist_backend_set_error(ctx->be,
                                GEIST_E_UNSUPPORTED,
                                "moe: layer %d: an expert projection has no kernel",
                                ctx->layer_idx);
        return GEIST_E_UNSUPPORTED;
    }

    if (launched) {
        /* The cold experts' weighted sum per token on the host, in expert
         * order; the GPU adds the hot outputs, weighted, onto it without
         * the host waiting for them. */
        float *cold                          = sess->moe_x_host;
        bool   is_hot[GEIST_MOE_MAX_EXPERTS] = {false};
        for (size_t h = 0; h < j->n_hot; h++)
            is_hot[j->hot[h]] = true;
        memset(cold, 0, seq * d * sizeof(float));
        for (size_t i = 0; i < n_sel; i++) {
            const uint32_t sel = sess->moe_rows[i];
            const float    wt  = sess->moe_wts[sel];
            float         *dst = cold + (sel / k) * d;
            if (is_hot[sess->moe_ids[sel]]) {
                /* #373: a hot expert's down bias, weighted, joins the
                 * host's part; the device adds its outputs without it. */
                const float *db = moe_bias(j, L->moe_down_b, sess->moe_ids[sel], d);
                for (size_t c = 0; db != nullptr && c < d; c++)
                    dst[c] += wt * db[c];
                continue;
            }
            const float *src = sess->moe_y + i * d;
            for (size_t c = 0; c < d; c++)
                dst[c] += wt * src[c];
        }
        s = routed ? moe_gpu_route_finish(sess, j->layer, cold, sess->moe_acc)
                   : moe_gpu_finish(sess,
                                    seq,
                                    j->layer,
                                    j->decode_rows,
                                    j->n_hot,
                                    j->hot,
                                    cold,
                                    sess->moe_acc);
        if (s == GEIST_OK && !ctx->block_only)
            s = blk_add(ctx, d, sess->scratch_h_post_attn, sess->moe_acc, ctx->h_out_buf);
        moe_profile_mark(MOE_PROFILE_SUM, &t0);
        return s;
    }

    /* Weighted sum, in expert order so the result does not depend on which
     * thread ran which expert. */
    float *acc = (float *) v->buffer_map(sess->moe_acc);
    if (acc == nullptr) {
        return GEIST_E_BACKEND;
    }
    memset(acc, 0, seq * d * sizeof(float));
    for (size_t i = 0; i < n_sel; i++) {
        const uint32_t sel = sess->moe_rows[i];
        const float    wt  = sess->moe_wts[sel];
        float         *dst = acc + (sel / k) * d;
        const float   *src = sess->moe_y + i * d;
        for (size_t c = 0; c < d; c++) {
            dst[c] += wt * src[c];
        }
    }
    v->buffer_unmap(sess->moe_acc);
    if (ctx->block_only)
        return GEIST_OK;
    s = blk_add(ctx, d, sess->scratch_h_post_attn, sess->moe_acc, ctx->h_out_buf);
    moe_profile_mark(MOE_PROFILE_SUM, &t0);
    return s;
}

/* ---- Session state ---------------------------------------------------- */

/* Router logits, the gathered rows of one expert and the weighted sum, plus
 * the host-side routing (blk_moe_ffn). */
enum geist_status moe_session_alloc(struct transformer_arch_session *sess) {
    const struct transformer_arch_state *st    = sess->model;
    struct geist_backend                *be    = st->backend;
    const size_t                         n_exp = st->config.moe_n_experts;
    const size_t                         n_sel = sess->m_max * moe_k(&st->config);
    /* The host reads the logits and writes the sum: on a GPU they live in
     * cached host memory the device writes and reads in place. */
    const bool        io = be->desc->caps.batched_submit;
    enum geist_status s  = io ? be->desc->vtbl->buffer_create(be,
                                                              sess->m_max * n_exp * sizeof(float),
                                                              GEIST_BUFFER_IO,
                                                              GEIST_MEMORY_AUTO,
                                                              &sess->moe_logits)
                              : transformer_scratch_alloc(
                                        be, sess->m_max * n_exp * sizeof(float), &sess->moe_logits);
    if (s == GEIST_OK)
        s = io ? be->desc->vtbl->buffer_create(be,
                                               sess->m_max * st->d_model * sizeof(float),
                                               GEIST_BUFFER_IO,
                                               GEIST_MEMORY_AUTO,
                                               &sess->moe_acc)
               : transformer_scratch_alloc(
                         be, sess->m_max * st->d_model * sizeof(float), &sess->moe_acc);
    if (s == GEIST_OK && io)
        s = be->desc->vtbl->buffer_create(be,
                                          sess->m_max * st->d_model * sizeof(float),
                                          GEIST_BUFFER_IO,
                                          GEIST_MEMORY_AUTO,
                                          &sess->moe_x_io);
    if (s != GEIST_OK)
        return s;
    const size_t inter  = moe_inter(st);
    sess->moe_ids       = heap_alloc_array_aligned(uint32_t, n_sel);
    sess->moe_wts       = heap_alloc_array_aligned(float, n_sel);
    sess->moe_rows      = heap_alloc_array_aligned(uint32_t, n_sel);
    sess->moe_row_start = heap_alloc_array_aligned(size_t, moe_slots(&st->config) + 1);
    sess->moe_xg        = heap_alloc_array_aligned(float, n_sel * st->d_model);
    sess->moe_y         = heap_alloc_array_aligned(float, n_sel * st->d_model);
    sess->moe_g         = heap_alloc_array_aligned(float, n_sel *inter);
    sess->moe_u         = heap_alloc_array_aligned(float, n_sel *inter);
    sess->moe_x_host    = heap_alloc_array_aligned(float, sess->m_max * st->d_model);
    if (sess->moe_ids == nullptr || sess->moe_wts == nullptr || sess->moe_rows == nullptr ||
        sess->moe_row_start == nullptr || sess->moe_xg == nullptr || sess->moe_y == nullptr ||
        sess->moe_g == nullptr || sess->moe_u == nullptr || sess->moe_x_host == nullptr) {
        geist_backend_set_error(be, GEIST_E_OOM, "transformer: MoE routing state alloc failed");
        return GEIST_E_OOM;
    }
    if (!io) {
        s = be->desc->vtbl->buffer_create_aliased(be,
                                                  sess->moe_g,
                                                  n_sel * inter * sizeof(float),
                                                  GEIST_BUFFER_SCRATCH,
                                                  &sess->moe_g_buf);
        if (s == GEIST_OK)
            s = be->desc->vtbl->buffer_create_aliased(be,
                                                      sess->moe_u,
                                                      n_sel * inter * sizeof(float),
                                                      GEIST_BUFFER_SCRATCH,
                                                      &sess->moe_u_buf);
        if (s != GEIST_OK)
            return s;
    }
    return moe_gpu_session_alloc(sess);
}

void moe_session_free(struct transformer_arch_session *sess) {
    moe_gpu_session_free(sess);
    transformer_buffer_release(sess->model->backend, &sess->moe_g_buf);
    transformer_buffer_release(sess->model->backend, &sess->moe_u_buf);
    void *host[] = {sess->moe_x_host,
                    sess->moe_xg,
                    sess->moe_y,
                    sess->moe_g,
                    sess->moe_u,
                    sess->moe_ids,
                    sess->moe_wts,
                    sess->moe_rows,
                    sess->moe_row_start};
    for (size_t i = 0; i < sizeof host / sizeof host[0]; i++)
        safe_free(&host[i]);
    sess->moe_xg = sess->moe_y = sess->moe_g = sess->moe_u = sess->moe_x_host = nullptr;
    sess->moe_wts                                                             = nullptr;
    sess->moe_ids = sess->moe_rows = nullptr;
    sess->moe_row_start            = nullptr;
    transformer_buffer_release(sess->model->backend, &sess->moe_logits);
    transformer_buffer_release(sess->model->backend, &sess->moe_acc);
    transformer_buffer_release(sess->model->backend, &sess->moe_x_io);
}
