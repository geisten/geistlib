/*
 * src/archs/transformer/forward/ple_ngram.c - see ple_ngram.h.
 */
#define GEIST_INTERNAL_ARCH_LAYER

#include "ple_ngram.h"

void ple_ngram_rows(const struct ple_ngram *g,
                    int32_t                 tok,
                    const int32_t           prev[static g->ngram - 1],
                    int32_t                *rows) {
    const size_t n_prev = g->ngram - 1;
    int64_t      ctx[PLE_NGRAM_MAX];
    ctx[0]   = tok;
    bool cut = false;
    for (size_t s = 1; s < g->ngram; s++) {
        const int32_t t = cut ? -1 : prev[n_prev - s];
        cut             = cut || t < 0 || t == g->eos;
        ctx[s]          = cut ? g->eos : t;
    }
    for (size_t n = 2; n <= g->ngram; n++) {
        uint64_t mixed = (uint64_t) ctx[0] * g->mult[0];
        for (size_t j = 1; j < n; j++)
            mixed ^= (uint64_t) ctx[j] * g->mult[j];
        const size_t base = (n - 2) * g->heads_per_gram;
        for (size_t k = 0; k < g->heads_per_gram; k++) {
            const size_t h = base + k;
            rows[h]        = (int32_t) (mixed % g->vocab[h] + g->offset[h]);
        }
    }
}
