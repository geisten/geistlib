/*
 * src/archs/transformer/forward/ple_ngram.h - the n-gram hash that picks a
 * token's rows of qwen4exp's per-layer embedding table.
 *
 * Layer: ARCHITECTURE (internal).
 *
 * Qwen4-35B-A3B's table holds ~160 M rows of 128 values (20 B parameters,
 * the bulk of the file). Each token reads (ngram - 1) * heads_per_ngram of
 * them, picked by hashing the token and its predecessors:
 *
 *   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1])   (uint64, wrapping)
 *   row     = mixed_n % vocab[h] + offset[h]          n = 2 .. ngram
 *
 * An EOS among the predecessors, or a missing one (before the sequence
 * start), reads as EOS from there back. The token's own EOS does not cut.
 * Same as llama.cpp's llm_graph_input_qwen4exp_ple::set_input.
 */
#ifndef GEIST_INTERNAL_ARCH_TRANSFORMER_PLE_NGRAM_H
#define GEIST_INTERNAL_ARCH_TRANSFORMER_PLE_NGRAM_H

#ifndef GEIST_INTERNAL_ARCH_LAYER
#error "transformer/forward/ple_ngram.h is internal to the architecture layer."
#endif

#include <stddef.h>
#include <stdint.h>

constexpr size_t PLE_NGRAM_MAX       = 4;
constexpr size_t PLE_NGRAM_HEADS_MAX = 32;

struct ple_ngram {
    size_t   ngram;          /* 2 .. PLE_NGRAM_MAX */
    size_t   heads_per_gram; /* (ngram - 1) * heads_per_gram <= PLE_NGRAM_HEADS_MAX */
    int32_t  eos;
    uint64_t mult[PLE_NGRAM_MAX];
    uint32_t offset[PLE_NGRAM_HEADS_MAX];
    uint32_t vocab[PLE_NGRAM_HEADS_MAX]; /* each > 0 */
};

/* The (ngram - 1) * heads_per_gram rows of token tok. prev holds the
 * ngram - 1 tokens before it, oldest first; a negative id is missing. rows
 * has room for (ngram - 1) * heads_per_gram. */
void ple_ngram_rows(const struct ple_ngram *g,
                    int32_t                 tok,
                    const int32_t           prev[static g->ngram - 1],
                    int32_t                *rows);

#endif
