/*
 * test_ple_ngram_unit - qwen4exp's n-gram row hash against values from an
 * independent Python transcription of llama.cpp's
 * llm_graph_input_qwen4exp_ple::set_input, with the Qwen4-35B-A3B GGUF's
 * constants (ple.layer_multipliers, ple.head_offsets, ple.head_vocab_sizes).
 * Covers a full window, a missing history, an EOS predecessor that cuts the
 * older one, and the token's own EOS, which does not cut.
 */
#define GEIST_INTERNAL_ARCH_LAYER
#include "test_helpers.h"
#include "src/archs/transformer/forward/ple_ngram.h"
#include <stdio.h>

static const struct ple_ngram G = {
        .ngram          = 3,
        .heads_per_gram = 8,
        .eos            = 248044,
        .mult           = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL},
        .offset         = {0,
                           10000019,
                           20000098,
                           30000201,
                           40000322,
                           50000461,
                           60000602,
                           70000771,
                           80000960,
                           90001183,
                           100001412,
                           110001659,
                           120001912,
                           130002173,
                           140002444,
                           150002747},
        .vocab          = {10000019,
                           10000079,
                           10000103,
                           10000121,
                           10000139,
                           10000141,
                           10000169,
                           10000189,
                           10000223,
                           10000229,
                           10000247,
                           10000253,
                           10000261,
                           10000271,
                           10000303,
                           10000339},
};

struct ple_case {
    int32_t tok, prev[2];
    int32_t want[16];
};

static const struct ple_case CASES[] = {
        {9707,
         {151644, 872},
         {5195486,
          18112008,
          25723113,
          30598090,
          46901776,
          55468242,
          67249079,
          76351767,
          89346403,
          99783113,
          107314724,
          111899311,
          126292081,
          131875212,
          147098299,
          158231458}},
        {9707,
         {-1, -1},
         {3759915,
          10772454,
          21318655,
          34880915,
          41145073,
          52748765,
          67589494,
          72350923,
          87531061,
          97761344,
          107615620,
          117288475,
          127746522,
          135470464,
          146917604,
          150053842}},
        {1234,
         {248044, 872},
         {3883212,
          16057970,
          23436641,
          31661452,
          40049793,
          53214319,
          67727302,
          79764594,
          88176918,
          92732758,
          105079037,
          115420875,
          124793261,
          135124843,
          141185466,
          155932629}},
        {248045,
         {5, 248044},
         {9099422,
          11480803,
          26399629,
          33825922,
          40884038,
          50040723,
          60718268,
          75471548,
          89441606,
          93962207,
          102222825,
          119876381,
          121298804,
          137535089,
          144108711,
          155630898}},
};

int main(void) {
    int fails = 0;
    for (size_t c = 0; c < sizeof CASES / sizeof CASES[0]; c++) {
        int32_t rows[16];
        ple_ngram_rows(&G, CASES[c].tok, CASES[c].prev, rows);
        for (size_t h = 0; h < 16; h++) {
            if (rows[h] != CASES[c].want[h]) {
                fprintf(stderr,
                        "case %zu head %zu: %d, want %d\n",
                        c,
                        h,
                        rows[h],
                        CASES[c].want[h]);
                fails++;
            }
        }
    }
    if (fails) {
        fprintf(stderr, "FAIL: %d row(s)\n", fails);
        return GEIST_TEST_FAIL;
    }
    printf("PASS: qwen4exp n-gram rows match the reference\n");
    return GEIST_TEST_PASS;
}
