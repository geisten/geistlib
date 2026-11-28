/*
 * ports/esp32s3/examples/bitnet_check — a BitNet b1.58 model on an ESP32-S3.
 *
 * The model is the synthetic GGUF the project's CMakeLists.txt generates
 * (2 layers, d 256, I2_S weights, F16 embedding, noise for weights): right
 * for arithmetic and timing, meaningless as language.
 *
 *   1. the PIE kernel for an I2_S row equals a trit-by-trit sum, the int8
 *      one of the head a plain sum;
 *   2. twelve greedy steps give the logits a host run of cpu_xtensa gives
 *      (W2A8, int8 head). cpu_scalar's kernel (W2A32) is 0.013 away at the
 *      last step, the FP32 head 0.006, so this check also fails if either
 *      silently fell back;
 *   3. tokens per second, with the model read from mapped flash and from
 *      a copy in PSRAM, and where that time goes: the library's forward
 *      profile (attention / ffn / head) and the backend's own (primitives
 *      and linear kernels) over the timed steps, next to the cost of the
 *      ternary linears alone at this model's shapes. A third run keeps the
 *      KV cache in FP32, the backend's default (the first two ask for int8). The data cache
 *      prefetches lines on its own (DCache autoload), and
 *      sdkconfig.psram120 builds the same check at 120 MHz.
 *
 * Ends with the line "===== done =====".
 */
#define GEIST_INTERNAL_BACKEND_LAYER
#define GEIST_INTERNAL_ARCH_LAYER

#include <geist.h>
#include <geist_backend.h>
#include <geist_util.h>

#include "src/archs/transformer/forward/profile.h"
#include "src/backends/cpu_xtensa/internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp32s3/rom/cache.h"
#include "esp_heap_caps.h"
#include "sdkconfig.h"
#include "esp_partition.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static int n_bad = 0;

static void verdict(bool ok, const char *what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    n_bad += ok ? 0 : 1;
}

/* ---- 1. the kernel ---- */

enum { K_N = 768, K_ROWS = 256 };

static void check_kernel(void) {
    uint8_t *row  = heap_caps_aligned_alloc(16, K_N / 4, MALLOC_CAP_INTERNAL);
    int8_t  *xq   = heap_caps_aligned_alloc(16, K_N + 16, MALLOC_CAP_INTERNAL);
    int8_t  *trit = heap_caps_malloc(K_N, MALLOC_CAP_INTERNAL);
    if (row == nullptr || xq == nullptr || trit == nullptr) {
        verdict(false, "I2_S kernel: buffers");
        return;
    }
    uint32_t r     = 0x2545f491u;
    int      wrong = 0;
    for (int rep = 0; rep < 200; rep++) {
        int32_t ref = 0, sum = 0;
        memset(row, 0, K_N / 4);
        memset(xq, 0, K_N + 16);
        for (int i = 0; i < K_N; i++) {
            r ^= r << 13, r ^= r >> 17, r ^= r << 5;
            trit[i] = rep == 0 ? 1 : rep == 1 ? -1 : (int8_t) ((int) (r % 3u) - 1);
            xq[i]   = rep == 0 ? 127 : rep == 1 ? -128 : (int8_t) (r >> 8);
            /* element g*32 + bb of a 128-group: byte bb, shift 6 - 2g */
            row[(i / 128) * 32 + i % 32] |=
                    (uint8_t) ((unsigned) (trit[i] + 1) << (6 - 2 * ((i % 128) / 32)));
            ref += trit[i] * xq[i];
            sum += xq[i];
        }
        wrong += cpu_xtensa_i2s_row_dot(K_N, row, xq) - sum != ref;
    }
    verdict(wrong == 0, "PIE I2_S row dot equals the trit-by-trit sum on 200 rows of 768");

    /* the int8 head's kernel against a plain sum; trit doubles as w */
    wrong = 0;
    for (int rep = 0; rep < 200; rep++) {
        int32_t ref = 0;
        for (int i = 0; i < K_N; i++) {
            r ^= r << 13, r ^= r >> 17, r ^= r << 5;
            trit[i] = rep == 0 ? -128 : (int8_t) r;
            xq[i]   = rep == 0 ? -128 : (int8_t) (r >> 8);
            ref += trit[i] * xq[i];
        }
        int8_t *w = (int8_t *) row; /* K_N / 4 bytes: check in four pieces */
        int32_t got = 0;
        for (int p = 0; p < 4; p++) {
            memcpy(w, trit + p * (K_N / 4), K_N / 4);
            got += cpu_xtensa_q8_row_dot(K_N / 4, w, xq + p * (K_N / 4));
        }
        wrong += got != ref;
    }
    verdict(wrong == 0, "PIE int8 row dot equals sum(w * x) on 200 rows of 768");

    volatile int32_t sink = 0;
    int              reps = 0;
    int64_t          t0 = esp_timer_get_time(), t1;
    do {
        for (int k = 0; k < K_ROWS; k++) {
            sink += cpu_xtensa_i2s_row_dot(K_N, row, xq);
        }
        reps++;
        t1 = esp_timer_get_time();
    } while (t1 - t0 < 500000);
    printf("# I2_S kernel: %.2f ns per weight (one row of %d from internal RAM)\n",
           (double) (t1 - t0) * 1000.0 / ((double) reps * K_ROWS * K_N),
           K_N);
    heap_caps_free(row);
    heap_caps_free(xq);
    heap_caps_free(trit);
}

/* ---- the ternary linears alone ----
 *
 * One W2A8 linear is a row quantization plus n_out row dots. Timed here on
 * internal RAM at the shapes the model uses, so the forward profile below
 * can be split into "ternary linear" and "everything else". */

static double time_linear(size_t n_in, size_t n_out, double *quant_us) {
    uint8_t *row = heap_caps_aligned_alloc(16, n_in / 4, MALLOC_CAP_INTERNAL);
    int8_t  *xq  = heap_caps_aligned_alloc(16, n_in + 16, MALLOC_CAP_INTERNAL);
    float   *x   = heap_caps_malloc(n_in * sizeof(float), MALLOC_CAP_INTERNAL);
    if (row == nullptr || xq == nullptr || x == nullptr) {
        return -1.0;
    }
    memset(row, 0x66, n_in / 4);
    memset(xq, 0, n_in + 16);
    for (size_t i = 0; i < n_in; i++) {
        x[i] = (float) ((int) (i * 37u % 201u) - 100) / 50.0f;
    }
    volatile int32_t sink = 0;
    int32_t          sum  = 0;
    int              reps = 0;
    int64_t          tq = 0, t0 = esp_timer_get_time(), t1;
    do {
        const int64_t a = esp_timer_get_time();
        sink += (int32_t) cpu_xtensa_quantize_act_row(n_in, x, xq, &sum);
        tq += esp_timer_get_time() - a;
        for (size_t r = 0; r < n_out; r++) {
            sink += cpu_xtensa_i2s_row_dot(n_in, row, xq) - sum;
        }
        reps++;
        t1 = esp_timer_get_time();
    } while (t1 - t0 < 200000);
    heap_caps_free(row);
    heap_caps_free(xq);
    heap_caps_free(x);
    *quant_us = (double) tq / reps;
    return (double) (t1 - t0) / reps;
}

static void check_parts(void) {
    /* per layer: q, o (256 -> 256), k, v (256 -> 128), gate, up (256 -> 768),
     * down (768 -> 256); two layers */
    static const struct {
        size_t      n_in, n_out;
        int         per_layer;
        const char *what;
    } L[] = {{256, 256, 2, "attn q, o"},
             {256, 128, 2, "attn k, v"},
             {256, 768, 2, "ffn gate, up"},
             {768, 256, 1, "ffn down"}};
    double attn = 0, ffn = 0;
    for (size_t i = 0; i < sizeof L / sizeof L[0]; i++) {
        double       q  = 0;
        const double us = time_linear(L[i].n_in, L[i].n_out, &q);
        printf("# linear %3u -> %3u (%s): %.0f us, of which quantizing the row %.0f us\n",
               (unsigned) L[i].n_in,
               (unsigned) L[i].n_out,
               L[i].what,
               us,
               q);
        *(i < 2 ? &attn : &ffn) += us * L[i].per_layer * 2;
    }
    printf("# ternary linears per token, RAM, by this count: attention %.2f ms, ffn %.2f ms\n",
           attn / 1000.0,
           ffn / 1000.0);
}

/* ---- 2. and 3. the model ---- */

/* Prompt ids and the top logit of each greedy step, from
 *   GEIST_KV_INT8=1 GEIST_DUMP_BACKEND=cpu_xtensa dump_geist_greedy synth-bitnet.gguf ids.bin 12
 * on an M1 Max (2026-11-28; with GEIST_Q8_LMHEAD=0 it reproduces the
 * x86-64 run of 2026-11-27 to 1e-6). The head is the int8 copy (W8A8). The
 * file's embedding rows repeat every four tokens, so the top two logits tie;
 * the value is what is compared. */
static const geist_token_t PROMPT[] = {1, 270, 265, 300, 280};
static const float         WANT[12] = {0.372620f, 1.313450f, 1.699013f, 1.783927f,
                                       1.730859f, 1.581042f, 1.447469f, 1.341752f,
                                       1.211130f, 1.135974f, 1.072354f, 0.993175f};
/* The same run with the KV cache in FP32, the backend's default. */
static const float WANT_FP32[12] = {0.393287f, 1.299547f, 1.730493f, 1.801213f,
                                    1.703057f, 1.575957f, 1.461469f, 1.339252f,
                                    1.224120f, 1.136172f, 1.048042f, 1.002372f};
enum { N_PROMPT = 5, N_CHECK = 12, N_TIMED = 24, MAX_SEQ = 64 };

static float top_logit(struct geist_session *s) {
    size_t       n  = 0;
    const float *lg = geist_session_peek_logits(&n, s);
    if (lg == nullptr || n == 0) {
        return NAN;
    }
    float best = lg[0];
    for (size_t i = 1; i < n; i++) {
        best = fmaxf(best, lg[i]);
    }
    return best;
}

static void run_model(struct geist_backend *be,
                      const void           *data,
                      size_t                size,
                      const char           *where,
                      enum geist_kv_mode    kv) {
    const struct geist_session_opts opts = {
            .temperature = 0.0f, .max_seq_len = MAX_SEQ, .kv_mode = kv};
    const float *want = kv == GEIST_KV_FP32 ? WANT_FP32 : WANT;
    struct geist_model             *m    = nullptr;
    struct geist_session           *s    = nullptr;
    char                            what[96];

    int64_t t0 = esp_timer_get_time();
    if (geist_model_load_from_memory_with_opts(data, size, be, &opts, &m) != GEIST_OK ||
        geist_session_create(m, be, &opts, &s) != GEIST_OK) {
        printf("# %s: %s\n", where, geist_last_create_error());
        snprintf(what, sizeof what, "model loads (%s)", where);
        verdict(false, what);
        geist_model_destroy(m);
        return;
    }
    printf("# %s: arch %s, loaded in %.0f ms\n",
           where,
           geist_model_arch(m),
           (double) (esp_timer_get_time() - t0) / 1000.0);

    t0 = esp_timer_get_time();
    enum geist_status st = geist_session_prefill_tokens(s, N_PROMPT, PROMPT);
    printf("# %s: prefill of %d tokens %.1f ms\n",
           where,
           N_PROMPT,
           (double) (esp_timer_get_time() - t0) / 1000.0);

    float worst = 0;
    for (int i = 0; i < N_CHECK && st == GEIST_OK; i++) {
        const float   got = top_logit(s);
        geist_token_t t   = 0;
        worst             = fmaxf(worst, isnan(got) ? 1.0f : fabsf(got - want[i]));
        st                = geist_session_decode_step(s, &t);
    }
    printf("# %s: largest deviation of the top logit over %d steps %.3g\n",
           where,
           N_CHECK,
           (double) worst);
    snprintf(what, sizeof what, "logits match the host's W2A8 run to 1e-3 (%s)", where);
    verdict(st == GEIST_OK && worst < 1e-3f, what);

    /* The profile so far holds the prefill and the checked steps; start the
     * counters again so the report below covers the timed steps only. */
    fprintf(stderr, "# %s: profile of the prefill and %d steps (not the timed ones):\n", where, N_CHECK);
    transformer_profile_report(true);
    cpu_xtensa_profile_report(true);

    t0 = esp_timer_get_time();
    for (int i = 0; i < N_TIMED && st == GEIST_OK; i++) {
        geist_token_t t = 0;
        st              = geist_session_decode_step(s, &t);
    }
    const double ms = (double) (esp_timer_get_time() - t0) / 1000.0 / N_TIMED;
    if (st == GEIST_OK) {
        printf("# %s: %.1f ms per token, %.2f tokens/s (%d steps, positions %d to %d)\n",
               where,
               ms,
               1000.0 / ms,
               N_TIMED,
               N_PROMPT + N_CHECK,
               N_PROMPT + N_CHECK + N_TIMED - 1);
        fprintf(stderr, "# %s: profile of these %d steps (2 layer calls and 1 head call each):\n", where, N_TIMED);
        transformer_profile_report(true);
        cpu_xtensa_profile_report(true);
    } else {
        printf("# %s: decode failed: %s\n", where, geist_session_errmsg(s));
        n_bad++;
    }
    geist_session_destroy(s);
    geist_model_destroy(m);
}

/* DCache autoload: after a miss in the two regions the cache fetches the
 * following lines by itself. Off at boot. Measured on this board
 * (2026-11-28, PSRAM 80 MHz): the I2_S row dots from PSRAM went from 6.1 to
 * 5.1 ms per token, 85.9 to 94.0 tokens/s; sizes 0..2 of the register's
 * 2-bit field gave less. The ROM header says "do not call in an SDK
 * application": a port-level choice of this example, not the library's. */
static void dcache_autoload(int size, const void *a, size_t na, const void *b, size_t nb) {
    Cache_Disable_DCache_Autoload();
    const struct autoload_region_config r0 = {.region = 0, .ena = 1, .addr = (uint32_t) a, .size = na};
    const struct autoload_region_config r1 = {.region = 1, .ena = 1, .addr = (uint32_t) b, .size = nb};
    const struct autoload_config        c  = {.ena     = 1,
                                              .order   = CACHE_AUTOLOAD_POSITIVE,
                                              .trigger = CACHE_AUTOLOAD_MISS_TRIGGER,
                                              .size    = (uint8_t) size};
    const int rc0 = Cache_Config_DCache_Region_Autoload(&r0);
    const int rc1 = Cache_Config_DCache_Region_Autoload(&r1);
    Cache_Config_DCache_Autoload(&c);
    Cache_Enable_DCache_Autoload();
    printf("# DCache autoload size %d on (regions: %d %d)\n", size, rc0, rc1);
}

static void check_model(void) {
    struct geist_backend *be = nullptr;
    if (geist_backend_create("auto", nullptr, nullptr, &be) != GEIST_OK || be == nullptr) {
        verdict(false, "backend is created");
        return;
    }
    printf("# backend: %s\n", geist_backend_name(be));

    const esp_partition_t *part =
            esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    const void             *map = nullptr;
    esp_partition_mmap_handle_t handle;
    if (part == nullptr ||
        esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, &map, &handle) != ESP_OK) {
        verdict(false, "the model partition is mapped");
        geist_backend_destroy(be);
        return;
    }
    /* The reader takes the tensors' extent from the header; the partition's
     * unused tail is never read. */
    void *copy = heap_caps_aligned_alloc(64, part->size, MALLOC_CAP_SPIRAM);
    dcache_autoload(3, map, part->size, copy != nullptr ? copy : map, part->size);
    run_model(be, map, part->size, "flash", GEIST_KV_INT8);

    if (copy != nullptr) {
        memcpy(copy, map, part->size);
        run_model(be, copy, part->size, "PSRAM", GEIST_KV_INT8);
        run_model(be, copy, part->size, "PSRAM, KV in FP32", GEIST_KV_FP32);
        heap_caps_free(copy);
    } else {
        printf("# PSRAM: no room for a copy of the model, skipped\n");
    }
    esp_partition_munmap(handle);
    geist_backend_destroy(be);
}

void app_main(void) {
    printf("\n===== geistlib %s on the ESP32-S3: BitNet b1.58 =====\n", geist_version_string());
    /* CONFIG_ESPTOOLPY_FLASHFREQ stays "80m" at 120 MHz (the image header's
     * value; the timing tuning raises it at boot). */
    printf("# PSRAM clock %d MHz, flash %d MHz\n",
           CONFIG_SPIRAM_SPEED,
#if CONFIG_ESPTOOLPY_FLASHFREQ_120M
           120
#else
           80
#endif
    );
    /* The library's forward profiler, read once from the environment. Its
     * cost is two clock reads per stage, far below a millisecond per token. */
    setenv("GEIST_PROFILE_FORWARD", "1", 1);
    check_kernel();
    check_parts();
    check_model();
    printf("# smallest free heap: %u bytes, internal %u\n",
           (unsigned) esp_get_minimum_free_heap_size(),
           (unsigned) heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
    printf("# %s\n", n_bad == 0 ? "all checks passed" : "CHECKS FAILED");
    printf("===== done =====\n");
    while (true) {
        vTaskDelay(1000);
    }
}
