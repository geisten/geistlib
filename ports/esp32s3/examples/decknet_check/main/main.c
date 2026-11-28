/*
 * ports/esp32s3/examples/decknet_check — geistlib on an ESP32-S3.
 *
 * Three checks, each printed with its verdict:
 *   1. the backend registry hands out cpu_xtensa;
 *   2. the PIE kernel for ternary weights equals a plain sum(w * x), and
 *      how long it takes per weight;
 *   3. the deck check (decknet) on the repository's synthetic network gives
 *      the values of tests/data/decknet_synth/expected.txt (case "file").
 *
 * Ends with the line "===== done =====" so a host script knows when to stop
 * reading the serial port.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include <geist.h>
#include <geist_backend.h>
#include <geist_decknet.h>

#include "src/backends/cpu_xtensa/internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

extern const uint8_t gguf_start[] asm("_binary_synth_gguf_start");
extern const uint8_t gguf_end[] asm("_binary_synth_gguf_end");
extern const uint8_t cur_start[] asm("_binary_cur_ppm_start");
extern const uint8_t ref_start[] asm("_binary_ref_ppm_start");

static int n_bad = 0;

static void verdict(bool ok, const char *what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    n_bad += ok ? 0 : 1;
}

/* A binary PPM (P6) has three header lines here; the pixels follow. */
static const uint8_t *ppm_pixels(const uint8_t *p) {
    int nl = 0;
    while (nl < 3) {
        if (*p++ == '\n') {
            nl++;
        }
    }
    return p;
}

static void check_backend(void) {
    struct geist_backend *be = nullptr;
    enum geist_status     st = geist_backend_create("auto", nullptr, nullptr, &be);
    if (st != GEIST_OK || be == nullptr) {
        printf("# backend: %s\n", geist_last_create_error());
        verdict(false, "backend \"auto\" is created");
        return;
    }
    printf("# backend: %s\n", geist_backend_name(be));
    verdict(strcmp(geist_backend_name(be), "cpu_xtensa") == 0, "\"auto\" is cpu_xtensa");
    geist_backend_destroy(be);
}

enum { TERN_N = 512, TERN_ROWS = 192 };

static void check_tern_kernel(void) {
    int8_t  *w   = heap_caps_aligned_alloc(16, TERN_N, MALLOC_CAP_INTERNAL);
    int8_t  *x   = heap_caps_aligned_alloc(16, TERN_N + 16, MALLOC_CAP_INTERNAL);
    uint8_t *row = heap_caps_aligned_alloc(16, TERN_N / 4, MALLOC_CAP_INTERNAL);
    if (w == nullptr || x == nullptr || row == nullptr) {
        verdict(false, "ternary kernel: buffers");
        return;
    }
    uint32_t r     = 0x1234567u;
    int      wrong = 0;
    int32_t  x_sum = 0;
    for (int rep = 0; rep < 200; rep++) {
        int32_t ref = 0;
        x_sum       = 0;
        memset(x, 0, TERN_N + 16);
        for (int i = 0; i < TERN_N; i++) {
            r ^= r << 13, r ^= r >> 17, r ^= r << 5;
            w[i] = rep == 0 ? 1 : rep == 1 ? -1 : (int8_t) ((int) (r % 3u) - 1);
            x[i] = rep == 0 ? 127 : rep == 1 ? -128 : (int8_t) (r >> 8);
            ref   += w[i] * x[i];
            x_sum += x[i];
        }
        cpu_xtensa_tern_pack_row(TERN_N, w, row);
        wrong += cpu_xtensa_tern_dot(TERN_N, row, x, x_sum) != ref;
    }
    verdict(wrong == 0, "PIE ternary dot equals sum(w * x) on 200 rows of 512");

    volatile int32_t sink = 0;
    int              reps = 0;
    int64_t          t0 = esp_timer_get_time(), t1;
    do {
        for (int k = 0; k < TERN_ROWS; k++) {
            sink += cpu_xtensa_tern_dot(TERN_N, row, x, x_sum);
        }
        reps++;
        t1 = esp_timer_get_time();
    } while (t1 - t0 < 500000);
    printf("# ternary kernel: %.2f ns per weight (one row of %d from internal RAM, %d passes)\n",
           (double) (t1 - t0) * 1000.0 / ((double) reps * TERN_ROWS * TERN_N),
           TERN_N,
           reps * TERN_ROWS);
    heap_caps_free(w);
    heap_caps_free(x);
    heap_caps_free(row);
}

static void check_decknet(void) {
    struct geist_decknet *d  = nullptr;
    enum geist_status     st = geist_decknet_load_from_memory(
            (size_t) (gguf_end - gguf_start), gguf_start, &d);
    if (st != GEIST_OK) {
        printf("# decknet: load failed (%d): %s\n", (int) st, geist_last_create_error());
        verdict(false, "decknet loads");
        return;
    }
    struct geist_decknet_info info;
    st = geist_decknet_info(d, &info);
    printf("# decknet: slots %s, image %u x %u, %u homographies\n",
           info.slots,
           (unsigned) info.image_width,
           (unsigned) info.image_height,
           (unsigned) info.n_homographies);

    const uint8_t *cur = ppm_pixels(cur_start), *ref = ppm_pixels(ref_start);
    const size_t   n = (size_t) info.image_width * info.image_height * 3;
    struct geist_decknet_result res;
    struct geist_decknet_slot   sl;
    st = geist_decknet_run(d, n, cur, ref, &res);
    if (st != GEIST_OK || geist_decknet_slot(d, 0, &sl) != GEIST_OK) {
        verdict(false, "decknet runs");
        return;
    }
    const float want_gain[3] = {1.11111307f, 1.16273367f, 1.07531369f};
    const float want_p[8]    = {0.155236438f, 0.113916114f, 0.793315649f, 0.60837549f,
                                0.472466141f, 0.529093206f, 0.285891056f, 0.205662802f};
    const float got_p[8]     = {sl.occ_front, sl.occ_rear, sl.wall_front, sl.rack,
                                sl.plate,     sl.deep,     sl.tube_n,     sl.tube_r};
    float       worst        = 0;
    for (int i = 0; i < 3; i++) {
        worst = fmaxf(worst, fabsf(res.gain[i] - want_gain[i]));
    }
    for (int i = 0; i < 8; i++) {
        worst = fmaxf(worst, fabsf(got_p[i] - want_p[i]));
    }
    printf("# decknet: gain %.6f %.6f %.6f, largest deviation over 11 values %.3g\n",
           (double) res.gain[0],
           (double) res.gain[1],
           (double) res.gain[2],
           (double) worst);
    verdict(worst < 1e-4f, "decknet matches expected.txt to 1e-4");

    int     reps = 0;
    int64_t t0 = esp_timer_get_time(), t1;
    do {
        st = geist_decknet_run(d, n, cur, ref, &res);
        reps++;
        t1 = esp_timer_get_time();
    } while (reps < 5 || t1 - t0 < 2000000);
    printf("# decknet: %.1f ms per deck check (%d runs)\n",
           (double) (t1 - t0) / reps / 1000.0,
           reps);
}

void app_main(void) {
    printf("\n===== geistlib %s on the ESP32-S3 =====\n", geist_version_string());
    check_backend();
    check_tern_kernel();
    check_decknet();
    printf("# smallest free heap: %u bytes, internal %u\n",
           (unsigned) esp_get_minimum_free_heap_size(),
           (unsigned) heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
    printf("# %s\n", n_bad == 0 ? "all checks passed" : "CHECKS FAILED");
    printf("===== done =====\n");
    while (true) {
        vTaskDelay(1000);
    }
}
