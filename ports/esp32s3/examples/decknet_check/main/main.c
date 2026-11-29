/*
 * ports/esp32s3/examples/decknet_check — geistlib on an ESP32-S3.
 *
 * Two checks, each printed with its verdict:
 *   1. the backend registry hands out cpu_xtensa;
 *   2. the deck check (decknet) on the repository's synthetic network gives
 *      the values of tests/data/decknet_synth/expected.txt (case "file").
 *
 * Ends with the line "===== done =====" so a host script knows when to stop
 * reading the serial port.
 */
#include <geist.h>
#include <geist_backend.h>
#include <geist_decknet.h>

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
