/*
 * src/backends/cpu_xtensa/profile.c — where this backend's time goes.
 *
 * Layer: BACKEND.
 *
 * The forward profile of the arch layer stops at "attention" and "ffn". This
 * one counts the backend's own entry points inside them: the primitives and
 * the two linear kernels. What the arch layer does itself (the int8 KV
 * cache and its attention, activation quantization, residual plumbing) is
 * the difference between the two reports. On with GEIST_PROFILE_FORWARD,
 * read once when the backend is created; off, the cost is one branch per
 * call. Sequential use only: the counters are plain.
 */
#define GEIST_INTERNAL_BACKEND_LAYER

#include "internal.h"

#include "clock.h"
#include "env.h"

#include <stdio.h>

bool cpu_xtensa_profile_on = false;

static uint64_t          g_ns[CPU_XTENSA_PROF_COUNT];
static uint64_t          g_calls[CPU_XTENSA_PROF_COUNT];
static const char *const g_names[CPU_XTENSA_PROF_COUNT] = {
        "rmsnorm",
        "add",
        "mul",
        "relu_squared",
        "rope_apply",
        "attention",
        "i2s: quantize row",
        "i2s: row dots",
        "f16 as fp32",
        "f16 as int8 (W8A8)",
};

void cpu_xtensa_profile_init(void) {
    cpu_xtensa_profile_on = geist_env_flag("GEIST_PROFILE_FORWARD", false);
}

uint64_t cpu_xtensa_profile_now(void) {
    return geist_now_ns();
}

void cpu_xtensa_profile_add(enum cpu_xtensa_prof slot, uint64_t t0) {
    g_ns[slot] += geist_now_ns() - t0;
    g_calls[slot]++;
}

void cpu_xtensa_profile_report(bool reset) {
    if (!cpu_xtensa_profile_on) {
        return;
    }
    uint64_t total = 0;
    for (size_t i = 0; i < CPU_XTENSA_PROF_COUNT; i++) {
        total += g_ns[i];
    }
    fprintf(stderr, "cpu_xtensa profile (%.2f ms in all):\n", (double) total / 1e6);
    for (size_t i = 0; i < CPU_XTENSA_PROF_COUNT; i++) {
        fprintf(stderr,
                "  %-18s %9.2f ms  (%llu calls)\n",
                g_names[i],
                (double) g_ns[i] / 1e6,
                (unsigned long long) g_calls[i]);
        if (reset) {
            g_ns[i]    = 0;
            g_calls[i] = 0;
        }
    }
}
