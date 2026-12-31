# mk/common.mk — base build rules, included after target/mode setup.
#
# Producer of:
#   $(LIB_FILE)        — lib/$(TARGET)/$(MODE)/libgeist.a
#   $(BIN_TARGETS)     — bin/$(TARGET)/$(MODE)/<every-binary>
#
# Consumes from target-$(TARGET).mk:
#   CC, CFLAGS_TARGET, LDFLAGS_TARGET, LDLIBS_TARGET
#
# Source layout under src/: base/ (foundation: heap, arena, error, hw_probe),
# then io/, formats/, backends/, archs/, engine/.

# ---- Layout --------------------------------------------------------------

# OPENMP=0 builds without OpenMP (below) into trees of their own: the
# objects do not record the flags they were built with.
OMP_SUFFIX := $(if $(filter 0,$(OPENMP)),-noomp)
BUILD_DIR := build/$(TARGET)/$(MODE)$(OMP_SUFFIX)
LIB_DIR   := lib/$(TARGET)/$(MODE)$(OMP_SUFFIX)
BIN_DIR   := bin/$(TARGET)/$(MODE)$(OMP_SUFFIX)

# ---- Mode flags ----------------------------------------------------------
# release : production
# debug   : -O0 -g for gdb stepping
# asan    : sanitizer build for refactor safety net
# tsan    : ThreadSanitizer build for the multi-session concurrency tests.
#           OpenMP is stripped (stock libomp is not TSan-instrumented and
#           floods the report with false positives at barriers); the omp
#           pragmas compile to serial loops, which is exactly right — the
#           races under test are cross-session, not intra-kernel.
#           geist_par_for (src/base/par.h) runs on its own pthread pool
#           here, so this is also the leg that checks that pool (#618).
# perf    : -O3 + symbols for perf record / sampling profilers
# fuzz    : asan + libFuzzer coverage instrumentation for `make fuzz-libfuzzer`.
#           Its own mode, not asan plus EXTRA_CFLAGS, so the objects land in
#           their own build dir: there is no flag hash, and a reused asan
#           tree would leave the fuzzer running over an uninstrumented library.

ifeq      ($(MODE),release)
    CFLAGS_MODE  := -O3 -DNDEBUG
    LDFLAGS_MODE :=
else ifeq ($(MODE),debug)
    CFLAGS_MODE  := -O0 -g3 -DDEBUG
    LDFLAGS_MODE :=
else ifeq ($(MODE),asan)
    # -Wno-pass-failed: the sanitizer instrumentation blocks the vectorization
    # that `#pragma omp (parallel for) simd` asks for, and clang reports that as
    # -Wpass-failed=transform-warning — an error under -Werror. It fires at -O1
    # with the sanitizers on, never at -O3, so only this mode is affected, and
    # "did not vectorize" is not a defect in a build that exists to find memory
    # errors. gcc has no such option and ignores the -Wno- form, so this stays
    # portable across both CI compilers.
    CFLAGS_MODE  := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wno-pass-failed
    LDFLAGS_MODE := -fsanitize=address,undefined
else ifeq ($(MODE),tsan)
    # -Wno-unused-function: OMP-only kernel helpers go unused without -fopenmp.
    # -Wno-unknown-pragmas: gcc (unlike clang) makes the now-unknown `#pragma
    # omp` an error under -Werror once -fopenmp is stripped.
    CFLAGS_MODE  := -O1 -g -fsanitize=thread -fno-omit-frame-pointer -Wno-unused-function -Wno-unknown-pragmas
    LDFLAGS_MODE := -fsanitize=thread
    # Strip OpenMP from the target flags (see mode table above).
    CFLAGS_TARGET  := $(filter-out -Xpreprocessor -fopenmp,$(CFLAGS_TARGET))
    LDFLAGS_TARGET := $(filter-out -lomp,$(LDFLAGS_TARGET))
else ifeq ($(MODE),fuzz)
    CFLAGS_MODE  := -O1 -g -fsanitize=address,undefined,fuzzer-no-link -fno-omit-frame-pointer -Wno-pass-failed
    LDFLAGS_MODE := -fsanitize=address,undefined
else ifeq ($(MODE),perf)
    CFLAGS_MODE  := -O3 -g -fno-omit-frame-pointer
    LDFLAGS_MODE :=
else ifeq ($(MODE),cov)
    # Line/branch coverage build for the CI gate (scripts/coverage_gate.py).
    # -O2, not -O0/-O1: the run includes real-model prefill/decode, which -O0
    # makes unaffordable; and with gcc on x86, -O1 + --coverage + -ffast-math
    # pushed tolerance-checked tests over their limits (INT8 attention, the
    # audio W8A8 parity) that pass at -O1 alone, at -O2 with coverage and in
    # release. The baselines are measured with these flags.
    CFLAGS_MODE  := -O2 -g --coverage -fno-omit-frame-pointer
    LDFLAGS_MODE := --coverage
    # gcc only (clang does not know these options), seen on x86:
    # - its --coverage path analysis reports an unchecked malloc() passed
    #   to a [static n] parameter as an access to a zero-size region; the
    #   release and sanitizer builds keep these as errors, this one measures;
    # - -fprofile-arcs + -freciprocal-math (from -ffast-math) put the INT8
    #   attention kernels 1e-5..7e-3 off the reference at -O1
    #   (test_x86_attention_int8_unit); the CI runs pass with it off.
    ifneq ($(findstring gcc,$(CC)),)
        CFLAGS_MODE += -Wno-error=stringop-overflow -Wno-error=stringop-overread
        # after CFLAGS_TARGET, or its -ffast-math turns it back on
        CFLAGS_MODE_LATE := -fno-reciprocal-math
    endif
else
    $(error Unknown MODE=$(MODE). Use one of: release, debug, asan, tsan, fuzz, perf, cov)
endif

# OPENMP=0: any mode without OpenMP, as iOS, a mac without libomp or MSVC
# build. geist_par_for (src/base/par.h) runs on its pthread pool (GCD on
# Apple); -fopenmp-simd keeps the `#pragma omp simd` loops vectorized as
# with OpenMP; the other omp pragmas left compile to serial loops (#618).
ifeq ($(OPENMP),0)
    CFLAGS_TARGET  := $(filter-out -Xpreprocessor -fopenmp,$(CFLAGS_TARGET)) \
                      -fopenmp-simd -Wno-unknown-pragmas -Wno-unused-function
    LDFLAGS_TARGET := $(filter-out -fopenmp -lomp,$(LDFLAGS_TARGET))
endif

# ---- Base CFLAGS ---------------------------------------------------------

# -Wswitch-enum: a new enum value fails the build at every switch over that
# enum, `default:` or not (#346). tests/test_switch_enum_py.py proves it.
# -Wimplicit-fallthrough: gcc's -Wextra has it already (at level 3, which
# also takes a /* fallthrough */ comment); clang needs it named, and then
# takes only [[fallthrough]] (#343).
# -Wmissing-prototypes: an external function is defined after a declaration
# in a header, so the definition and its callers check one prototype. Not
# -Wstrict-prototypes: in C23 `()` is a prototype and K&R definitions are
# gone, so it has nothing left to report (#343).
# -Wformat=2: a format string that is not a literal is an error, so every
# printf-like helper carries [[gnu::format(printf, ...)]] and its callers'
# arguments are checked against the format (#343).
# -Wnull-dereference: gcc reports a dereference its optimizer sees on a path
# where the pointer is null (clang only a literal null). Two sites needed a
# check the compiler could follow (#343).
# Not -Wcast-qual: its 111 sites all drop a qualifier on purpose (free of an
# owned const field, a const job handed to geist_par_for, read-only mmap
# aliased into a void * API) and found no bug (#343).
WARNINGS_BASE   := -Wall -Wextra -Wpedantic -Wswitch-enum -Wimplicit-fallthrough \
                   -Wmissing-prototypes -Wformat=2 -Wnull-dereference -Werror
WARNINGS_STRICT := $(WARNINGS_BASE) -Wshadow -Wundef

# Include paths:
#   -Iinclude   public headers (geist.h, geist_backend.h, geist_weight.h)
#   -Isrc/base  foundation layer — heap.h (project-wide allocation policy),
#               arena.h, error.h, hw_probe.h. Depends on nothing
#               internal; every other layer may include it by basename.
#   -Isrc/quant quantization contract — quant.h (block layouts, dequant row
#               codecs, quantized linear kernels) + iq_grids.h. Format-agnostic;
#               shared by formats/gguf and the CPU backends.
#   -Isrc/sampling  token sampling and repetition penalties (sampler.h),
#               below the archs so the transformer and the engine both use
#               it (#441).
#   -I.         project root — internal tests reaching across the engine/arch
#               boundary via path-relative includes
#               (e.g. `#include "src/archs/transformer/arch_state.h"`)
CFLAGS_BASE := -std=c23 $(WARNINGS_BASE) -fno-strict-aliasing \
               -Iinclude -I. \
               -Isrc/base \
               -Isrc/quant \
               -Isrc/backends/common \
               -Isrc/formats/gguf \
               -Isrc/formats/ptqtp \
               -Isrc/io \
               -Isrc/engine \
               -Isrc/sampling \
               -Isrc/archs/audio_conformer \
               -Isrc/archs/vision_siglip \
               -Ithird_party/stb

# ---- Backend selection ---------------------------------------------------
# `make BACKENDS="cpu_scalar cpu_neon"` enables both at compile time;
# runtime picks via geist_backend_create("name") or "auto".
# Default is cpu_scalar so the build works on any target as fallback.
BACKENDS ?= cpu_scalar
BACKEND_DEFINES := $(foreach b,$(BACKENDS),-DGEIST_BACKEND_$(shell echo $(b) | tr '[:lower:]' '[:upper:]')=1)

# ---- Dense fp32 GEMM provider --------------------------------------------
# Selects who implements geist_sgemm / geist_sgemv (the dense fp32 matmul used
# by the prefill path and the audio/vision encoders):
#   native     — hand-written NEON/scalar, no external lib (self-contained)
#   openblas   — cblas via OpenBLAS (Linux / Pi default)
#   accelerate — cblas via Apple Accelerate (macOS default)
# The target-*.mk files set the per-target default; `native` is the fallback.
# Orthogonal to the quantized decode kernels, which never use BLAS. Each
# provider fragment sets GEMM_CFLAGS / GEMM_LDLIBS.
GEMM_PROVIDER ?= native
include mk/gemm-$(GEMM_PROVIDER).mk  # sets GEMM_CFLAGS / GEMM_LDLIBS

CFLAGS        := $(CFLAGS_BASE) $(BACKEND_DEFINES) $(GEMM_CFLAGS) $(CFLAGS_MODE) $(CFLAGS_TARGET) $(CFLAGS_MODE_LATE) $(EXTRA_CFLAGS)
# Strict CFLAGS for the src/ tree — adds -Wshadow -Wundef on top of CFLAGS.
CFLAGS_STRICT := -std=c23 $(WARNINGS_STRICT) -fno-strict-aliasing \
                 -Iinclude -I. \
                 -Isrc/base \
                 -Isrc/quant \
                 -Isrc/backends/common \
                 -Isrc/formats/gguf \
                 -Isrc/formats/ptqtp \
                 -Isrc/io \
                 -Isrc/engine \
                 -Isrc/sampling \
                 -Isrc/archs/audio_conformer \
                 -Isrc/archs/vision_siglip \
                 -Ithird_party/stb \
                 $(BACKEND_DEFINES) $(GEMM_CFLAGS) $(CFLAGS_MODE) $(CFLAGS_TARGET) $(CFLAGS_MODE_LATE) $(EXTRA_CFLAGS)
LDFLAGS := $(LDFLAGS_MODE) $(LDFLAGS_TARGET) $(EXTRA_LDFLAGS)
LDLIBS  := $(LDLIBS_TARGET) $(GEMM_LDLIBS) $(EXTRA_LDLIBS)

# ---- Model families and encoder towers (build-time selection) -------------
# `make FAMILIES="bitnet llama"` compiles only those family units
# (src/archs/transformer/families/<name>.c) and registers only their
# general.architecture names; any other GGUF is refused at load like an
# unknown architecture. `make TOWERS=0` leaves out the Gemma 4 audio and
# vision encoder towers. The defaults build everything; the test suite
# assumes them. A change of either variable rebuilds what depends on it
# (select-config stamp below), no `make clean` needed.
#
# The set comes from src/archs/transformer/family_list.h, the one list of
# families (#345): each "X(unit, UNIT, ..." line gives a unit and its
# selection macro. A unit file without a line, or a line without its file,
# stops the build here. FAMILY_LIST is a variable so scripts/check_wiring.py
# can prove that.
FAMILY_LIST  ?= src/archs/transformer/family_list.h
FAMILY_SED   := s/^ *X(\([a-z0-9_]*\), *\([A-Z0-9_]*\),.*/\1:\2/p
FAMILY_PAIRS := $(sort $(shell sed -n '$(FAMILY_SED)' $(FAMILY_LIST)))
ALL_FAMILIES := $(sort $(foreach p,$(FAMILY_PAIRS),$(firstword $(subst :, ,$(p)))))
FAMILY_UNITS := $(sort $(basename $(notdir $(wildcard src/archs/transformer/families/*.c))))
ifneq ($(ALL_FAMILIES),$(FAMILY_UNITS))
$(error family_list.h and src/archs/transformer/families/ disagree: listed without a unit '$(filter-out $(FAMILY_UNITS),$(ALL_FAMILIES))', a unit not listed '$(filter-out $(ALL_FAMILIES),$(FAMILY_UNITS))')
endif
FAMILIES     ?= $(ALL_FAMILIES)
TOWERS       ?= 1
ifneq ($(filter-out $(ALL_FAMILIES),$(FAMILIES)),)
$(error FAMILIES: unknown family '$(filter-out $(ALL_FAMILIES),$(FAMILIES))' (known: $(ALL_FAMILIES)))
endif
ifeq ($(strip $(FAMILIES)),)
$(error FAMILIES must name at least one of: $(ALL_FAMILIES))
endif
ifneq ($(TOWERS),0)
ifneq ($(TOWERS),1)
$(error TOWERS must be 0 or 1)
endif
endif
FAMILY_SOURCES := $(patsubst %,src/archs/transformer/families/%.c,$(sort $(FAMILIES)))
FAMILY_DEFINES := $(foreach p,$(FAMILY_PAIRS),$(if $(filter $(firstword $(subst :, ,$(p))),$(FAMILIES)),-DGEIST_FAMILY_$(lastword $(subst :, ,$(p)))=1))
TOWER_SOURCES  := \
    src/archs/audio_conformer/arch.c \
    src/archs/audio_conformer/audio_encoder.c \
    src/archs/audio_conformer/encoder_weights.c \
    src/archs/audio_conformer/encoder_stream.c \
    src/archs/audio_conformer/encoder_forward.c \
    src/archs/audio_conformer/audio_kernels.c \
    src/archs/audio_conformer/audio_linear.c \
    src/archs/audio_conformer/mel_pipeline.c \
    src/archs/vision_siglip/arch.c \
    src/archs/vision_siglip/vision_encoder.c \
    src/archs/vision_siglip/vision_kernels.c \
    src/archs/vision_siglip/image_pipeline.c

# ---- Sources -------------------------------------------------------------
# Library sources: files without main().

LIB_SOURCES := \
    src/base/heap.c \
    src/base/error.c \
    src/base/hw_probe.c \
    src/base/calibration.c \
    src/base/omp_idle.c \
    src/base/par.c \
    src/base/cpu_limit.c \
    src/base/cache_dir.c \
    src/engine/allocator.c \
    src/engine/backend.c \
    src/engine/backend_registry.c \
    src/engine/arch_registry.c \
    src/engine/model.c \
    src/sampling/sampler.c \
    src/sampling/sampler_penalties.c \
    src/engine/dry_breakers.c \
    src/engine/session.c \
    src/engine/decision.c \
    src/engine/gguf_tokenizer.c \
    src/engine/version.c \
    src/archs/transformer/arch.c \
    src/archs/transformer/arch_state.c \
    src/archs/transformer/prefill_tuning.c \
    src/archs/transformer/arch_family.c \
    src/archs/transformer/exec_plan.c \
    src/archs/transformer/scratch_plan.c \
    src/archs/transformer/rotation.c \
    src/archs/transformer/moe_gpu.c \
    src/archs/transformer/moe_profile.c \
    src/archs/transformer/forward/attention.c \
    src/archs/transformer/forward/blocks.c \
    src/archs/transformer/forward/moe.c \
    src/archs/transformer/forward/kv_store.c \
    src/archs/transformer/forward/layer.c \
    src/archs/transformer/forward/layer_deltanet.c \
    src/archs/transformer/forward/layer_ple.c \
    src/archs/transformer/forward/ple_ngram.c \
    src/archs/transformer/forward/qwen4exp.c \
    src/archs/transformer/forward/linear.c \
    src/archs/transformer/forward/profile.c \
    src/archs/transformer/forward/probes.c \
    src/archs/transformer/forward/step.c \
    src/archs/transformer/forward/head.c \
    src/archs/transformer/forward/decision_rows.c \
    src/archs/transformer/forward/mtp.c \
    src/archs/transformer/forward/spec_head.c \
    src/archs/transformer/weight_load/tensor_views.c \
    src/archs/transformer/weight_load/layer_wiring.c \
    src/archs/transformer/arch_ops.c \
    src/archs/transformer/snapshot.c \
    src/formats/gguf/common.c \
    src/formats/gguf/iq4.c \
    src/formats/gguf/q8_0.c \
    src/formats/gguf/q4_0.c \
    src/formats/gguf/q4_1.c \
    src/formats/gguf/q5_0.c \
    src/formats/gguf/mxfp4.c \
    src/formats/gguf/q3_K.c \
    src/formats/gguf/q4_K.c \
    src/formats/gguf/q5_K.c \
    src/formats/gguf/q6_K.c \
    src/formats/gguf/iq2_s.c \
    src/formats/gguf/iq3_s.c \
    src/formats/gguf/tq2_0.c \
    src/formats/gguf/pq2_0.c \
    src/formats/gguf/ptq1_0.c \
    src/backends/common/geist_gemm.c \
    src/backends/common/gemma4_kernels.c \
    src/backends/common/kivi.c \
    src/backends/common/fwht.c \
    src/backends/common/hadamard.c \
    src/backends/common/linear_ref.c \
    src/backends/common/host_buffer.c \
    src/backends/common/host_ops.c \
    src/backends/common/cpu_threads.c \
    src/backends/common/thread_ws.c \
    src/formats/ptqtp/ptqtp_awq.c \
    src/io/aux_file.c \
    src/io/file_map.c \
    src/io/gguf_reader.c \
    src/io/safetensors_reader.c
LIB_SOURCES += $(FAMILY_SOURCES)
ifeq ($(TOWERS),1)
LIB_SOURCES += $(TOWER_SOURCES)
endif

# Optional decknet image network (#532, include/geist_decknet.h). Off, the
# default: none of its sources is compiled and none of its tests or fuzz
# harnesses is built, so the library and every binary are what they were
# before the arch existed. On: three objects join the archive.
DECKNET ?= 0
ifneq ($(DECKNET),0)
ifneq ($(DECKNET),1)
$(error DECKNET must be 0 or 1)
endif
endif
DECKNET_SOURCES := \
    src/engine/decknet.c \
    src/archs/decknet/load.c \
    src/archs/decknet/run.c \
    src/archs/decknet/stream.c
# The integer part of a stream's pass on a GPU (#533), where a backend that
# has one is built.
ifneq ($(filter metal,$(BACKENDS)),)
DECKNET_SOURCES += src/backends/metal/decknet.c
endif
ifneq ($(filter vulkan,$(BACKENDS)),)
DECKNET_SOURCES += src/backends/vulkan/decknet.c
endif
ifeq ($(DECKNET),1)
LIB_SOURCES += $(DECKNET_SOURCES)
endif

# src/backends/common/ above is the shared compute library (GEMM, gemma4
# kernels, KIVI) — used by every backend AND by the arch layer, so it is
# always compiled. host_buffer.c, host_ops.c, cpu_threads.c and
# thread_ws.c, the CPU backends' shared buffer ops, view checks, region hooks
# and workspace registry, are listed here once rather than in each CPU
# backend fragment. The per-backend implementation TUs are NOT listed here;
# they come from BACKEND_SOURCES below, gated by BACKENDS.

# ---- Backend sources (selected by BACKENDS) ------------------------------
# Each enabled backend contributes its implementation TUs via a per-backend
# fragment mk/backend-<name>.mk that appends to BACKEND_SOURCES. Only the
# backends named in BACKENDS are compiled — this is what lets a GPU backend
# (vulkan/cuda) ship without compiling on targets that lack its toolchain.
# The registration side (which compiled-in backends are visible at runtime)
# lives in src/engine/backend_registry.c, gated by the matching
# GEIST_BACKEND_<NAME> define from BACKEND_DEFINES above.
BACKEND_SOURCES :=
include $(foreach b,$(BACKENDS),mk/backend-$(b).mk)
LIB_SOURCES += $(BACKEND_SOURCES)

# GPU backends: `metal` (macOS) and `vulkan` (Linux discrete GPUs) — both
# load their runtime via dlopen, so enabling them adds no link-time deps.
# Build with e.g. `make BACKENDS="vulkan cpu_x86 cpu_scalar"` (and remember
# `make clean` when changing BACKENDS — the registry TU is not re-built
# automatically on a -D flag change).

# Third-party single-header libraries (stb_image, stb_image_resize2). One
# implementation TU per project — compiled with -w to silence the dozens of
# pedantic warnings inside stb.
STB_OBJ := $(BUILD_DIR)/third_party/stb/stb_impl.o

# Binary sources: files with main(). Tests/benches live in tests/, eval/profile
# demos in tools/. Each binary links against libgeist.a and mirrors its source
# path under bin/ (tests/test_foo -> bin/.../tests/test_foo; tools/eval_geist ->
# bin/.../tools/eval_geist).
TEST_SOURCES := $(wildcard tests/test_*.c tests/bench_*.c)
DEMO_SOURCES := tools/bench_decision.c tools/bench_reasoning_batch.c tools/bench_reasoning_probe.c tools/eval_geist.c tools/dump_geist_logits.c tools/dump_geist_greedy.c tools/dump_geist_tf_logits.c tools/dump_geist_embedding.c tools/dump_geist_tokens.c tools/zo_tune.c

# These tests call cblas_* directly as an independent reference to validate
# geist's own kernels. They can't link under GEMM_PROVIDER=native (no cblas to
# compare against). Drop them there; they still run under the cblas providers
# (accelerate / openblas).
CBLAS_REF_TESTS := \
    tests/test_backend_cross_ref_unit.c tests/bench_q4k_kernel.c \
    tests/bench_sgemv.c tests/test_state_decode_int.c tests/test_iq_kernel_int.c \
    tests/test_transformer_block_via_vtable_int.c tests/test_q4k_kernel_int.c \
    tests/test_prefill_q3k_int.c tests/test_q6k_prefill_int.c
ifeq ($(GEMM_PROVIDER),native)
    TEST_SOURCES := $(filter-out $(CBLAS_REF_TESTS),$(TEST_SOURCES))
endif

# These tests need cpu_neon: some call the cpu_neon kernels (linear_q4k_*,
# linear_iq*_, ...) directly, others tune tolerances or assumptions to the
# NEON W4A8 path (state_layer_fwd, multi_session). When cpu_neon is not in
# BACKENDS, drop them — otherwise they fail at link or assert on scalar
# drift. The vtable-routed tests still run without cpu_neon.
NEON_KERNEL_TESTS := \
    tests/test_q4k_kernel_int.c tests/test_q6k_prefill_int.c \
    tests/test_prefill_q3k_int.c tests/test_iq_kernel_int.c \
    tests/test_backend_vs_direct_int.c tests/bench_q4k_kernel.c \
    tests/test_i2_s_parity_unit.c tests/test_tl1_parity_unit.c \
    tests/test_state_layer_fwd_int.c \
    tests/test_multi_session_int.c tests/test_q8_0_prefill_unit.c \
    tests/test_q5_0_w5a8_unit.c
ifeq ($(filter cpu_neon,$(BACKENDS)),)
    TEST_SOURCES := $(filter-out $(NEON_KERNEL_TESTS),$(TEST_SOURCES))
endif

# Tests that exercise cpu_x86 kernel TUs directly. Linker-gated on the
# backend being compiled in.
X86_KERNEL_TESTS := tests/test_w4a8_kernel_unit.c tests/test_q4k_to_w4a8_unit.c \
                    tests/test_w4a8_gemv_unit.c \
                    tests/test_q4k_to_q4kx8_unit.c \
                    tests/test_q4kx8_gemm_unit.c \
                    tests/test_q4k_tiled_unit.c \
                    tests/test_w8a8_gemm_unit.c \
                    tests/test_q6k_gemv_unit.c \
                    tests/test_i2s_gemv_unit.c \
                    tests/test_q8w_gemv_unit.c \
                    tests/test_f32q_unit.c \
                    tests/test_cpu_xtensa_i2s_parity_unit.c
ifeq ($(filter cpu_x86,$(BACKENDS)),)
    TEST_SOURCES := $(filter-out $(X86_KERNEL_TESTS),$(TEST_SOURCES))
endif

# The cpu_xtensa tests link that backend's kernels directly; the parity test
# also links the W2A8 oracle of cpu_x86 and is in X86_KERNEL_TESTS as well.
XTENSA_KERNEL_TESTS := tests/test_backend_cpu_xtensa_unit.c tests/test_cpu_xtensa_i2s_parity_unit.c
ifeq ($(filter cpu_xtensa,$(BACKENDS)),)
    TEST_SOURCES := $(filter-out $(XTENSA_KERNEL_TESTS),$(TEST_SOURCES))
endif

# The decknet tests link geist_decknet_*, which only a DECKNET=1 library has.
ifneq ($(DECKNET),1)
    TEST_SOURCES := $(filter-out $(wildcard tests/test_decknet_*.c),$(TEST_SOURCES))
endif
# So does the stream bench (#533): it exists only in a DECKNET=1 build.
ifeq ($(DECKNET),1)
    DEMO_SOURCES += tools/bench_stream.c
endif

# Fuzz harnesses. Deliberately not tests/test_*.c: mk/run-tests.sh globs that
# prefix, and a fuzzer is not a pass/fail test. They still build like any other
# binary so `make bin` keeps them compiling.
FUZZ_SOURCES := $(wildcard tests/fuzz_*.c)
ifneq ($(DECKNET),1)
    FUZZ_SOURCES := $(filter-out tests/fuzz_decknet.c tests/fuzz_decknet_stream.c,$(FUZZ_SOURCES))
endif

BIN_SOURCES  := $(TEST_SOURCES) $(DEMO_SOURCES) $(FUZZ_SOURCES)

# The harnesses are libFuzzer entry points first; GEIST_FUZZ_STANDALONE adds the
# deterministic driver, which is what makes them linkable (and runnable) without
# -fsanitize=fuzzer, i.e. in every gcc job.
$(BUILD_DIR)/tests/fuzz_%.o: CFLAGS += -DGEIST_FUZZ_STANDALONE

# ---- Derived paths -------------------------------------------------------

LIB_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(LIB_SOURCES)) $(STB_OBJ)

# For build systems that compile the library themselves (ports/esp32s3 under
# ESP-IDF): the sources and the -D flags of this configuration, one per line.
# The per-unit defines of arch_family.o and arch_registry.o are included; a
# unit that does not read them ignores them.
.PHONY: print-lib-sources print-lib-defines print-lib-fp-strict-sources
print-lib-sources:
	@printf '%s\n' $(LIB_SOURCES)
# The units of this configuration whose floats follow a reference operation
# by operation (the two `-ffp-contract=off` rules below): a compiler that
# contracts a * b + c by default needs the flag for them.
print-lib-fp-strict-sources:
	@printf '%s\n' $(filter $(DECKNET_SOURCES) src/sampling/sampler_penalties.c,$(LIB_SOURCES))
print-lib-defines:
	@printf '%s\n' $(filter -D%,$(CFLAGS)) $(FAMILY_DEFINES) -DGEIST_TOWERS=$(TOWERS)
BIN_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(BIN_SOURCES))

LIB_FILE := $(LIB_DIR)/libgeist.a
BIN_TARGETS := $(patsubst %.c,$(BIN_DIR)/%,$(BIN_SOURCES))

DEPS := $(LIB_OBJS:.o=.d) $(BIN_OBJS:.o=.d)

# ---- Rules ---------------------------------------------------------------
# $(call config_stamp,<name>,<value>,<objects>): a content stamp
# $(BUILD_DIR)/<name> holding <value>, so a build-time selection switched
# 0 -> 1 -> 0 never mixes old objects in and needs no make clean. When
# <value> differs from the stamp, <objects>, the archive and the binaries are
# forced to rebuild: Darwin make/archive timestamps can have one-second
# resolution, so mtimes alone would miss a quick transition. No extra work
# for an unchanged value.
define config_stamp
ifneq ($(2),$$(shell cat $$(BUILD_DIR)/$(1) 2>/dev/null))
.PHONY: force-$(1)-transition
$(3) $$(LIB_FILE) $$(BIN_TARGETS): force-$(1)-transition
endif
.PHONY: force-$(1)
$$(BUILD_DIR)/$(1): force-$(1)
	@mkdir -p $$(@D)
	@if [ "$(2)" != "$$$$(cat $$@ 2>/dev/null)" ]; then printf '%s\n' '$(2)' > $$@; fi
$(3): $$(BUILD_DIR)/$(1)
endef

# FAMILIES / TOWERS: the two TUs that read the selection (the family
# registry, the arch registry).
SELECT_CONFIG := $(sort $(FAMILIES)) towers=$(TOWERS)
$(eval $(call config_stamp,select-config,$(SELECT_CONFIG),$(BUILD_DIR)/src/archs/transformer/arch_family.o $(BUILD_DIR)/src/engine/arch_registry.o))
$(BUILD_DIR)/src/archs/transformer/arch_family.o: CFLAGS_STRICT += $(FAMILY_DEFINES)
$(BUILD_DIR)/src/engine/arch_registry.o: CFLAGS_STRICT += -DGEIST_TOWERS=$(TOWERS)


# Optional decision API. Always link its symbols; disabled builds use stubs.
# DECISION_CONTEXT=1 adds snapshot-backed prefix scoring on top (#5).
DECISION ?= 0
DECISION_CONTEXT ?= 0
ifneq ($(DECISION),0)
ifneq ($(DECISION),1)
$(error DECISION must be 0 or 1)
endif
endif
ifneq ($(DECISION_CONTEXT),0)
ifneq ($(DECISION_CONTEXT),1)
$(error DECISION_CONTEXT must be 0 or 1)
endif
ifeq ($(DECISION),0)
$(error DECISION_CONTEXT=1 requires DECISION=1)
endif
endif
DECISION_CONFIG := $(DECISION) $(DECISION_CONTEXT)
# Only this translation unit depends on the flag; callers query the linked
# capability.
$(eval $(call config_stamp,decision-config,$(DECISION_CONFIG),$(BUILD_DIR)/src/engine/decision.o))
# DECKNET: the archive and the binaries follow the flag in both directions.
DECKNET_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(DECKNET_SOURCES))
$(eval $(call config_stamp,decknet-config,$(DECKNET),$(DECKNET_OBJS)))
# With DECKNET=0 none of those objects is built, so the archive carries the
# stamp: it is rewritten on the way back to 0 as well.
$(LIB_FILE): $(BUILD_DIR)/decknet-config
# The decknet loader rejects NaN and Inf and its resampler clamps them; the
# pass follows the numpy reference operation by operation (no reassociation,
# no fused multiply-add), which is what keeps it within rounding of it.
$(DECKNET_OBJS): CFLAGS_STRICT += -fno-fast-math -ffp-contract=off
$(BUILD_DIR)/tests/test_decknet_unit.o $(BUILD_DIR)/tests/test_decknet_malformed_unit.o $(BUILD_DIR)/tests/fuzz_decknet.o: CFLAGS += -fno-finite-math-only

# GCC's target-wide -ffast-math otherwise folds isfinite to true. These
# numeric API guards must observe NaN/Inf; leave the inference kernels alone.
$(BUILD_DIR)/src/engine/decision.o: CFLAGS_STRICT += -DGEIST_ENABLE_DECISION=$(DECISION) -DGEIST_ENABLE_DECISION_CONTEXT=$(DECISION_CONTEXT) -fno-finite-math-only
$(BUILD_DIR)/tools/bench_decision.o $(BUILD_DIR)/tests/test_decision_errors_unit.o: CFLAGS += -fno-finite-math-only
# NaN sentinels in C prove beta == 0 never reads it (#12).
$(BUILD_DIR)/tests/test_geist_gemm_unit.o: CFLAGS += -fno-finite-math-only
# The repetition penalties match llama.cpp's floats exactly: no reciprocal
# division, no fused multiply-add, and option checks that see NaN/Inf.
$(BUILD_DIR)/src/sampling/sampler_penalties.o: CFLAGS_STRICT += -fno-fast-math -ffp-contract=off
# INT8 attention quantizes each query row as lrintf(q / (amax / 127)). With
# -freciprocal-math gcc may turn either division into a multiply in one TU
# and not in another (seen at -O1 --coverage on x86): a value next to a .5
# boundary then rounds to a different code, and kernel and reference differ
# by ~1e-3 of the scale (#4). These TUs keep the divisions as written.
$(BUILD_DIR)/src/archs/transformer/forward/attention.o $(BUILD_DIR)/src/backends/cpu_neon/attention_int4.o $(BUILD_DIR)/src/backends/cpu_neon/attention_int8.o $(BUILD_DIR)/src/backends/cpu_x86/attention_int8.o $(BUILD_DIR)/src/backends/cpu_x86/attention_int8_avx512_vnni.o: CFLAGS_STRICT += -fno-reciprocal-math
$(BUILD_DIR)/tests/test_attention_int8_unit.o $(BUILD_DIR)/tests/test_x86_attention_int8_unit.o: CFLAGS += -fno-reciprocal-math
$(BUILD_DIR)/tests/test_sampler_penalties_unit.o: CFLAGS += -fno-finite-math-only
$(BUILD_DIR)/tests/test_session_penalties_int.o: CFLAGS += -fno-fast-math -ffp-contract=off

# -Wconversion -Wsign-conversion, per directory (#343): an implicit
# conversion that can change a value or its sign is an error in these
# directories. src/engine had one site, a real bug (#427); the others had
# none. Not in src/archs (146 sites), src/backends/{common,cpu_neon,cpu_x86}
# (65), src/formats (10), src/quant (4) and tests/ (173): every site there is
# index or geometry arithmetic on non-negative ints that only a cast would
# silence, and none was a bug (numbers in #343).
CONVERSION_DIRS := src/base src/io src/engine src/sampling src/archs/vision_siglip \
                   src/archs/decknet \
                   src/backends/cpu_scalar src/backends/metal src/backends/vulkan \
                   src/backends/cuda
$(foreach d,$(CONVERSION_DIRS),$(BUILD_DIR)/$(d)/%.o): CFLAGS_STRICT += -Wconversion -Wsign-conversion
$(BUILD_DIR)/tools/%.o: CFLAGS += -Wconversion -Wsign-conversion

# Object compilation. -MMD -MP generates .d files for header tracking.
# src/*.c uses CFLAGS_STRICT (adds -Wshadow -Wundef); tools/ and tests/ use
# the slightly more relaxed CFLAGS. Both build clean under -Wall -Wextra -Werror.
$(BUILD_DIR)/src/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

# stb single-header lib implementation TU. Compiled with -w because the
# stb headers throw many warnings under -Wall -Wextra -Wpedantic that we
# can't fix in a vendored file. Only this TU; consumers including the
# headers (without the IMPLEMENTATION macro) compile clean.
#
# -fno-sanitize=object-size for the same reason: stb_image_resize2.h:6270
# picks a scanline function-pointer table with a ternary and indexes it,
# which UBSan reads as a load past the end of the chosen array; with CI's
# halt_on_error=1 that makes the resize path untestable. Narrow on purpose:
# alignment, overflow and bounds checks stay on for stb. No-op in
# non-sanitizer modes.
$(STB_OBJ): third_party/stb/stb_impl.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_MODE) $(CFLAGS_TARGET) -Ithird_party/stb -w \
	    -fno-sanitize=object-size -MMD -MP -c $< -o $@

$(LIB_FILE): $(LIB_OBJS)
	@mkdir -p $(@D)
	@rm -f $@  # members of deselected families/towers must not linger (ar rcs only adds)
	$(AR) rcs $@ $(LIB_OBJS)

# Preprocessed-assembly rule (.S) for in-tree consumers; the engine ships no
# .S source. EXTRA_ASFLAGS passes -D to it.
EXTRA_ASFLAGS ?=
$(BUILD_DIR)/%.o: %.S
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_MODE) $(CFLAGS_TARGET) $(EXTRA_ASFLAGS) -c $< -o $@

# Binary linking — each binary links against libgeist.a.
$(BIN_DIR)/%: $(BUILD_DIR)/%.o $(LIB_FILE)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) -o $@ $< $(LIB_FILE) $(LDLIBS)

# Keep the binaries' objects. On a fresh tree there are no .d files yet, so the
# chained rule above makes the objects intermediate and make deletes them after
# linking; the next call reads the .d files, sees missing explicit targets, and
# recompiles them and relinks every binary. .NOTINTERMEDIATE needs make 4.4;
# macOS ships 3.81.
.SECONDARY: $(BIN_OBJS)

# Include generated dependency files (silent if missing).
-include $(DEPS)
