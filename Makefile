# geist Makefile — entry point.
#
# Usage:
#   make                       # auto-detect TARGET, MODE=release
#   make TARGET=pi5            # cross-compile (override CC if needed)
#   make MODE=asan             # sanitizer build
#   make MODE=asan TARGET=pi5  # combinations
#   make test                  # unit + integration + python suites
#   make bench                 # reproducible benchmark vs llama.cpp / bitnet.cpp
#   make DECISION=1            # optional numeric decision API
#   make FAMILIES="bitnet" TOWERS=0  # a library with only the BitNet family
#   make OPENMP=0              # without OpenMP (geist_par_for's own threads)
#   make help                  # show all options
#
# Output layout (per-target, per-mode segregated):
#   build/$(TARGET)/$(MODE)/   *.o, *.d
#   lib/$(TARGET)/$(MODE)/     libgeist.a
#   bin/$(TARGET)/$(MODE)/     tests/test_*, tests/bench_*, tools/eval_geist, ...
#   (each $(MODE)-noomp under OPENMP=0, a build without OpenMP)
#
# Adding a new target architecture:
#   1. Create mk/target-<name>.mk (set CC, CFLAGS_TARGET, LDFLAGS_TARGET, LDLIBS_TARGET)
#   2. Run: make TARGET=<name>

# Auto-detect target (mac on macOS, pi5 on ARM64 Linux, linux otherwise).
TARGET ?= $(shell mk/detect-target.sh)
MODE   ?= release

.PHONY: all lib bin shared fuzz fuzz-libfuzzer fuzz-libfuzzer-run run agent-contract-smoke runtime-contract-smoke release-check release-state-check bench-smoke fetch-bench-model clean distclean help test test-unit test-int test-e2e test-all test-py test-dequant fetch-model fetch-llama-model fetch-qwen3-model fetch-gemma3-model fetch-qwen35-model fetch-e4b-model fetch-audio-tower bench bench-synth bench-small bench-detailed bench-quality-small bench-quality-detailed bench-compare-ref bench-mmlu bench-vision bench-video bench-audio bench-mm format format-check

# Default goal. `lib` is the deliverable; `bin` builds the in-tree test and
# evaluation tools under bin/<target>/<mode>/. This repository ships no CLI.
all: lib bin

# Pull in target settings (CC, CFLAGS_TARGET, LDFLAGS_TARGET, LDLIBS_TARGET).
# Guard first: an empty or unknown TARGET otherwise dies on a missing
# `mk/target-.mk`, which tells the reader nothing about what went wrong.
ifeq ($(wildcard mk/target-$(TARGET).mk),)
  $(error unsupported TARGET '$(TARGET)' — no mk/target-$(TARGET).mk. \
    Available: $(patsubst mk/target-%.mk,%,$(wildcard mk/target-*.mk)). \
    Pick one with `make TARGET=<name>`)
endif
include mk/target-$(TARGET).mk

# Pull in common build rules (LIB_FILE, BIN_TARGETS, object/link rules).
include mk/common.mk

lib: $(LIB_FILE)

bin: $(BIN_TARGETS)

# Exercise the same output directories in both feature modes. An environment
# witness makes stale enabled/disabled objects a failure instead of a skip.
.PHONY: test-decision
# DECISION/DECISION_CONTEXT: 1/1, 1/0, 0/0 and back to 1/1, so every
# transition relinks (0/1 is rejected by mk/common.mk).
DECISION_TESTS := $(BIN_DIR)/tests/test_decision_unit $(BIN_DIR)/tests/test_decision_errors_unit \
                  $(BIN_DIR)/tests/test_decision_prefix_unit
test-decision:
	@for config in "1 1" "1 0" "0 0" "1 1"; do \
	    set -- $$config; \
	    $(MAKE) DECISION=$$1 DECISION_CONTEXT=$$2 $(DECISION_TESTS) || exit $$?; \
	    GEIST_EXPECT_DECISION=$$1 $(BIN_DIR)/tests/test_decision_unit || exit $$?; \
	    $(BIN_DIR)/tests/test_decision_errors_unit || exit $$?; \
	    GEIST_EXPECT_DECISION_CONTEXT=$$2 $(BIN_DIR)/tests/test_decision_prefix_unit || exit $$?; \
	done
	@if $(MAKE) -n DECISION=0 DECISION_CONTEXT=1 lib >/dev/null 2>&1; then \
	    echo "test-decision: DECISION=0 DECISION_CONTEXT=1 must be rejected"; exit 1; \
	fi

# decknet (#532) is built only with DECKNET=1, so the default targets neither
# compile nor test it. This builds it into the same output directories, runs
# its tests and its deterministic fuzz driver, then goes back to DECKNET=0
# and proves the way back: no decknet symbol is left in the archive.
.PHONY: test-decknet
DECKNET_TESTS := $(BIN_DIR)/tests/test_decknet_unit $(BIN_DIR)/tests/test_decknet_malformed_unit \
                 $(BIN_DIR)/tests/test_decknet_stream_unit \
                 $(BIN_DIR)/tests/fuzz_decknet $(BIN_DIR)/tests/fuzz_decknet_stream
# The stream bench (#533) is built here so that it cannot rot; it is not run.
DECKNET_BINS  := $(DECKNET_TESTS) $(BIN_DIR)/tools/bench_stream
test-decknet:
	@$(MAKE) DECKNET=1 $(DECKNET_BINS)
	@$(BIN_DIR)/tests/test_decknet_unit
	@$(BIN_DIR)/tests/test_decknet_malformed_unit
	@$(BIN_DIR)/tests/test_decknet_stream_unit
	@$(BIN_DIR)/tests/fuzz_decknet $(FUZZ_RUNS)
	@$(BIN_DIR)/tests/fuzz_decknet_stream $(FUZZ_RUNS)
	@rm -f $(DECKNET_BINS)  # mk/run-tests.sh runs whatever test binary it finds
	@$(MAKE) DECKNET=0 lib
	@if nm $(LIB_FILE) 2>/dev/null | grep -q decknet; then \
	    echo "test-decknet: a DECKNET=0 library still has decknet symbols"; exit 1; \
	fi
	@echo "test-decknet: OK (and the DECKNET=0 library has no decknet symbol)"

# Agent-runtime API contract (docs/API_CONTRACT.md). An out-of-tree agent
# runtime links these symbols across a release boundary, so a signature change
# must fail HERE, not in the consumer's build. Compiling pins the signatures,
# linking pins their existence.

# The gate a release passes before the tag: the four version sites agree, the
# API contract holds, no `STABLE since` names a version newer than this one,
# and nothing is stranded under CHANGELOG [Unreleased] or in changes/. NOT a
# per-PR check — promoting a symbol to a future version is legitimate in a PR
# and wrong only at the moment of tagging. See scripts/check-release.sh.
release-check:
	@sh scripts/check-release.sh --pre-tag

# Networked postcondition: what /releases/latest serves agrees with main and
# carries the complete asset set. CI runs this daily and after publication.
release-state-check:
	@sh scripts/check-published-release.sh

# runtime-contract-smoke: the API geist-runtime builds on (#622), enforced
# the same way.
CONTRACT_SMOKES := $(BIN_DIR)/examples/agent_contract_smoke $(BIN_DIR)/examples/runtime_contract_smoke
agent-contract-smoke runtime-contract-smoke: %-contract-smoke: $(BIN_DIR)/examples/%_contract_smoke
	@$<
$(CONTRACT_SMOKES): $(BIN_DIR)/examples/%: examples/%.c $(LIB_FILE) include/geist.h include/geist_util.h
	@mkdir -p $(@D)
	$(CC) -std=c23 -Wall -Wextra -Wpedantic -Werror -Iinclude $(LDFLAGS) -o $@ $< $(LIB_FILE) $(LDLIBS)

# The shared library FFI callers load (examples/ffi): every object of the
# archive, linked with the same libraries as the static programs (#80).
ifneq ($(filter mac%,$(TARGET)),)
SHARED_LIB := $(LIB_DIR)/libgeist.dylib
SHARED_LINK = -dynamiclib -Wl,-force_load,$(LIB_FILE)
else
SHARED_LIB := $(LIB_DIR)/libgeist.so
SHARED_LINK = -shared -Wl,--whole-archive $(LIB_FILE) -Wl,--no-whole-archive
endif
shared: $(SHARED_LIB)
$(SHARED_LIB): $(LIB_FILE)
	$(CC) $(SHARED_LINK) $(LDFLAGS) -o $@ $(LDLIBS)

# `make run ARGS='model.gguf "your prompt"'` — build the smallest useful
# program against the library and run it. The engine ships no CLI;
# examples/simple_generate.c is the STABLE-core demo.
run: lib
	@$(MAKE) -C examples TARGET=$(TARGET) MODE=$(MODE)
	@OMP_WAIT_POLICY=active examples/simple_generate $(ARGS)

# Test runner — invokes mk/run-tests.sh against the test bin directory.
# FILTER is an optional substring that narrows each suite to the binaries
# whose name contains it (test-unit/-int/-e2e, bench-smoke): `make test
# FILTER=q3k` runs only the unit and int tests with "q3k" in their name.
# test-py ignores it.
TEST_BIN_DIR := $(BIN_DIR)/tests
# Run artifacts live OUTSIDE the repo so the working tree stays clean; override
# with `make bench-small BENCH_OUT_DIR=...` to put them elsewhere.
BENCH_OUT_DIR ?= $(HOME)/bench-geistlib/quality_perf
# Overrides for the bench-* quality/perf suites; passed through via BENCH_PY
# below.
BENCH_GGUF ?=
BENCH_THREADS ?=
BENCH_REF_GGUF ?=
BENCH_REF_BIN ?=

# ---- Reference test model -------------------------------------------------
# The _int / _e2e / bench suites load a real GGUF via GEIST_GGUF_PATH and skip
# cleanly when it is absent (see tests/test_helpers.h). `make fetch-model`
# downloads it once into MODEL_DIR; the suites below auto-point
# GEIST_GGUF_PATH at it when present (unless the caller already set it).
#
# Source: unsloth's Gemma 4 E2B-it GGUF (Q4_K_M, ~3.1 GB). Overridable —
# point MODEL_URL elsewhere, or pass HF_TOKEN=... for a gated mirror.
MODEL_DIR     ?= gguf_artifacts
MODEL_FILE    ?= gemma4-e2b-Q4_K_M.gguf
MODEL_PATH    := $(MODEL_DIR)/$(MODEL_FILE)
MODEL_HF_REPO ?= unsloth/gemma-4-E2B-it-GGUF
MODEL_HF_FILE ?= gemma-4-E2B-it-Q4_K_M.gguf
# A revision, not `main`: this fixture decides what seven test targets assert, so it may not
# change under us. Upstream LFS oid at that revision, verified 2026-09-19 (3106738272 bytes).
MODEL_HF_REV  ?= 0314792d7f1f7e229411f620751375812bb9faf2
MODEL_URL     ?= https://huggingface.co/$(MODEL_HF_REPO)/resolve/$(MODEL_HF_REV)/$(MODEL_HF_FILE)
MODEL_SHA256  := 740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8

# `make test` / test-int / test-e2e auto-fetch the model when it is missing,
# then point GEIST_GGUF_PATH at it so the model-gated suites actually run
# instead of skipping. Set AUTO_FETCH_MODEL=0 to keep the network out of
# `make test` (suites then skip cleanly when the model is absent — handy for
# CI / offline). A caller-provided GEIST_GGUF_PATH always wins and suppresses
# the download. MODEL_PREREQ is the on-demand download dependency; it is the
# real file target ($(MODEL_PATH)), so it no-ops when the model already exists.
AUTO_FETCH_MODEL ?= 1
ifeq ($(strip $(GEIST_GGUF_PATH)),)
  ifeq ($(AUTO_FETCH_MODEL),1)
    MODEL_PREREQ := $(MODEL_PATH)
  endif
endif

# Shell prelude for GGUF-consuming recipes, evaluated at recipe time (after any
# on-demand download): prefer a caller-set GEIST_GGUF_PATH, else use the
# reference model if present. Absolute path so it resolves regardless of cwd.
GGUF_ENV = if [ -z "$$GEIST_GGUF_PATH" ] && [ -f "$(MODEL_PATH)" ]; then \
               export GEIST_GGUF_PATH="$(abspath $(MODEL_PATH))"; \
           fi;

# `make test` chains unit + int + py — daily-iteration default. The model is
# listed FIRST so the on-demand download (if any) happens up front, before the
# unit tests run, rather than mid-run between unit and int suites.
test: $(MODEL_PREREQ) check-headers test-unit test-int test-py

# Every public header must compile on its own, as C23 and as C++17. geist is a
# C library; its consumers are not all C programs, and `extern "C"` is only
# half of what that takes — `T arr[static n]` is not C++ grammar, which is why
# include/ writes it GEIST_AT_LEAST(n) (AGENT.md §1). One translation unit per
# header, so a missing include inside one cannot hide behind another's.
# geist-memory runs the same check on its two headers; keep the two in step.
PUBLIC_HEADERS := $(wildcard include/*.h)
CXX ?= g++

.PHONY: check-headers
check-headers:
	@mkdir -p $(BUILD_DIR)/headers
	@for h in $(PUBLIC_HEADERS); do \
		b=$$(basename $$h); \
		printf '#include <%s>\nint main(void) { return 0; }\n' "$$b" \
			| $(CC) -std=c23 $(WARNINGS_BASE) -Iinclude -x c - \
			  -o $(BUILD_DIR)/headers/$$b.c || exit 1; \
		printf '#include <%s>\nint main() { return 0; }\n' "$$b" \
			| $(CXX) -std=c++17 -Wall -Wextra -pedantic-errors -Iinclude -x c++ - \
			  -o $(BUILD_DIR)/headers/$$b.cxx || exit 1; \
	done
	@echo "check-headers: $(words $(PUBLIC_HEADERS)) public headers compile as C23 and as C++17"

# ---- Fuzzing ------------------------------------------------------------
#
# Two targets on purpose, the split geist-memory already uses:
#
#   make fuzz            deterministic PRNG driver, builds with whatever CC the
#                        job has. Runs in every Linux gcc job, so the harnesses
#                        cannot rot unnoticed, and a failure reproduces from a
#                        fixed seed.
#   make fuzz-libfuzzer  coverage-guided, needs clang. This is the one that
#                        finds new shapes; the gate keeps it short and a
#                        maintainer raises FUZZ_SECONDS to hunt.
#
# Targets are ordered by attack surface: GGUF first (a whole file an attacker
# writes, read through mmap, metadata explicitly untrusted — gguf_reader.c:153),
# then the tokenizer (vocab, scores and merges out of that same file, then an
# encoder over caller text). Neither needs a model or the network: the input IS
# the format.
FUZZ_RUNS    ?= 3000
FUZZ_SECONDS ?= 30
FUZZ_CC      ?= clang
FUZZ_TARGETS := gguf tokenizer
# The decknet loader and forward pass (#532) and the frame geometry of its
# stream (#533), where the arch is built.
ifeq ($(DECKNET),1)
FUZZ_TARGETS += decknet decknet_stream
endif
FUZZ_BINS    := $(addprefix $(TEST_BIN_DIR)/fuzz_,$(FUZZ_TARGETS))

fuzz: $(FUZZ_BINS)
	@for t in $(FUZZ_TARGETS); do \
		echo "== fuzz_$$t ($(FUZZ_RUNS) runs)"; \
		$(TEST_BIN_DIR)/fuzz_$$t $(FUZZ_RUNS) || exit 1; \
	done

# Instrumenting the harness alone would fuzz blind: the branches worth reaching
# are in gguf_reader.c and gguf_tokenizer.c, so the whole library is rebuilt
# with coverage under MODE=fuzz (asan + -fsanitize=fuzzer-no-link, see the mode
# table in mk/common.mk). The re-entry through $(MAKE) is what makes
# $(LIB_FILE) and $(TEST_BIN_DIR) expand to that mode's paths.
fuzz-libfuzzer:
	$(MAKE) MODE=fuzz CC=$(FUZZ_CC) fuzz-libfuzzer-run

# -fsanitize=fuzzer supplies main, so GEIST_FUZZ_STANDALONE must stay off for
# this TU. The corpus seed comes from the harness itself — the format knowledge
# lives next to the parser it feeds, not in a checked-in blob.
# $(LDFLAGS) as every other binary links with: fuzz_decknet_stream pulls in
# par.o, which needs the target's OpenMP runtime (-lomp on macOS).
fuzz-libfuzzer-run: $(LIB_FILE) $(FUZZ_BINS)
	@mkdir -p $(BUILD_DIR)/fuzz
	@for t in $(FUZZ_TARGETS); do \
		mkdir -p $(BUILD_DIR)/fuzz/corpus-$$t; \
		$(TEST_BIN_DIR)/fuzz_$$t --seed > $(BUILD_DIR)/fuzz/corpus-$$t/seed; \
		$(CC) $(CFLAGS) $(LDFLAGS) -fsanitize=fuzzer tests/fuzz_$$t.c $(LIB_FILE) $(LDLIBS) \
		    -o $(BUILD_DIR)/fuzz/fuzz-$$t || exit 1; \
		echo "== fuzz_$$t (libFuzzer, $(FUZZ_SECONDS)s)"; \
		$(BUILD_DIR)/fuzz/fuzz-$$t $(BUILD_DIR)/fuzz/corpus-$$t \
		    -max_total_time=$(FUZZ_SECONDS) -max_len=65536 -rss_limit_mb=2048 || exit 1; \
	done

test-unit: bin
	@$(GGUF_ENV) mk/run-tests.sh $(TEST_BIN_DIR) "_unit" "$(FILTER)"

test-int: bin $(MODEL_PREREQ)
	@$(GGUF_ENV) mk/run-tests.sh $(TEST_BIN_DIR) "_int" "$(FILTER)"

test-e2e: bin $(MODEL_PREREQ)
	@$(GGUF_ENV) mk/run-tests.sh $(TEST_BIN_DIR) "_e2e" "$(FILTER)"

# Python-side tests (tooling: benchmark, decision eval, converters, CI gates).
# Hermetic: no GGUF, no network. Exit non-zero on any failure.
test-py:
	@status=0; \
	for f in $(wildcard tests/test_*.py); do \
		echo "=== $$f ==="; \
		python3 "$$f" || status=$$?; \
	done; \
	if [ $$status -ne 0 ]; then echo "test-py: FAIL"; exit $$status; fi; \
	echo "test-py: PASS"

# $(call skip_on_77,<command>): run it; its exit 77 (SKIPPED, tests/README.md)
# reports "<target>: SKIPPED" and succeeds.
skip_on_77 = $(1); rc=$$?; if [ $$rc -eq 77 ]; then echo "$@: SKIPPED"; exit 0; fi; exit $$rc

# The BitNet embedding chain end to end on a synthetic model: converter ->
# GGUF -> loader -> per-projection norms -> pooling -> peek_embedding. Kept out
# of test-py (which is hermetic by contract) because it runs a built binary,
# and out of test-int because it needs no reference GGUF — it builds its own.
# Skips (77) when numpy or the tool is missing, so it is safe to run anywhere.
test-embedding: bin
	@$(call skip_on_77,python3 tests/scripts/embedding_e2e_smoke.py $(BIN_DIR)/tools/dump_geist_embedding)

# Dequant parity against gguf-py, the canonical reference implementation.
# Kept out of test-py, which is hermetic by contract — this one needs a real
# GGUF. Skips (77) when the model or the `gguf` package is missing, so it is
# safe to run anywhere; pass GGUF files as arguments to check specific ones.
test-dequant: bin
	@$(call skip_on_77,python3 tests/scripts/validate_gguf_dequant.py $(DEQUANT_MODELS))

# `make test-all` adds e2e but excludes benches. Model first (see `test`).
test-all: $(MODEL_PREREQ) test-unit test-int test-py test-e2e

# Download the reference GGUF (~3.1 GB) once into MODEL_DIR. Idempotent: the
# file rule no-ops when the model already exists. Override source via
# MODEL_URL; pass HF_TOKEN=... for gated mirrors.
fetch-model: $(MODEL_PATH)
	$(call verify_sha256,$(MODEL_PATH),$(MODEL_SHA256))
	@echo "Reference model ready (SHA-256 verified): $(MODEL_PATH)"

# Shared download recipe for the model-file rules below: curl into $@.part and
# rename on success, so an interrupted transfer never leaves a truncated file
# at the final path (-C - resumes the .part next run). Honors HF_TOKEN for
# gated mirrors. $(1) = human-readable size, $(2) = URL.
define fetch_gguf
	@command -v curl >/dev/null 2>&1 || { echo "$@: curl not found in PATH" >&2; exit 1; }
	@mkdir -p $(@D)
	@echo "Downloading $(@F) ($(1)) from:"
	@echo "  $(2)"
	@curl -fL --retry 3 --retry-delay 2 -C - \
	  $(if $(HF_TOKEN),-H "Authorization: Bearer $(HF_TOKEN)",) \
	  -o "$@.part" "$(2)"
	@mv "$@.part" "$@"
endef

# SHA-256 pin check for the fetch-* targets: prints both hashes on mismatch so
# a truncated download, a corrupted CI cache and a silently changed upstream
# all fail loudly BEFORE a test runs. Changing a model means changing its pin,
# which also rotates any CI cache key derived from it. $(1) = file, $(2) = pin.
# The URLs name a Hugging Face commit, never `main`: a branch moves, and the
# pin would only report that after the download. Re-pin URL and hash together.
define verify_sha256
	@hash=$$( (command -v sha256sum >/dev/null && sha256sum "$(1)" || shasum -a 256 "$(1)") | cut -d' ' -f1 ); \
	if [ "$$hash" != "$(2)" ]; then \
	  echo "$@: SHA-256 mismatch for $(1)" >&2; \
	  echo "  expected $(2)" >&2; \
	  echo "  actual   $$hash" >&2; \
	  echo "  (truncated/corrupt download or cache -> delete the file and re-run;" >&2; \
	  echo "   persists -> upstream content changed, re-pin deliberately)" >&2; \
	  exit 1; \
	fi
endef

# One SHA-pinned GGUF fixture: the download rule for $($(1)_MODEL_PATH) and the
# $(2) target that verifies the pin. $(1) = variable prefix (LLAMA for
# LLAMA_MODEL_PATH/_URL/_SHA256), $(3) = human-readable size, $(4) = label.
define gguf_fixture
$$($(1)_MODEL_PATH):
	$$(call fetch_gguf,$(3),$$($(1)_MODEL_URL))

$(2): $$($(1)_MODEL_PATH)
	$$(call verify_sha256,$$($(1)_MODEL_PATH),$$($(1)_MODEL_SHA256))
	@echo "$(4) ready (SHA-256 verified): $$($(1)_MODEL_PATH)"
endef

# Verified here, not only in fetch-model: AUTO_FETCH_MODEL=1 makes `make test` depend on this
# file directly, so the pin has to hold on that path as well.
$(MODEL_PATH):
	$(call fetch_gguf,~3.1 GB,$(MODEL_URL))
	$(call verify_sha256,$@,$(MODEL_SHA256))

# Benches are timing tools, not tests — separate target. Each bench prints
# its own metrics; runner just reports run/skip/fail status.
bench-smoke: bin
	@$(GGUF_ENV) GEIST_INCLUDE_BENCH=1 mk/run-tests.sh $(TEST_BIN_DIR) "bench_" "$(FILTER)"

# ---- make bench: the reproducible benchmark ------------------------------
# One command, one report, meant to be run by someone who does not trust the
# numbers yet. Protocol frozen in tools/bench_reproduce.py; every row in
# benchmark/reference_runs.json came from it.
#
# Its own model, deliberately: MODEL_* above is the *test fixture* (Gemma,
# 3.1 GB, wired into seven test targets). The reproducer takes the smallest
# model that carries a published claim instead of making a curious visitor
# wait for three gigabytes.
BENCH_MODEL_DIR  ?= gguf_artifacts
BENCH_MODEL_FILE ?= bitnet-2b4t-i2_s.gguf
BENCH_MODEL_PATH := $(BENCH_MODEL_DIR)/$(BENCH_MODEL_FILE)
BENCH_MODEL_URL  ?= https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/a1f2f1c765812aa8af3f6eda4a313707064bba15/ggml-model-i2_s.gguf
# Upstream LFS oid at that revision, verified 2026-09-15.
BENCH_MODEL_SHA256 := 4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162

$(eval $(call gguf_fixture,BENCH,fetch-bench-model,~1.1 GB,Benchmark model))

# Gemma 4 E4B variant (4.6 GB) — the second gemma4 geometry (42 layers,
# d_model 2560, 5+1 sliding pattern). Exists so the metadata-driven family
# populator (#258) has an executing check; fetched on demand, not by the
# default test flow.
E4B_MODEL_DIR  ?= gguf_artifacts
E4B_MODEL_FILE ?= gemma4-e4b-Q4_K_M.gguf
E4B_MODEL_PATH := $(E4B_MODEL_DIR)/$(E4B_MODEL_FILE)
E4B_MODEL_URL  ?= https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q4_K_M.gguf
# Upstream LFS oid at that revision, verified 2026-09-19 (4977171584 bytes).
E4B_MODEL_SHA256 := 85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87

$(eval $(call gguf_fixture,E4B,fetch-e4b-model,~4.6 GB,E4B model))

# Llama-family reference model. Small on purpose (369 MB): it exists to prove
# the engine reads a SECOND architecture family and tokenizer mode, not to
# measure anything, so test_llama_{load,e2e}_int stop skipping. Not part of
# AUTO_FETCH_MODEL -- a local `make test` should not grow by another download
# on top of the 3.1 GB reference; CI fetches it explicitly.
LLAMA_MODEL_DIR  ?= gguf_artifacts
LLAMA_MODEL_FILE ?= smollm2-360m-instruct-q8_0.gguf
LLAMA_MODEL_PATH := $(LLAMA_MODEL_DIR)/$(LLAMA_MODEL_FILE)
LLAMA_MODEL_URL  ?= https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f/smollm2-360m-instruct-q8_0.gguf
# Pinned content hash (= the upstream LFS oid, Apache-2.0 model); checked by
# verify_sha256 on every fetch-llama-model run.
LLAMA_MODEL_SHA256 := 48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201

$(eval $(call gguf_fixture,LLAMA,fetch-llama-model,~369 MB,Llama reference model))

# Qwen3 reference model (#275). Small third family (609 MB): proves the
# qwen3 populator (metadata head_dim 128 ≠ d_model/n_heads, per-head
# QK-norm) and the qwen2 pretokenizer parity path. SHA-pinned like the
# llama fixture; CI fetches it explicitly.
QWEN3_MODEL_DIR  ?= gguf_artifacts
QWEN3_MODEL_FILE ?= qwen3-0.6b-q8_0.gguf
QWEN3_MODEL_PATH := $(QWEN3_MODEL_DIR)/$(QWEN3_MODEL_FILE)
QWEN3_MODEL_URL  ?= https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf
# Upstream LFS oid, verified 2026-08-19; revision-pinned 2026-09-15.
QWEN3_MODEL_SHA256 := 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031

$(eval $(call gguf_fixture,QWEN3,fetch-qwen3-model,~609 MB,Qwen3 reference model))

# Gemma 3 reference model (#37). google/gemma-3-270m-it as Q4_K_M (~241 MB):
# the gemma3 family unit (sandwich norms, query_pre_attn_scalar, 5:1 local/
# global layers, GEGLU) on the A/B runners, which cannot see a local file.
# Byte-identical to the file the #674 perplexity check used.
GEMMA3_MODEL_DIR  ?= gguf_artifacts
GEMMA3_MODEL_FILE ?= gemma-3-270m-it-Q4_K_M.gguf
GEMMA3_MODEL_PATH := $(GEMMA3_MODEL_DIR)/$(GEMMA3_MODEL_FILE)
GEMMA3_MODEL_URL  ?= https://huggingface.co/lmstudio-community/gemma-3-270m-it-GGUF/resolve/2a3f11cd1f383dc6fa7d34c34aef9e44d5bdedf2/gemma-3-270m-it-Q4_K_M.gguf
# Upstream LFS oid at that revision, verified 2026-10-15.
GEMMA3_MODEL_SHA256 := 9b06391b17444a1ea4d0747145b54722b57bd32df715cc436d6011b8c356622a

$(eval $(call gguf_fixture,GEMMA3,fetch-gemma3-model,~241 MB,Gemma 3 reference model))

# Qwen3.5 hybrid reference model (#281). 0.8B Q8_0 (~780 MB): proves the
# per-layer token-mixer dispatch (gated DeltaNet + gated attention) and
# the qwen35 pretokenizer. SHA-pinned; CI fetches it explicitly.
QWEN35_MODEL_DIR  ?= gguf_artifacts
QWEN35_MODEL_FILE ?= qwen3.5-0.8b-q8_0.gguf
QWEN35_MODEL_PATH := $(QWEN35_MODEL_DIR)/$(QWEN35_MODEL_FILE)
QWEN35_MODEL_URL  ?= https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q8_0.gguf
# Upstream LFS oid, verified 2026-08-23; revision-pinned 2026-09-15.
QWEN35_MODEL_SHA256 := 0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c

$(eval $(call gguf_fixture,QWEN35,fetch-qwen35-model,~780 MB,Qwen3.5 reference model))

# Gemma 4 audio tower (~590 MB), extracted from the public checkpoint via
# HTTP Range requests — tools/fetch_audio_tower.py pulls only the
# model.audio_tower.* / model.embed_audio.* byte ranges out of the 9.7 GB
# file. Content-pinned like fetch-llama-model: the script refuses an output
# whose SHA-256 differs, so a changed upstream fails before a test runs.
# Not part of AUTO_FETCH_MODEL; CI's audio-smoke job fetches it explicitly.
AUDIO_TOWER_PATH   ?= audio_bench/audio_tower.safetensors
AUDIO_TOWER_SHA256 := d6c45a6c276212dc3a793e66dfc588d89c12d1ac92c0e4b85494390ca848cd77

$(AUDIO_TOWER_PATH):
	@python3 tools/fetch_audio_tower.py -o "$@" --sha256 $(AUDIO_TOWER_SHA256)

fetch-audio-tower: $(AUDIO_TOWER_PATH)
	@echo "Audio tower ready (SHA-256 verified on fetch): $(AUDIO_TOWER_PATH)"

bench: bin fetch-bench-model
	@python3 tools/bench_reproduce.py --gguf "$(BENCH_MODEL_PATH)" \
	  --target "$(TARGET)" --mode "$(MODE)" $(BENCH_ARGS)

# ---- make bench-synth: the hermetic baseline -------------------------------
# No download. tools/gen_synth_gguf.py writes a GGUF with a real model's
# geometry and random weights (stdlib only, seconds), then the same
# bench_perf_sweep every other suite uses runs on it. Kernel, attention and
# memory timings transfer to a real model of that geometry and quantization;
# the outputs, and anything value-dependent (expf slow paths), do not — see
# the tool's docstring. SYNTH_PRESET: llama32-1b-q4_k | smollm2-360m-q8_0 |
# bonsai2-27b-pq2_0 (7.2 GB, under a minute to write; shorten SYNTH_ARGS for
# it on a CPU host).
SYNTH_DIR    ?= gguf_artifacts/synth
SYNTH_PRESET ?= llama32-1b-q4_k
SYNTH_GGUF   := $(SYNTH_DIR)/$(SYNTH_PRESET).gguf
SYNTH_ARGS   ?= --seq-lens 128,512 --decode-n 64 --warmup 32 --repeats 3

$(SYNTH_DIR)/%.gguf: tools/gen_synth_gguf.py
	@mkdir -p $(@D)
	@python3 tools/gen_synth_gguf.py "$@" --preset "$*"

bench-synth: bin $(SYNTH_GGUF)
	@OMP_WAIT_POLICY=$${OMP_WAIT_POLICY:-active} \
	  $(TEST_BIN_DIR)/bench_perf_sweep --gguf "$(SYNTH_GGUF)" $(SYNTH_ARGS)

# Modality-specific multimodal benches — runnable separately so a user
# benching the vision pipeline doesn't pay for audio/quality suites.
# Each just filters the bench_<modality>_* binaries; argument-less
# invocation hits the default test asset paths.
bench-vision: bin
	@GEIST_INCLUDE_BENCH=1 mk/run-tests.sh $(TEST_BIN_DIR) "bench_vision_"

bench-video: bin
	@GEIST_INCLUDE_BENCH=1 mk/run-tests.sh $(TEST_BIN_DIR) "bench_video_"

bench-audio: bin
	@GEIST_INCLUDE_BENCH=1 mk/run-tests.sh $(TEST_BIN_DIR) "bench_audio_"

# All multimodal encoders end-to-end. Useful as a single CI gate.
bench-mm: bench-vision bench-video bench-audio

# Reproducible quality/performance suites — all drive tools/bench_quality_perf.py,
# which records a row into benchmark/results/APPLE.md only when the run sets a new best
# for that (model, host, os, target/mode, threads) key. BENCH_REF_* are read by the
# quality/compare suites only; harmless (empty) for the plain perf suites.
BENCH_PY = BENCH_GGUF="$(BENCH_GGUF)" BENCH_THREADS="$(BENCH_THREADS)" \
           BENCH_REF_GGUF="$(BENCH_REF_GGUF)" BENCH_REF_BIN="$(BENCH_REF_BIN)" \
           python3 tools/bench_quality_perf.py --target "$(TARGET)" --mode "$(MODE)" \
             --bin-dir "$(TEST_BIN_DIR)" --out-dir "$(BENCH_OUT_DIR)" \
             --benchmark-md benchmark/results/APPLE.md --record --suite

bench-small:            bin ; @$(BENCH_PY) small
bench-detailed:         bin ; @$(BENCH_PY) detailed
bench-quality-small:    bin ; @$(BENCH_PY) quality-small
bench-quality-detailed: bin ; @$(BENCH_PY) quality-detailed
bench-compare-ref:      bin ; @$(BENCH_PY) compare-ref

# Quality: MMLU accuracy via the self-contained tools/eval_mmlu.py harness
# (drives the eval_geist REPL, tokenizes with the model's OWN GGUF tokenizer —
# no external HF tokenizer, no chat-template parity issue; 5-shot base-completion
# cloze). Needs `pip install datasets` for the real cais/mmlu set. Override
# MMLU_LIMIT/MMLU_SHOTS; MMLU_LIMIT=0 runs the full ~14k-question set.
MMLU_LIMIT ?= 200
MMLU_SHOTS ?= 5
bench-mmlu: bin $(MODEL_PREREQ)
	@$(GGUF_ENV) OMP_WAIT_POLICY=active python3 tools/eval_mmlu.py \
	  --bin $(BIN_DIR)/tools/eval_geist \
	  --gguf "$${GEIST_GGUF_PATH:-$(abspath $(MODEL_PATH))}" \
	  --hf --shuffle --limit $(MMLU_LIMIT) --shots $(MMLU_SHOTS)

clean:
	@rm -rf $(BUILD_DIR) $(LIB_DIR) $(BIN_DIR)
	@echo "Cleaned $(BUILD_DIR)."

distclean:
	@rm -rf build lib bin
	@rm -f *.npy *.bin test_* eval_geist bench_sgemv summary.json module_tree.txt
	@echo "Cleaned all targets, modes, and temporary files."

# Code formatting via clang-format. Reads .clang-format from repo root.
# `make format` rewrites in place; `make format-check` is dry-run for CI.
# Covers the whole src/ tree (recursive), tests/, and any root-level *.c/*.h.
# third_party/ is vendored and intentionally excluded, as are the GENERATED
# SPIR-V shader headers (*_spv.h, emitted by `make vulkan-shaders`) and the CUDA
# PTX headers (*_ptx.h, `make cuda-kernels`) — machine
# output is not subject to the style gate and reformatting it would churn.
FORMAT_FILES := $(wildcard *.c *.h tests/*.c tests/*.h tools/*.c tools/*.h) \
                $(shell find src \( -name '*.c' -o -name '*.h' \) ! -name '*_spv.h' ! -name '*_ptx.h')

# The tree is formatted with clang-format 22 and CI pins 22.1.5. Other
# majors disagree with it on code nobody has touched -- Ubuntu's apt ships
# 18, Homebrew's default llvm is 23 -- so a bare `clang-format` reports
# drift that is not there, and `make format` with one writes churn CI then
# rejects. Resolve a 22.x binary instead of trusting PATH, and say how to
# get one rather than emitting a diff nobody should apply. Override with
# `make format-check CLANG_FORMAT=...` to use another version deliberately.
# (No parentheses inside the $(shell ...) below: make would take the first
# one as its closing paren.)
CLANG_FORMAT_MAJOR := 22
ifneq ($(filter format format-check,$(MAKECMDGOALS)),)
ifeq ($(origin CLANG_FORMAT),undefined)
CLANG_FORMAT := $(shell for c in clang-format-$(CLANG_FORMAT_MAJOR) \
      /opt/homebrew/opt/llvm@$(CLANG_FORMAT_MAJOR)/bin/clang-format \
      /usr/local/opt/llvm@$(CLANG_FORMAT_MAJOR)/bin/clang-format \
      clang-format; do \
    command -v "$$c" >/dev/null 2>&1 || continue; \
    "$$c" --version 2>/dev/null | grep -q "version $(CLANG_FORMAT_MAJOR)\." \
      && echo "$$c" && break; \
  done)
endif
ifeq ($(strip $(CLANG_FORMAT)),)
$(error No clang-format $(CLANG_FORMAT_MAJOR).x found. Install it with 'pip install clang-format==22.1.5' -- what CI uses -- or 'brew install llvm@$(CLANG_FORMAT_MAJOR)'. To use a different version deliberately: make $(MAKECMDGOALS) CLANG_FORMAT=clang-format)
endif
endif

# A handle of the wrong type must not compile (#347).
.PHONY: check-handles
check-handles:
	@CC="$(CC)" CFLAGS="$(CFLAGS_STRICT)" sh scripts/check_handles.sh
check-static: check-handles
# Module boundaries (#344): tools/layers.json says which layer of src/ may use
# which; tools/check_layers.py proves it from the compiler's include tree, the
# objects' undefined symbols (nm), every internal header compiled alone and
# the portability #ifs per file, against tools/layers_baseline.txt. The
# selftest finds the violations seeded in tests/layers/; no binary runs.
.PHONY: check-layers
check-layers: lib
	@CC="$(CC)" python3 tools/check_layers.py --selftest
	@python3 tools/check_layers.py --build-dir $(BUILD_DIR)
check-static: check-layers

# make check-static: every static gate, no models and no GPU (#333 Phase 1).
# A gate is its own target and adds itself here as one more prerequisite:
#   check-static: check-static-<name>
.PHONY: check-static
check-static: check-static-tidy

# clang-tidy: the seeded defects in tests/static/ must be found, and the
# library must have no finding beyond this configuration's baseline (#342):
# scripts/static-baseline.txt on macOS arm64, static-baseline-linux-x86_64.txt
# for TARGET=linux CC=clang BACKENDS="vulkan cpu_x86 cpu_scalar" (#420).
CLANG_TIDY ?= clang-tidy
.PHONY: check-static-tidy
check-static-tidy:
	@CLANG_TIDY=$(CLANG_TIDY) python3 scripts/check_static.py --selftest
	@CLANG_TIDY=$(CLANG_TIDY) python3 scripts/check_static.py

# Family and backend wiring (#345): the mistakes in tests/wiring/ fail to
# compile, and each family and each CPU backend builds and links alone.
.PHONY: check-static-wiring
check-static-wiring:
	@python3 scripts/check_wiring.py
check-static: check-static-wiring

format:
	@$(CLANG_FORMAT) -i $(FORMAT_FILES)
	@echo "Formatted $(words $(FORMAT_FILES)) files."

format-check:
	@$(CLANG_FORMAT) --dry-run --Werror $(FORMAT_FILES) && \
	echo "All $(words $(FORMAT_FILES)) files conform to .clang-format"

# benchmark/c23_metrics.json: a ceiling per C23 gap of #333 (#341). CI runs
# `tools/c23_metrics.py check`; a change that adds one raises the ceiling and
# commits the file (write only raises); `tools/c23_metrics.py lower` lowers.
.PHONY: c23-metrics
c23-metrics:
	@python3 tools/c23_metrics.py write
	@python3 tools/c23_metrics.py show

# Which C23 features $(CC)/$(CXX) have: <stdbit.h>, counted_by, fixed enums
# in a C++17 header, [[gnu::cleanup]], typeof, ... (#341). CI runs it on every
# toolchain against tools/toolchain_probe.expect; docs/TOOLCHAIN_PROBE.md.
.PHONY: toolchain-probe
toolchain-probe:
	@CC="$(CC)" CXX="$(CXX)" sh tools/toolchain_probe.sh
# build/include_graph/: direct include edges per layer, from clang's
# preprocessor output (#341). A report, not committed and not checked (#442):
# make check-layers enforces the edges that matter. Needs clang.
.PHONY: include-graph
include-graph:
	@python3 tools/include_graph.py write
	@python3 tools/include_graph.py show

help:
	@printf '%s\n' \
	"geist build system   (detected TARGET=$(TARGET), MODE=$(MODE), CC=$(CC))" \
	"" \
	"Build & run:" \
	"  make                       lib + dev binaries for this TARGET/MODE" \
	"  make run ARGS='m.gguf \"hi\"'      build + run examples/simple_generate" \
	"  make lib | bin             only the static lib | only the binaries" \
	"  make shared                the shared library for FFI callers (examples/ffi)" \
	"  make DECISION=1            enable experimental numeric candidate scoring" \
	"  make DECKNET=1             build the experimental decknet image network (#532)" \
	"  make check-static          clang-tidy ratchet, wiring cases, family matrix (no models, no GPU)" \
	"  make check-layers          layer table: includes, symbols, headers alone, #ifs (#344)" \
	"  make DECISION=1 DECISION_CONTEXT=1  add snapshot-backed prefix scoring (#5)" \
	"  make FAMILIES=\"bitnet llama\"  build only these model families (default: all)" \
	"  make TOWERS=0              leave out the Gemma 4 audio/vision encoder towers" \
	"  make OPENMP=0              build without OpenMP, into <MODE>-noomp dirs" \
	"  make MODE=debug|asan|tsan|cov|perf   gdb | ASan+UBSan | TSan races | coverage | -O3+g profiling" \
	"  make clean | distclean     remove current TARGET/MODE | remove everything" \
	"" \
	"Test:" \
	"  make test                  unit + int + py  (auto-fetches model; AUTO_FETCH_MODEL=0 to skip)" \
	"  make test-unit|test-int|test-e2e|test-all   [FILTER=substr]" \
	"  make [MODE=asan] test-decision            check feature on/off without cleaning" \
	"  make [MODE=asan] test-decknet             build DECKNET=1, run its tests and fuzz driver, go back" \
	"  make fetch-model [HF_TOKEN=..]              download reference GGUF (~3.1 GB, SHA-pinned)" \
	"  make fetch-llama-model                      download SmolLM2 fixture (~369 MB, SHA-pinned)" \
	"  make fetch-qwen3-model                      download Qwen3-0.6B fixture (~609 MB, SHA-pinned)" \
	"  make fetch-gemma3-model                     download Gemma-3-270m-it fixture (~241 MB, SHA-pinned)" \
	"  make fetch-qwen35-model                     download Qwen3.5-0.8B hybrid fixture (~780 MB, SHA-pinned)" \
	"  make fetch-audio-tower                      extract Gemma 4 audio tower (~590 MB, SHA-pinned)" \
	"  make fetch-e4b-model [HF_TOKEN=..]          download Gemma 4 E4B GGUF (~4.6 GB, SHA-pinned)" \
	"" \
	"Bench (timing/quality tools, not pass/fail):" \
	"  make bench                                  reproducible cross-engine benchmark" \
	"  make fetch-bench-model                      download the BitNet GGUF bench needs (~1.1 GB, SHA-pinned)" \
	"  make bench-smoke | bench-mm                 raw probes | multimodal encoders" \
	"  make bench-synth [SYNTH_PRESET=...]         hermetic perf sweep on a synthetic GGUF (no download)" \
	"  make bench-small | bench-detailed           record perf to benchmark/results/APPLE.md" \
	"  make bench-quality-small|-detailed          MMLU acc -> benchmark/results/APPLE.md" \
	"  make bench-compare-ref BENCH_REF_URL=...    MMLU vs a running llama-server" \
	"  make bench-mmlu [MMLU_LIMIT=0]              MMLU accuracy (pip install datasets)" \
	"" \
	"Format:  make format | format-check          (clang-format, reads .clang-format)" \
	"Metrics: make c23-metrics                    (benchmark/c23_metrics.json, #341)" \
	"         make toolchain-probe                C23 features of CC/CXX (docs/TOOLCHAIN_PROBE.md)" \
	"         make include-graph                  include edges per layer (build/include_graph/)" \
	"" \
	"Release: make release-check                  candidate metadata and published ancestry" \
	"         make release-state-check            geisten.net latest: version, ancestry, assets" \
	"" \
	"Targets: mac, mac-omp (Accelerate), pi5 (OpenBLAS+OpenMP), linux" \
	"  cross-compile:   make TARGET=pi5 CC=aarch64-linux-gnu-gcc-14" \
	"  dependency-free static ARM build:   make TARGET=pi5 GEMM_PROVIDER=native EXTRA_LDFLAGS=-static"
