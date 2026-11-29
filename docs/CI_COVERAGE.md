# CI test-coverage matrix

What each shipped environment is tested with, and the deliberate gaps. Source of
truth: [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) (per-push /
per-PR) and [`release.yml`](../.gitea/workflows/release.yml) (per-tag build +
smoke). Goal: **every environment we ship a release artifact for is exercised by
the test suite**, not just built.

## Tiers

CI runs in two tiers on git.geisten.net. A pull request waits for the fast
one only; everything heavy runs after the merge.

**Required (every pull request, branch protection on `main`).** Eight
checks, listed in [`.gitea/required-checks.txt`](../.gitea/required-checks.txt):
`clang-format`, static analysis (`make check-static`: clang-tidy on the
macOS arm64 sources, with a findings ratchet; the family and backend wiring
cases, each family and each CPU backend built alone, `scripts/check_wiring.py`), the API contract, the source
version and changelog check, `changed paths`, and build + model-free unit tests on Linux x86_64 (musl in
Alpine, `cpu_x86 cpu_scalar` — the release recipe), Linux arm64 (glibc,
cloud runner) and macOS arm64 (`mac-light`). About 15 minutes; nothing in
it loads a real model, needs a GPU or measures time.

**Post-merge (every push to `main`, nightly at 03:47 UTC, dispatch).** Every
job whose `if:` tests `needs.changes.outputs.full`: ASan/UBSan, TSan, the
coverage ratchet, integration + e2e on real models, Vulkan on lavapipe,
AVX-512 under SDE, the audio legs (they fetch the 614 MB tower and the 3 GB
model), the Metal gate and the perf floors on dedicated hardware (macOS
arm64 on `macos-15-heavy`, Linux arm64 on the Pi 5, `ubuntu-24.04-arm-pi`;
these two skip `main` pushes and run nightly, on dispatch and with `ci:full`,
because each holds its host's benchmark lock for 40+ minutes; the
coverage ratchet skips `main` pushes too: ~30 min of a `desktop-ci` slot,
six tests at a time),
the other build legs (scalar + clang in one job, arm64 musl, `TARGET=pi5`,
macOS GCD). Small x86_64 legs share a job (and one `desktop-ci` slot):
scalar with clang, the SDE dispatch proof with the audio W8A8 parity leg.

**Documented builds (`readme-build`).** `make lib` in clean `debian:13`,
`alpine:3.21` and `ubuntu:24.04` images run nightly, on dispatch, and on a
pull request whose diff touches a recipe or a build file (`README.md`,
`docs/QUICKSTART.md`, `docs/DEPLOY.md`, `Makefile`, `mk/`;
`scripts/ci-changes.sh` prints `build=true`) — not on other pull requests,
`ci:full` included, and not on `main` pushes. They recompile what the
required legs already compile with the same gcc 14 (musl included) and only
catch a recipe that drifts, so three `desktop-ci` slots per merge bought
little.

**Failures on `main` become issues.** The last job of a run on `main`,
`file failing main jobs as issues` (`scripts/ci-issues.py`, the job's own
token), opens one issue per failing job name, `CI on main: <job>`, labelled
`ci-failure`; a later failure comments on it, the first green run closes it.
Skipped and cancelled jobs change nothing.

**Opting in on a pull request.** Label it `ci:full` before pushing (the label
is read when the run starts: add it, then push), and the post-merge tier,
coverage included, runs on the pull request; or dispatch CI on the branch
(`tea actions workflows dispatch --ref <branch> ci.yml`). Each `ci:full` run
adds ~25 jobs, among them the ~30 min coverage job, to the shared runners,
and every other pull request's required jobs queue behind them.

**When to set `ci:full` (agents and humans alike).** Only when the pull
request changes

- kernels (`src/backends/cpu_*`, SIMD or quantized math),
- a GPU backend (Metal, Vulkan),
- memory handling (allocation, arenas, mmap, KV cache, buffer lifetimes),
- threading (OpenMP regions, GCD, sessions run in parallel, cancellation),
- or other code a sanitizer is there to catch (bounds, untrusted lengths,
  undefined behaviour),

or when the user asks for it. Everything else — refactors outside those
areas, tools, scripts, CI, documentation, tests — relies on the nightly run
of the full tier (03:47 UTC), whose failures become issues. When in doubt,
leave it off: the nightly run catches it the next morning. Documentation-only
pull requests skip both tiers' build jobs (`scripts/ci-changes.sh`). On the
GitHub mirror, pull requests run both tiers on GitHub's runners.

## Matrix

| Environment | Build | Unit | Int + e2e (real model) | musl-static | ASan/UBSan | CI job |
| :-- | :--: | :--: | :--: | :--: | :--: | :-- |
| **macOS arm64** (Accelerate/AMX) | ✅ | ✅ | ⚪ qwen3.5¹ | — | ✅⁴ | `build-test`, `build-test-full` |
| **macOS x86_64** (cpu_x86 AVX2, Accelerate) | ✅ | ✅ | ⚪ qwen3.5¹ | — | ✅⁴ | `build-test`, `build-test-full` (GitHub only) |
| **Linux arm64** (cpu_neon, glibc) | ✅ | ✅ | ✅ | ✅ | ✅ | `build-test`, `build-test-full`, `build-test-musl`, `asan` |
| **Linux x86_64** (cpu_x86 AVX-512/VNNI, glibc) | ✅ | ✅ | ✅³ | ✅ | ✅² | `build-test-x86_64`, `build-test-musl-x86_64`, `asan-x86_64` |
| **Linux x86_64** (cpu_scalar, no SIMD) | ✅ | ✅ | — | — | — | `build-test-x86_64-scalar-clang` |
| **Linux x86_64** (cpu_x86, clang) | ✅ | ✅ | — | — | — | `build-test-x86_64-scalar-clang`⁵ |
| **Linux x86_64** (cpu_xtensa on a host) | ✅ | ✅⁶ | — | — | — | `build-test-x86_64-scalar-clang` |

Every environment in [`release.yml`](../.gitea/workflows/release.yml)
(macos-arm64, linux-arm64, linux-x86_64) has build **and** test coverage. On
top of the matrix, dedicated post-merge legs run on every `main` push: TSan
multi-session (x86_64), the coverage ratchet (x86_64), AVX-512 under Intel
SDE, Vulkan on lavapipe and the Metal GPU step inside `build-test-full`;
`check-headers` (every public header compiled standalone as C23 and C++17)
runs inside the required `build-test`.

No self-hosted runner is attached to the public GitHub mirror: there, any pull
request can edit a workflow to target it. The hardware tier (Pi 5, native
AVX-512, Vulkan on a physical GPU, A/B and cross-engine benchmarks) runs from
this repository's workflows on git.geisten.net, where the repository is
private — nightly on `main`, and on demand for a branch or a reviewed PR
([HARDWARE_CI.md](HARDWARE_CI.md)).

## Caveats and deliberate gaps

1. **macOS int/e2e — the qwen3.5 fixture only.** The whole real-model path
   (forward pass, tokenizer, KV, chat loops) runs on both Linux arches; the
   macOS post-merge leg runs the qwen35 family suite plus the determinism and
   known-answer checks on the cached qwen3.5 0.8B (#441, #452). macOS runs
   the full unit suite in the required tier.
2. **x86_64 ASan/UBSan (`asan-x86_64`).** Model-free unit suite with the
   release binary's backends and GEMM, UBSan halting, leak detection on.
3. **x86_64 int/e2e — post-merge.** Includes a `GEIST_FORCE_ISA=avx2` pass, so
   the non-AVX-512 dispatch is exercised even on runners that have AVX-512 and
   an unguarded AVX-512 kernel (SIGILL on x86-64-v3) fails `main` and files
   an issue; label a PR that adds an x86 kernel `ci:full`.
4. **macOS ASan/UBSan (`build-test-full`, both arches).** Catches clang-only
   breakage at -O1 that the gcc sanitizer legs cannot see, e.g. an `omp simd`
   the instrumentation cannot satisfy (`-Wpass-failed=transform-warning` under
   `-Werror`). Model-free unit suite.
5. **x86_64 clang (`build-test-x86_64-scalar-clang`).** Every other x86_64 leg uses
   gcc. clang outlines OpenMP `parallel for` bodies into functions that do not
   inherit a kernel's `target` attribute, which can abort instruction
   selection (#415); this leg builds and runs the model-free unit suite.
6. **cpu_xtensa.** The ESP32-S3 backend is portable C apart from its PIE
   kernels, which only the firmware build assembles. The leg builds
   `BACKENDS="cpu_xtensa cpu_x86 cpu_scalar"` and runs the backend's two
   tests: its tables, and its I2_S integers against cpu_x86's W2A8 kernel.
   The chip itself is checked by hand ([ESP32S3.md](ESP32S3.md)).

### AVX-512 is exercised *opportunistically*, not guaranteed

The x86_64 release binary is **x86-64-v3 baseline (AVX2/FMA) with the AVX-512/VNNI
kernels compiled per translation unit and runtime-dispatched via `hw_probe`
(`__builtin_cpu_supports`)** — one binary runs on any x86-64-v3 CPU and uses
AVX-512 only where present, **no SIGILL**. GitHub-hosted runners do **not**
guarantee an AVX-512 CPU, so:

- `build-test-x86_64` **reports** whether the runner CPU has AVX-512 (see its
  "Report CPU features" step). When present, the AVX-512 kernels are exercised;
  when absent, runtime dispatch falls back to AVX2/scalar and the AVX-512 kernels
  are *built but not run* on that leg.
- `build-test-x86_64-scalar-clang` **guarantees** the SIMD-free portable reference
  builds and passes — the baseline every SIMD kernel is checked against, runner
  CPU notwithstanding.

The `avx512-sde` job **guarantees** AVX-512/VNNI execution on every `main` push: the shipped x86_64 binaries run under Intel SDE's Sapphire Rapids
emulation, `test_x86_isa_dispatch_unit` hard-fails unless the dispatcher
actually selects the VNNI tier (a silent downgrade cannot pass), and the
targeted W4A8/W8A8/Q4Kx8/Q6K/i2s and INT8-KV attention kernel tests execute
with their built-in scalar-parity checks. Coverage tiers for x86 SIMD are therefore: **built**
(all legs) → **opportunistically executed** (`build-test-x86_64`, CPU
permitting, reported per run) → **guaranteed executed under emulation**
(`avx512-sde`) → **real hardware** (`native-avx512` in
`.gitea/workflows/native-avx512.yml`, nightly; mandatory
AVX-512F/BW/DQ/VL+VNNI enforced by the same dispatch test, BF16 reported
explicitly either way).

## Model fixtures — what the int/e2e legs actually load

| Fixture | Family it proves | Source (pinned) | Mandatory where |
| :-- | :-- | :-- | :-- |
| `gemma4-e2b-Q4_K_M.gguf` (~3.1 GB) | gemma (primary reference) | `unsloth/gemma-4-E2B-it-GGUF` | Linux arm64 + x86_64 int/e2e |
| `smollm2-360m-instruct-q8_0.gguf` (~369 MB) | llama populator + GPT-2-BPE tokenizer mode | `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF`, revision- and SHA-256-pinned in the Makefile (`LLAMA_MODEL_SHA256`), Apache-2.0 | Linux arm64 + x86_64 int/e2e |
| `qwen3-0.6b-q8_0.gguf` (~609 MB) | qwen3 geometry, per-head Q/K norm and tokenizer mode | `Qwen/Qwen3-0.6B-GGUF`, revision- and SHA-256-pinned in the Makefile | Linux arm64 + x86_64 int/e2e |
| `qwen3.5-0.8b-q8_0.gguf` (~780 MB) | qwen35 hybrid DeltaNet/attention family | `unsloth/Qwen3.5-0.8B-GGUF`, revision- and SHA-256-pinned in the Makefile | Linux arm64 + x86_64 int/e2e |
| `audio_tower.safetensors` (~614 MB) | Conformer audio encoder, W8A8 attention and LConv | Range-extracted and SHA-256-pinned (`make fetch-audio-tower`) | `audio-smoke` (arm64, NEON) + `avx512-sde` (its audio W8A8 parity steps, AVX-512/VNNI) |

The llama tests (`test_llama_load_int`, `test_llama_e2e_int`) are **executed,
not merely built**: both Linux int/e2e legs fetch the model
(`make fetch-llama-model`, which verifies the SHA-256 on every run and fails
loudly on a truncated download, a corrupted cache, or a changed upstream) and
run with `GEIST_STRICT_FIXTURES=gguf`, which turns a "model not found" skip
into a failure. The CI cache key embeds the content pin, so re-pinning the
model rotates the cache. Local `make test` without the model skips cleanly.

### Metal is built in every PR and executed on a real GPU after the merge

The required macOS arm64 leg builds the default backends (`cpu_neon
cpu_scalar metal`); its post-merge counterpart in `build-test-full`
(`macos-15-heavy`, the M1 Max under its benchmark lock) runs a mandatory GPU
step:

- `test_backend_metal_probe` — registration, backend lifecycle, buffer
  round-trip (host↔device);
- `test_backend_metal_parity_unit` — `linear_m1`/`linear_mN` numerical
  parity against `cpu_scalar` on identical weight bytes for every dtype the
  metal resolver covers (Q4_0/Q4_1/Q8_0, the K-quants, IQ4_XS/IQ4_NL,
  Q3_K/IQ3_S, F32), with x/w/y allocated through the backend's buffer API so
  the GPU path runs by construction. Tolerance 1e-3 relative; several
  formats pin their block scales small because the simdgroup GEMM stages
  weights in **half**, whose integer lattice ends at 2048 (a staging-precision
  property, not a bug; unpinned scales produce √n·ulp noise).

In this step a SKIP (exit 77) **fails**: on Apple silicon a device is expected,
and a skipped gate must not read as a green one. On Linux legs metal is not
built and both tests skip cleanly in the unit suite.

Model e2e on Metal is a separate tier. Every PR builds the fixture-gated
`test_qwen35_metal_e2e_int`; the post-merge leg runs the qwen3.5 fixture
suite, not the Gemma 4 reference. Gemma 4 and Qwen35 Metal e2e are manual, fixture-provisioned gates;
the nightly `bench-matrix` workflow runs the E2B reference on Metal for speed
only.

## Vulkan: software tier after every merge, hardware tier nightly

The `vulkan-lavapipe` job builds `BACKENDS="vulkan cpu_x86 cpu_scalar"` and
executes `test_backend_vulkan_registry_unit`, the buffer round-trip test and
`test_backend_vulkan_linear_parity` on Mesa's **lavapipe** — a real Vulkan
implementation (loader → ICD → SPIR-V pipelines), so the full dispatch chain
runs on a hosted runner. The tests are invoked directly: exit 77 (missing
loader/device) fails the job. `vulkaninfo --summary` is logged per run.
Tolerances live in the parity test: 1e-3 relative (f32 paths), 2e-2 for the
f16 coopmat path where exposed. Minimum Vulkan: 1.2.
The job then builds `test_decknet_stream_unit` with `DECKNET=1` and runs it
twice on lavapipe, on a backend as it is and on one made with
`GEIST_VK_DECKNET_ONLY=1` (#533): a decknet stream's frames on the Vulkan
backend against the CPU path, bit for bit, with the stream's buffers in host
memory and once more with them device-local (`GEIST_VK_DECKNET_MEMORY`, which
the test sets itself). The test skips that part where the backend has no
device, so the job asks for the line that says it ran.

Physical-GPU validation is the `vulkan-gpu` workflow in the private
`.gitea/workflows/vulkan-gpu.yml` on git.geisten.net, nightly on `main` and on demand for
a ref: the same tests on a desktop with a discrete GPU (RTX 2080 Ti). A
missing device is a failure, not a skip, same as the lavapipe leg. It does not
gate PRs — a PR that touches the Vulkan backend is dispatched there by hand
before merging. Runner setup and operational notes: [HARDWARE_CI.md](HARDWARE_CI.md).

On top of the three, this tier runs model e2e the emulated tiers cannot
afford: `test_known_answer_e2e` (five cloze prompts, floor 4/5) and
`test_prefill_determinism_int`, against a GGUF on the runner host named by the
repo variable `GEIST_GGUF_PATH`. Kernel parity does not imply a working forward
pass.

### Diagnostics are kept as artifacts

Both software-emulated tiers upload a `ci-diagnostics/` artifact on every run,
pass or fail:

| job | artifact | holds |
| :-- | :-- | :-- |
| `vulkan-lavapipe` | `vulkan-lavapipe-diagnostics` | `vulkaninfo --summary`, mesa/loader package versions, per-test output |
| `avx512-sde` | `avx512-sde-diagnostics` | host `lscpu`, per-test output under SDE |

A Mesa or driver update can land under the job without a change in this
repository, so the first question after a red run is what the environment
was; hence `if: always()`.

## Coverage ratchet

The `coverage` job runs nightly (03:47 UTC), on dispatch and for a PR
labelled `ci:full` — not on pushes to `main`: it took ~140 min of one of
`desktop-ci`'s four slots, and one per merge made it the biggest CI
bottleneck (2026-10-21). Since #483 it runs six test binaries at a time
(`GEIST_TEST_JOBS=6`, the longest first) and takes ~30 min: the heavy int
tests run the model on `cpu_scalar`, one core each, and the `--coverage`
counters are atomic (`-fopenmp` implies `-pthread`), which makes them ~9x
slower but exact under threads. libgcov merges each process's counters into
the `.gcda` files under a file lock, so the parallel run measures what a
serial one does. A coverage drop shows up the next morning; to
check a change before merging, label its PR `ci:full`. It builds `MODE=cov` (gcc-14, `-O2 --coverage`, Linux x86_64 on
the desktop runner; the only arm64 runner is the Pi 5, where it took hours)
and runs the model-free unit suite plus the real-model int suite with
`GEIST_STRICT_FIXTURES=gguf,audio` — a fixture skip (model or audio tower)
would hollow out the measurement, so it fails instead. (e2e is not measured: it re-drives the same
engine paths for another ~30 min and moves the numbers by noise.) `gcovr`
produces JSON + Cobertura XML + HTML (uploaded as the `coverage-report` artifact), and
`scripts/coverage_gate.py` gates per-subsystem **line and branch** coverage
against the versioned baselines in `benchmark/coverage_baselines.json`, with
the overall figure and per-subsystem table published to the job summary.

- **Scope**: `src/base`, `src/engine`, `src/io`, `src/sampling`, `src/formats`,
  `src/quant`, `src/archs/transformer`, `src/archs/audio_conformer`,
  `src/archs/vision_siglip`, `src/backends/common`, `src/backends/cpu_scalar`.
  `vision_siglip` is barely reached by unit + int (~12 % line); its baseline
  only keeps it from falling.
- **Exclusions, each deliberate**: `src/backends/cpu_neon`, `metal/`,
  `vulkan/` cannot execute on this runner (their correctness legs live in
  the arm64/metal/vulkan jobs); `cpu_x86` is measured but not gated (SIMD
  leg, one runner family); `src/base/calibration.c` counts in `src/base` but
  is only reached through cpu_neon's and Metal's tunables, so x86 leaves it
  at 0 %; `third_party/` and generated `*_spv.h` are not
  our code; tests and benches are the instruments, not the subject.
- **Ratchet**: measured on `main`, rounded DOWN to whole percent, tolerance
  0.5 pp per metric. Raising after an improvement is routine; lowering is a
  reviewed, justified edit of the baselines file. An unset (`null`) baseline
  fails the gate and prints the measured value, so new subsystems enter by
  deliberate commit, not by silent adoption.
- **Security floor**: `src/io` (the malformed-GGUF parser surface) holds a
  hard 85 % line-coverage floor regardless of the ratchet. Raise it with the
  coverage; never let it drift down.
- **Self-test**: `tests/test_coverage_gate_py.py` (hermetic, runs in
  `make test-py`) proves the gate fires on regression, empty scope, unset
  baseline and floor violation — and passes when on-baseline.

## Static analysis

`make check-static` is the umbrella for every static gate; each gate is its
own target and a prerequisite of it. Today: `check-static-tidy`, clang-tidy
22 over the library sources with this host's flags (`.clang-tidy`: every
`clang-analyzer-*` and `bugprone-*` check but four, each excluded with a
reason). Required job `static analysis (clang-tidy, macOS arm64)`: 20 s on
`macmini-m6`, 44-51 s on `mac-light`, of which the check is 14 s and 32-34 s
(runs 2732-2780, Nov 2026). It runs beside the build legs, so it adds no
wall time to the required tier.

- **Ratchet:** `scripts/static-baseline.txt` (file, check, message, count; no
  line numbers). A new finding fails, a fixed one must leave the list. An
  analyzer finding in it needs a reason in `scripts/static-reasons.txt`, a
  `NOLINT` its reason on the same line.
- **Self-test:** `tests/static/seeded_defects.c` holds a null dereference and
  a use-after-free, each on a `// expect: <check>` line. The job fails unless
  the findings there are exactly those marks: a seeded defect that goes
  unreported fails, and so does a defect added to a fixture without its mark.
- **Linux x86_64 + Vulkan (#420):** required job `static analysis
  (clang-tidy, Linux x86_64 + Vulkan)` runs `make check-static-tidy
  TARGET=linux CC=clang BACKENDS="vulkan cpu_x86 cpu_scalar"` on
  `ubuntu-24.04` against its own baseline,
  `scripts/static-baseline-linux-x86_64.txt`: each configuration analyses
  other sources and other `#if` branches, so neither sees the other's
  findings. `static-reasons.txt` is shared (keyed by file and check).
  clang-tidy borrows gcc-14's `omp.h` (`OMP_CC`), which its own headers lack.
- **Gap:** `tests/` and `tools/` are not analysed.

Evaluated and not adopted (#342, measured on main 13cb783e):

| Tool | Result | Decision |
| :-- | :-- | :-- |
| gcc-14 `-fanalyzer`, Linux arm64, 128 sources, 42 s | 9 findings: 4 repeat clang-tidy's baseline, 5 new, all false positives (no real one). Gave up (`-Wanalyzer-too-complex`) at 2034 program points in 64 of 128 files. At `-O0`: 2 findings, both false positives. Finds both seeded defects. | Rejected: nothing beyond clang-tidy, and half the files are not fully explored |
| cppcheck 2.22, `warning,portability`, the 135 macOS sources, 72 s | 11 findings: 9 `invalidPointerCast` on intentional byte-buffer views, 2 false positives (`calibration.c` snprintf target, `moe.c` `rbe` under `routed`). On the fixture: misses the `nullptr` dereference, reports a leak that is not there. | Rejected: finds nothing the other two miss, does not parse C23 `nullptr` |
| clang `-Wthread-safety`, every mutex in `src/` (Metal sequence and residency locks, audio stream queue, heap large-map cache, par pool and workers, backend error, profile and probe registries) through an annotated wrapper | `guarded_by` on a struct member does not bind to the object in C (clang 21 and 22 both report `a->n` as unguarded while `a->mu` is held), so only lock balance and globals are checkable. 9 findings, 0 bugs: 6 intentional lock hand-offs (Metal region begin/end, standalone pool, `compute_segment_locked`), 3 single-threaded atexit reads of probe counters. TSan multi-session already runs post-merge. | Rejected: ~70 call sites renamed for a check that cannot see the shared state |

## Fuzzing (parsers)

Three harnesses in `tests/`, ordered by attack surface — none needs a
model or the network, because the input *is* the format:

- `fuzz_gguf.c` → `gguf_open_memory` plus every accessor on the result
  (tensor list, dtype names, metadata getters, one index past the end) and it
  reads each tensor's payload bytes, so a length that escapes the mapping is a
  read ASan reports. The whole file is untrusted input.
- `fuzz_tokenizer.c` → `gguf_tokenizer_load_copy` out of the same file, then
  encode/decode/`id_for_text`. The GGUF is closed and freed right after the
  load: copy mode promises independence from the mapping, so a surviving
  pointer becomes a use-after-free instead of a silent success. Vocab, scores,
  `token_type` and merges are all attacker-controlled arrays.

- `fuzz_decknet.c` (built with `DECKNET=1` only, #532) →
  `geist_decknet_load_from_memory`, and for every file the loader accepts a
  forward pass on two images, the slots read back, the homographies replaced
  by bytes of the input and a second pass. The sparse pooling rows carry
  array indices as F32; one the loader let through would show as a bad read
  in the pass. The deterministic driver fails when fewer than 50 of its
  inputs get as far as the pass.
- `fuzz_decknet_stream.c` (`DECKNET=1` only, #533) →
  `geist_decknet_stream_push_frame` and `_set_reference` with a frame
  description out of the input (format, width, height, stride, extent) on a
  buffer of exactly that extent, optionally with homographies out of the
  input. The harness computes for itself whether the description fits the
  buffer and aborts on a wrong verdict in either direction. A third of the
  inputs also run a gating sequence (`geist_decknet_stream_set_gate`): four
  frames through a gated stream and through one without gating, which have
  to agree in every bit at threshold 0, and the same frame twice has to give
  one result at any threshold. The deterministic driver fails when fewer
  than 100 frames are accepted, fewer than 100 refused, or fewer than 100
  gating sequences take a part of their tiles.

All are entry points for libFuzzer *and* carry a deterministic PRNG driver
behind `GEIST_FUZZ_STANDALONE`, which is what lets them run in a gcc job:

| Target | Job | Cost |
| :-- | :-- | :-- |
| `make MODE=asan fuzz` (3000 runs/harness, fixed seed) | `asan-x86_64` | < 1 s, reuses that job's sanitizer tree |
| `make fuzz-libfuzzer FUZZ_SECONDS=30 DECKNET=1` (coverage-guided) | `build-test-x86_64-scalar-clang` | ~1.5 min run, ~7 M execs per parser target |
| `make MODE=asan test-decknet` (decknet tests + 3000 fuzz runs) | `asan-x86_64`, the build-test legs | a few seconds after the DECKNET=1 objects are built |

`MODE=fuzz` (asan + ubsan + `-fsanitize=fuzzer-no-link`) instruments the
library in its own build tree. Do not substitute
`MODE=asan EXTRA_CFLAGS=-fsanitize=fuzzer-no-link`: the build system does not
track flags, an existing asan tree is reused as-is, and the fuzzer runs blind.

The corpus is generated by the harness (`--seed`), not checked in, and not
persisted between runs. A nightly long run is not worth it until the corpus is
cached (`actions/cache`, one entry per target): from the same seed, 10 minutes
explore little beyond what 30 s at ~230 k exec/s already reach.

## Non-goals

- **Windows** — no supported toolchain, CI leg or release artifact exists; it is
  not a target.
- **x86 below x86-64-v3** — the shipped baseline is AVX2/FMA. AVX-512/VNNI is
  runtime-dispatched where present, with per-kernel AVX2/scalar fallbacks; no
  separate SIMD tier below x86-64-v3 is maintained.
