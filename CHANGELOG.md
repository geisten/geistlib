# Changelog

All notable changes to geist are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
once it reaches 1.0. While in 0.x, `EXPERIMENTAL`-tagged API may change in any
minor release.

Unreleased changes live as fragments in [changes/](changes/README.md); a
release folds them in here (`scripts/changelog.py`).

## [Unreleased]

### Added

- `geist_model_backend_name()` (EXPERIMENTAL): the backend a model runs on,
  which differs from the handle passed to the load when `"auto"` fell back to
  the CPU.

### Changed
- **The MoE profile cache is on by default (#621).** `GEIST_MOE_PROFILE_CACHE`
  unset now means `~/.cache/geist/moe-profile` (or `$XDG_CACHE_HOME`'s); `0`
  turns it off, and with `CI` set an unset variable stays off. On the RTX
  2080 Ti (Vulkan, profile counted on another text) Qwen4-35B-A3B decodes
  44 -> 55 tok/s and Qwen3.6-35B-A3B 70 -> 88 tok/s, both with faster prefill.
- **Layer split: the GPU stage's output rows come back by DMA (#84).** The
  split read them on the host straight out of the stage's scratch, which on
  Vulkan is the uncached BAR window (24-90 MB/s, #78). A split session now
  also gets an IO buffer (cached host memory) on the split backend; a
  device copy fills it and the host reads that. Qwen3-14B Q8_0, split 26,
  RTX 2080 Ti + 9950X, 16 interleaved cycles: prefill -3.9 % time
  ([-4.6 %, -1.5 %], 15/16 cycles faster), decode within noise; two
  cpu_x86 instances still byte-identical. `split-ab.yml` runs the split's
  tests and a parent/patch A/B on the GPU box.

- **Apple Silicon builds the Metal backend by default.** `mk/target-mac.mk`
  and `mk/target-mac-omp.mk` default to `BACKENDS="cpu_neon cpu_scalar
  metal"` on arm64 (an Intel Mac keeps the x86 pair), so a plain `make` and
  the `macos-arm64` release archive contain Metal; the release job fails if
  the archive lacks it. The backend dlopens Metal.framework: no new link flag
  for geistlib's binaries or for SDK consumers. The macOS CI legs build the
  default backends instead of an explicit list.
- **`"auto"` picks Metal on Apple Silicon**, falling back to `cpu_neon` for a
  model Metal cannot run. Metal beats `cpu_neon` on every model measured from
  SmolLM2 360M to Bonsai 2 27B on an M1 Max (prefill 5-14x, decode
  1.9-2.5x). `geist_backend_create("auto")` now creates `metal` when it is
  built in and finds a GPU, else the CPU backend as before; Linux and x86 are
  unchanged (Vulkan stays opt-in). A load on such a backend that Metal
  refuses with `GEIST_E_UNSUPPORTED` (weight formats) or `GEIST_E_OOM`
  (working-set budget, also for a probe session of the load's
  `max_seq_len`) is repeated on a `cpu_neon` backend the model owns; the
  caller's `"auto"` handle stays valid for `geist_session_create` /
  `geist_decision_create`. Explicit names never fall back;
  `GEIST_BACKEND=cpu_neon` restores the old pick. Metal's logits are not
  bit-identical to `cpu_neon`'s: tests that compare bits now name the CPU
  backend, and the cross-engine harness always passes its expected backend.
  docs/API_CONTRACT.md ("What `"auto"` picks"), docs/BACKENDS.md.
- **Metal refuses a matrix it has no kernel for at load** (Q5_0, IQ2_S,
  TQ1_0), naming the tensor, instead of failing the first prefill with
  "resolver installed no kernel". New backend cap
  `resolve_weight_complete` (geist_backend.h) marks a backend whose
  resolver refusal is final; only Metal sets it.
- **Metal DeltaNet prefill 4x faster per layer (#99).** The chunked
  delta rule (qwen35: Bonsai 2 27B, Qwen3.5) runs as seven dispatches per
  call on simdgroup MMAs, with only the state recurrence in chunk order,
  instead of 12 scalar dispatches per 64-token sub-chunk. One Bonsai layer
  at 320 / 512 tokens: 5.26 / 8.39 -> 1.28 / 1.98 ms (llama.cpp's recurrent
  kernel: 2.20 / 3.91 ms for the scan alone); Qwen3.5 4B 4.00 -> 0.83 ms.
  DeltaNet GPU time in a Bonsai prefill falls from ~1.0 to 0.25 ms per
  token. Not bit-identical (summation order): z within 1e-5 of a double
  oracle like the old kernels, greedy output and the 231-item decision
  check against llama.cpp unchanged. Shapes outside the tiling (head sizes
  not multiples of 32, conv kernel != 4) use the serial mixer.
- **Metal: PQ2_0 prefill GEMM 5-12 % faster per call, Bonsai 2 27B prefill
  7-10 % faster (#103), output bit-identical.** The MMAs of the 64x64-tile
  kernel alone reach ~10 TFLOP/s on the M1 Max; the staging between its
  barriers cost the rest. x now arrives as f16 from one conversion dispatch
  per GEMM (`cvt_f32_f16_rows`, into a grow-only private scratch, 11 MB on
  Bonsai), the weights decode through a 256-entry half4 table, and the next
  k step's codes and x are loaded before the current MMAs. ffn_up at 320
  rows: 7.95 -> 8.4 TFLOP/s. `tests/bench_metal_pq2_gemm` covers every
  Bonsai GEMM shape.

### Fixed
- **Vulkan: a destroyed model's weights leave the backend (#121).** The
  registry of device copies (host pointer -> VRAM buffer) only ever grew:
  each model loaded on one backend instance kept its weights' VRAM until
  the instance went, and a later model with a tensor at an address an
  earlier one used could find the old copy. Destroying a model's aliased
  weight buffers now removes the copies made from them. In
  `test_layer_split_int` (Qwen3-14B Q8_0, a dozen models on one instance,
  RTX 2080 Ti) split 26 now runs with every KV mode; before, F32 and INT4
  ran out of device memory.

- **The INT4 KV cache no longer breaks Qwen3 and Gemma 4 (#53, #69).** A
  4-bit K cannot hold the outlier channels a QK norm leaves in the K rows,
  rotated or not; V at 4 bits costs next to nothing. `GEIST_KV_INT4` now
  keeps K at INT8 (the INT8 layout) and packs only V: 3/4 of the INT8
  footprint instead of 1/2. `fused->attention_kv_int4` takes K as `I8
  [n_kv, n_kv_heads, head_dim]` (EXPERIMENTAL table); session snapshots
  move to version 3. A lossy cache now has a stated quality bar
  (`test_kv_quality_int`, ARCHITECTURE.md): against FP32 KV on the same
  backend, teacher-forced over 256 positions of
  `benchmark/prompts/moe-long.txt`, mean JS <= 0.01 nats and top-1 >= 85 %.
  Qwen3-0.6B, cpu_neon / Metal: INT4 0.31 / 35 % before, 0.0050 / 89.5 %
  and 0.0051 / 92.2 % now (Llama 3.2 3B 0.034 -> 0.0076, SmolLM2 0.017 ->
  0.0022). The Metal distance of #69 was two runs each far from FP32, not a
  Metal defect.
- **INT8 KV is Hadamard-rotated by default (#53).** Unrotated it misses the
  bar on QK-norm models, whose Q and K carry the outliers: Qwen3-0.6B 0.016
  nats / 82 % top-1, rotated 0.0011 / 95 % (the noise floor of another
  backend's FP32 is 0.0004 / 95 %). INT8 is the default cache of the CPU
  backends off Apple. The append now quantizes, and the attention rotates,
  a prefill chunk's rows across threads, which keeps the default path's
  speed: Pi 5, Qwen3-0.6B, 10 cycles, prefill 512 +0.3 % ([-0.2 %,
  +0.5 %]), decode within noise; 9950X cpu_x86 prefill -0.8 %, decode
  +2.0 % ([-3.5 %, +3.7 %]). `GEIST_KV_ROT=0` opts out. INT4 decode on the
  Pi is 4.6-8.1 % slower than with its 4-bit K (it reads 1.5x the cache
  bytes), the price of the bar, and still faster than INT8.
- **A family can refuse INT4 where it misses the bar
  (`transformer_family.kv_int4_instead`, #53).** Gemma 4 (a 4-bit V hurts
  there too: E2B 0.146 / 69 % with INT4, 0.029 / 87 % with INT8 against a
  0.024 / 88 % floor between two FP32 backends) gets INT8, Qwen3-MoE
  (30B-A3B: INT4 0.020 / 89 %) its F16; stderr says so once. KIVI misses
  the bar on every model measured (Qwen3 0.10, Llama 3.2 0.20, SmolLM2
  0.12) and stays an explicit experiment.

- **cpu_neon kernels no longer leak their scratch with every thread that
  ends (#100).** The q4_K/q6_K/TL1 kernels' `_Thread_local` high-water
  buffers grow through `heap_tl_grow`, which frees them at thread exit; a
  host that runs each request on a new thread leaked up to the largest
  prefill's packed activations per thread. LeakSanitizer reported them,
  so the ASan jobs failed on `test_linear_fallback_unit`. Steady state
  unchanged: the same capacity compare, no call, no allocation.
- **`make shared` builds the FFI shared library (#80).** It links
  `libgeist.so` / `libgeist.dylib` with the GEMM provider's libraries; the
  hand-written line in `examples/ffi/README.md` and CI left `cblas_sgemm`
  unresolved on Linux, and CI's FFI step piped the failure into `head`, so
  it passed without running. The step now fails with the example and
  checks for a non-empty continuation.
- **cpu_neon: the same model gives the same logits however its weights
  are mapped (#76).** The decode-time F32 linear (Gemma 4's per-layer
  `inp_gate`/`proj`) ran Accelerate's `cblas_sgemv`, which rounds
  differently with the matrix's address, so mmap-aliased and copied weights
  (`GEIST_WEIGHT_MMAP=0`) diverged (Gemma 4 E2B: last-step logits 0.77 apart
  after 24 greedy tokens). It is now a fixed-order NEON row dot: bit-identical
  in both modes, `test_awq_int` passes on cpu_neon. Decode within noise
  (bench_revision_ab, M1 Max, -7.9 % median, control +-22 %).
- **The published-embedding test states and gates its current RMSE (#56).**
  `test_published_embedding_e2e` reproduces Microsoft's BitNet-embedding
  vector to RMSE 1.01e-3 on cpu_neon since the online FP32-KV softmax
  (f78ce0f1), not the documented 8.5e-4: the reordered sum, amplified by the
  int8 activation quantization of the I2_S linears, moves single components
  by up to 1.1e-3. The test and `docs/BITNET_EMBEDDINGS_PLAN.md` say so, and
  the bound tightens from 5e-3 to 1.5e-3.
- **Audio-tower tests fail on a configured but unreadable tower (#57).**
  `GEIST_AUDIO_MODEL_PATH` pointing at a missing file, or the default path
  being a dangling symlink, made the tower parity tests SKIP, so a parity
  run reported "identical" without running. They now fail and say why; no
  tower configured still skips.

## [0.21.0] — 2026-10-19

### Added
- **Vulkan: streamed weights are copied on the transfer queue, one weight
  ahead (#78 phase 2).** Where the device has a transfer-only queue family
  (the copy engines), the copies of spilled weights into their VRAM slots
  run there and overlap the GEMMs: each streamed GEMM is a submission of its
  own that waits on a timeline semaphore for its copy, and the weight a
  chunk streamed next last time is copied into the other slot meanwhile.
  RTX 2080 Ti, Qwen3-14B Q8_0, chunk 512: every layer on the GPU 551-553 ->
  654-660 tok/s prefill, split 26 + offload 522-540 -> 616-638; decode and
  peak VRAM unchanged. On by default; `GEIST_VK_STREAM_ASYNC=0` keeps the
  copies in the batch. `stream-async.yml` measures it.
- **Offload: prefill of a split model on the GPU, decode split (#78).** A
  model split across the CPU and a discrete GPU (#49) also loads its CPU
  layers on the GPU, in host memory and streamed (`GEIST_W_HOST`,
  EXPERIMENTAL). Prefill chunks of at least `GEIST_OFFLOAD_M_MIN` rows
  (default 64 where the host has memory for that copy; `0` off) run every
  layer on the GPU and write the CPU layers' new K/V rows into their
  caches; decode stays split. Such chunks may exceed the CPU kernels' 128
  rows. RTX 2080 Ti + Ryzen 9950X, Qwen3-14B Q8_0 split 26: prefill 125 ->
  515 tok/s, decode 8.6 -> 9.1; Q4_K_M split 20: 200 -> 570, decode 12.4 ->
  13.2. Costs a host copy of the CPU layers' weights (+4-5 GB here; the
  driver refuses to import the read-only mapping). Byte-identical on two
  CPU backends with an FP32 cache (`test_layer_split_int`). A chat's next
  prompt runs on the GPU too: CPU decode steps mirror their K/V rows into
  the GPU copy.
- **`split_layers = GEIST_SPLIT_AUTO` (EXPERIMENTAL, #78): the loader picks
  the split.** As many leading layers as fit the split backend's free
  memory with their KV cache (for `max_seq_len`, else 4096 positions) and a
  reserve for its scratch; all of them on unified memory, none (no split)
  when not even one fits. `GEIST_VERBOSE` prints the plan;
  `bench_perf_sweep` takes `GEIST_BENCH_SPLIT_LAYERS=auto`.
- **benchmark/results/BONSAI-PRISM.md: Ternary Bonsai 2 27B against the
  PrismML llama.cpp fork** on the M1 Max (CPU, Metal), a Ryzen 9 9950X and an
  RTX 2080 Ti, with the int8-against-float prefill A/B runs and raw data.
- **Vulkan streams spilled weights for prefill (#78).** A weight that did
  not fit VRAM (#466) is copied into one of two VRAM slots before a
  `linear_t` of at least `GEIST_VK_STREAM_M_MIN` rows (default 32, `0` off)
  instead of being read over the bus by the shaders. Qwen3-14B Q8_0 on an
  RTX 2080 Ti (4.7 GB spilled), every layer on Vulkan, pp512: 177 -> 550
  tok/s; decode unchanged. `tests/bench_offload_cost` and
  `offload-cost.yml` measure the cost model (docs/OFFLOAD.md).
- **Layer split across two backends (#49, EXPERIMENTAL).**
  `geist_session_opts.split_backend` / `split_layers`, read at model load:
  the first N layers run on a second backend (a GPU for the layers that fit
  it), the embedding, the rest and the head on the load backend. Placement
  is fixed at load; a split model is two single-backend states of the same
  GGUF, each holding only its own layers and KV cache, and
  `transformer_run_all_layers` moves the hidden rows across once per step
  and direction. Family units and blocks are unchanged. Two CPU backends:
  byte-identical to the unsplit model (SmolLM2, Qwen3, BitNet 2B-4T,
  Llama 3.2; FP32 / INT8 / INT4 KV). RTX 2080 Ti box, Qwen3-14B Q8_0 (does
  not fit the card), 26 of 40 layers on the GPU: prefill 168 / decode 9.6
  tok/s against 88 / 5.2 CPU-only; llama.cpp `-ngl 26` 485 / 9.2, with its
  op offload off (`-nopo 1`) 145 / 9.5. Every layer on the GPU (weights past
  VRAM in host memory) prefills 1.4x faster than the split but decodes 3.5x
  slower: the split is for decode. On the M1 Max a split never beats Metal
  alone. Refused: per-layer embeddings, shared KV, DeltaNet, MTP, a
  rotated basis, AWQ, KIVI sessions, snapshots
  (`benchmark/results/LAYER-SPLIT.md`). `bench_perf_sweep` reads
  `GEIST_BENCH_SPLIT_BACKEND` / `_LAYERS`; `tools/bench_layer_split.py` and
  `vulkan-split.yml` measure it.
- **Qwen3-MoE (`qwen3moe`, Qwen3-30B-A3B) on the CPU backends (#48).** A
  family unit (`families/qwen3moe.c`) composed of Qwen3's attention and a
  new shared block, `blk_moe_ffn` (`forward/moe.c`): softmax router over
  all experts, top-k, renormalised weights, the rows routed to one expert
  gathered so its projections run as one m-row linear. The loader slices
  each 3-D expert tensor into per-expert views (`load_layer_experts`, no
  copy). Against llama.cpp `d81235049` on the same GGUF, cpu_neon: same
  top-1 on three prompts, JS 0.00005-0.0054 nats. With an FP32 KV cache,
  per-position JS against the exact reference equals llama.cpp's; cpu_x86's
  default INT8 KV cache triples it on this MoE
  (`benchmark/results/QWEN3MOE.md`). GPU backends refuse the
  model at load for now; an unsupported router (non-softmax gating, a
  shared expert) is refused by name. Tools: `tools/dump_geist_greedy`,
  `benchmark/dump_llamacpp_greedy.c`, `tools/compare_logits.py`.
- **`GEIST_W_EXACT` (`geist_weight.h`, EXPERIMENTAL).** The loader marks a
  weight whose precision must be kept (the MoE router); `cpu_x86` keeps such
  an F32 weight on its exact path instead of W8A8.
- **`make FAMILIES="..."` and `make TOWERS=0`: build only the model families
  you need (#37).** `FAMILIES` (default: all of bitnet gemma3 gemma4 llama
  qwen3 qwen35) selects which `families/<name>.c` units are compiled and
  registered; other GGUFs are refused at load ("unsupported architecture"
  with the supported list). `TOWERS=0` drops the Gemma 4 audio/vision encoder
  towers. A content stamp rebuilds the two dependent translation units on
  every change, and the archive is recreated so no deselected object lingers.
  macOS arm64, `FAMILIES=bitnet TOWERS=0`: `libgeist.a` 1.22 -> 1.07 MB,
  `examples/simple_generate` 892 -> 613 kB; BitNet logits byte-identical to the
  full build. Builds outside `make` that set no `GEIST_FAMILY_*` get every
  family.
- **research: expert usage of MoE models (#48, phase 0).**
  `tools/moe_usage/` counts the router's choices per layer inside llama.cpp
  and measures how much of them a profiled hot set serves on held-out text.
  At 18.3 % of the experts (Strata's reference point, 50 %): Granite 3.1
  3B-A800M 40 %, OLMoE-1B-7B 41 %, Qwen3-30B-A3B 54 %. Result:
  `benchmark/results/MOE-EXPERT-USAGE.md`.
- **`make fetch-gemma3-model` (#37).** google/gemma-3-270m-it Q4_K_M from
  lmstudio-community at a pinned revision, SHA-256 checked like the other
  fixtures, so the Pi 5 and geist-vulkan A/B runners can measure Gemma 3.
- **Decision prefix scoring (#5, EXPERIMENTAL, `DECISION=1 DECISION_CONTEXT=1`).**
  `geist_decision_prefix_prepare` prefills a shared context once and keeps
  the session's complete snapshot (KV rows, DeltaNet conv and recurrent
  state, positions, pending logits); `geist_decision_score_from_prefix`
  restores it and prefills only the question. Bit-identical to prefilling
  prefix and question in a fresh session; DENSE and FP32 KV cache only, with
  the snapshot budget checked before allocation. Qwen3.5 0.8B on an M1 Max,
  per question with a two-chunk prefix: 4.1x faster on CPU, 6.8x on Metal.
  New queries `geist_decision_prefix_available`, `_supported`,
  `geist_decision_prefill_chunk`, `geist_decision_prefix_get_info`; the
  decoder vtable gains the optional `prefill_geometry` hook at its end.
  `DECISION_CONTEXT=0` (default) keeps the symbols as stubs.
- **Repetition control in the sampler: `repeat_penalty`, frequency /
  presence penalties and DRY (#695, EXPERIMENTAL).** New
  `geist_session_opts` fields `repeat_penalty`, `repeat_last_n`,
  `frequency_penalty`, `presence_penalty`, `dry_multiplier`, `dry_base`,
  `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`,
  `n_dry_sequence_breakers`, appended to the struct and all off when zero: a
  zero-initialized struct decodes bit for bit as before (logit and token
  hashes unchanged on Qwen3 0.6B and Gemma 3 270M, greedy and sampled).
  The arithmetic is llama.cpp's `penalties` and `dry` samplers (pinned
  `2d8d612e4`), applied in its order before top-k / top-p / temperature;
  greedy decoding takes the argmax of the penalized logits. The history is
  every text token in the session's context (prompt, decoded and prefilled
  tokens, as llama.cpp's server accepts its prompt), tracked per position so
  truncate, reset, the speculative rewind and snapshots carry it (snapshot
  format version 2). DRY sequence breakers are strings (default
  `"\n" ":" "\"" "*"`), matched against the vocabulary at session create the
  way llama.cpp does and handed to the architecture through a new optional
  `set_dry_breakers` slot at the end of `geist_arch_ops_decoder`. Qwen3 0.6B
  Q4_K_M at temperature 0, "Write a poem about the sea.": "The sea is a
  metaphor for the human soul." repeated without end; with
  `repeat_penalty = 1.1` it writes on. The struct grew: binaries built
  against older headers must be rebuilt. `examples/simple_generate` takes
  `--repeat-penalty`.
- **`tools/convert_hf.py`: reproducible Hugging Face → GGUF conversion with a
  quality gate (#623).** `convert` takes a pinned HF commit through llama.cpp's
  converter at the protocol pin (`2d8d612e4`), optionally `llama-quantize`, and
  writes a manifest with the sha256 of every input, the converter commit, its
  Python dependencies and the output hash; `--check-determinism` converts twice
  and fails unless the files are byte-identical. `gate` compares the
  candidate's perplexity with the source precision through `eval_geist` on a
  fixed public-domain text (`tools/data/ppl_alice.txt`), honouring the model's
  BOS, against documented bounds per quantization (wider below 2 B
  parameters). `manifest` turns a gated manifest into a geist-runtime catalog
  entry. Verified on Qwen3 0.6B (BF16 / Q8_0 / Q4_K_M) and Gemma 4 E2B
  (BF16 / Q8_0): all conversions reproducible, Q8_0 within 0.3 % of the
  source; the `convert-gate` workflow runs SmolLM2 135M end to end. The gate
  found #674 (Gemma 3 270M logits) and #675 (Q5_0 weights).

- **`geist_session_cancel`: stop a prefill from another thread (#628).**
  EXPERIMENTAL, in `geist_util.h`. Safe from any thread; a prefill checks
  before each sub-batch (the session's `m_max` positions) and a `decode_step`
  before it starts, and the call that sees the request returns the new status
  `GEIST_E_CANCELLED`. The prefill keeps the sub-batches it finished
  (`geist_session_length`) and leaves no logits pending; a request made while
  no call runs stops the next one, so a cancel racing the start of a prefill
  is not lost. Architectures opt in through a new optional `bind_cancel` slot
  in `struct geist_arch_ops_decoder`. A chat UI's stop button no longer waits
  for the whole prompt. Test: `test_session_cancel_unit`, also on the TSan leg.
- **`geist_backend_memory_info`: how much device memory a GPU backend has
  left**. EXPERIMENTAL, in `geist_util.h`, through a new optional
  descriptor callback `memory_info`. Reports the heap weights and KV caches
  are placed in (`total_bytes`), what a new allocation can still get
  (`free_bytes`), whether that number counts every process on the device
  (`device_wide`) and whether the heap is system RAM (`unified_memory`). A
  runtime that sized the context window from system RAM gave Gemma 4 E2B a
  131072-token window on an 11 GiB RTX 2080 Ti (5.7 GB of KV cache); it can
  now size it from the device. Vulkan enables `VK_EXT_memory_budget` where
  the device has it and reports the driver's budget minus usage (other
  processes included), else the heap minus this backend's own allocations;
  Metal reports the recommended working set minus `currentAllocatedSize`;
  CPU backends return `GEIST_E_UNSUPPORTED` (their memory is system RAM, which
  the caller queries from the OS). `GEIST_HAS_BACKEND_MEMORY_INFO` is defined
  with it, so a consumer pinned to an older engine can still build. Test:
  `test_backend_memory_info_unit` (vulkan-gpu CI leg).
- **GGUF Q5_0 weights load and run (#675).** `llama-quantize ... Q4_K_M`
  keeps some tensors of small models in Q5_0 (ggml type 6), and the loader
  refused them (`'blk.0.attn_q.weight' has unsupported dtype Q5_0`). New
  `GEIST_DTYPE_Q5_0` in `geist_types.h`, appended after `GEIST_DTYPE_PQ2_0`
  (value 23) so no published dtype value moves; `GEIST_DTYPE_COUNT` grows by
  one. There is no native kernel yet: cpu_scalar runs the reference,
  cpu_x86 the multi-threaded generic dequant linear, cpu_neon the dequant
  trampolines, and Vulkan installs its host path (refused under
  `GEIST_VK_STRICT=1`); Metal resolves nothing for it and the first linear
  fails with `linear_w: backend resolver installed no kernel`. Token
  embeddings in Q5_0 dequantize on the host. Qwen3-0.6B quantized to Q5_0
  by llama-quantize: perplexity 24.65 against 24.01 for BF16 (llama.cpp:
  23.39 / 22.99). Vulkan's host linear (all dtypes without a shader) now runs
  `geist_linear_ref` split over OpenMP threads, on host copies of x and y
  rather than reading the mapped buffers (BAR-resident when the device has
  a BAR window) once per output row, single-threaded. That model's 8-token
  prompt plus 16 decoded tokens did not finish in 20 minutes before and
  takes 83 s now, on a loaded host; most of what is left is per-linear
  overhead, not the dot products. Test: `test_q5_0_unit`.

### Changed
- **cpu_neon: PQ2_0 prefill on int8 SDOT tiles (#82).** The x8 M>1 PQ2_0
  linear quantizes the activations to int8 and runs 4-token SDOT tiles, as
  decode does, instead of dequantizing the weights for SGEMM. Ternary Bonsai
  2 27B on an M1 Max, pp512: 15.0 -> 31.3 tok/s; decode unchanged; 64 of 64
  greedy tokens identical to the SGEMM path. `GEIST_PQ2_0_SGEMM_PREFILL=1`
  restores dequant + SGEMM (benchmark/results/BONSAI-PRISM.md).
- **cpu_x86: PQ2_0 prefill on AVX-512 VNNI register tiles (#85).** Hosts
  with AVX-512 VNNI run the PQ2_0 M>1 linear on 4 x 4 register tiles of
  `vpdpbusd` int8 dot products instead of the AVX2 path (bind order AMX >
  VNNI > AVX2). Ternary Bonsai 2 27B on a Ryzen 9 9950X, pp512: 35.7 -> 58.1
  tok/s; decode unchanged; 64 of 64 greedy tokens identical to the forced
  AVX2 path, last-step KL 8.0e-5 (benchmark/results/BONSAI-PRISM.md).
- **Metal: PQ2_0 prefill GEMM on 64 x 64 tiles (#77).** Each simdgroup
  computes a 32 x 32 block, so one dequantized weight tile serves twice the
  rows. M1 Max, Bonsai 2 27B shapes at 320 rows: ffn_up -4.8 %, attn_qkv
  -5.7 %, ffn_down -0.9 % per GEMM; output byte-identical.
  `tests/bench_metal_pq2_gemm` times the PQ2_0 GEMM per shape.
- **Metal prefill on Bonsai 2 27B 14-16 % faster, now ahead of Prism's
  llama.cpp fork (#77).** Prefill command sequences commit a buffer every
  16 dispatches instead of 192: the same kernels run ~15 % faster in short
  buffers on the M1 Max (`GEIST_METAL_PIPELINE_PREFILL=N` overrides; decode
  keeps 192). The dense F32/F16/BF16 prefill GEMM stages 64 k per barrier
  (qwen35 alpha/beta 0.57 -> 0.21 ms per call) and the Hadamard rotation
  runs in registers and simd shuffles (3.3x per call); both are
  byte-identical to the old kernels, and Bonsai / Gemma 4 E2B logits are
  byte-identical end to end. `bench_revision_ab`: prefill at 664 / 1245 /
  2406 tokens -14.8 / -15.9 / -16.1 % (FP32 KV), decode -6 to -9 %.
  `GEIST_METAL_PROFILE` now also reports per-command-buffer GPU time.
- **Metal prefill flash attention is 4-5x faster per call (#91).** The
  prefill kernels (`attention_flash_sg_f16`, `attention_flash_sg8_f16`)
  ran at 0.8-0.95 TFLOP/s on the M1 Max, the part of a long prompt's
  prefill that grew with its length. One MSL template over head_dim
  (`attention_flash_d<hd>`, the head_dims the old pair covered) replaces
  them, with llama.cpp's structure (whole 8x8 score tiles per simdgroup,
  softmax on all lanes, 64-key blocks) plus 16 query rows per threadgroup
  and O in registers. Per call, m = 320 rows, F16 KV: Bonsai 2 27B at 2k /
  8k rows 16.2 / 71 -> 3.0 / 12.4 ms (llama.cpp 3.5 / 13.9), Gemma 4 E2B
  sliding 1.64 -> 0.39 ms (0.40), global head_dim 512 at 8k 44.5 -> 7.9 ms
  (39.9). End to end (`bench_revision_ab`, FP32 KV): Bonsai prefill at
  664 / 1245 / 2406 tokens 99 / 99 / 97 -> 101 / 100 / 102 tok/s, flat in
  length; Gemma 4 E2B at 2k / 4k / 8k 1035 / 718 / 558 -> 1426 / 1074 /
  1011 tok/s. Decode unchanged. Same arithmetic contract (f16 operands,
  f32 scores, softmax and accumulation), not bit-identical: greedy tokens
  and decisions unchanged on both models, logits within 2.5e-3 (Bonsai) /
  0.26 (Gemma, 1 % of the row's largest logit). The kernel needs 64 cache
  rows; smaller caches take the scalar kernel (from 32 before).
  `tests/bench_metal_flash_attn` times one call.
- **Metal decode on an F32 KV cache no longer converts the cache to f16
  every token (#64).** The split-KV decode kernels read the F32 cache and
  round each element to half as they load it (`attention_dec_f32kv`,
  `attention_dec512_f32kv`, the same source as the F16 kernels), instead
  of a `kv_append_rows_f16` pass over every live row per layer and token.
  Logits are byte-identical (Bonsai 2 27B, Gemma 4 E2B, SmolLM2; ragged
  chunks, decode, snapshot restore, truncate). M1 Max: the decode
  attention call at 8k rows 1.36-1.46 -> 1.11-1.20 ms on Bonsai shapes;
  Gemma 4 E2B FP32-KV decode at 8k 8.4 % faster (A/B, 10/10 cycles),
  Bonsai within noise. Prefill keeps the per-call staging: 1-5 % of the
  flash call, where both direct-read flash kernels tried were slower.
  `bench_perf_sweep` loads the model for its longest run, so sweeps past
  ~4000 tokens work.
- **`make vulkan-shaders` is pinned to one glslc, and CI checks the
  SPIR-V headers.** The committed `*_spv.h` are compiler output; another
  glslc rewrites dozens of them. The target now refuses any glslc but
  Debian 13's package 2025.2-1 (`GLSLC_VERSION` in `mk/backend-vulkan.mk`;
  `GLSLC_VERSION_CHECK=0` overrides), and the Vulkan CI job regenerates
  every header with it and fails on a diff. The rmsnorm shaders write out
  the `fma()` their shipped SPIR-V already used (the pinned compiler no
  longer contracts on its own); `add_f32`/`mul_f32` share `ew3.glsl`.
- **Qwen3-MoE gets an F16 KV cache; the CPU backends have one (#48).**
  A model family can now name the KV cache a session gets under AUTO
  (`transformer_family.kv_auto`). It ranks after an explicit `kv_mode` and
  the `GEIST_KV_*` variables and before the backend's default; F16 falls
  back to FP32, never to a quantized cache. `qwen3moe` asks for F16. On
  this MoE, INT8 KV tripled the per-position divergence from the exact
  reference: on cpu_x86, mean JS 0.0060 with INT8 vs 0.0018 with F16, at
  the same decode speed. cpu_scalar, cpu_neon (vcvt) and cpu_x86 (F16C) now
  read an F16 cache. They switch to it only on request: the new
  `caps.kv_f16_by_default` (Metal, Vulkan) marks the backends that turn
  AUTO into F16 on their own, so dense models keep their defaults.
- **cpu_x86: a repacked Q4_K matrix no longer stays resident twice.** The
  Q4_K kernels read only the repack, so it is marked `GEIST_W_RAW_COLD` and
  the loader drops the source pages (#729). 9950X peak RSS, logits byte-
  identical: Llama 3.2 3B Q4_K_M 4.0 -> 2.9 GB, Qwen3-30B-A3B 31.1 -> 17.4 GB.
- **The last family names leave shared code (#37).** Prism rotation support,
  the large-model prefill chunk and the audio/vision towers are now family
  capabilities (`rotation`, `prefill_delta`, `towers` in
  `families/<name>.c`) instead of `"qwen35"` / `"gemma4"` string compares in
  `rotation.c`, `prefill_tuning.c` and `engine/model.c`. The engine asks the
  architecture through a new optional decoder hook,
  `geist_arch_ops_decoder.supports_towers`, appended at the end of the
  EXPERIMENTAL vtable (existing offsets unchanged). No behaviour change:
  long-prompt logits of Qwen3.8-27B, Ternary-Bonsai-2-27B and Qwen3.5-0.8B
  byte-identical to `main`; Gemma 4 still attaches the audio tower and
  Qwen3 still refuses it, with identical output.
- **Metal prefill no longer slows down off multiples of 32 / 8 rows
  (#35).** The interior fast GEMM kernels (every quant template, Q4_K,
  Q6_K, F32) and the flash attention handle a ragged last tile themselves:
  they clamp the input row and write only the valid rows. Before, any
  other row count took the bounds-checked GEMM and the scalar attention.
  Qwen3 0.6B Q8_0, M1 Max, prefill ms main / now: 8 tokens 26 / 16,
  16 tokens 27 / 17, 48 tokens 29 / 18, 63 tokens 34 / 19.5 (64 tokens
  19), 65 tokens 37 / 23, 80 tokens 36 / 24. Full tiles are unchanged.
- **Model families are units composed of shared blocks (#37).** Each family
  (BitNet, Llama, Qwen3, Gemma 3, Gemma 4, Qwen3.5) is one file,
  `src/archs/transformer/families/<name>.c`, holding its metadata, geometry
  and layer order; `forward/blocks.{h,c}` holds the family-free blocks it
  composes. The generic `layer_attn.c` / `layer_ffn.c` stages and their
  per-family flags are removed. No public API change. Output byte-identical
  to the previous engine on every family checked (cpu_neon, cpu_scalar,
  Metal, all KV modes, the Qwen3.8-27B MTP block; Vulkan tests on an RTX
  2080 Ti), and speed within the A/B resolution on a Pi 5, Ryzen 9 9950X,
  RTX 2080 Ti and M1 Max. Removing a family now touches four places.
  `GEIST_PROFILE_FORWARD` keeps per-layer attention / FFN / PLE times; the
  old stages' per-op breakdowns are gone. A GGUF whose BitNet family carries
  a `geglu` activation key is now refused at load instead of running
  unfused.
- **Linux: geistlib respects container CPU limits (#27).** The parallel team
  was one thread per host CPU even inside `docker run --cpus=4` or under
  `taskset`, so CFS throttled the cgroup every period. geist_par now caps
  its team at the affinity mask and the cgroup quota (v2 `cpu.max`, v1
  `cfs_quota_us`, rounded up), unless `OMP_NUM_THREADS` is set. AMD 9950X
  in a `--cpus=4` container, Qwen3.5 4B Q4_0: prefill 62–75 -> 232–241
  tok/s, decode 2.3–5.3 -> 20.6–21.7 tok/s.
- **Pi 5 / cpu_neon: Q8_0 prefill 2.3-2.6x faster (#7).** The W8A8 M>1 kernel
  ran one output row at a time and reduced every 16-byte SDOT to a scalar.
  A register-tiled kernel now runs 4 rows x 8 tokens on `vdotq_laneq_s32`
  (8 independent int32 chains, weights transposed once per block).
  Raspberry Pi 5, Qwen3 0.6B Q8_0: prefill 128 tokens 77 -> 203 tok/s,
  512 tokens 69 -> 156 tok/s (llama.cpp 215 / 188); decode unchanged.
  `GEIST_Q8_0_SDOT_PREFILL=0` keeps the old kernel.
- **bench: BitNet 2B-4T baselines re-measured against pinned bitnet.cpp
  commits (#29).** Pi 5: decode (32p) 19.16 vs 9.44 tok/s (2.03x), prefill
  (512p) 47.1 vs 47.5 (0.99x) against bitnet.cpp `01eb415`. 9950X: 132.9 vs
  58.3 (2.28x) and 975 vs 720 (1.35x) against `0b341e582`. bitnet.cpp's
  main is ~30x slower on the Pi's I2_S path, and upstream llama.cpp
  `d81235049` cannot load I2_S. `bench_reproduce.py --record` now stores
  each baseline's commit and its llama.cpp build, and refuses a run without
  them.
- **Apple CPU: Q4_K prefill about 30 % faster, a register-tiled SDOT kernel
  (#16).** The ntile4 Q4_K prefill kernel formed one 16-byte dot product
  per (row, token) and reduced it to a scalar. The new kernel accumulates 4
  weight rows at once with `vdotq_laneq_s32` over 8 tokens, and the
  gate/up pair runs through it. M1 Max, pp512, 3 rounds: Gemma 4 E2B
  Q4_K_M 159-166 -> 206-215 tok/s, Llama 3.2 3B Q4_K_M 99-109 -> 142-144
  tok/s; decode unchanged. Results are bit-identical to the old kernel.
  `GEIST_Q4K_SDOT_PREFILL=0` keeps it.
- **cpu_neon: decode-time F32 GEMVs use all threads (#16).** A large F32
  linear at M=1 ran Accelerate's sgemv on the calling thread. From 256K
  weights it now splits its output rows across the threads. Gemma 4's
  per-layer F32 gates (2 x 1536 x 256 a layer): `gate_lin` -34 %,
  `proj_lin` -20 % on the M1 Max, Gemma 4 E2B decode about -3 to -6 %.
- **cpu_neon: Q4_K/Q6_K decode GEMVs split their rows statically at every
  size (#16).** Below 4096 output rows they handed out 4-row chunks through
  one shared atomic counter, a leftover of OpenMP's `schedule(dynamic, 4)`.
  M1 Max decode, 3 alternating rounds: Llama 3.2 3B Q4_K_M 36.1-36.7 ->
  40.2-42.0 tok/s, Gemma 4 E2B Q4_K_M 40.6-40.8 -> 45.3-46.6 tok/s.
- **INT8 attention no longer depends on reciprocal math (#4).** Its query
  quantization, lrintf(q / (amax / 127)), compiles with
  `-fno-reciprocal-math` in every kernel and reference TU. gcc at
  `-O1 --coverage` had turned one division into a multiply in one TU and not
  another, and codes next to a .5 boundary rounded differently: up to 7.6e-3
  of the scale.
- **x86 prefill 4–11 % faster on every tiled format: the activations are
  prepared once per GEMM.** The tiled int8 GEMM (#18) unpacked and
  transposed the activation tile again for every weight window. One
  parallel pass now prepares them per K block, and every window reads
  them. AMD 9950X, prefill 512 against the parallel quantization:
  Qwen3.8 27B Q4_0 -4 %, Qwen3.5 4B Q4_0 -4 %, Gemma 4 E2B Q4_K_M -8 %,
  Llama 3.2 3B Q4_K_M -11 % (-16 % at 128). Same integer sums; long
  prompts go in blocks of 512 rows (at most 12 MB of prepared
  activations at K = 17408).
- **Apple CPU prefill on Q4_K models about 30 % faster (#16).** Two
  changes on the M1 Max (cpu_neon):
  - Full prefill chunks stay on the int8 SDOT kernels. Before, each
    64-row weight tile was dequantized to FP32 for Accelerate's sgemm.
    Over 3 alternating rounds the int8 path ran +22 % on Gemma 4 E2B
    Q4_K_M (pp512) and +18 % on Llama 3.2 3B Q4_K_M. Its logits are as
    close to the cpu_scalar oracle or closer (Gemma KL 0.00014 against
    0.0012).
  - The GELU (Accelerate `vvtanhf`) runs on all threads in blocks instead
    of one thread: Gemma 4 E2B prefill -8 % on its own.
  Decode is unchanged.
- **Metal prefill on Q4_K_M models 15–40 % faster: a new Q6_K GEMM (#17).**
  The Q6_K simdgroup GEMM stepped K by 8 with two barriers per step, and a
  quarter of the threads dequantized. Full 64 x 32 tiles now take
  `matmul_q6k_mm_sg_fast`, the Q4_K fast kernel's structure on Q6_K blocks.
  M1 Max, pp512, 3 alternating rounds: Gemma 4 E2B Q4_K_M 841–996 ->
  1007–1283 tok/s, Llama 3.2 3B Q4_K_M 543–585 -> 621–978 tok/s (noisy
  host). Same half products and float accumulation order, so the logits
  are bit-identical. `GEIST_METAL_Q6K_MM_FAST=0` keeps the old kernel.
- **x86 prefill on Q4_K models 14–15 % faster: the activations are
  quantized on all threads.** The tiled k-quant GEMMs (Q4_K, Q5_K, Q6_K,
  #18) quantized their Q8_Kx4 activations on one thread before the GEMM ran
  on all of them. AMD 9950X, prefill 512: Llama 3.2 3B Q4_K_M 916 -> 775 ms,
  Gemma 4 E2B Q4_K_M 1063 -> 886 ms; decode unchanged. Each group of 4 rows
  is independent, so the result is bit-identical.
- **x86 prefill without thread settings up to 30 % faster: one thread per
  physical core.** With SMT, the default prefill team was every logical
  CPU. After the tiled kernels (#18) the SMT siblings cost more than they
  add. AMD 9950X, pp512, no thread variables set, before / after:
  Qwen3.5 4B 470 / 518 tok/s, Gemma 4 E2B 547 / 707 tok/s (Qwen3.8 27B
  about +4 % at 16 against 32 threads); decode unchanged. This is the rule
  decode already had; `OMP_NUM_THREADS` and `GEIST_PREFILL_THREADS` still
  decide when set.
- **x86 prefill on Q4_0 models about 2x faster: the tiled int8 GEMM covers
  Q4_0, Q4_1 and Q5_K (#18).** On AVX-512 VNNI hosts, Q4_0 / Q4_1 weights are
  read from the GGUF bytes into the same int8 tiles; the per-32-block scales
  of weights and Q8_0 activations stay per block, so the integer block sums
  are the register-tile kernel's. AMD 9950X, prefill 512: Qwen3.5 4B Q4_0
  2022 -> 986 ms, Qwen3.8 27B Q4_0 13094 -> 5074 ms (about 101 tok/s;
  llama.cpp 54); decode unchanged. Logits stay as close to the cpu_scalar
  oracle as before.
- **x86: Q6_K prefill from the GGUF bytes, no W8A8 predecode on AVX-512
  VNNI (#18).** The tiled int8 GEMM now covers Q6_K too, at the speed of
  the predecode GEMM it replaces, so those hosts no longer keep the 1.5 B/wt
  W8A8 copy of every Q6_K weight. AMD 9950X resident memory: Gemma 4 E2B
  Q4_K_M 3308 -> 2922 MB, Llama 3.2 3B Q4_K_M 4839 -> 3685 MB; Llama 3.2 3B
  prefill 512 -1.6 %.
- **x86 prefill on Q4_K models 24–31 % faster: a tiled int8 Q4_K GEMM
  (#18).** On AVX-512 VNNI hosts, Q4_K weights are unpacked once per K block
  into int8 tiles and multiplied by an 8x16 VPDPBUSD microkernel (port of
  llama.cpp's tiled k-quant matmul, d834d44e6). AMD 9950X, pp512: Gemma 4
  E2B Q4_K_M 527 -> 694 tok/s, Llama 3.2 3B Q4_K_M 379 -> 547 tok/s, ahead
  of llama.cpp (633 / 509); decode unchanged.
- **x86 release builds: Qwen3.5 prefill about twice as fast (#12).** The
  BLAS-free native GEMM of the release binaries had no SIMD path on x86, so
  the gated-DeltaNet prefill ran its sgemm calls scalar. AVX2/FMA kernels
  (x86-64-v3, the target's baseline) bring it to the OpenBLAS build's level:
  AMD 9950X, Qwen3.5 0.8B Q8_0 prefill 512 966 -> 431 ms (-56 %), Qwen3.5 4B
  Q4_0 -33 %; decode unchanged. Builds linking OpenBLAS are not affected.
- **Releases are downloaded from geisten.net, not GitHub; no more
  BitNet-embedded binaries.** Development and releases moved to
  git.geisten.net; github.com/geisten/geistlib is the public mirror and gets no
  new releases. The SDK archives, slim CLIs and `SHA256SUMS` are at
  `https://geisten.net/download/geistlib/<tag>/` (`latest/` for the newest).
  The `geist-bitnet-*` CLIs with the model folded in (1.1 GB each) are no
  longer built: the slim CLI plus the BitNet GGUF from Hugging Face does the
  same, and the apps download their models themselves. Releases no longer
  carry Sigstore build-provenance attestations; verify against `SHA256SUMS`.
- **CI: no self-hosted runner on this public repository.** A pull request can
  edit a workflow to target any runner attached to the repo, and a job-level
  `if:` guard is part of the file it edits. The Pi 5, native AVX-512 and
  Vulkan-GPU workflows (`pi5`, `pi5-ab`, `pi5-decision`, `native-avx512`,
  `vulkan-ab`, `cross-engine-campaign`, and `ci.yml`'s `vulkan-gpu` job) moved
  to git.geisten.net (self-hosted Gitea; now `.gitea/workflows/` of the
  private primary repository, see `docs/HARDWARE_CI.md`),
  which checks this repo out at a ref: nightly on `main`, on demand for a
  branch or a reviewed PR. `vulkan-gpu` no longer runs on branch PRs.
- **Vulkan prefill for head_dim 96 and host-visible scratch pools (#739).**
  head_dim 96 (BitNet b1.58-large) gets the tensor-core attention kernel
  instead of the one-row-per-query fallback, and a host-visible scratch pool
  now grows its prefill chunk up to 512 while the BAR window holds it, as a
  device-local pool already did. BitNet b1.58-large TQ2_0 on an RTX 2080 Ti:
  pp512 6190 -> 13180 t/s, pp1024 4690 -> 11910 t/s (llama.cpp v0.6.0:
  14070 at pp512). Models with a device-local pool are unchanged.
- **The llama.cpp reference moves to v0.6.0 (`d8123504`, was `2d8d612e`).**
  The cross-engine campaign, the Apple performance guard and the HF → GGUF
  converter run at the release; convert-gate needs numpy 2.2 for its
  gguf-py. The AMD 9950X and RTX 2080 Ti matrix columns are re-measured
  against it (`benchmark/results/MATRIX.md`): v0.6.0 is 15–20 % faster in CPU
  prefill, and geist's Vulkan prefill now leads or ties on every model but
  TQ2_0.
- **cpu_neon in a macOS VM uses the Linux kernel set, and Apple decode keeps
  a spare core only from 6 P-cores up (#456).** The hosted `macos-15` runner
  is an `Apple M1 (Virtual)` guest with 3 cores and no AMX: Accelerate's sgemm
  runs at NEON fp32 speed there (84-112 GFLOP/s per thread, against
  200-256 GOP/s of int8 SDOT). The Apple kernel defaults assume AMX
  (dequant + `cblas_sgemm` prefill from m = 64, predecoded Q4_K/Q6_K layouts,
  the interleaved Q6_K decode GEMV), so the hosted runner measured them at
  NEON speed. `hw_probe` now reads `kern.hv_vmm_present` into
  `is_virtual_machine`, and a guest gets the Linux defaults; bare-metal Macs
  keep the Apple ones, and every `GEIST_*` policy variable still overrides.
  Decode left one P-core idle on every Apple host (7 of 8 threads measured
  best on the M1 Max). On 3 cores that leaves 2 threads for a GEMV that is
  compute-bound per core, so the spare now starts at 6 P-cores. Hosted M1 VM,
  Gemma 4 E2B Q4_K_M, `mac-ab` (main vs this change, 3 interleaved cycles):
  prefill 29.1 / 27.2 / 25.2 / 23.6 -> 61.8 / 60.7 / 55.9 / 47.0 tok/s at
  128 / 256 / 512 / 1024 (+99 to +123 %), decode 11.9 / 12.5 / 10.5 / 9.1 ->
  16.9 / 13.4 / 11.9 / 10.6 (+8 to +41 %). A second job measured pp512 24.2 ->
  49.5 and tg64 8.2 -> 9.7 (2 cycles x 10 samples), with llama.cpp at 57-77
  and 19-22 in the same job. The bare-metal M1 Max cell
  (`CROSS-ENGINE-APPLE-M1MAX.md`) is unchanged by construction and was not
  re-measured.

- **Vulkan decode attention reads each K/V row once per GQA group (#475).**
  The flash-decoding partial pass (`attn_part_f16`, n_q == 1, f16 KV, more
  than 192 keys) ran one workgroup per (128-key chunk, q-head), so every
  q-head of a group re-read its kv-head's cache. It now runs one workgroup
  per (key span, kv-head, batch of up to 4 q-heads) and scores each K/V row
  against all q-heads of the batch; spans start at the sliding window's
  first key and walk 16/32/64-key tiles with an online softmax, sized so the
  dispatch still fills the GPU with few kv-heads. Two variants
  (`attn_part_g2_f16` for groups of 1-2, `attn_part_f16` for larger ones,
  in batches of 4). `attn_comb` merges the spans in parallel per dim block
  with subgroup reductions; the partial layout is now acc `[head][span][hd]`
  followed by `(m, l)` `[head][span][2]`. RTX 2080 Ti, 3072 context, 2
  alternating rounds: attention partial pass per call Qwen3 0.6B 46.6 ->
  32.4 us, Gemma 4 E2B 32.0 -> 18.0, Llama 3.2 3B 68.9 -> 38.8, Qwen3.5 4B
  77.5 -> 40.4; decode tok/s at 3072 Qwen3 0.6B 246 -> 268 (+9 %), Gemma 4
  E2B 145 -> 153 (+5 %), Llama 3.2 3B 124 -> 136 (+10 %), Qwen3.5 4B 113
  -> 116 (+3 %); 512 context unchanged within noise. Greedy tokens equal
  main's at 1000 and 3000 context on all four models.

- **CI: the self-hosted GPU steps take the machine-wide GPU lock (#706).**
  `scripts/gpu-lock.sh` (sourced at the top of a step) takes the same
  `flock` on `$GEIST_GPU_LOCK` (default `/tmp/geist-gpu.lock`) as
  geist-runtime's `scripts/test-gpu.sh`, waits up to an hour, and logs load
  and GPU memory. Used by `ci.yml`'s two vulkan-gpu steps, `vulkan-ab.yml`
  and GPU cross-engine campaigns; builds and CPU campaigns stay outside it.

- **Qwen3.5 sessions get the device-local scratch pool and the 512-row
  prefill chunk on Vulkan (#467).** `scratch_device_wanted` kept every model
  with a DeltaNet mixer or an attention output gate on the host-visible pool,
  whose chunk the 256 MB BAR window held to 128 rows (`GEIST_M_MAX=512`
  spilled the pool into system memory: ~1000 t/s). The DeltaNet host oracle
  maps only the `dn_scratch_*` slabs and the recurrent state, buffers of
  their own, not pool slots; the gate's host loops over `scratch_q` /
  `scratch_attn` run only without the backend's `attn_qgate_split` /
  `sigmoid_mul`. The predicate now asks exactly that, so the pool goes
  device-local and the auto-chunk growth of #671 takes the chunk to 512,
  measured best for every qwen35 model (256 is 10-25 % slower). RTX 2080 Ti,
  mean of two alternating rounds: Qwen3.5-4B Q4_0 pp512 2002 -> 3475 t/s
  (+74 %), pp1024 1966 -> 3361, pp2048 1945 -> 3284; Qwen3.5-0.8B Q8_0
  pp512 9060 -> 15448 (+71 %); Ternary-Bonsai-2-27B PQ2_0 500 -> 633
  (+27 %). Decode, Gemma 4 E2B and Llama 3.2 3B unchanged; CPU-vs-Vulkan
  logits as before.
- **Vulkan: Q4_0 / Q8_0 / Q4_1 / Q5_K prefill GEMMs on the 128 x 128
  tensor-core frame, narrow Q8_0 GEMMs as batched matvecs (#467).** The
  PQ2_0-frame body that runs Q4_K / Q6_K / TQ2_0 / F32 gains A stages for
  the legacy 32-element blocks (Q4_0 and Q8_0 in their struct-of-arrays
  layout, Q4_1 in its native block) and Q5_K, each also single-buffered for
  GEMMs of more than 64 workgroups. `vk_linear_cm_route` moves Q5_K there
  from n_out x m >= 5 x 2^16 like Q4_K / Q6_K, and the legacy types from
  7 x 2^16, below which their 64 x 64 tile stays faster. Qwen3.5's 16- and
  32-row DeltaNet alpha / beta projections (Q8_0) fit no tensor-core tile
  and ran on the register-tiled `matmul_q8_0`, 4 x 4 workgroups each walking
  the whole k range: 192 calls per 4B pp512 at 118 us. A Q8_0 GEMM of at
  most 2^15 outputs, including an m % 16 tail, now runs as a matvec per
  batch row (`matvec_q8_0_mt`, 12 us). Existing shaders compile to
  byte-identical SPIR-V. RTX 2080 Ti, pp512 (chunk 128), mean of two
  alternating rounds: Qwen3.5-4B Q4_0 1469 -> 2004 t/s (+36 %),
  Qwen3.5-0.8B Q8_0 7230 -> 9052 (+25 %), Qwen3-0.6B Q8_0 12382 -> 18073
  (+46 %); Gemma 4 E2B Q4_K_M (5671 -> 5659), BitNet b1.58-large TQ2_0
  (6088 -> 6090) and decode unchanged.
- **Weight loading: the loader's storage intent decides what the weight arena
  holds (#468).** The arena-skip rule of backends that copy weights to the
  device (`caps.weights_device_copy`, Vulkan) was a size proxy ("2-D and at
  least 1 MiB"), evaluated again by the capacity pre-scan. Each load call now
  says what the tensor is for — bound by kernels (norms, biases, conv taps),
  a matrix behind `resolve_weight`, or a lookup-only table — and only the
  first kind is copied into the arena; matrices of any size and lookup tables
  alias the GGUF mapping. The arena now grows in 32 MiB chunks when a tensor
  does not fit, so its size no longer has to be predicted on a device-copy
  backend; elsewhere the pre-scan still sizes one chunk for the whole model.
  A small half-precision matrix widened to F32 is no longer staged in the
  arena a second time, and on Vulkan its F32 copy lives in host memory the
  backend uploads from, as `per_layer_model_proj`'s does (#658). Vulkan
  arena, RTX 2080 Ti: Qwen3.5 0.8B / 4B 73 → 32 MiB, Gemma 4 E2B 87 → 34 MiB,
  Bonsai 27B 255 → 32 MiB. CPU backends and Metal load as before.
- **One row-dequant dispatch, `quant_dequant_row` (#465).** The per-dtype
  "decode a weight row to f32" switch existed six times: the reference
  linear kernel behind cpu_scalar and Vulkan's host path
  (`common/linear_ref.c`), the transformer's embedding / PLE row lookup, the
  Metal host fallback, the spec head and the two GGUF helpers. All of them
  now call `quant_dequant_row` (declared in `quant.h` next to
  `quant_raw_bytes`), which decodes F32, F16, BF16, every block format with
  a row codec and I2_S, and refuses a run that is not whole blocks or
  overruns the tensor. Output is bit-identical for every dtype a copy
  handled before (new `test_quant_dequant_row_unit`; Qwen3-0.6B and Gemma 4
  E2B logits unchanged on cpu_scalar and cpu_x86). Copies that lacked a
  dtype gain it: the embedding / PLE lookup TQ2_0; the Metal host fallback
  Q3_K, Q5_0, IQ*, TQ2_0, PQ2_0 and I2_S (it read them as zeros);
  `gguf_dequant_to_fp32` / `gguf_dequant_row_to_fp32` Q4_0, Q4_1, Q5_0 and
  I2_S. `gguf_dequant_row_to_fp32` also refuses a row past the tensor.

- **Vulkan: the tensor-core prefill attention runs four subgroups per
  workgroup in one online-softmax pass (#475, #658).** The previous kernel
  gave each 16-query-row block one 32-lane subgroup, stepped over 16 keys
  with four workgroup barriers each and computed QK^T twice (a max pass,
  then exp and P@V). The new `attention_f16_{,hd128_,hd512_}mw_cm` kernels
  split each 64-key step across four subgroups (QK^T by key, P@V by output
  column, K and V read straight from global memory), need two barriers per
  step and one QK^T pass: the row max only moves when a tile exceeds it by
  more than e^8, and then the O tiles are rescaled through shared memory.
  head_dim 512 no longer splits into two workgroups that both recompute
  QK^T. Routed on 32-lane subgroups only; other widths keep the old kernel.
  RTX 2080 Ti, `GEIST_VK_PROFILE` attention time at pp512: Gemma 4 E2B
  36.5 → 6.8 ms (llama.cpp: 11.6), E4B 32.3 → 8.1, Llama 3.2 3B 15.2 → 5.8,
  Qwen3 0.6B 17.0 → 4.1, Qwen3.5 4B 6.8 → 2.3; at pp2048 E2B 266 → 54 ms.
  End-to-end pp512 (best of four alternating rounds, t/s): E2B 3671 → 4319,
  E4B 1849 → 2015, Llama 3.2 3B 3578 → 3823, Qwen3 0.6B 10513 → 12405,
  Qwen3.5 4B 1353 → 1368. CPU-vs-Vulkan logits at 300/512 tokens match
  main's.
- **Vulkan: a single-buffered 128 x 128 Q4_K/Q6_K tile for wide prefill
  GEMMs (#658).** The double-buffered tile holds ~40 KB of shared memory, so
  Turing ran one workgroup per SM. A variant with one shared buffer pair (one
  extra barrier per k-step) runs two, and takes every Q4_K/Q6_K GEMM with more
  than 64 workgroups (n_out ≥ 2560 at 512 tokens); narrower ones keep the
  double-buffered tile, which is 3-7 % faster while the SMs are not all busy.
  Per shape at m = 512: Q4_K 6144x1536 482 → 283 us, 8192x3072 935 → 667 us,
  Q6_K 2560x10240 1.70 → 1.35 ms. RTX 2080 Ti, pp512: Gemma 4 E2B 4187 → 4547
  t/s, E4B 2130 → 2540, Llama 3.2 3B 3443 → 4325; decode unchanged.
- **Vulkan: F32-weight prefill GEMMs run on the tensor cores (#658).** Gemma
  4's per-layer-embedding projections (`inp_gate`, `proj` and the widened
  `per_layer_model_proj`) are F32, and the register-tiled `matmul_f32` ran
  them at under 1 TFLOPS: 36 ms of a 512-token Gemma 4 E2B prefill against
  ~7 ms in llama.cpp. They now take the 128 x 128 Q4_K/Q6_K tile with an F32
  A stage (weights and activations rounded to f16, f32 accumulation) when
  n_out % 128 == 0 and n_in % 32 == 0; 6 ms. RTX 2080 Ti, pp512: Gemma 4 E2B
  3557 → 4183 t/s, E4B 1806 → 2122; Llama 3.2 3B (no F32 weights) and decode
  unchanged. CPU-vs-Vulkan logits as before.
- **Vulkan: Gemma 4's F32 PLE projection no longer sits in the weight arena
  (#658).** `per_layer_model_proj`, widened from F16 to F32 at load, was the
  one large matrix kept in the arena, so on Gemma 4 E4B the arena grew to
  157 MB of the 256 MB BAR window and the 42 MiB host-visible scratch buffer
  fell back to system RAM. On backends that copy weights to the device the
  widened matrix now lives in host memory of its own, and `resolve_weight`
  uploads it to VRAM as before; the arena shrinks to 104 MB and the scratch
  buffer fits the BAR. RTX 2080 Ti, pp512 / tg16: E4B 1561 → 1893 t/s prefill,
  99.2 → 101.7 t/s decode; E2B and Llama 3.2 3B unchanged. CPU backends and
  Metal load it as before; logits are unchanged.
- **Vulkan: the Gated-DeltaNet mixer splits each head's state across
  workgroups (#467).** The delta rule is independent per value column, so
  the new `deltanet_scan_f32` gives each column to 8 lanes (16 state rows
  each, in registers) and a head to 8 workgroups, where `deltanet_delta_f32`
  ran one workgroup per head with a 128-step serial chain per token. q/k
  l2norm and the gated RMSNorm move to a small `deltanet_norm_f32` pass, and
  the causal conv loads its tokens in batches of 8 instead of one load
  behind each in-place store. DeltaNet GPU time at pp512 on the RTX 2080 Ti:
  Qwen3.5 0.8B 30–41 → 9 ms, 4B 43 → 17 ms, Ternary-Bonsai 27B 100 → 53 ms
  (RADV iGPU, 0.8B: 270 → 123 ms). Prefill: 0.8B 4150–5130 → 6640 t/s, 4B
  1257–1271 → 1308–1344 t/s, 27B 465 → 478 t/s; decode 0.8B 277 → 314 t/s,
  4B 112 → 117 t/s. Runs where the device has clustered subgroup ops with
  subgroups of at least 8 lanes and d_k ≤ 128 is a multiple of 4; other
  devices and geometries keep `deltanet_delta_f32`. CPU-vs-Vulkan logits are
  unchanged (corr 0.99982 on the 0.8B, 0.99972 on the 4B).
  `geist_deltanet_mix_args` now documents that `qkv` is scratch the backend
  may overwrite, which the conv already did.
- **Vulkan (internal): one table lists the compute pipelines (#469).**
  `src/backends/vulkan/vk_pipes.def` has one row per pipeline (enum id,
  SPIR-V blob, profiler name, binding count, plain / tiled-GEMM / coopmat),
  and `enum vk_pipe`, `vk_pipe_nbind[]`, `vk_pipe_needs_coopmat()`,
  `vk_pipe_is_tiled_gemm()`, the blob table and the `GEIST_VK_PROFILE` names
  are generated from it. A new pipeline is one row plus its `_spv.h`
  `#include` instead of edits in six places; a missing include fails to
  compile and a binding count outside 2..`VK_MAX_BINDINGS` is a
  `static_assert`. Pipeline order, the generated tables and the profile
  output are unchanged.
- **Vulkan shaders (internal): one body for the register-tiled GEMMs
  (#465).** `matmul_q4k`, `matmul_q6k` and `matmul_f32` were the last
  register-tiled GEMMs with their own copy of the tile loop and the
  `subgroupAdd` tail; they now include `mm_legacy.glsl` with a `DT_Q4K` /
  `DT_Q6K` / `DT_F32` hook beside Q4_0, Q4_1, Q8_0, TQ2_0, PQ2_0 and Q5_K
  (`matmul_q5k` and `matmul_tq2_0` were already folded). Each kernel keeps its
  thread mapping, workgroup geometry and arithmetic order; glslc emits
  byte-identical SPIR-V for all nine `mm_legacy` users, so the `_spv.h`
  headers are unchanged.

- **CI: documentation-only pull requests skip the build and test jobs.** A
  new `changes` job (`scripts/ci-changes.sh`) sets `code=false` when a pull
  request changes only `*.md`, `docs/`, `benchmark/results/`, `assets/`,
  `CITATION.cff`, `LICENSE`, `NOTICE` or the `GEIST_VERSION_*` lines of
  `include/geist.h`; the 14 build and test jobs then report skipped, which
  main's required checks accept. A documentation file a test reads counts as
  code. Pushes to main always run everything.
- **cpu_x86: TQ2_0 prefill on AVX2 hosts 11 % faster (#662).** The M>1 kernel
  `dot_rows` (hosts without AVX-512 VNNI) uses named accumulators and one loop
  over the 32-byte halves instead of `acc[NR]` / `p16[NR]` arrays in a nested
  loop, which gcc 15 unrolled and kept on the stack. Output is bit-identical.
  Ryzen 9 9950X with `GEIST_FORCE_ISA=avx2`, bitnet-b1.58-large TQ2_0, pp512:
  −11.0 % prefill time (95 % interval −12.2 % … −8.8 %, 12/12 cycles).
- **Vulkan: weight uploads reuse one staging buffer (#469).** Each staged
  upload created, mapped and freed a host-visible buffer of the weight's full
  size (page faults on hundreds of MB per tensor). A persistent 64 MiB buffer
  now carries every upload in chunks. Ternary Bonsai 2 27B (7.2 GB) loads in
  3.1–3.5 s instead of 4.2–5.5 s on an RTX 2080 Ti (three interleaved runs).
- **Vulkan: TQ2_0 prefill GEMM on the tensor cores (#467).** A TQ2_0 A stage
  in `matmul_legacy_cm_body.glsl` (64 x 64 tile) and in the 128 x 128 PQ2_0
  frame (`matmul_pq2_0_cm_body.glsl`), which takes over from
  `n_out * m >= 4 * 2^16`. BitNet b1.58-large TQ2_0 on an RTX 2080 Ti, pp512:
  TQ2_0 GEMM GPU time ~210 → ~37 ms, prefill 412 → 84 ms (1243 → 6070 t/s);
  CPU-vs-Vulkan logits unchanged (corr 0.99958, 0.99959 before).
- **Vulkan: Q4_1 prefill GEMM on the tensor cores (#467).** A Q4_1 A stage
  (native 20-byte block) in `matmul_legacy_cm_body.glsl`. Qwen3.5 4B Q4_0 (its
  Q4_1 tensors) on an RTX 2080 Ti, pp512: Q4_1 GEMM 55.0 → 11.9 ms, prefill
  876 → 1071 t/s.
- **Vulkan: Q5_K prefill GEMM on the tensor cores (#467).** The Q4_K coopmat
  kernel's body (`matmul_kq_cm_body.glsl`) now takes a Q5_K A stage (the qh
  fifth bit). Qwen3.8 27B Q4_0 (its Q5_K tensors) on an RTX 2080 Ti with the
  #466 spill, pp256 GPU time 864 → 290 ms for Q5_K; with the Q4_0 kernel the
  27B prefills at 50.8 t/s (18.7 before).
- **Vulkan: Q4_0 prefill GEMM on the tensor cores (#467).** The Q8_0
  coopmat kernel's body now takes a Q4_0 A stage too (shared
  `matmul_legacy_cm_body.glsl`). RTX 2080 Ti, Qwen3.5 4B Q4_0 pp512: the Q4_0
  GEMM 1739 → 323 ms, prefill 253 → 817 t/s; CPU-vs-Vulkan logits unchanged
  (corr 0.99968).

- **Vulkan: Q8_0 GEMMs run on the tensor cores.** Batched Q8_0 linears with
  `n_out % 64 == 0` and `m % 16 == 0` take a new `KHR_coopmat` kernel (the
  64 × 64 double-buffered frame of the Q4_K one, f16 operands, f32
  accumulation) instead of the register-tiled GEMM. RTX 2080 Ti pp512:
  Qwen3 0.6B Q8_0 2130 → 5570 t/s, Qwen3.5 0.8B Q8_0 1890 → 5360 t/s; decode
  unchanged. Root cause and ranking in
  `benchmark/results/VULKAN-PREFILL-GAP-2080TI-2026-10-07.md` (#467).
- **Vulkan: GEMMs with a row count that is not a multiple of 16 still use the
  tensor cores.** The leading `m & ~15` rows take the tensor-core kernel and
  only the tail runs on the register-tiled GEMM (before, the whole chunk fell
  back). A prompt that fits one prefill chunk now hits the tensor cores
  regardless of its length. RTX 2080 Ti: Gemma 4 E2B pp100 787 → 1128 t/s,
  pp500 1131 → 1324; Qwen3 0.6B Q8_0 pp100 2222 → 3957; Bonsai 2 27B pp100
  39 → 260, pp500 126 → 393; aligned lengths (pp512) unchanged.
- **Vulkan: weights that do not fit the device spill to host memory (#466).**
  A model larger than VRAM used to fail at load. Weights now go to VRAM until
  one would leave less than a reserve (1/16 of the device; overridden by
  `GEIST_VK_WEIGHT_RESERVE`; other processes' usage counted through
  `VK_EXT_memory_budget`); the rest live in host memory and are read over the
  bus, with one note on stderr. Qwen3.8 27B Q4_0 on an RTX 2080 Ti: pp512
  18.7 t/s, tg 2.2 t/s (cpu_x86 on a 9950X: 32.6 / 4.8). The KV cache does not
  spill. `test_backend_vulkan_vram_budget_unit` checks a spilled model decodes
  the same tokens.
- **Vulkan: tensor-core prefill attention for head_dim 128 and 512 and for
  sliding windows (#475).** The coopmat attention ran only at head_dim 256
  without a window. RTX 2080 Ti, pp512, attention GPU time: Qwen3 0.6B 42.8 →
  15.7 ms (prefill 1454 → 1635 t/s); Gemma 4 E2B unchanged in total (global
  hd-512 layers 19.3 → 16.0 ms, windowed hd-256 layers ~even).
- **Vulkan: compiled pipelines persist across processes (#469).** Backend
  creation built ~70 compute pipelines, ~2 s on an RTX 2080 Ti the first time
  any new executable ran (the NVIDIA driver keys its shader cache by
  executable). A `VkPipelineCache` is now loaded from and saved to
  `~/.cache/geist/vulkan-pipelines-<pipelineCacheUUID>.bin` (or
  `$XDG_CACHE_HOME/geist`; `GEIST_VK_PIPELINE_CACHE` names the file, `0` turns
  it off): a new executable's first backend 1962 → 306 ms. Written through a
  temporary file and a rename; an unreadable or foreign file is an empty cache.
- **Vulkan shaders: one `silu()` (#465).** `silu.glsl` replaces the four
  copies in `silu_f32`, `silu_mul_f32` and the two DeltaNet kernels; the
  DeltaNet epilogue's norm reduces one value instead of feeding `reduce2` a
  dummy zero. No behaviour change (DeltaNet parity and qwen3.5 0.8B
  CPU-vs-Vulkan logits unchanged).
- **One internal parallel-for, with or without OpenMP (#618, first batch).**
  `geist_par_for` (`src/base/par.h`) runs a loop as one OpenMP region where
  the build has OpenMP, on GCD `dispatch_apply` on Apple without it, and on a
  small pthread pool otherwise (idle workers spin for `GEIST_IDLE_SPIN_MS`,
  then sleep). The cpu_x86 BitNet kernels go through it — every I2_S GEMV and
  GEMM (native, x4, t5, the fused pairs) and the F16 / Q8 lm_head — and
  cpu_x86's per-phase thread count (`GEIST_DECODE_THREADS`, …) now applies in
  a build without OpenMP too. Output is bit-identical. The other ~160
  `#pragma omp` sites still run serially without OpenMP. Test:
  `test_par_for_unit`, also on the TSan leg.
- **The rest of cpu_x86 on the same parallel-for (#618, second batch).** Every
  remaining OpenMP loop of the backend goes through `geist_par_for`: the
  Q4_0 / Q4_1 / IQ4, Q8_0, TQ2_0, PQ2_0 (AVX2), Q4_K / Q5_K (raw), Q6_K /
  Q3_K and generic linears, the Q4_Kx8 GEMV and GEMM, the W4A8 / W8A8 kernels,
  the load-time repacks, gelu / SiLU / RMSNorm / add and the attention driver.
  A region whose loops were separated by a barrier (quantize the activations,
  then the GEMM; a split decode's chunks, then their merge) is now one call per
  phase. Per-thread scratch is claimed per range (`par_slot`), and attention
  keeps OpenMP's `schedule(dynamic)` by handing its items out from a shared
  counter. Output is bit-identical with and without OpenMP. `make OPENMP=0`
  builds without OpenMP into `<MODE>-noomp` directories (`tools/bench_revision_ab.py`
  follows). Only the AMX PQ2_0 GEMM is left on OpenMP; a build without it
  takes the AVX2 GEMM. Ryzen 9 9950X, 16 threads: with OpenMP, Gemma 4 E2B
  and Qwen3.5 4B Q4_0 within noise of before; without, Gemma 4 E2B runs at
  100-102 % of the OpenMP build (was 16 % prefill, 55 % decode), Qwen3.5 4B
  decode at 99 % and prefill at 83 % (its DeltaNet layers' loops in
  `layer_deltanet.c` are still OpenMP).
- **The architecture layer and the shared kernels on the same parallel-for
  (#618, third batch).** The DeltaNet mixer (prefill conv + gating, the
  per-head chunked delta rule, the decode step's heads), the portable INT8 /
  INT4 KV attention (split decode, grouped passes, one-head loop; still
  handed out item by item as OpenMP's `schedule(dynamic)` did), the
  speculative lm_head (sketch build and rough scores), the audio tower's
  linears and attention (batch and streaming), the vision tower's attention,
  the Hadamard rows (`hadamard.c`), the PTQTP kernels and the selected-rows
  thread toggle no longer use OpenMP directly. Per-thread scratch (DeltaNet
  staging, sketch rows, vision scores) is claimed per range. Output is
  bit-identical with and without OpenMP. cpu_x86 and these files have no
  `#pragma omp` left outside the AMX PQ2_0 GEMM; cpu_neon and vulkan still
  do. Ryzen 9 9950X, 16 threads: with OpenMP, Qwen3.5 4B Q4_0 and Gemma 4
  E2B within noise of before; without, Qwen3.5 4B runs at 100 % of the
  OpenMP build in prefill (was 83 %) and 101 % in decode, Gemma 4 E2B at
  100 % / 102 %.
- **cpu_neon and Vulkan on the same parallel-for (#618, cpu_neon batch).**
  Every OpenMP loop of cpu_neon goes through `geist_par_for`: the Q4_K, Q6_K,
  Q5_K, Q3_K, Q8_0, Q4_0 / Q4_1 (row-major and x8), IQ2_S / IQ3_S / IQ4_XS /
  IQ4_NL, TQ2_0 / I2_S, PQ2_0 and TL1 kernels, the dequant + SGEMM/SGEMV
  trampolines and the F16 GEMV (`weight_resolve.c`), the fused FFN's
  activation quantization, the FP32 and INT8 / INT4 KV attention, and
  Vulkan's host linear and weight repacks. Loops that used
  `schedule(dynamic, n)` (the short decode GEMVs, the prefill tiles, the
  dequant tiles, attention) still hand out n items at a time, from a shared
  counter (`cpu_neon/parallel.h`). The dequant trampolines' fp32 tiles,
  thread-local in each OpenMP worker before, are one slot per thread in the
  calling thread's workspace: a call without them takes the reference
  whole instead of mixing reference and kernel rows when some worker's tile
  cannot grow. The kernels' "already inside
  an OpenMP team" work-sharing branches are gone (no caller is), and so is
  the opt-in `GEIST_PP=1` spin pool (`cpu_neon/parallel.c`): a build without
  OpenMP gets the same kind of spinning pool from `geist_par_for`. cpu_neon's
  per-phase thread count (`GEIST_DECODE_THREADS`, Pi 5's 3 decode threads)
  now applies without OpenMP too. Output is bit-identical with and without
  OpenMP (logits of a prefill and 8 greedy decode steps under qemu,
  Cortex-A76, 4 threads). Only the cpu_x86 AMX PQ2_0 GEMM is left on OpenMP.
- **The Vulkan out-of-device-memory error names what the whole device holds**. It used to report only this backend's own usage ("4315 of 11264 MiB
  are in use"), which reads as impossible when another model or process holds
  the rest; with `VK_EXT_memory_budget` it adds "the device reports 10950 of
  11264 MiB in use (other models or processes included ...)".
- **Vulkan: Q4_K and Q6_K prefill GEMMs run in the PQ2_0 tensor-core frame
  (#658).** 128 weight rows × 128 tokens per 256-thread workgroup, 8
  subgroups of 32 × 64, both tiles stored k-contiguous with 128-bit shared
  stores, B loaded column-major, the next k-step's loads in flight during the
  MMAs. `matmul_pq2_0_cm_body.glsl` takes a `DT_Q4K` / `DT_Q6K` A stage (the
  PQ2_0 SPIR-V is unchanged); f32 accumulation as before, so the logits match
  the 64 × 64 kernels'. The new tile costs the same per workgroup however few
  tokens it holds, so `vk_linear_cm_route` gives it a GEMM only from
  `n_out × m ≥ 3·2¹⁶` (against the 32 × 32 tile) or `5·2¹⁶` (against the
  64 × 64 one); narrow k/v projections and small chunks keep the old tiles.
  RTX 2080 Ti, pp512 at the default chunk, k-quant GEMM time per prefill and
  t/s: Gemma 4 E2B 156 → 77 ms, 1978 → 3092 t/s; E4B 336 → 177 ms, 986 →
  1369 t/s; Llama 3.2 3B 245 → 151 ms, 1583 → 2758 t/s. At `GEIST_M_MAX=128`
  / `256`: E2B 1687 → 1949 / 2034 → 2577, E4B 800 → 1069 / 970 → 1429, Llama
  1258 → 2024 / 1628 → 2640.
- **Vulkan host and shader constants have one source** (#474 item 7).
  `src/backends/vulkan/shaders/vk_limits.h`, included by `ops.c` and the
  `.comp` files, holds the embedding dtype codes, rows and batch rows per
  workgroup of the linear kernels, and the shared-memory limits (Hadamard
  block, attention / qkv-prep head_dim, flash-decode chunk, DeltaNet d_k /
  d_v / conv taps). The hadamard, attn_part and attn_comb push blocks are
  named structs, and those and the embed / ffn_norm_gate_up / qkv_prep blocks
  carry a `static_assert` on their size. Every regenerated SPIR-V header is
  byte-identical. The generic attention path now refuses head_dim > 512 to
  the host instead of dispatching a shader that returns without writing.

### Removed
- **The PTQTP ternary format (legacy).** Its loader (`gguf_ptqtp.c`) and
  2-/3-plane GEMV/GEMM kernels (`ptqtp_kernel.c`) had no caller in `src/`
  since v0.1.0, and no model loads PTQTP weights; only their own tests and
  benches used them. Gone with them: `bench_ptqtp`, `bench_5trit_probe`,
  `test_ptqtp_int`, `test_ptqtp_kernel_correctness_unit`, `test_3plane_unit`,
  `test_ptqtp_p0_paper_parity.py`, `tools/ptqtp_single_tensor.py`,
  `tools/ptqtp_version.py` and ROADMAP item #376 (PTQTP parity gate).
  Ternary and 2-bit weights stay supported through I2_S/TQ (BitNet) and
  PQ2_0 (Bonsai). The AWQ scale loader (`src/formats/ptqtp/ptqtp_awq.c`,
  `geist_session_opts.awq_scales_path`) is unchanged.
- **`geist_arch_ops_decoder.set_session_opts` (`geist_arch.h`,
  EXPERIMENTAL).** Only a decoder arch without `session_alloc` used it, and
  none exists: `session_alloc` / `session_free` are now required, and a
  model whose arch registers neither is refused at load. The slots after
  it move up by one pointer.
- **`geist_backend_primitives.embedding_lookup` (`geist_backend.h`,
  EXPERIMENTAL).** No arch called it; the transformer looks rows up through
  `fused->embedding_lookup_scaled[_rows]` or dequantizes on the host. Gone
  from cpu_neon, cpu_scalar, Metal and Vulkan; the Metal parity test checks
  `embedding_lookup_scaled` at scale 1, which is what Metal's
  `embedding_lookup` ran.
- **The `../gemma-4-E2B-it/` and `../../gemma-4-E2B-it/` search paths** for
  `tokenizer.bin`, `audio_tower.safetensors`, `mel_constants.bin` and
  `vision_tower.safetensors`: a development-tree layout no test or CI job
  uses. The environment overrides, the GGUF's directory and the
  working-directory defaults (`./tokenizer.bin`, `audio_bench/`,
  `audio_test_data/`, `vision_bench/`) are unchanged.

- **Metal: undocumented kernel switches and debug traces.** The default-on
  kill switches `GEIST_METAL_FLASH`, `F32_MM`, `PLE_BLOCK`, `Q4K_N4`,
  `Q4K_MM_SG`, `RMSNORM_SIMD`, `Q6K_N4` and `DN_CHUNK` are gone (their kernels
  are always used, as by default), as are the opt-in `GEIST_METAL_Q4K_M16_N2`
  kernel and the `GEIST_METAL_DEBUG_LINEAR` / `GEIST_SEQ_COUNT` traces.
  Kernels no shape reaches any more (`matmul_q6k_m8`, `matmul_q6k_m16`,
  `matvec_q4k`, the non-simd `rmsnorm_rows`/`rmsnorm_add_rows`) are deleted.
  Library setup is table-driven and the ops share one submit helper; dispatch
  is unchanged. `GEIST_METAL_Q6K_MM_FAST` and `GEIST_SKIP_*` stay.
- **CPU: opt-in kernels that lost their A/B, and undocumented env knobs.**
  Every removed path was off by default; default logits are byte-identical.
  M1 Max, Gemma 4 E2B Q4_K_M, cpu_neon, 8 interleaved cycles against a
  control copy of the base (control within ±1 %):
  - the whole-FFN Q4_K/Q6_K tile fusion (`GEIST_FFN_TILE_FUSION=1`, with
    its `GEIST_FFN_TILE_BLOCKS`): prefill 512 -21.7 %, 0 of 8 cycles faster.
    The fused-op id `GEIST_FUSED_FFN_GEGLU_Q4Q6_MN` and the
    `ffn_geglu_q4q6_mN` slot leave `geist_backend.h` (EXPERIMENTAL);
  - cpu_neon's dequant + SGEMM prefill for Q4_K/Q6_K
    (`GEIST_Q4K_SGEMM_PREFILL`, `GEIST_Q6K_SGEMM_PREFILL`,
    `GEIST_QK_SGEMM_THRESHOLD`, `GEIST_QK_SGEMM_TILE_ROWS`): both on,
    prefill 512 -7.4 %, 2 of 8 cycles faster; decode unaffected. The
    `qk_sgemm_threshold` calibration tunable is no longer measured; it stays
    in the table so calibration blobs written before still apply;
  - cpu_neon's Q4_K block-scale prefill (`GEIST_Q4K_BLOCK_Q8_PREFILL`),
    bit-identical to the m-tiled kernel since #698, and the mtile4_ntile4
    kernel over the plain predecoded layout, which no policy reached;
  - `GEIST_ATTENTION_OMP_SCHEDULE`, `GEIST_Q6K_NTILE4_STREAM_PREFILL`, the
    x86 `GEIST_Q4K_TILED`, `GEIST_Q5K_TILED`, `GEIST_Q6K_TILED`,
    `GEIST_Q4_0_TILED` and `GEIST_PROFILE_GEMM`: the defaults they overrode
    stay.

### Fixed
- **Vulkan: buffers the host reads take cached memory (#78).** STAGING/IO
  buffers and the download staging used the first host-visible type, which
  on NVIDIA is write-combined: reading 35.7 MB back ran at ~650 MB/s (~90
  MB/s from the BAR window). They now prefer `HOST_CACHED`; the DMA readback
  of that size runs at ~5 GB/s. Upload staging keeps the write-combined type.
  vulkan-ab on the RTX 2080 Ti (runs 1372, 1373): every row within noise.

- **AWQ works with mmap-alias weights, without copying the model (#66,
  #72).** AWQ divides the attn/ffn norm gammas; with the default mmap-alias
  weights (CPU and Metal) those were the read-only GGUF pages, and the load
  died of SIGBUS. The folded norms now get buffers of their own, a few KB
  per layer, and every other weight stays aliased: gemma4-e2b with AWQ peaks
  at 3977 MB RSS on cpu_neon (3976 MB without; 8396 MB with
  `GEIST_WEIGHT_MMAP=0`), and Metal is unchanged at 6032 MB. With
  `GEIST_WEIGHT_MMAP=0` the gammas are still folded in the copied weights,
  to the same logits on cpu_scalar and Metal (cpu_neon's F32 sgemv rounds
  differently for the GGUF's 32-byte-aligned matrices than for the arena's
  64-byte copies, with or without AWQ). `awq_scales_path` is documented as
  a load option: only `geist_model_load_with_opts` reads it,
  `geist_session_create` never did. `test_awq_int` passes the scales at
  load from a file it synthesises for the model under test, so it runs on
  CI instead of always skipping.
- **rope_apply refuses cos/sin views that do not cover x (#67).**
  cpu_scalar, cpu_neon and the Vulkan host fallback check that cos and sin
  hold `seq * n_rot` floats and that `n_rot` is even and at most
  `head_dim` before rotating; the Vulkan device path applies the same
  check. Metal already did.
- **CPU backends: every tensor view is bounded by its buffer.** cpu_scalar's
  and cpu_neon's rope_apply, embedding_lookup, attention and F16 KV append
  unpacked their F32 views without checking the shape product for overflow
  or offset + size against the buffer, so a view larger than its buffer
  read or wrote past it (AGENT.md §4). They now use the same checked
  accessor as the elementwise ops (`src/backends/common/host_buffer.h`);
  `test_tensor_view_unit` covers embedding_lookup. Valid views are
  unaffected.

- **Vulkan: lookup tables are no longer uploaded inside the forward pass
  (#468).** The embedding lookup registered an untied `token_embd`, and
  Gemma 4's per-layer embedding table, with `resolve_weight` on the first
  token: a repack and upload in the middle of the forward pass that could
  run out of device memory mid-decode, and that ran again on every token
  when the resolve chose the host path. The rows of such a table are now
  dequantized on the host and uploaded per call (the staged gather Metal
  uses, #529); a tied `token_embd` is still looked up in the lm_head's
  device copy. Gemma 4 E2B on an RTX 2080 Ti uses 1.5 GiB less device
  memory after its first prompt (3.3 → 1.8 GiB with a 300-token prefill),
  Bonsai 27B (untied, PQ2_0) 0.3 GiB less, and Gemma's host RSS in
  `bench_perf_sweep` drops from 2.1 to 0.6 GB: the table's file pages are
  no longer read whole for the upload. Logits are bit-identical for
  Gemma 4 E2B, Qwen3.5 0.8B / 4B and Bonsai 27B.
- **cpu_x86: the Q4_Kx8 kernels quantize activations with one scale per
  256-element super-block (#694).** `quantize_q8_Kx4` (prefill) and the M = 1
  GEMV's quantizer took one max-abs over the whole row and wrote it into every
  super-block's scale, so a single activation outlier coarsened the rest of
  the row; llama.cpp's Q8_K, which the layout copies, scales per super-block.
  Q4_K weights on AVX-512 hosts change numerically (prefill and decode); the
  kernels and their speed are unchanged.
- **cpu_x86: the W8A8 kernels take one activation scale per 256 elements
  (#694).** Q6_K prefill on AVX-512 VNNI hosts and every F32 dense weight
  (Gemma 4's per-layer-embedding gate and projection) quantized each
  activation row with a single scale. Gemma 4 E2B Q4_K_M on a decision
  prompt: the layer outputs' error against the fp32 oracle, averaged over the
  prompt, falls from 2.2 % / 15.3 % / 13.3 % (layers 0 / 10 / 34) to 1.2 % /
  7.7 % / 6.8 %, about llama.cpp's level. Prefill speed is unchanged within
  noise (9950X, pp128 / pp512).
- **cpu_neon: the W*A8 kernels quantize activations with one scale per 256
  elements, or per 32 for the 32-element formats (#698).** Every int8
  activation quantizer on cpu_neon (Q4_K, Q5_K, Q6_K, Q3_K, IQ2_S, IQ3_S,
  IQ4_XS, IQ4_NL, Q4_0, Q4_1, Q8_0; decode, prefill, the pair kernels, the
  Q4_K / Q6_K repacked layouts and the fused GEGLU tile) took one scale for
  the whole row, so one outlier in Gemma's FFN activations put every other
  element of the row on its grid. The scales now follow llama.cpp's vec_dot
  type for each weight: Q8_K (256) for the K-quants and IQ formats, Q8_0 (32)
  for Q4_0, Q4_1, Q8_0 and IQ4_NL. The `_pre` kernels in `quant.h` take
  `x_scales` (one per group, row-major) instead of `scale_x`, and
  `quantize_x_q8_groups` replaces `quantize_x_for_q4k` and
  `quantize_x_for_q4k_blocks`. Gemma 4 E2B Q4_K_M on the geist-runtime
  decision fixtures, Pi 5 build (cortex-a76, FP32 KV; run under qemu, which
  reproduces the board's numbers to the hundredth): the "Choose the even
  number" candidate logits move from -2.83 / 4.34 (wrong winner) to 11.29 /
  6.56 against cpu_scalar's 10.34 / 7.15; the largest gap to cpu_scalar over
  the three fixtures falls from 13.2 to 3.6. With prefill forced onto fp32
  SGEMM the gap is 0.2, so what remains is the int8 activations themselves, as
  in llama.cpp. Outputs change on every cpu_neon host for those weight types;
  the dequant + SGEMM trampolines (Apple prefill at m >= 64), F32 / F16 /
  BF16, the ternary kernels and every other backend are bit-identical.
  `test_neon_act_outlier_unit` puts one |x| = 100 element in each token row:
  relative error 0.33-0.51 with per-row scales, 0.004-0.005 now (bar 0.02).

- **Vulkan: Gemma 4 keeps its scratch pool in VRAM under
  `GEIST_VK_SCRATCH_DEVICE=1` (#488).** The device-local pool skipped every
  model with per-layer embeddings, although PLE's host loops only run when the
  on-device row lookup is unbound. Gemma 4 therefore requested its whole pool
  host-visible; from `GEIST_M_MAX=256` on it no longer fit the 256 MB BAR and
  fell back to system RAM, and prefill collapsed. RTX 2080 Ti, Gemma 4 E2B
  pp512 with the flag: 356 → 1739 t/s at M 256, 349 → 1785 at M 512 (1385 at
  the default 64); E4B at M 512: 239 → 809. Decode no longer drops at large M
  (117 → 151 t/s).
- **Vulkan: the device-local scratch pool is the default.**
  `GEIST_VK_SCRATCH_DEVICE=0` keeps the host-visible pool; the arch still uses
  the device pool only where no host path maps a slot, so the other models
  are unchanged. At the default chunk this stops Gemma 4 from shrinking its
  chunk or spilling its pool to fit the BAR window. RTX 2080 Ti, defaults:
  Gemma 4 E2B pp512 1384 → 1621 t/s, E4B pp512 272 → 748 t/s and tg 74 → 91
  t/s; Llama 3.2 3B and Qwen3 0.6B within ±1 %. The default chunk stays 128:
  256 gained 3–4 % on the device-pool models but cost Bonsai 2 27B 20 % and
  Qwen3.5 4B part of its pool to system RAM.
- **Vulkan: sessions with a device-local scratch pool default to 512-row
  prefill chunks when the device has room.** The device pool takes the BAR
  window out of the chunk's limits, and a bigger chunk feeds the GEMMs. The
  chunk grows only when the bigger pool fits in half of the free device memory
  (`geist_backend_memory_info`); sessions on a host-visible pool (DeltaNet,
  quantized KV, …) keep the chunk the BAR allows. RTX 2080 Ti, defaults, pp512:
  Gemma 4 E2B 1641 → 1839 t/s, E4B 754 → 865, Llama 3.2 3B 1229 → 1334; Qwen3
  0.6B Q8_0 with the tensor-core GEMM ~5000 → 6630.
- **Vulkan: narrow k-quant GEMMs keep the 64 × 64 tensor-core tile from 256
  rows on, and the Q6_K tile is double-buffered (#658).** The 32 × 32 tile
  was chosen for every `n_out < 4096` so that a 64-row chunk had workgroups
  enough; with 512-row chunks the 64 × 64 tile already has 192 and is faster.
  RTX 2080 Ti, defaults, pp512: Gemma 4 E2B 1813 → 2079 t/s, E4B 851 → 968,
  Llama 3.2 3B 1315 → 1595. The Q6_K kernel now stages k-step ks+1 while the
  MMAs consume ks, as the Q4_K one does: 407 → 392 µs per call on Gemma.

- **Vulkan: a cached descriptor set could rebind another dispatch to the wrong
  buffer (#665).** When a buffer was destroyed, every cached descriptor set
  became reusable, and a reused set was rewritten for a dispatch with more
  bindings than its layout had (`VUID-VkWriteDescriptorSet-dstBinding-00315`).
  The overrun landed in a neighbouring set, so qwen35 sessions created next to
  other live sessions occasionally computed with a wrong buffer (logits off by
  up to ~6), and `test_session_snapshot_unit` failed about every second run on
  an RTX 2080 Ti. Reuse now requires the same binding count.
- **Stock Gemma 3 predicts text (#674).** A generative Gemma 3 GGUF (e.g.
  google/gemma-3-270m-it) ran every layer as global attention with the global
  RoPE base, scaled the queries by 1/sqrt(head_dim) and normalized V like
  Gemma 4: perplexity 2983 where llama.cpp has 17.1. Five of every six layers
  are now local (`attention.sliding_window`, `rope.freq_base_swa`), the
  queries take query_pre_attn_scalar^-1/2 and V is left alone; the perplexity
  is 17.3 (+1.1 %; +0.6 % over 3.5k tokens). Embedding Gemma 3 models keep the
  all-global stack. `test_gemma3_generative_e2e` (GEIST_GEMMA3_GGUF_PATH).

## [0.20.0] — 2026-10-07

### Added
- **Plan a model before loading it** (#625). `geist_model_plan` /
  `geist_model_plan_from_memory` read only the GGUF's header and tensor
  table and report what a load with the given options would cost: the
  trained window, the weight bytes, the KV bytes per position of a session
  (equal to `geist_session_kv_bytes_per_token` of that session) and the
  model's own bytes per position of `max_seq_len` (its RoPE tables). The
  window is fixed at load, so a runtime can now choose it from the memory
  it has and load once, instead of loading twice. No weight is read and
  nothing is allocated on the backend: 15 ms for Qwen3.8 27B and Bonsai 2
  27B on an M1 Max, 3–24 ms for the smaller models, and equal to a real
  session for Gemma 4 E2B/E4B, Qwen3 0.6B, Qwen3.5 0.8B, SmolLM2 and BitNet.
  To share rather than repeat: the KV-mode resolution of `session_alloc`
  (`transformer_kv_layout_resolve`), the geometry steps of `state_create`
  (`geometry_from_metadata`, `geometry_layers`) and the RoPE row widths are
  functions both use. EXPERIMENTAL, a new optional decoder hook `plan`
  (appended), part of the runtime contract gate. Tests:
  `test_model_plan_unit` (plan = session for every KV mode and an env-chosen
  one, file = memory, a longer window grows the backend's allocations by
  exactly the planned bytes, refusals). `transformer_state_destroy` no
  longer reads a layer array whose allocation failed.
- **The geist-runtime contract** (#622). geist-runtime, the chat layer over
  libgeist, gets the calls it was missing, all EXPERIMENTAL for now:
  `geist_model_metadata_str` (string metadata such as
  `tokenizer.chat_template`, kept from load, so a runtime needs no second GGUF
  parser and works with models loaded from memory),
  `geist_model_context_length` (the trained window, `<arch>.context_length`),
  `geist_session_length` and `geist_session_truncate` (go back to an earlier
  position without processing the kept part again; refused, the session
  unchanged, for recurrent layers, the compressed KIVI region and MTP
  drafting), and `geist_session_kv_bytes_per_token` (a session's KV bytes per
  position for its resolved KV mode, to choose the longest window that fits
  into memory). New optional decoder vtable hooks `truncate` and
  `kv_bytes_per_token`, appended. `examples/runtime_contract_smoke.c` binds
  every symbol the runtime calls (`make runtime-contract-smoke`, in CI and the
  release jobs). Tests: `test_session_truncate_unit` (bit-identical logits
  after truncate and refill, every refusal, the bytes per mode).
- **Device-local scratch pool on Vulkan** (opt-in, EXPERIMENTAL, #488).
  `GEIST_VK_SCRATCH_DEVICE=1` keeps a session's activation scratch in
  device-local VRAM instead of the 256 MB BAR window, where a large pool
  (an explicit `GEIST_M_MAX` of 128 or more on a 27B) spilled into system
  memory and every GPU op on it crossed PCIe. Only `h_a`, `h_b` and the
  logits rows, which the host reads, stay host-visible. The arch takes it only
  for sessions with no host loop over the other slots (dense KV; no PLE,
  DeltaNet, attention output gate, MTP, SubLN or AWQ); a CPU
  fallback that would still need a device-local slot fails with an error
  instead of reading over the bus. New nullable core vtable entry
  `buffer_create_view` in `include/geist_backend.h` (EXPERIMENTAL) slices a
  backend buffer by offset without a host pointer; Vulkan implements it, the
  other backends leave it null and keep slicing with `buffer_create_aliased`.
  `GEIST_VK_VERBOSE=1` notes every scratch buffer that lands in host memory
  and reports scratch placement counts at teardown. Correctness checked on
  lavapipe (`test_backend_vulkan_scratch_placement_unit`); the prefill speed-up
  is unmeasured — lavapipe has no BAR heap.
- **Vulkan fallback accounting and strict mode** (#474). Every place work
  leaves the GPU (a declined fused op, a host view or copy of mapped memory, a
  host-path weight) is counted per site and printed under `GEIST_VK_VERBOSE`;
  the first host-path linear names how many weights and bytes run there.
  `GEIST_VK_STRICT=1` makes each of them an error that names the site. A
  failed argmax dispatch now returns the dispatch error instead of sending the
  arch to a host scan of logits the GPU never wrote.
- **Vulkan device-memory budget** (#466). Device-local allocations (weight
  copies, KV cache, x ring) are checked against the heap before they are made;
  a model that does not fit fails with the MiB the allocation needs, the MiB in
  use and the limit instead of a bare driver status. `GEIST_VK_VRAM_BUDGET`
  lowers the limit for tests. There is still no spill to host memory.
- **Apple selected-row decision heads** (EXPERIMENTAL, #586).
  `GEIST_DECISION_SELECTED_ROWS` skips the vocabulary head and sampler while
  preserving candidate logits, output normalization, gains, softcaps and Bonsai
  Hadamard/PQ2 arithmetic. CPU Scalar/NEON and Metal reuse supported native row
  tiles; capability queries and creation reject unsupported combinations
  explicitly. DENSE stays the default reference behind `DECISION=1`, which
  remains off by default. Result metadata and the paired benchmark expose
  projected rows, logical staging bytes and head time; no Jev speedup or
  representative quality claim is implied.
- **Session snapshot / restore** (`geist_session_snapshot_size`,
  `geist_session_snapshot`, `geist_session_restore`, EXPERIMENTAL, #548). A
  session's complete decoding state (used KV rows, every Gated-DeltaNet
  layer's recurrent state, the pending logits, a still-owed decode step and
  the sampler RNG) as a caller-owned byte image, restorable into the same or
  another session of the same loaded model. This is the reusable prefix
  `pin_prefix` cannot give Qwen3.5's hybrid: prefill the constant context
  once, then restore + prefill only the new tokens per request. Restored
  sessions continue bit-identically (tokens and logits), across FP32, F16,
  INT8 and INT4 KV caches; KIVI, an enabled MTP drafter and embedding models
  return `GEIST_E_UNSUPPORTED`. In-process format only, bound to the model
  handle.
- **Optional numeric decision API** (`include/geist_decision.h`, EXPERIMENTAL,
  #585). `DECISION=1` enables independent resettable scoring sessions over
  distinct single-token candidates. DENSE uses existing model-conformant
  logits and returns logits plus candidate-conditional probabilities; these
  are not calibrated confidence. Default builds retain unsupported stubs.
  `tools/bench_decision.py` records hashes, raw timings, candidate quality and
  warm p50/p95 against dense scoring, one-token and longer generation paths.
  See `docs/DECISION.md` for limits and the reproducible protocol.
- **`geist_model_load_from_memory_with_opts`** (EXPERIMENTAL, #428). The
  in-memory twin of `geist_model_load_with_opts`: `opts->max_seq_len` sets the
  model's sequence cap, which bounds every session. An embedded model was
  stuck at the 4096 default before, whatever its consumer needed.
  `docs/API_CONTRACT.md` now describes the model cap and the session cap.
- **Metal reads lookup-only tables on the host** (`caps.lookup_tables_on_host`,
  #529). A Metal dispatch makes every buffer it binds resident in full. So the
  Gemma 4 PLE table and an untied `token_embd` were paged in whole to read one
  row per token: on gemma4-e2b, 1540 MiB (52 % of the file) were resident after
  a 13-token prompt, cold cache. The host now dequantizes those rows straight
  out of the mmap into the scratch the next op reads. Only the touched rows
  page in: 104 of 98 560 pages after an 80-token prompt and 64 steps. Greedy
  tokens and logits are byte-identical on gemma4-e2b; tied tables stay on the
  device. New `geist_backend_caps` bit, off when zero-initialized.
- **Metal keeps a model wired between requests** (#530). macOS unwires what a
  command buffer made resident about 2 s after the GPU goes idle, so the first
  token after any pause paid to wire the model again (300-360 ms instead of
  67 ms on qwen3.8-27B), and to read it from the SSD as well once memory
  pressure had evicted the file pages (5.8 s). Metal now keeps an
  `MTLResidencySet` of the buffers the GPU binds (macOS 15+) and requests its
  residency every 500 ms until `GEIST_METAL_KEEP_ALIVE_S` seconds pass without
  a dispatch (default 180, as llama.cpp); `0` leaves the unwiring to macOS.
  Tables the host gathers (#529) never join the set.
- **Signed build provenance for release assets.** The release workflow attests
  every file in `SHA256SUMS` with `actions/attest-build-provenance` and refuses
  to publish until `gh attestation verify` accepts each one. Consumers check a
  download with `gh attestation verify <file> --repo geisten/geistlib`.
- **Metal checks the GPU working set at load and session create** (#531).
  Everything a command buffer binds must be resident at once, so a model plus
  KV plus scratch above `recommendedMaxWorkingSetSize` used to fail or page in
  the middle of a generation. Metal now refuses the allocation that would cross
  the budget, and loading or creating the session fails with `GEIST_E_OOM` and
  a message naming the free and the needed MiB and `sudo sysctl
  iogpu.wired_limit_mb`. A one-time notice is printed from 90 %.
  `GEIST_METAL_IGNORE_BUDGET=1` lifts the check. The count is
  `currentAllocatedSize`, which includes lookup tables the host gathers
  (#529), so near the line it is conservative.
- **Per-model prefill knobs** (`src/archs/transformer/prefill_tuning.h`): the
  prefill chunk `m_max` and the OpenMP spin policy resolve as default + delta +
  override — the platform/backend default, a signed delta from a table row
  keyed by arch family and weight bytes, then `GEIST_M_MAX` and the new
  `GEIST_PREFILL_BLOCKTIME_MS` (absolute; -1 leaves the runtime alone). First
  row: qwen35 hybrids from 4 GiB (Ternary-Bonsai-2-27B) get chunk 128 and
  `KMP_BLOCKTIME=0`, measured on the M1 Max at pp512: +14 % and +21 % prefill
  on their own, +28 % together, no decode loss at 27B. Smaller models keep the
  runtime's spin (blocktime 0 costs a 0.8B 16 % decode for 8 % prefill). The
  blocktime is one value per process, applied from the first model loaded.
- Optional `geist_backend_resources_snapshot`: Metal device allocated bytes and
  unified-memory attribution, callable during inference without GPU synchronization.
  CPU providers explicitly return unsupported. Allocation is not physical residency.
- **`tools/gen_synth_gguf.py --preset bonsai2-27b-pq2_0`**: a synthetic
  Ternary-Bonsai-2-27B, the real file's geometry, tensor formats (`PQ2_0`, BF16
  DeltaNet alpha/beta) and `prism.hadamard` keys to the byte (7.2 GB), so the
  27B ternary path can be timed without the download. `benchmark/results/
  TERNARY.md` has the first x86 numbers taken with it.
- **`tools/bench_revision_ab.py`: end-to-end A/B of git revisions, each built
  from scratch.** Every revision gets a git worktree of its own;
  `bench_perf_sweep` runs on the binaries in rotating order, next to a copy of
  the baseline binary as a control; each row reports the median per-cycle
  change with a distribution-free 95 % interval (the sign test's). An
  incrementally built tree differs from a clean build in code layout, which
  on x86-64 moved single prefill stages by 2-3 % on its own, and the control
  shows how far the host moves while it runs (`benchmark/METHODOLOGY.md`).


### Added
- **Ternary-Bonsai-2-27B on Vulkan** (PQ2_0 + `prism.hadamard`; #472, #473). PQ2_0
  matvec/GEMM kernels (struct-of-arrays repack at upload, float activations like
  metal), a PQ2_0 arm in the embedding lookup, and `fused->hadamard_rotate` on the
  device (blockwise orthonormal Walsh-Hadamard transform, block up to 1024,
  bit-identical to the host implementation). A small F16/BF16 matrix a GPU
  backend refuses to resolve (Bonsai's BF16 `ssm_alpha`/`ssm_beta`) is widened to
  F32 at load and runs on the device; the arena capacity now reserves for it.
  The 7.21 GB model fits an 11 GiB RTX 2080 Ti, passes the PrismML-fork goldens
  (prompt ids, next-token top 5, first 16 greedy tokens — `test_bonsai_e2e_int`
  now runs them on every available backend) and its logits are bit-identical to
  `cpu_scalar` (FP32 KV) on the 2080 Ti and the RADV iGPU. PQ2_0 also has a
  tensor-core GEMM (128 × 128 tile, f16 accumulation folded into f32 every 64 k;
  `GEIST_VK_PQ2_F32_ACC=1` for f32), a wide-load matvec with the activations
  broadcast from shared memory and a register-resident DeltaNet state; the
  model-owned default session is built on first use, so a model no longer holds
  a second, unused scratch pool. RTX 2080 Ti: pp512 ≈ 395 t/s (517 with
  `GEIST_M_MAX=128`), tg ≈ 36 t/s — the PrismML fork's Vulkan build does 556 and
  29.7; numbers, the side-by-side profile and the RADV analysis in
  `benchmark/results/TERNARY.md`.

- **Qwen3.5/3.6/3.8 on Vulkan** (#409, #410): the gated-DeltaNet mixer, partial
  RoPE, SiLU/SwiGLU and attention-gate epilogues, and GPU kernels for Q4_0,
  Q4_1, Q8_0, Q5_K and TQ2_0 (Q4_0/Q8_0/TQ2_0 are repacked struct-of-arrays at
  upload). A qwen35 model now loads and decodes fully on the device; logits are
  bit-identical to `cpu_scalar` on an FP32 KV cache (0.8B, 4B and the 27B Q4_0 on
  a 21 GiB RADV iGPU; RTX 2080 Ti for the smaller ones). The DeltaNet state is
  zeroed and snapshotted through `buffer_upload`/`buffer_download`, so it lives
  in unmappable VRAM and `session_reset` really clears it.
  Interleaved RoPE (llama family) no longer reads the query/key rows back to
  the host on every layer: llama-3.2-3B Q4_K_M prefill at pp1024 went from 37
  to 1024 t/s (the weights are permuted at load since #464).
- **BitNet prefill on Vulkan**: `relu_squared` and the BitNet int8 activation
  fake-quant (`fused->bitnet_act_quant`) run on the device instead of as host
  loops over mapped memory, one flush plus a PCIe round trip per layer. TQ2_0
  bitnet_b1_58-large on an RTX 2080 Ti: pp1024 67 → 1146 t/s, tg 50 → 284 t/s.
- New capability `weights_device_copy` (`geist_backend.h`): backends that upload
  their large 2-D weights themselves leave them out of the host arena, so a
  model is not held twice (a 16 GB model no longer asks for 32 GB).

- **`geist_model_load_with_opts`** (`@stability EXPERIMENTAL`, `<geist.h>`):
  load a model with explicit session bounds, so the buffers the model owns —
  RoPE tables, the default session's scratch — are sized for what the caller
  will actually use. `geist_model_load` is now a one-line wrapper that passes
  `nullptr` and keeps today's behaviour exactly. Additive: no existing caller
  changes, and the architecture vtable already carried the `opts` parameter
  (`state_create`), which the engine had been passing `nullptr` for.

- **Ternary-Bonsai-2-27B on CPU and metal** (PrismML's ternary
  Qwen3.8-27B, `PQ2_0` + `prism.hadamard.*`). New dtype `GEIST_DTYPE_PQ2_0`
  (appended after `IQ4_XS`; ggml type 142 of PrismML-Eng/llama.cpp). On
  `cpu_neon`: SDOT W2A8 decode GEMV and an NEON-dequant + SGEMM prefill, both
  on an x8-interleaved copy (`GEIST_PQ2_0_X8_GEMV=0` keeps the row kernel and
  ~6 GB of RSS). On `metal`: a PQ2_0 GEMV, the simdgroup GEMM and the
  embedding lookup. New optional backend slot `fused->hadamard_rotate`
  (`@stability EXPERIMENTAL`, `<geist_backend.h>`) for the blockwise
  Walsh-Hadamard activation transform the folded weights need, implemented
  by `cpu_scalar`, `cpu_neon`, `cpu_x86` and `metal`. A GGUF whose
  `prism.hadamard` keys the qwen35 forward cannot honour exactly is refused
  at load (`GEIST_E_FORMAT` / `GEIST_E_UNSUPPORTED`) rather than run with
  wrong math. Output matches the PrismML fork's (prompt ids, next-token top
  5, first 24 greedy tokens on the pinned chat prompt); numbers in
  `benchmark/results/TERNARY.md`.
- **Host DeltaNet sub-chunks** the delta rule at 64 tokens, and CPU backends
  declare `caps.dn_subchunk`: `GEIST_M_MAX=128` no longer pays O(C²) in
  DeltaNet on qwen35 models (logits byte-equal to before at m_max 64 and
  128). The default stays 64.
- **Dense F16/BF16 projections a backend cannot resolve** are widened to F32
  at load (Vulkan has no half-precision dense linear).
- **Metal runs F16/BF16 and I2_S linears** (#569; #564, #560). Half-precision
  weights get F16/BF16 variants of the F32 decode and GEMM kernels, so an
  all-F16 or all-BF16 model of any size now runs on Metal. Bonsai-27B logits
  are bit-identical to before, and the F32 widen copy is gone on Metal. I2_S
  gets a decode GEMV and a GEMM kernel: BitNet-2B-4T now runs end to end on
  Metal, with the same top-1 token as cpu_scalar (logit correlation 0.99993).
- **cpu_x86 runs the attention over the INT8 KV cache, its default, in its
  own AVX2 kernel.** It was the architecture's portable loop, vectorized by
  the compiler alone; the backend's AVX2 attention served only the F32
  cache. New optional backend op `fused->attention_kv_int8`
  (`GEIST_FUSED_ATTN_KV_INT8`, `struct geist_attention_kv_int8_args`,
  `<geist_backend.h>`): the layer plan binds it where the backend's probe
  accepts the geometry, and the architecture keeps the rotation
  (`GEIST_KV_ROT`). Its decomposed twin is the host loop over the same
  cache bytes, which `GEIST_KV_INT8_FUSED=0` keeps. The two agree to fp32
  rounding, not bit for bit (-ffast-math groups the softmax sums
  differently); any thread count gives the same bits. x86-64, 4 threads: per
  call 1.4-2.8x faster than the host loop (five head layouts, 512-8192
  positions, decode and 64-token prefill chunks; `bench_attention_int8` now
  times both). End to end (synthetic weights, both builds from scratch) at
  2048 positions, prefill -11 % and decode -11 % in the Llama 3.2 1B
  geometry (Q4_K), -24 % and -23 % in SmolLM2-360M's (Q8_0); at 512, the
  same within the noise in Llama 3.2 1B's, and in SmolLM2-360M's prefill
  -8 % (15 of 16 runs) and decode within the noise.
- **Attention over the packed INT4 KV cache is a backend op too**
  (`fused->attention_kv_int4`, `GEIST_FUSED_ATTN_KV_INT4`,
  `struct geist_attention_kv_int4_args`, `<geist_backend.h>`): K and V are
  packed U8 views, two signed 4-bit values a byte; the rest is
  `attention_kv_int8`'s. `cpu_neon` implements it with the `vdotq_s32` loop
  that was in the architecture layer, unchanged: the same instructions
  (clang 19, with and without OpenMP, alignment NOPs aside) and the same
  bits (kernel outputs and the logits of an INT4-KV session, plain and
  rotated, compared under qemu). The architecture's
  `attention_int4_via_buffers` is portable C, the decomposed twin, and
  `forward/attention.c` no longer includes `arm_neon.h`.
  `GEIST_KV_INT8_FUSED=0` keeps both host loops.

### Changed
- **`geist_attention_kv_int8_args` and `geist_attention_kv_int4_args` are one
  struct, `geist_attention_kv_args`** (`geist_backend.h`, EXPERIMENTAL, #631).
  The two had the same fields; the INT4 cache layout is now documented on the
  `attention_kv_int4` slot. Backends implementing either slot rename the
  argument type; nothing else changes.

- **Promoted to STABLE for the geist-runtime contract** (#622):
  `geist_model_load_with_opts`, `geist_model_load_from_memory_with_opts`,
  `geist_model_add_bos` and `geist_model_add_eos`.

- **Vulkan weight lookup is a hash index** (#469, #474 item 8). The host
  pointer → device buffer registry consulted on every `linear_t` and
  embedding call is indexed by an open-addressed table instead of scanned:
  75 000 lookups over a 300-weight registry take 0.2 ms instead of 4.8 ms
  (x86_64 release, about 16 µs saved per 250-linear decode token).
- **Vulkan: GGUF pages behind uploaded weights are released** (#468). A
  matrix the backend copied to the device no longer keeps its file pages
  resident (`gguf_release_range`, MADV_DONTNEED on the read-only mapping);
  a host fallback that still reads them faults them back in. On a
  unified-memory GPU this stops the model from being resident twice; a
  2-layer fixture's mapping drops from 18.5 MiB to 6 MiB resident after load.
- **cpu_x86 IQ4_NL and IQ4_XS run native int8 kernels on the GGUF bytes:
  decode about 4-5x, prefill about 1.7-1.9x faster** (#410). Both used to
  fall back to the generic dequantize-and-dot path. They now share the Q4_0
  kernels' Q8_0 activation quantizer and tiling, look the nibbles up in the
  non-linear table with one VPSHUFB per block, and sum with the sign trick;
  IQ4_XS adds its 6-bit sub-block scale. On 1B synthetic models (4-core
  Xeon) decode drops 77-84 % and prefill 39-48 %.
- **Metal wraps read-only `load_from_memory` bytes in place: one copy of the
  weights** (#577). Only file-backed memory was wrapped with
  `newBufferWithBytesNoCopy`; anything else was copied into a Metal buffer. A
  caller that verifies the GGUF into its own mapping and seals it with
  `mprotect(PROT_READ)` therefore held the weights twice on unified memory.
  Read-only anonymous memory now qualifies too (`load_from_memory` already
  requires the bytes to outlive the model), and the region check walks the
  128 MiB entries macOS splits a large mapping into, so a tensor across such a
  seam (Gemma 4 E4B's 1.9 GB per-layer table) is no longer copied either.
  HELIO with Gemma 4 E4B Q4_K_M on an M1 Max: peak RSS 9.9 -> 5.3 GiB, outputs
  identical. Writable heap memory keeps the copy.
- **Metal Q4_K/Q6_K prefill keeps ragged batches on the fast GEMM** (#578).
  A batch whose row count was not a multiple of the GEMM tile (32 rows for
  Q4_K, 64 for Q6_K) sent every tile of the matrix through a slower kernel,
  and a batch of 2-31 rows through the m8/m16 kernels, which cost as much as
  a full 64-row pass. Whole tiles now take the interior fast kernel and only
  the tail a bounded one; up to 9 rows go row by row through the matvec
  kernel; Q4_K takes the bounded simdgroup GEMM for 10-31 rows as the other
  formats do. Gemma 4 E4B, M1 Max: a 275-token prompt in 64-token chunks
  2.9 -> 1.2 s, 2 rows 301 -> 52 ms; HELIO's prefill P95 halves, outputs
  identical.
- **cpu_x86 Q3_K runs a native int8 kernel on the GGUF bytes: decode about
  29x, prefill about 3.5x faster** (#410). Q3_K used to fall back to the
  generic dequantize-and-dot path. The Q6_K raw kernels (decode GEMV and
  prefill GEMM) now also read Q3_K, which has the same shape (16 int8-scaled
  sub-blocks, unsigned codes with a uniform offset), with no predecoded copy
  of the weights. On a 1B synthetic Q3_K model (4-core Xeon) decode drops
  96 % and prefill 63-72 %, at both the AVX2 and the VNNI tier; Q6_K is
  unchanged.

- **cpu_x86 Q5_K runs a native int8 kernel on the GGUF bytes: prefill about
  2.2x, decode about 3.4x faster** (#410). Q5_K used to fall back to the
  generic dequantize-and-dot path. The Q4_K raw kernel is now generic over
  the block format, so Q5_K reads its fifth bit from `qh` and shares the
  maddubs/madd pipeline, with no predecoded copy of the weights. On a 1B
  synthetic Q5_K model (4-core Xeon) prefill drops 53-56 % and decode 70 %
  at both the AVX2 and the VNNI tier.

- **cpu_x86 Q4_0, Q4_1 and TQ2_0 prefill run AVX-512 VNNI register tiles:
  about twice as fast** (#410). On VNNI hosts M>1 now walks 4 output rows x
  4 tokens per tile in zmm registers with one VPDPBUSD per block pair (Q4_0
  / Q4_1) or four per 256-element block (TQ2_0), the pattern Q8_0 already
  used. The integer block sums are the AVX2 kernels' own, so results agree
  to float rounding. On a synthetic Llama-3.2-1B-geometry model, prefill of
  64 and 256 tokens drops 46 % for Q4_0 and 48-51 % for TQ2_0
  (`tools/bench_revision_ab.py`, 6 cycles, 6/6 faster); decode is
  unchanged. AVX2 hosts, and `GEIST_FORCE_ISA=avx2`, keep the AVX2 kernels.
- **cpu_x86 Q6_K prefill reads the GGUF bytes below AVX-512 VNNI: 7x faster,
  one copy of the weights** (#577). Q6_K prefill used to read a W8A8
  predecode (1.5 bytes per weight next to the 0.82 of the GGUF bytes) whose
  only vector kernel is AVX-512 VNNI; everywhere else its dot ran scalar.
  Below VNNI (AVX2 hosts, e.g. the Steam Deck) prefill now runs the native
  Q6_K kernel the decode path already used, tiled four tokens per weight
  row, and no predecode is built. On a synthetic Llama-3.2-1B-geometry
  all-Q6_K model at the AVX2 tier, prefill of 64 and 256 tokens is 86 %
  faster (`tools/bench_revision_ab.py`, 6 cycles, 6/6 faster), decode is
  within noise, and peak RSS drops from 2.33 to 0.95 GiB. VNNI hosts keep the
  predecode, which prefills about twice as fast there; `GEIST_Q6K_RAW=1`
  takes the raw kernel on any host, `=0` keeps the predecode.
  `test_x86_q6k_raw_unit` checks it against cpu_scalar under a derived
  activation-rounding bound and bit for bit against the decode kernel.
- **cpu_x86 keeps one copy of the Q4_K weights below AVX-512** (#577). Every
  Q4_K weight was repacked into a Q4_Kx8 or W4A8 blob about as large as the
  GGUF bytes, which stay resident too: with `load_from_memory` they are the
  caller's buffer, with `load(path)` the file's pages. The repack only pays
  off where the AVX-512 Q4_Kx8 prefill panels run; below them (AVX2 hosts,
  e.g. the Steam Deck) a new kernel now reads the GGUF block layout directly,
  with no repack. On a synthetic Llama-3.2-1B-geometry Q4_K model (small
  vocabulary) at the AVX2 tier, peak RSS after a prompt and 8 tokens drops
  from 1.31 to 0.68 GiB, loaded from memory or from the file, and
  decode and prefill are within noise of the repack (`tools/bench_revision_ab.py`,
  6 cycles). AVX-512 hosts keep the repack, which prefills about twice as
  fast there; `GEIST_Q4K_RAW=1` takes the raw kernel on any host, `=0` keeps
  the repack. `test_x86_q4k_raw_unit` checks the kernel against cpu_scalar
  under a derived activation-rounding bound.

- **Native TQ2_0 linear on cpu_x86** (#410). Ternary TQ2_0 ran the generic
  path, which decodes every trit to fp32 before the dot. It now stays in int8:
  the activations are quantized once per call with one scale per 256
  elements (as llama.cpp's Q8_K for this format), the 2-bit codes go straight
  into maddubs, and the -1 offset comes from each activation block's integer
  sum. The weights are read from the GGUF bytes, with no repack and no extra
  memory, and prefill tiles four tokens per weight-row pass. On a synthetic
  bitnet-large-geometry TQ2_0 model (4-core Xeon, `tools/bench_revision_ab.py`,
  6 cycles), decode takes 79-82 % less time and prefill at 128 and 512 tokens
  66-68 % less. `tools/gen_synth_gguf.py` writes TQ2_0 (`--wtype tq2_0`).
  Outputs move by int8 activation rounding, within the bound that
  `test_x86_tq2_0_unit` derives.

- **Native Q4_0 and Q4_1 linear on cpu_x86** (#410). Both ran the generic
  path, which dequantizes every weight to fp32 before the dot. They now stay
  in int8 like Q8_0 (#512): the activations are quantized to Q8_0 blocks once
  per call, and the raw nibbles go straight into maddubs, with the format's
  offset (Q4_0's -8, Q4_1's min) taken from each activation block's integer
  sum. The weights are read from the GGUF bytes, with no repack and no extra
  memory. Prefill tiles four tokens per pass over a weight row. On a synthetic
  Llama-3.2-1B-geometry Q4_0 model (4-core Xeon, `tools/bench_revision_ab.py`,
  6 cycles), decode takes 85 % less time and prefill at 128 and 512 tokens 46 %
  less. Outputs move by int8 activation rounding, within the bound that
  `test_x86_q4_0_unit` derives.

- **Vulkan prefill GEMMs run on GPUs whose subgroups are not 32 lanes**
  (#471). The register-tiled GEMMs assume one 32-lane subgroup per output
  row. On any other subgroup size, every batched linear fell back to one
  matvec dispatch per token. That covers RADV (wave64) and lavapipe (8
  lanes). Intel compiles each shader at 8, 16 or 32 lanes. Where the device
  allows it (`subgroupSizeControl`, `computeFullSubgroups`, 32 within its
  size range), these pipelines are now created with a required subgroup size
  of 32 and full subgroups, and the tiled GEMM runs. The tensor-core GEMMs
  keep the native size and are still used only on 32-lane devices. Devices
  that cannot pin 32, lavapipe among them, keep the matvec loop.
  `GEIST_VK_VERBOSE=1` reports the pin.
- **A DeltaNet model that a backend can run neither on the device nor on
  the host is refused at load** (#470, `geist_backend.h`, experimental). On
  Vulkan, a qwen35-family model whose DeltaNet heads exceed the shaders'
  limits (`head_k` > 256, `head_v` > 128, a conv outside 2..8) used to load
  and then fail the first prefill. The host fallback cannot map the recurrent
  state, which Vulkan keeps in VRAM. The load now fails and names the
  geometry. New `GEIST_FUSED_DELTANET_MIX` with the `dn_*` query fields;
  Vulkan's probe and kernel share one geometry check. Backends whose state is
  host-mappable (CPU, Metal) are unaffected.

- **A rotated model loads only where the backend promises its Hadamard
  geometry** (#495, `geist_backend.h`, experimental). `hadamard_rotate` now
  joins probe-and-bind: new `GEIST_FUSED_HADAMARD_ROTATE` and the
  `geist_fusion_query` fields `width`, `block`, `perm_hd`/`perm_nk`/`perm_rep`
  and `inverse`. The loader asks `supported()` for every rotated width
  instead of testing the slot for null. A `prism.hadamard.block_size` past
  4096 used to load on Metal and fail on the first token; it is now refused
  at load. Backends that install `hadamard_rotate` must answer the new op in
  `supported()`, or rotated models no longer load on them. The probe checks
  geometry only: a Metal shader that fails to compile still surfaces at the
  first call.

- **Llama-family Q/K rows are permuted once at load** (#464). GGUFs store
  `attn_q` / `attn_k` rows in interleaved RoPE pair order; the forward pass
  used to permute the q/k activations on every layer and token, on the host
  or through a per-backend fused op. The loader now reorders the weight rows
  head by head, so every family rotates half-split pairs and no backend needs
  an interleaved kernel. Logits are byte-identical (llama-3.2-3B Q4_K_M and
  Llama3-8B-1.58 TQ2_0 on cpu_scalar/cpu_neon/metal, both weight modes).
  Metal no longer flushes once per layer on llama: decode 1.45x on
  llama-3.2-3B, 2.6x on smollm2-360M (M1 Max). In mmap-alias mode the permuted
  q/k rows live in a backend buffer instead of the file mapping; on a
  `weights_device_copy` backend (Vulkan) in one host allocation the backend
  uploads from, so they stay out of the BAR window. An F16/BF16 q/k that a
  backend widens to F32 at load is permuted too.
  **Removed (EXPERIMENTAL API):** `fused->rope_apply_interleaved` and
  `GEIST_FUSED_ROPE_INTERLEAVED` from `geist_backend.h`; the enumerators after
  it shift by one.

- **A reset marks the Gated-DeltaNet state fresh instead of clearing it**
  (`forward/step.c`, `forward/layer_deltanet.c`). On the backends without a
  `deltanet_mix` (cpu_x86, cpu_scalar, cpu_neon) a reset cleared every
  DeltaNet layer's conv history and delta state S with memset on the
  calling thread, ahead of the next conversation's prefill: 157 MB on
  Qwen3.5-27B, 16.7 ms on a 4-vCPU Xeon. It now marks the layers fresh
  (`dn_fresh`), as does a new session, and each layer's next forward reads
  zeros for its state: the chunked prefill's first sub-chunk skips the two
  GEMMs on S, 40 % of its multiply-adds, and writes S instead of adding to
  it (`transformer_dn_head_chunk_fresh`); the token loop and a speculative
  snapshot clear the buffers first. On the synthetic Ternary-Bonsai-2-27B
  the reset takes 2 µs, the delta rule of a 64-token prefill 177 ms of
  thread time instead of 333, and the prefill after a reset 988 ms instead
  of 1025 (-4.4 % [-6.8, -1.5], 24 of 30 cycles, both builds from scratch;
  `bench_perf_sweep` starts its clock after the reset); reset and prefill
  together 986 ms instead of 1042 (-4.6 % [-8.4, -2.3], 16 of 20
  alternating runs). Decode is unchanged. The logits are the same bit for
  bit; `test_deltanet_reset_unit` fills the buffers with garbage after a
  reset and checks logits and state against a clearing reset, prompt by
  prompt, through decode and a speculative verify. Metal and Vulkan, whose
  `deltanet_mix` reads the buffers on-device, keep clearing them.
- **cpu_x86 runs RMSNorm and the residual add on the whole team in AVX2**
  (`cpu_x86/elementwise.c`). Both were cpu_scalar's, on the calling thread
  while the rest of the team waited: the two norms and two adds of each
  layer took 47 ms of a 64-token prefill of the synthetic
  Ternary-Bonsai-2-27B on a 4-vCPU Xeon (`perf`). The norm now spreads its
  rows over the team and the add its 4 KB chunks; below 16384 floats, a
  decode token's 5120 among them, the calling thread does them alone. The
  sum of squares stays a double, so the norm differs from cpu_scalar's only
  in the order of that sum, and the add is cpu_scalar's to the bit. A call
  at 64 × 5120 takes 54 µs instead of 339 (norm) and 49 µs instead of 218
  (add); in the model the calling thread spends 11 ms per prefill in them,
  and the prefill takes 1.067 s instead of 1.145 s (-5.8 %, 95 % interval
  -10.7 to -3.0 %, 24 of 30 cycles; both builds from scratch,
  `tools/bench_revision_ab.py`). `test_rmsnorm_add_x86_unit` holds the norm
  to a double reference within 4 ulp and the add to cpu_scalar's bits.
- **The layer-output scale is skipped when it is 1** (`layer_ple.c`). Only
  Gemma 4 (PLE) loads a per-layer output scale; every other model gets 1,
  and the step after each layer still multiplied the hidden state by it: a
  pass on the calling thread on the CPU backends, a dispatch on Metal and
  Vulkan. It now returns at once for a scale of 1, which changes no bit on
  the CPU backends. On a 4-vCPU Xeon the step took 10.6 ms of a 64-token
  prefill of the synthetic Ternary-Bonsai-2-27B and takes 0.05 ms now
  (`GEIST_PROFILE_PREFILL`): 1 % of the prefill, below what a clean-build
  A/B resolves on this host (-1.8 % [-5.9, +6.2] and +0.4 % [-5.9, +4.8] in
  two runs). The dispatch it saves the GPU backends per layer is
  unmeasured. `test_layer_scale_output_unit` checks that a scale of 1
  neither maps the state nor calls `scale_f32`, and that any other scale
  still applies on both paths.
- **The Walsh-Hadamard transform vectorizes its first passes** (`fwht.c`).
  Its passes of len 1, 2 and 4 have inner loops of 1, 2 and 4 butterflies,
  too short for the compiler to vectorize, and they ran scalar. Each now
  runs as one loop over the block, which vectorizes, with the same
  butterflies in the same order, so the result does not move by a bit (the
  Vulkan and Metal ports run that order). On a 4-vCPU Xeon a 1024-float
  block takes 0.63 ns per float instead of 1.98; the `prism.hadamard`
  rotation of the synthetic Ternary-Bonsai-2-27B takes 106 ms of thread time
  per 64-token prefill instead of 324 ms, and the prefill is about 5 %
  faster: over 40 cycles of three A/Bs (both builds from scratch,
  `tools/bench_revision_ab.py`) the median change per cycle is -5.2 % (95 %
  bootstrap interval -6.7 to -1.8 %), and 31 of the 40 cycles were faster.
  `test_fwht_unit` now pins the butterfly order to the bit.
- **The chunked DeltaNet prefill's conv vectorizes** (`layer_deltanet.c`).
  Its channel loop chose the source of every tap per element, the old conv
  state or the chunk's rows, and called silu's scalar `expf` beside it, so
  none of it vectorized. `transformer_dn_conv_silu_row` now picks a token's
  input rows before the channel loop, names the four taps of the kernel
  every known variant uses, and gives silu a pass of its own, which
  vectorizes where libm has a vector `expf` (glibc's libmvec). On a 4-vCPU
  Xeon the region takes 50 ms of thread time per 64-token prefill of the
  synthetic Ternary-Bonsai-2-27B instead of 427 ms, and the prefill takes
  1.099 s instead of 1.201 s (-11.8 %, 95 % interval -16.4 to -3.2 %, 10 of
  10 cycles; a second run gave -8.6 %, -11.9 to -0.1 %, 9 of 10; both builds
  from scratch, `tools/bench_revision_ab.py`).
  `test_deltanet_conv_unit` holds the row to a double-precision reference
  and a chunked prefill to the sequential recurrence on a Qwen3.5-style
  fixture, `test_deltanet_chunk_int`'s oracle without a model to fetch.
- **The chunked DeltaNet prefill makes no denormals** (`layer_deltanet.c`).
  The chunk scales by e^γ, γ the gating summed over up to 64 tokens. A
  fast-forgetting head runs γ past -87, and then the decay factors and their
  products are denormals, a microcode assist each on x86, in the chunk's
  SGEMMs as much as in its loops. `transformer_dn_head_chunk` now takes a
  factor below e^-60 as 0 (the attention kernels' floor), clamps the
  argument so that libmvec's `expf` never takes its slow path, and skips the
  forward substitution's entries below the floor. On the synthetic
  Ternary-Bonsai-2-27B 3-5 % of the chunk's scaled K and Q were denormal.
  On a 4-vCPU Xeon the head loop's thread time per 64-token prefill fell
  from 1.25 s to 0.37 s, and the prefill takes 1.186 s instead of 1.431 s
  (-15.9 %, 95 % interval -24.5 to -12.4 %, 10 of 10 cycles; both builds
  from scratch, `tools/bench_revision_ab.py`). The chunked logits are
  bit-identical to before. `test_deltanet_chunk_unit` now fails on any
  denormal in the chunk's output, state or workspace.
- **cpu_x86 runs SiLU, and SwiGLU's silu(gate) * up in one pass, in AVX2 on
  all threads** (`elementwise.c`). Before, it used cpu_scalar's
  single-threaded loop, a libm `expf` and a division per element, followed
  by a second pass for the multiply. The exp is Cephes' in AVX2 (1.26 ulp),
  floored at -87 so that it never takes libmvec's slow path. The fused
  `silu_mul` matches `silu` then `mul` bit for bit, and the exec plan now
  binds it on cpu_x86. On a 4-vCPU Xeon one call on a 64 × 17408 FFN gate
  takes 226 µs instead of 1143 µs. The synthetic Ternary-Bonsai-2-27B
  prefills 64 tokens in 1.507 s instead of 1.566 s (-3.9 %, 95 % interval
  -12.3 to -1.2 %, 9 of 10 cycles; both builds from scratch,
  `tools/bench_revision_ab.py`). `test_silu_x86_unit` holds `silu` to 8 ulp
  of a double reference and `silu_mul` to the bytes of `silu` then `mul`.
- **cpu_x86 prefills `PQ2_0` on AMX-INT8** (`kernel_pq2_0_amx.c`) where the
  host has it and Linux grants the tile data. The AVX2 GEMM ran at its floor,
  four `maddubs` per block, row and token; one `TDPBSSD` does a 16 × 16 × 64
  int8 product in 16 cycles. The weights enter as `code - 1` in tiles of 16
  rows, extracted once per block and reused for every 16-token tile, against
  the same int8 activations repacked per block; each block's exact int32 dots
  are scaled into fp32 accumulators two steps after their tile store, since
  a vector load can read a tile store only once it has committed. At m = 64
  on a 4-vCPU Xeon (Sapphire Rapids class) a 17408 × 5120 FFN matrix takes
  2.62 ms instead of 23.6 ms and the 5120 × 17408 one 2.66 ms instead of
  21.3 ms. The synthetic Ternary-Bonsai-2-27B prefills 64 tokens in 1.58 s
  instead of 7.21 s, 4.6 times as fast (-78.4 %, 95 % interval -79.1 to
  -76.9 %, 6 of 6 cycles; both builds from scratch,
  `tools/bench_revision_ab.py`). Per-thread scratch sits a page apart: packed
  side by side, the L2 prefetchers pulled the neighbour's lines across cores
  and two threads ran 1.6 times slower per core. `GEIST_FORCE_ISA` below
  `avx512_vnni` keeps the AVX2 GEMM; `test_pq2_0_unit` holds both to the
  exact W2A8 model.
- **cpu_x86 prefills `PQ2_0` with a W2 x A8 GEMM** (`linear_pq2_0.c`), the
  decode GEMV's arithmetic over many tokens, instead of the generic kernel
  that dotted fp32-decoded weight rows. Every token's row is quantized to
  int8 with its own absmax scale; a group of 4 weight rows walks the blocks,
  extracts each block's codes once and dots them against every token, with
  the accumulators in L1. At m = 64 on a 4-vCPU Xeon (Sapphire Rapids class)
  a 17408 × 5120 FFN matrix takes 22.7 ms instead of 107.5 ms and the
  5120 × 17408 one 20.3 ms instead of 204 ms. The synthetic
  Ternary-Bonsai-2-27B prefills 64 tokens in 7.31 s instead of 37.7 s, 5.2
  times as fast (-80.5 %, 95 % interval -80.8 to -78.9 %, 6 of 6 cycles; both
  builds from scratch, `tools/bench_revision_ab.py`). Each token row gets the
  same int8 activation as a decode step would. `test_pq2_0_unit` holds the
  GEMM to the exact W2A8 model token by token.
- **cpu_x86 decodes `PQ2_0` (Ternary-Bonsai) with a W2 x A8 GEMV**
  (`linear_pq2_0.c`) instead of the generic kernel, which turned every
  weight into fp32 one element at a time. It is cpu_neon's recipe in AVX2:
  the activation is quantized to int8 once per call and stored in the codes'
  packing order, the raw 2-bit codes go into `maddubs`, and the +1 bias
  leaves through each block's activation sum. The GGUF bytes are read as
  they are; nothing is repacked. The dot outruns DRAM, so the loop prefetches
  4 KB ahead: the hardware prefetchers alone held it to 18 GB/s on 4
  threads. On a 4-vCPU Xeon (Sapphire Rapids class) one 17408 × 5120 FFN
  matrix takes 0.56 ms instead of 25.5 ms (43 GB/s, the host's read
  bandwidth). The synthetic Ternary-Bonsai-2-27B decodes a token in 0.200 s
  instead of 7.70 s, 38 times as fast (-97.4 %, 95 % interval -97.6 to
  -97.3 %, 6 of 6 cycles; both builds from scratch,
  `tools/bench_revision_ab.py`). Prefill of more than one token stays on the
  generic kernel. The int8 activation is cpu_neon's, value for value: the
  scheme `benchmark/results/TERNARY.md` checked against fp32 activations on
  the real model. `test_pq2_0_unit` holds the kernel to an exact model of
  that arithmetic.
- **cpu_x86 runs the attention over the INT8 KV cache on AVX-512 VNNI**
  where the host has it (`attention_int8_avx512_vnni.c`; the dispatcher's
  tier, which `GEIST_FORCE_ISA=avx2` clamps, and cpuid decide, per call).
  The dots are `vpdpbusd`, one instruction per 32 bytes and head (per 64
  from head_dim 128 up) where the AVX2 kernel takes four per 32, with K
  turned into u8 once for all heads of a pass; the V sums are zmm FMAs; and
  head_dim 512, Gemma 4 E2B's full-attention layers, is a compile-time case
  like 64, 128 and 256. The integer dots and the order of every V sum are
  the AVX2 kernel's; the rest rounds differently (-ffast-math), so the two
  agree to rounding (at most 2.5e-6 of the output scale in the new
  `test_x86_attention_int8_unit`, which also runs under Intel SDE in CI).
  x86-64 (Sapphire Rapids, 4 threads), per call against the AVX2 kernel:
  8-33 % faster in Llama 3.2 1B's layout, 16-29 % in Qwen3-0.6B's, 27-48 %
  at 8/1 heads and head_dim 256 (Gemma 4 E2B's sliding layers) and 30-49 %
  at head_dim 512 (its full ones), within noise to -27 % in SmolLM2-360M's
  (`bench_attention_int8`, which now has the head_dim 512 layout). End to
  end at 2048 positions (synthetic weights), prefill -3 % (Llama 3.2 1B,
  Q4_K) and -6 % (SmolLM2-360M, Q8_0); decode within noise.
- **cpu_x86's INT8-KV attention takes its prefill work KV head by KV
  head.** Both kernels (AVX2 and AVX-512 VNNI) handed the prefill items to
  the thread team in query order, so every thread went through the K and V
  rows of several KV heads in turn: with SmolLM2-360M's five KV heads on
  four threads, all five, 5 MB at 8192 positions where one core's L2 holds
  2 MB. The same items now come KV head by KV head; the results are the
  same bits, and a decode runs as before. x86-64, 4 threads, a 64-token
  prefill chunk, both orders alternated in one process: SmolLM2-360M's
  layout -3 / -11 / -35 % at 512 / 2048 / 8192 positions (VNNI kernel;
  AVX2 -0 / -9 / -20 %), 32/32 heads -1 to -12 %, Llama 3.2 1B's and
  Qwen3-0.6B's +1 to -6 %, one KV head (Gemma 4 E2B) unchanged. End to
  end (synthetic weights, both builds from scratch), a 4000-token prompt
  prefills as fast as before within the noise, -1.8 % in SmolLM2-360M's
  geometry (Q8_0) and -2.3 % in Llama 3.2 1B's; the attention stage of the
  prefill profile took 11.8 % less time in SmolLM2-360M's, in every run.
- **cpu_x86's INT8-KV attention runs a prefill item over up to four
  queries.** Both kernels (AVX2 and AVX-512 VNNI) gave each work item one
  query, so a 64-token chunk read the same K and V rows 64 times, and from
  2048 positions on the rows no longer stayed cached from one item to the
  next. An item now takes up to four consecutive queries and runs each
  block of 512 positions for all of them before the next block; each query
  keeps its own arithmetic, so the results are the same bits. The plan does
  this only where a span runs past one block, the call reads more than 1 MB
  of K and V, and at least eight items remain; decode is unchanged. x86-64,
  4 threads, a 64-token chunk, per call at 2048 / 8192 positions: Llama 3.2
  1B's layout -30 / -44 % (VNNI kernel; AVX2 -21 / -35 %), Qwen3-0.6B's
  -43 / -44 % (-32 / -36 %), Gemma 4 E2B's full layers -19 / -35 %
  (-14 / -17 %), SmolLM2-360M's -4 / -30 % (-0 / -15 %: its 320-byte rows
  spread over all cache sets and stay cached longer); at 512 positions and
  in the sliding layers, where no item takes several queries, -11 to +2 %.
  Decode within +-3 %, except 32/32 heads (MHA) on the VNNI kernel, +1 to
  +4 %. End to end (synthetic weights, both builds from scratch), within
  the noise: a 4000-token prompt prefills 3.1 % faster in Llama 3.2 1B's
  geometry (Q4_K), a 2048-token one and SmolLM2-360M's as fast as before;
  at 4000 tokens the attention stage of the prefill profile took 19.7 %
  less time in Llama 3.2 1B's, in every run.
- **cpu_x86 sessions keep a layer's INT8/INT4 K and V caches apart in the
  cache sets.** K and V were buffers of their own, and large allocations
  start at the same offset in a page; one KV head's rows lie a cache row
  apart, so at a power-of-two row (512 bytes in Llama 3.2 1B) they take
  one n_kv_heads-th of the L1 and L2 sets, and a KV head's K and V rows
  took the same ones. A layer's K and V are now slices of one buffer, V
  half a row further into its page than K (half a page at most), on
  backends that set the new capability bit `kv_q8_block`
  (`geist_backend.h`, EXPERIMENTAL): `cpu_x86`. The results are the same
  bits. x86-64, 4 threads, a 64-token prefill chunk at 1024-4096 positions,
  per call: Llama 3.2 1B's layout -5 to -15 % (VNNI kernel; AVX2 -0 to
  -9 %), Qwen3-0.6B's -5 to -19 % (-4 to -10 %), 32/32 heads -26 to -39 %
  (-23 to -38 %); SmolLM2-360M (320-byte rows) and one KV head (Gemma 4
  E2B) within +-2 %; decode -10 to +3 %. End to end (synthetic weights,
  Llama 3.2 1B's geometry, both builds from scratch) the change is below
  the noise, -0.5 % and +0.4 % at 2048 and 4000 tokens; the attention stage
  of the prefill profile took 4.4 % less time, in every run.
- **cpu_x86 sessions keep a layer's FP32 K and V caches apart in the cache
  sets too.** The dense cache had the layout the INT8 one had before: K and
  V buffers of their own, at the same offset in a page. On backends that
  set the new capability bit `kv_dense_block` (`geist_backend.h`,
  EXPERIMENTAL), `cpu_x86`, a layer's FP32 (or F16) K and V are now slices
  of one buffer, V one KV head's slice further into its page than K
  (rounded up to 64 bytes; with one KV head, whose rows lie next to each
  other, not at all). The results are the same bits. x86-64, 4 threads,
  cpu_x86's FP32 attention per call at 512 / 1024 positions: a 64-token
  prefill chunk in Llama 3.2 1B's layout -26 / -25 %, Qwen3-0.6B's
  -19 / +1 %, Llama 3 8B's -26 / -1 %, decode -36 / -18 %, -9 / +1 %,
  -20 / -0 %; SmolLM2-360M's, 32/32 heads and one KV head within -4 to
  +5 %; from 2048 positions on no direction, -5 to +2 % (four points at
  +3 to +6 % in a first run came to -5 to +0 % on two more). V half a row
  on, as in the INT8 cache, gained more at 512 positions (-40 to -45 %
  with 8 KV heads) but was 0-5 % slower from 4096 on. End to end
  (synthetic weights, FP32 cache, both builds from scratch, 10 runs
  each), Llama 3.2 1B's geometry prefills a 1024-token prompt 4.2 %
  faster (the 64 decode steps after it -3.6 %, a 512-token prompt -1.8 %
  and -2.7 %: within the noise); the attention stage of the prefill
  profile took 26.5 % (16.4 %) less time, in every run. In SmolLM2-360M's
  geometry, whose rows take every set already, the attention stage did
  not move; there a session of 820 to 1638 positions now gets huge pages
  for its K and V (the allocator advises them from 2 MB, which the block
  reaches before K alone): at 1136 positions decode -6 %, prefill +1 %
  (neither beyond the noise).
- **cpu_x86's attention over the FP32 KV cache works as its INT8 one.**
  Each (query, head) pair was a work item that read its KV head's K and V
  rows on its own — 1 GB of reads for a 64-token chunk at 1024 positions
  in Llama 3.2 1B's layout — and a decode with fewer than 16 (query, head)
  pairs (SmolLM2-360M's 15 heads, 8 heads on one KV head) ran the scalar
  reference. Now a work item takes up to four query heads of one KV head
  and, in a prefill, up to four queries, scores eight positions at a time
  and keeps its V sums in registers, and a decode is split across the
  context into up to four chunks (`attention.c`, its plan measured for
  it). The same results to rounding: 1.4e-6 of the largest output at most
  in a prefill, 3.6e-6 in a split decode. x86-64, 4 threads, per call at
  512-8192 positions: a 64-token prefill chunk 48-82 % faster (Llama 3.2
  1B's layout -53 to -79 %), decode 29-91 % faster (-43 to -74 %; 15/5
  heads and one KV head, which ran the reference, -81 to -91 %). End to end
  (synthetic weights, FP32 cache, both builds from scratch, 8 runs each),
  Llama 3.2 1B's geometry prefills 512, 1024 and 2048 tokens 4, 16 and
  33 % faster and decodes 5 and 14 % faster after 1024 and 2048 (after 512,
  within the noise); SmolLM2-360M's prefills 1024 and 2048 tokens 15 and
  40 % faster and decodes 39 and 60 % faster.
- **The KV cache code of the architecture layer has no NEON left.** The
  last of it, the row absmax that scales K and V rows for the INT8 and INT4
  caches (`forward/kv_store.c`), is portable C that takes the maximum on the
  bit patterns (sign cleared, an unsigned integer max), which gcc 14 (x86-64,
  aarch64) and clang 19 (aarch64) vectorize; the float compare-and-select it
  replaces on x86 stays scalar under clang with `-fno-finite-math-only`. The
  same bits (INT8 and INT4 sessions compared under qemu); on x86-64 as fast
  a row of 64 and 12-17 % faster at 128 and 256.
- **cpu_neon runs the attention over the INT8 KV cache, its default off
  Apple, as its own kernel** (`fused->attention_kv_int8`, built with
  FEAT_DotProd). The `vdotq_s32` loop moves out of the architecture layer
  unchanged: the same instructions (clang 19, `-mcpu=cortex-a76`; with
  OpenMP the loop's outlined function is instruction for instruction the
  one before) and the same bits (every output of the kernel and the logits
  of an INT8-KV session, plain and rotated, compared under qemu). The
  architecture's loop is portable C only now. It still runs for
  `cpu_scalar` and under `GEIST_KV_INT8_FUSED=0`, where on arm64 its dots
  are whatever the compiler makes of it (clang 19: `smull`/`saddw`, not
  `sdot`).
- **cpu_scalar's linear kernels allocate nothing.** For every quantized and
  half-precision weight they took a heap row buffer per call, which
  `geist_weight.h` rules out for `linear_m1` / `linear_mN`, and returned
  without writing `y` when it could not be had. They are now
  `geist_linear_ref`, which decodes a row a tile at a time into a stack
  buffer: the same bits on the dtypes tested, F16 26 % faster at m = 1,
  the rest unchanged within noise.
- **A Qwen3.5 prefill no longer allocates per DeltaNet layer.** The chunked
  delta rule staged each chunk in a fresh heap buffer, about 2.4 MB for the
  0.8B geometry on 4 threads, and more with more threads. The session now
  keeps that buffer, sized by its first chunked prefill. An allocator that
  maps and unmaps such blocks every time, as musl's does, paid about 2,800
  page faults per 256-token prefill for it and took about 4 % longer
  (measured with glibc told to do the same). With glibc's default there is
  no measurable change. The buffer now stays resident for the life of the
  session instead of being returned after each chunk.
- **The first token after a prefill costs no forward pass.** `decode_step`
  returns the token the last forward predicted and leaves the forward that
  appends it to the next call on the session: the next step, or a peek,
  prefill, pin or speculative call, each of which runs it first. `reset`
  drops it. Tokens, logits and `kv_len` are unchanged. The time to the first
  token is now the prefill alone: 164 → 122 ms for a 16-token prompt on
  Llama 3.2 1B Q4_K (x86-64, 4 threads). A generation that ends in a reset
  skips its last forward, and the per-token decode time is unchanged.

  With a sampling configuration, a reset directly after decode steps also
  skips that forward's random draw. The tokens sampled after it therefore
  differ from 0.11 for the same seed, though they are still the same from
  run to run. `<geist_arch.h>` now documents that an architecture may defer
  the forward.
- **The public headers are includable from C++.** `include/` writes its
  `[static len]` array-parameter contracts as `GEIST_AT_LEAST(len)`, which
  expands to `static len` in C and to nothing in C++; `extern "C"` alone could
  not make them parse, so `<geist_util.h>`, `<geist_arch.h>` and
  `<geist_backend.h>` were unusable from a C++ translation unit. No C-visible
  change — same parameter types, same diagnostics — and `make check-headers`
  now compiles every public header standalone as C23 and as C++17 on every PR.
- **`buffer_upload` / `buffer_download` take a non-null host pointer, as
  `geist_backend.h` always declared** (`GEIST_AT_LEAST(n_bytes)`). The CPU
  backends null-checked it anyway, but under that contract gcc and clang
  delete the check at `-O1` and above, so only a `-O0` build ever ran it;
  removing it leaves their optimized machine code unchanged. Metal, whose
  check did run, no longer returns `GEIST_E_INVALID_ARG` for a null pointer,
  and Metal and Vulkan now spell the contract `[static n_bytes]` like the
  vtable.

### Removed
- **`geist_decision_supported` and `geist_decision_reset`** (EXPERIMENTAL,
  #631). The first was `geist_decision_mode_supported(m,
  GEIST_DECISION_DENSE)` under another name; the second repeated what every
  `geist_decision_score` already does before its query. Only the tests
  called either. Use `geist_decision_mode_supported` with the mode you will
  create; a score needs no reset.

### Fixed
- **An idle process on the CPU backend no longer keeps its OpenMP workers
  spinning** (#651). cpu_neon asks libomp for `OMP_WAIT_POLICY=active`, which
  made `KMP_BLOCKTIME` infinite. A process holding a model and waiting, such
  as a chat at its prompt, kept 3-5 cores at 100 % until it exited: SmolLM2
  360M on an M1 Max idled at ~440 %, now 0 %. The backend now also sets
  `KMP_BLOCKTIME` to `GEIST_IDLE_SPIN_MS` (200 ms; override with the
  variable of the same name). That is far above any gap between decode
  steps. It also sizes the pool through `OMP_NUM_THREADS` instead of
  `omp_set_num_threads()`, which had initialized libomp at backend create.
  That initialization had kept the per-model blocktime from ever taking
  effect in-process, so the `0` meant for Qwen3.5 from 4 GiB never applied.
  It now could, but on Ternary-Bonsai-2-27B (M1 Max) it measured prefill
  -9.6 % and decode +18.3 %, so that row now keeps the idle bound too.
  `GEIST_PREFILL_BLOCKTIME_MS` works in-process now. An explicit `KMP_BLOCKTIME`, `OMP_WAIT_POLICY` or
  `OMP_NUM_THREADS` in the environment still wins. Linux builds (libgomp)
  read these variables only at process start and were not affected unless
  `OMP_WAIT_POLICY=active` came from the environment. The docs now pair
  that with `GOMP_SPINCOUNT=200000000`.
- **A Metal backend destroyed before its first op no longer leaks its device
  and command queue.** `metal_destroy_state` released the device, the queue
  and every library behind `if (st->f32_matmul_sg_pipeline != nullptr)`, a
  pipeline that is built lazily on the first quant op. A backend created and
  destroyed without running one (a probe, a failed model load) leaked
  them; the guard dates from the #178 module split. `leaks --atExit` on 20
  create/destroy cycles reported a leaked `MTLCommandQueue` and now reports 0.
- **GGUF string metadata length check** (#622). `gguf_get_meta_string` bounded
  a value by `8 + length > payload`, which a length near `UINT64_MAX` wraps
  past; the check is a subtraction now (AGENT.md §4), shared with the new
  index accessor `gguf_meta_string_at`.
- **Vulkan: a failed submit no longer hands out stale results; sizes past
  32 bits fail instead of wrapping** (#474). After a dropped batch,
  `buffer_map` returns nullptr with `GEIST_E_BACKEND` as the backend error
  (and the host-path linear, a host buffer copy and a download report the
  failure); every transformer caller that maps a buffer now turns nullptr into
  an error instead of dereferencing it. The push constants, dispatch sizes and
  offsets in `ops.c` go through a checked narrowing (`vk_ckd_u32`), so a value
  the shaders cannot index makes the op return `GEIST_E_INVALID_ARG`. The x
  ring is checked against `max_m` x `n_in` at weight resolve (a weight that
  could not be staged now fails the load rather than running as a silent host
  linear) and is created there, with the argmax word, instead of on the first
  decode.
- **A session's KV cache ignored its own `max_seq_len`** (#577). It was sized
  from the model's cap, so on a model loaded with a 32768-token cap a
  64-token session still held 32768 rows of KV (64 MiB in FP32 for a
  two-layer test model). It is now sized from the session cap, as
  `docs/API_CONTRACT.md` promises. `docs/BACKENDS.md` gains a "Resident
  memory per backend" section: which backends keep repacked weight copies,
  the switch for each, and the per-session KV formula.
- **Models with IQ4_NL or IQ4_XS token embeddings failed prefill** with
  `GEIST_E_UNSUPPORTED` ("unsupported dtype for row dequant"): the embedding
  row lookup had no case for either format. It now decodes them with the
  formats' own row decoders.
- **Vulkan DeltaNet and RMSNorm on GPUs with subgroups narrower than 32
  lanes.** Their reductions kept one shared slot per subgroup, sized for 32
  lanes, so on llvmpipe (8 lanes) and Intel (8 or 16) the extra subgroups wrote
  past the array. The DeltaNet mixer returned NaN, so qwen35-family models ran
  wrong on those devices. The slots now fit any subgroup size, and the
  DeltaNet parity test runs in both Vulkan CI jobs.
- **A failed Vulkan dispatch is an error, not a silent host rerun** (#474,
  item 2). The elementwise ops, RMSNorm (plain and with residual), RoPE,
  scale, attention and the Hadamard rotation try the GPU first and keep a
  host loop for shapes the shaders do not cover. "Not applicable" and "the
  dispatch failed" were one answer, so a command-buffer or descriptor failure
  (device lost, out of memory) re-ran the op on the host and returned
  `GEIST_OK`. Only a shape the shaders do not cover takes the host loop now;
  a failed dispatch returns its error. `test_backend_vulkan_dispatch_fail_unit`
  makes `vkBeginCommandBuffer` fail and checks every such op.
- **Vulkan fusion probes answer what the kernels run** (#474, item 3). The
  plan binds a fused kernel when the probe says yes and then treats a refusal
  as a layer error. The q/k/v prep probe accepted any even `head_dim`, but the
  kernel stops at 512, so a model with a wider head failed its first forward.
  The probe now applies the same limit. The gate/up probe and both gate/up
  kernels now share one geometry check, which also bounds the sizes to the
  32-bit push constants. `GELU_TANH_MUL_SCALED` probes no, because the Vulkan
  op is a host loop. `test_fused_probe_agreement_unit` now covers Vulkan and
  runs in both Vulkan CI jobs.
- **An F16/BF16 matrix no backend kernel covers fails at load, not at the
  first prefill** (#564). A backend that refuses a half-precision matrix gets
  it widened to F32 when it has at most 4M elements. A larger one used to load
  and then fail the first prefill with "resolver installed no kernel". The
  load now returns `GEIST_E_UNSUPPORTED`, and the message names the tensor,
  its dtype and its shape. Metal has run F16/BF16 natively since #569, so
  this is now a safety net.

- **Metal loads models with small F16/BF16 matrices under
  `GEIST_WEIGHT_MMAP=0`** (#561). The weight arena counted the second staged
  copy and the F32 copy of a widened half-precision matrix only on a backend
  with `weights_need_backend_arena`, but Metal widens without that cap:
  Ternary-Bonsai-2-27B ran out of arena at `blk.63`, llama-3.2-3B with F16
  `attn_k` ~500 MB early at `blk.22`. Both load now, and their logits match
  mmap-alias byte for byte. A backend that resolves such a matrix natively
  gets an arena larger by that surcharge.

- **Metal loads a model in milliseconds instead of up to a minute** (#555).
  The check whether a weight lives in a file mapping asked `mach_vm_region`
  for `VM_REGION_EXTENDED_INFO`, which walks every page of the whole GGUF
  mapping, once per tensor: 84 ms per tensor on a 16 GB model, and
  qwen3.8-27B took 68-75 s to load. The short submap flavor answers from the
  map entry alone; the 27B now loads in about 60 ms, qwen3.5-4B in 75 ms
  instead of 3.4 s.

- **`geist_model_load` and `geist_model_load_from_memory` return the cause's
  status.** Every architecture failure used to come back as `GEIST_E_IO`
  (`GEIST_E_FORMAT` from memory), even when the cause was an out-of-memory or
  an unsupported model. The architecture now hands its status up through the
  create-time error slot: a GPU budget refusal is `GEIST_E_OOM`, and BitNet on
  Metal (no `relu_squared`) is `GEIST_E_UNSUPPORTED`. The old code stays the
  fallback when no layer names a cause (#531).

- **The metal backend no longer leaks a command buffer and an encoder per
  submission** (#527). It drives Metal from plain C, where nothing drained the
  autoreleased `commandBuffer` and `compute`/`blitCommandEncoder` results: a
  decode loop's `phys_footprint` grew 7.3 KiB per token on qwen3.5-0.8B and
  9.2 KiB on gemma4-e2b (M1 Max), 7 to 9 GB per million tokens in a
  long-running server. Each command sequence (one prefill batch or decode step)
  and each standalone submission now runs in its own autorelease pool; growth
  is zero within noise and outputs are byte-identical.
  `test_metal_autorelease_unit` (opt-in, `GEIST_TEST_METAL_AUTORELEASE=1`)
  bounds it.
- **A null array passed to the public session API returns
  `GEIST_E_INVALID_ARG` in release builds too.** `geist_session_tokenize`,
  `pin_prefix`, `decode_speculative`, `attach_audio`, `audio_push`,
  `attach_image` and `attach_video` null-checked their arrays, but the headers
  declared them `GEIST_AT_LEAST(n)`, i.e. non-null. gcc and clang believed the
  declaration and deleted the check at `-O1` and above, so a null array was
  dereferenced. `prefill_tokens` had dropped its check to quiet gcc. All eight
  now take plain pointers and check them. The parameter types are unchanged,
  so there is no source or ABI change, and the preconditions only relax:
  `tokenize`'s `out_ids`, `pin_prefix`'s `ids` and `decode_speculative`'s
  `history` may be nullptr when their length is 0, and so may `ids` in the
  arch vtable's `pin_prefix`. For the three STABLE symbols this is a
  compatible change (`docs/API_CONTRACT.md`). One loss: gcc no longer warns a
  C caller that passes a visibly short array. `-Wno-nonnull-compare`, which
  hid the contradiction on every gcc build, is gone from `TARGET=linux` and
  `TARGET=pi5`.
- **Streaming audio emitted a wrong sub-token block when the encoder worker
  woke at 46 mod 48 mel frames** (#506): the subsample's last row reads one
  frame past the real ones, so a mid-stream push whose sub-token count ended
  exactly on a 12-token block sent that block to the LM with its last token
  computed from zero padding (~15 off) and never recomputed it — a greedy
  prediction flipped whenever the top-2 margin was under the resulting ~2.5
  logit shift. Mid-stream pushes now emit only sub-tokens no later frame can
  change (`audio_subsample_stable_tokens`), and the incremental subsample
  cache derives layer 1's stable rows from layer 0's instead of from a row
  parity that missed the odd-length case. The stream-parity unit test sweeps
  the cut points that bit.
- **Prefix pinning on gated-DeltaNet families refused** (#452): `pin_prefix`
  returned OK on a qwen3.5 session while `session_reset` clears the recurrent
  state and kept `kv_len` at the prefix, so the first decode after a reset
  diverged from a fresh prefill. It now returns `GEIST_E_UNSUPPORTED`, which
  the reset path's comment had promised all along.
- **`geist_session_tokenize` truncated silently on GGUF-embedded tokenizers**:
  a text needing more than `out_capacity` tokens returned `GEIST_OK` with the
  first `out_capacity` ids (`out_capacity == 0` returned `GEIST_OK` with none),
  although the STABLE contract says `GEIST_E_INVALID_ARG` on overflow and the
  `tokenizer.bin` path already returned it. The encoder stopped at its buffer
  and still reported success; it now fails instead, with `*n_out == 0` and
  nothing written. An allocation failure inside that encoder is now
  `GEIST_E_OOM` instead of `GEIST_E_IO`. `set_prompt` used the same encoder:
  a prompt past its internal bound (reachable only with an SPM vocab that has
  no `▁` piece) now fails instead of prefilling a shortened prompt.
- **A GGUF merge without a space reached `memcpy` as a null pointer**:
  `gguf_tokenizer_load` gave a `tokenizer.ggml.merges` entry without a
  space a null right half, and `gguf_tokenizer_load_copy` then copied it
  with `memcpy(dst, nullptr, 0)` — undefined even for zero bytes, and
  flagged by UBSan on glibc. The empty half now points at the end of the
  string. It takes a malformed file; no shipped model has such a merge.
  Found by the tokenizer fuzzer.

### Fixed

- **KIVI: `pin_prefix` on a used session wrote outside the residual ring.**
  Pinning reset `kv_len` but not the KIVI drain counters. Once 128 tokens
  had drained, the prefix prefill wrote below the ring's start: a heap
  overflow, which ASan flags. With fewer tokens it packed stale rows into
  the 2-bit cache. `pin_prefix` now empties the session the way `reset`
  does, which also empties the MTP cache and the DeltaNet state.
- **KIVI: a pinned prefix was corrupted by a long turn and a reset.** A
  prefix that is not a whole number of 128-token groups keeps its last
  rows in the residual ring, and the next drain reuses those rows. Reset
  then read them back from the wrong place, so every later turn saw a
  corrupted system prompt: logits were off by up to 59 on SmolLM2 360M.
  Those rows are now copied when the prefix is pinned and written back on
  a reset that follows a drain.
- **Qwen3.5: `pin_prefix` no longer accepts a prefix that a reset loses.**
  Gated-DeltaNet layers carry a recurrent state, and a reset clears it to
  the empty sequence. After the first reset, a pinned prefix was still in
  the attention layers' KV cache but missing from the recurrence, and
  nothing reported it. `pin_prefix` now returns `GEIST_E_UNSUPPORTED` for
  a non-empty prefix on such a model. `n = 0` still empties the session.
- **A CPU without the build's instruction set is refused instead of
  crashing.** The target flags let the compiler use their features in any
  function. For the aarch64 `linux` target those are ARMv8.2 dotprod and
  fp16; for `x86-64-v3` they are AVX2, FMA, BMI2 and F16C. A Cortex-A53
  or A72 (Raspberry Pi 3/4) therefore died with SIGILL during its first
  decode. `geist_backend_create` now returns `GEIST_E_UNSUPPORTED` and
  names the missing feature. `mk/target-linux.mk` shows how to build for
  such a core: `BACKENDS=cpu_scalar` with a matching `CFLAGS_TARGET`,
  since the cpu_neon kernels need dotprod to compile at all.
- **A quantized weight whose rows are not whole blocks is refused.** The
  kernels decode a weight row by row, so a row that ends inside a block
  starts the next one at the wrong byte and leaves its own end undecoded.
  The GGUF reader and `resolve_weight` checked only that the tensor as a
  whole was whole blocks: Q4_0 with 48 columns and 2 rows loaded. Every
  resolver now returns `GEIST_E_FORMAT` for it, and for a tensor that is
  not whole blocks either, which the check used to let through.
- **A CPU linear kernel that cannot take its fast path still computes `y`.**
  The kernels return void, so the caller takes `y` as written. When their
  activation scratch could not be allocated, the cpu_x86 and cpu_neon
  kernels wrote zeros, left `y` unwritten, or (cpu_neon Q4_K and Q6_K
  prefill, TQ2_0, I2_S) dereferenced the missing per-thread workspace and
  crashed. Given more than 128 rows, the cpu_neon Q3_K, Q5_K, Q8_0, IQ2_S,
  IQ3_S, TQ2_0 and I2_S prefill kernels returned without writing `y`; the
  engine never passes that many (`caps.max_m`). All of these now compute `y`
  with `geist_linear_ref`, which needs no scratch. The fast paths are
  unchanged: their hot loops disassemble to the same instructions, and
  Q8_0 end to end is within noise.
- **`geist_weight.h` documented the wrong argument order for `linear_mN`.**
  The usage line read `w->linear_mN(x, w, m, be, y)`; the typedef, and every
  kernel, take `(m, x, w, be, y)`. Only the comment changed.
- **`tools/bench_quality_perf.py --record` created `benchmark/BENCHMARK.md`**
  when run without `--benchmark-md`: its default still named that file,
  which no longer exists. The default is now `benchmark/results/APPLE.md`,
  the file `make bench-small` / `bench-detailed` record into.

## [0.11.0] — 2026-09-06

Ternary BitNet embedding models. Microsoft's July 2026 releases —
`BitNet-embedding-0.6B` (Qwen3 backbone) and `BitNet-embedding-270M` (Gemma3)
— are embedding models, not generative LLMs: natively trained at W1.58A8,
mean-pooled, with no LM head. This release is the converter, the
per-projection input norms they need, the pooling path, the embedding
accessor, `gemma3`, and the measurement apparatus.

geist reads the checkpoints as Microsoft ships them: both the safetensors,
via the in-tree converter, and the ready-made GGUFs on the model pages. On
the published 0.6B it reproduces the vendor's own printed embedding to
**RMSE 8.5e-4**. That is the only external ground truth available —
upstream's `llama-embedding` cannot run these checkpoints at all.

What that number does not cover is speed. `benchmark/embedding_protocol.json`
stays at `UNMEASURED`: a throughput figure needs a quiesced host, and none
was available. Nothing in this release claims one.

Two things are worth reading before upgrading. The pooling in these models is
**mean**, not last-token as their model cards say in prose, and geist was
wrong about it for the whole of this release's development — the file, the
vendor's own command, and the numbers all say mean. And
`geist_session_peek_logits` takes its arguments in the other order now, a
deliberate exception to the `STABLE` promise recorded in
`docs/API_CONTRACT.md`.

### Changed (BREAKING)
- **`geist_session_peek_logits` takes its arguments in the other order**:
  `(size_t *n_logits, struct geist_session *s)`, was `(s, n_logits)`. Code
  built against 0.10.8 or earlier will not compile; swap the two arguments.
  The matching `struct geist_arch_ops_decoder::peek_logits` vtable slot moved
  with it, so out-of-tree architectures must swap too.

  This is a source-incompatible change to a `STABLE` symbol inside 0.x, which
  `docs/API_CONTRACT.md` otherwise reserves for a major bump. It is taken
  deliberately: the accessor family now follows AGENT.md §1's out-size-first
  order consistently, rather than carrying a split convention past 1.0, and
  the user base is currently small enough to absorb it. Recorded as an
  explicit exception in `docs/API_CONTRACT.md` rather than left implicit.

### Added
- **BitNet embedding models (July 2026)**, in three parts. What is and is
  not verified is set out in `docs/BITNET_EMBEDDINGS_PLAN.md`; the short
  version is that the forward path now reproduces the vendor's own published
  embedding to RMSE 8.5e-4, and that no throughput number has been taken.
  - `tools/convert_bitnet_embedding.py` converts the safetensors checkpoints
    to GGUF with I2_S ternary packing. numpy and the standard library only —
    no pinned llama.cpp branch and no torch, unlike Microsoft's converter.
    The I2_S packing is verified byte-identical against `pack_i2_s` from
    `tests/test_i2_s_parity.c`.
  - Per-projection input RMSNorm in the transformer arch, behind
    `has_projection_input_norms`. The fused triple-QKV and gate_up paths are
    disabled for such models: those kernels assume q/k/v (and gate/up) share
    one normalised input, which per-projection norms break.
  - `geist_session_peek_embedding(size_t *n_dims, struct geist_session *s)`
    (`@stability EXPERIMENTAL`, `<geist_util.h>`): the pooled, final-normed,
    L2-normalised sentence embedding for what a session has prefilled, with
    the same borrow-a-pointer ownership as `geist_session_peek_logits`.
    Returns nullptr on a generative model. Its parameter order follows
    AGENT.md §1 (out-size first, handle last), and `peek_logits` was moved to
    match it — see the breaking change above — so the two accessors now read
    the same way round. `geist_session_decode_step` in turn returns
    `GEIST_E_UNSUPPORTED` on an embedding model — prefill ran, there is
    simply no token to emit. `struct geist_arch_ops_decoder` gains a
    matching optional `peek_embedding` slot.
  - Models declaring a pooling this build does not implement are **refused
    at load** rather than pooled a plausible-looking wrong way.
  - `gemma3` architecture family — the 270M's backbone, and accepted on its
    own merits. `config.has_embed_scale` is split out of `has_ple`: the
    `sqrt(d_model)` embedding scale used to ride on the per-layer-embedding
    flag, which only worked while one family had both. gemma4 is unchanged.
    Scoped to the BitNet embedding 270M's geometry; stock Google Gemma-3
    GGUFs are untested. The 270M still cannot use **ternary** weights —
    geistlib blocks I2_S at 256 elements and its hidden size is 640 — so it
    converts with `--outtype f16` until a 128-granular I2_S path exists.
  - Measurement apparatus. `tools/dump_geist_embedding` writes a set of
    prompts' embeddings to a self-describing `.gemb`;
    `tools/eval_embedding_fidelity.py` gates cosine similarity against a
    reference at a 0.999 floor and carries a `--selftest`;
    `benchmark/embedding_protocol.json` pins the throughput protocol
    (pp128…pp4096, median of 3, `decode_n: 0` — these models emit no
    tokens). **Correctness now has a number and speed does not**: the
    published-GGUF test reaches RMSE 8.5e-4 against the vendor's vector,
    while `embedding_protocol.json` stays at `UNMEASURED` — a throughput
    figure needs a quiesced host, which neither CI nor a container is.


- **`make test-embedding`** — the embedding chain executed rather than
  inspected. `tests/scripts/embedding_e2e_smoke.py` builds a synthetic
  checkpoint in the real tensor layout, converts it, loads the GGUF, prefills
  and reads back the pooled vector, then asserts the structural invariants: the
  vector is finite, L2-normalised, bit-identical across repeated runs of the
  same prompt, different for different prompts, and demonstrably affected by
  each of the seven per-projection input norms. Skips (77) without numpy or a
  built `dump_geist_embedding`. Random weights, so it proves the chain *runs*,
  not that it computes the right thing — that still needs the real checkpoint
  and `tools/eval_embedding_fidelity.py`.

  The norm check perturbs half of each norm vector rather than scaling all of
  it: a uniform scale is cancelled exactly by the next RMSNorm downstream, so
  it cannot tell an applied norm from an ignored one.

  The target honours `MODE`, so `make MODE=asan test-embedding` runs the whole
  chain under AddressSanitizer — which is how the `scratch_proj_in` leak above
  surfaced.

- **PQ2_0 shares work between two projections over one x.** `cpu_neon` now
  installs `linear_pair_m1` / `linear_pair_mN` for PQ2_0, so FFN gate/up and
  attention q/k/v quantize the activation once (decode) or permute it once
  (prefill) instead of twice, and the decode forms walk both output ranges
  in one parallel region rather than two. Isolated-kernel A/B on Bonsai-27B
  shapes: attention q/k +6 % (stable across four rounds), FFN gate/up
  +1-4 %, prefill at m=128 +1-4 %. Bit-exact against the two separate calls
  — the pair is a scheduling change, not a numerical one.

- **The Hadamard rotation makes two fewer passes over each row.**
  `fwht_orthonormal` folds its `1/sqrt(n)` into the last butterfly stage
  instead of walking the block again for one multiply per element, and the
  host `geist_hadamard_rows` folds the sign vector into the gather it
  already performs (forward) or applies it per block while that block is
  still in L1 (inverse). Isolated A/B on Bonsai-27B widths: decode forward
  +7 % at width 5120 and +4 % at 17408, decode inverse +3 %, prefill at 128
  rows +4-6 %, stable across three rounds. Output is bit-identical -- checked
  against the previous implementation over every block size from 1 to 8192
  and over 18 shape/sign combinations. The `fwht` half also serves the
  INT8 KV-cache rotation in `forward/kv_store.c`.

- **`GEIST_DTYPE_PQ2_0` no longer shifts `BINARY`/`TERNARY`/`CUSTOM`.** It was
  inserted at 19, which moved those three off the values v0.11.0 published
  (19/20/21) — the exact breakage the note above `IQ4_NL` was written to
  prevent. PQ2_0 moves to the end of the enum (22) and the published values
  are restored; the metal embedding shader's dtype literal follows, and a
  `static_assert` now pins **every** dtype that shader hardcodes, not just
  the newest one. New `GEIST_DTYPE_COUNT` sentinel for sizing dtype-keyed
  tables: `CUSTOM` had been serving that role, so a dtype past it silently
  fell out of the weight-path counters. Caught before a release carried it.

### Fixed
- **The metal quant pipeline table dispatched a nil kernel.** Collapsing the
  five per-format selection chains into `metal_quant_pipes_for` dropped the
  Q5_K default that used to catch the formats with no naive kernel, so
  `PQ2_0`, `IQ4_NL`, `IQ4_XS`, `Q3_K` and `IQ3_S` reached
  `setComputePipelineState:nil` — a process abort — on the one shape neither
  GEMV nor GEMM took (`rows == 1`, `n_out < 4`). Their bounds-checked GEMM
  now takes every shape the GEMV refuses, and nothing is encoded when a
  pipeline failed to build. `test_backend_metal_parity_unit` covers the five
  tiny-`n_out` shapes; without the fix it segfaults.
- **PQ2_0 never reached the metal embedding lookup.** The shader arm and
  `metal_embed_table_geometry` were extended, but `metal_fused_supported`'s
  dtype list was not, so `exec_plan`'s probe said no and every token fell
  back to the host dequant.
- **The metal crossovers ignored an applied calibration blob.** They were
  resolved inside `metal_create`, which is strictly before
  `geist_backend_apply_calibration` can run. They are now folded in at the
  first `resolve_weight`, the way `cpu_neon` overlays its kernel policy, so
  a calibrated M4/M5 no longer runs the M1 Max seed.
- **The PQ2_0 kernels could hand the caller stale scratch.** The prefill
  kernel returned without writing `y` when a workspace grow failed, and its
  per-tile `continue` skipped the SGEMM that would have zeroed that tile's
  rows; the decode kernels dereferenced a null per-thread workspace and
  skipped the zeroing when `aux_fp32` was absent. All of them now zero `y`
  on refusal, as the rest of `cpu_neon` does.
- **The FFN activation-sparsity probe read post-Hadamard values** on rotated
  models, reporting ~0 % sparsity for every layer. It now runs before the
  rotation, on the gate output it is meant to measure.
- **metal's `hadamard_rotate` validated less than the host path**: the
  permutation geometry product was unchecked, `x`/`y` overlap was caught
  only by buffer identity and only when permuting, and a `block` below 4
  floats produced a `setThreadgroupMemoryLength` Metal rejects.
- **The rotation weight-name parser could underflow**: a name with six
  digits (`blk.123456.weight`) wrapped the kind length to `SIZE_MAX`,
  harmless only because the length comparison short-circuited the `memcmp`.

- **Embedding models pooled the wrong way.** `bitnet-embedding-*` are
  mean-pooled: their GGUFs carry gguf-py's `{arch}.pooling_type = 1`, which
  upstream's converter auto-detects from the checkpoint's
  `1_Pooling/config.json`, and only mean reproduces the embedding the model
  cards themselves print (RMSE 8.5e-4 against 0.24 for last-token). The
  cards say "last-token pooling" in prose; the file and the numbers disagree
  with the prose. `GEIST_POOLING_MEAN` was parsed but unimplemented and
  refused at prefill, and `tools/convert_bitnet_embedding.py` hardcoded
  `last_token`, so the pipeline produced last-token vectors end to end. Mean
  pooling is implemented (it spans prefill chunks, so it accumulates per
  chunk into a session-owned buffer and finalizes once), and the converter
  reads the pooling from the checkpoint instead of hardcoding it.
- **Upstream's published GGUFs now load.** `bitnet-embeddings-*-i2_s.gguf`
  on the Hugging Face model pages differ from our converter's output in
  three ways, each of which was fatal: norm gammas are F16 (converted at
  load now, `load_norm_to_f32_buffer`), a block carries 20 tensors where the
  per-layer buffer list held 16 (raised to 24), and the embedding metadata
  is spelled as `{arch}.pooling_type` rather than `bitnet.embedding.*` (both
  spellings are read; the per-projection norms are keyed on the tensors,
  which is the evidence, with the metadata able to opt out). Reaching a
  model that ships as a 428 MB ready-made GGUF no longer means re-converting
  from ~1.2 GB of safetensors. Accepting F16 gammas at load is what makes
  upstream's files readable; our own converter writes them F32 (see the entry
  below), so the two changes are independent — either alone leaves one of the
  two file shapes unloadable.
- `geist_session_tokenize` returns content tokens by design, and nothing
  reported what the model expects around them. New `geist_model_add_bos` /
  `geist_model_add_eos` (`@stability EXPERIMENTAL`) expose the tokenizer's
  own `add_bos_token` / `add_eos_token`. It matters for pooled vectors:
  these checkpoints set `add_eos_token`, and pooling over a sequence one
  token short of upstream's moves the embedding by RMSE 1.8e-2 — twenty
  times the quantization noise. `tools/dump_geist_embedding` now wraps
  accordingly, so the parity oracle compares like with like.
- **BitNet embedding conversions were unloadable.** Two defects, both found by
  running the chain end to end for the first time rather than by inspecting
  its parts, and both fatal on any real checkpoint:
  - `tools/convert_bitnet_embedding.py` wrote every 1-D norm as F16, following
    upstream's tensor-type table. geistlib's loader requires F32 and refuses
    the file outright (`src/archs/transformer/weight_load/layer_wiring.c:65`,
    and `:866` for `output_norm`). Norms are now F32 in both `--outtype i2_s`
    and `--outtype f16`; the embedding table stays F16 and projections are
    unaffected.
  - The per-layer owning-buffer list (`struct transformer_layer_weights::bufs`)
    held 16 entries. A BitNet embedding layer loads 18 tensors — 11 ordinary
    ones plus the seven per-projection input norms — so the load died on the
    seventh norm with a message naming the tensor it happened to reach rather
    than the cause. Capacity is now 24, and the count is pinned by a test.

  - `scratch_proj_in`, the extra scratch slice the per-projection norms need,
    was allocated in `allocate_runtime_session` but missing from the destroy
    path's `infra[]` list, so its buffer handle leaked once per session. Only
    reachable on a model that sets `has_projection_input_norms`, which is why
    no existing ASan run saw it.

  All three are regression-tested: `tests/test_bitnet_embedding_convert_py.py`
  checks every 1-D tensor's dtype, `tests/test_projection_input_norms_unit.c`
  pins the buffer capacity against the layer's tensor count, and
  `make MODE=asan test-embedding` runs the chain under LeakSanitizer. Each was
  confirmed to fail against the unfixed code.

## [0.10.8] — 2026-09-04

First published release after 0.10.1. It includes the changes that were staged
in source as 0.10.2 through 0.10.7 but never published as Git tags or GitHub
Releases, plus the work subsequently accumulated under `[Unreleased]`.

### Release integrity
- Reconnected the published `v0.10.1` lineage to `main` without changing its
  tree, deleting commits, or rewriting either history. Releases now run as one
  manually approved transaction from the exact `main` SHA: validate the
  candidate, build every platform, create and verify a draft, publish the tag
  and GitHub Release, then verify the public latest-release state. CI rejects
  incomplete version bumps, the README derives its displayed version from the
  latest GitHub Release, and a scheduled check detects future drift.

### Added
- **Per-tensor gains for forward-only fine-tuning** (`@stability
  EXPERIMENTAL`, `GEIST_TUNE` builds): `geist_model_gains` exposes the
  model-owned gains array; `struct geist_weight` gains a `gain_slot`
  pointer (present unconditionally for layout agreement, used only under
  `GEIST_TUNE`); arch descriptors gain a `gains` vtable slot.
  `tools/zo_tune` is the MeZO/QZO reference trainer (see `docs/TUNING.md`).
- **Per-machine calibration, PR 1 of 3** (`@stability EXPERIMENTAL`):
  measured tuning instead of two hard-coded reference points. New API
  `geist_backend_calibrate` / `_apply_calibration` / `_calibration_key`
  — the library measures and validates; consumers own persistence
  entirely (no filesystem access in the library). Backends export
  tunables via a descriptor slot; the driver adds median-of-three
  noise defense, an opaque key (µarch fingerprint from MIDR/sysctl ×
  tunable-set hash × per-backend generation), atomic apply, and
  `GEIST_E_STALE_CALIBRATION`. Precedence per knob: env override ??
  calibration ?? seed. cpu_neon ships five sondes
  (`q5k/q8_0/q4_01/iq4xs_native_mn`, `qk_sgemm_threshold`) that time
  the RESOLVER-INSTALLED paths on throwaway backend instances — a
  first raw-kernel draft confidently mis-calibrated the threshold
  until a real-model referee falsified it; the fidelity contract is
  now documented in the sonde file. `examples/geist_calibrate` is the
  reference consumer (quiet-machine gate, key-named file persistence,
  stale handling), and `test_calibration_paths_unit` pins BOTH kernel
  branches behind every calibrated knob numerically equivalent on
  every CI µarch — calibration can only ever pick between paths CI
  has proven interchangeable.

### Fixed
- **Probe-and-bind, batch 3 — `buffer_copy` stops swallowing device errors**
  (#352): the five per-token/per-layer sites (`step.c` ×3, `head.c`,
  `kv_store.c`) tested `v->buffer_copy != nullptr` *and* fell back to a host
  `memcpy` when the copy **failed** — `kv_store.c` said so outright ("fall
  through to the host path on failure"). `buffer_copy` exists only on the
  batched-submit backends (Metal, Vulkan), whose whole reason for having it
  is that mapping a buffer forces a pipeline flush; a failure there is a
  device error, and it was becoming a silent slow path. The capability is
  bound at plan build now and failures propagate.
- **Probe-and-bind, batch 2 — the two `fused->*` sites that were the hazard**
  (#352): the post-attention `rmsnorm_add` and the PLE gate's `gelu_tanh_mul`
  both had the `op == nullptr || op(...) != GEIST_OK` shape, re-running the
  host path over an output the fused kernel may already have written. Each got
  its own probe rather than reusing an existing bit: `geist_fusion_query`
  carries shapes and the layer's weight pointers, so the FFN-probed
  `fuse_rmsnorm_add` does not answer for the attention post-norm even where a
  backend happens to accept any geometry today. The other nine `fused->*`
  checks are deliberately left: they implement a documented three-way protocol
  (absent / `GEIST_E_UNSUPPORTED`, which is side-effect-free by contract /
  real error, propagated) that is per-weight routing rather than capability
  detection — see the triage table on the issue.
- **A model with a squared-ReLU FFN crashed on Metal** (#352): `layer_ffn.c`
  calls `prims->relu_squared` unconditionally, and the Metal backend declares
  that slot `nullptr` — a null function-pointer call, once per layer. Reachable
  for any GGUF whose `activation` key says `squared_relu` / `relu2` /
  `gated_squared_relu` (the key is read regardless of architecture) on a
  backend that lacks the primitive. It is refused at plan build now, naming
  the backend and the cause, instead of dereferencing null in the hot path.
  The bitnet-b1.58 model in this repo does not reach it — Metal rejects its
  I2_S weights in the linear first — so the crash is shown by construction,
  not by a run.
- **`geist_model_load` replaced a specific diagnosis with a guess** (#352):
  `state_create` returns `void *`, so a failure carries no status upward and
  the caller reported `GEIST_E_IO` "file missing or malformed" for every
  cause, overwriting whatever the arch layer had put in the create-time error
  slot. It now keeps a message a lower layer already set.
- **Probe-and-bind for the optional primitives, batch 1** (#352): the seven
  `prims->op != nullptr` tests in per-token and per-layer paths are bound once
  in the exec plan. Four had the shape
  `if (op == nullptr || op(...) != GEIST_OK) { host loop }`, which conflates
  "absent" with "failed" and re-ran work the device op may already have done —
  `layer.c` carries a comment about exactly that hazard for `add` while the
  `scale_f32` sites had the same shape and no such guard. Bound paths now call
  the primitive unconditionally and propagate its status, per the
  `geist_backend.h` contract that a successful probe means the op must
  succeed. `transformer_layer_scale_output` returns a status instead of `void`
  for the same reason. Behaviour is unchanged on both arms (verified against
  the unmodified tree on Metal and cpu_neon).
- **Allocation-free linear-kernel contract, batch 3 — the x86 side** (#336,
  closes #353): the five cpu_x86 prefill paths allocated their activation
  scratch on every call. `kernel_i2s.c` and `kernel_i2s_avx512_vnni.c` used
  raw `malloc` — outside `heap.h`, and 16-byte aligned on x86-64 for buffers
  that feed AVX-512 loads; `linear_q4k.c`, `linear_q6k.c` and `linear_f32q.c`
  used `heap_alloc_aligned`, three or four per call, per projection, per
  layer, per chunk. All five now take the per-thread cpu_x86 workspace, which
  grows to a high-water mark and is reused. The I2S GEMMs gained `_pre`
  variants on caller-owned scratch (the shape the NEON side already has), and
  `i2s_gemm_avx512_vnni` takes its activation-permute buffer from the caller
  instead of allocating one per GEMM. `linear_f32q`'s scratch-failure path
  used to `return` with `y` untouched — a silently wrong answer; it now falls
  back to the M=1 kernel like its siblings. New `test_x86_kernel_no_alloc_unit`
  asserts a zero `heap_alloc_count()` delta across 200 decode calls plus every
  prefill shape, and runs under Intel SDE so the VNNI paths are what is gated.
  **Throughput is unmeasured and declared so:** there is no x86 hardware in
  this setup (bench board is a Cortex-A76, dev machine is Apple silicon), and
  numbers from an emulator would be meaningless. The case here is the
  contract, as on the ARM side, where the equivalent change measured neutral
  except where allocations sat inside a parallel region.

  **Update (2026-09-01), measured on the AMD 9950X reference host:** paired
  A/B against the immediate parent commit, two alternating rounds each,
  mean-of-5 per round, quiesced host (`bench_perf_sweep --seq-lens 128
  --decode-n 128 --repeats 5 --threads 16`). BitNet 2B-4T (I2_S, the
  `kernel_i2s_avx512_vnni.c` GEMM this batch touched most): prefill pp128
  1077.4 → **1112.4 (+3.3 %)**, decode tg128 122.5 → 123.2 (+0.5 %, noise).
  Gemma 4 E2B-it Q4_K_M (the `linear_q4k`/`linear_q6k`/`linear_f32q` paths):
  prefill 506.8 → 504.5 (−0.5 %), decode 49.3 → 49.3 (parity) — both within
  the ±1.5 % noise band established in
  [`benchmark/results/X86.md`](benchmark/results/X86.md). No regression on
  either model; the I2S prefill GEMM gets a small, plausible win from
  dropping its per-call `malloc`/`free` pair, matching the ARM-side finding
  that this contract change is neutral-to-positive, never negative.

### Added
- **`GEIST_LOG_KERNELS=1`** (#327): the cpu_neon resolver counts its own
  decisions per catalog row and prints them at backend destroy. "Which kernels
  does this model actually run" was being answered by reading the GGUF's dtype
  histogram and reasoning about the table — which is how a Q4_0-only change
  came to be suspected of moving a Q4_K model's throughput. The reference model
  reports `q4_K 182, q6_K 24, f32 71` and no Q4_0 row at all.
- **Apple perf guard band in CI** (#327): the coarse cliff detector
  (`benchmark/perf_gate.py`) ran only on the Linux leg. It now runs on the
  macOS leg too, against the qwen3.5-0.8B Q8_0 that leg already caches — the
  3.1 GB gemma4 reference is a download the mac runner deliberately skips.
  Floors are ~40 % of the worst of four observed runs (prefill 127.5 / 108.7 /
  132.3 / 75.1, decode 59.2 / 46.7 / 58.7 / 25.5 — a 1.8× spread on the shared
  runner). Calibrating from one sample, then from the lower of two, produced a
  gate that failed an unrelated PR; a cliff detector is for multiples, not
  percentages.

### Fixed
- **APPLE.md described a benchmark protocol that no longer existed** (#327):
  it documented pp200/tg50 and best-of-2 / best-of-5, while
  `tools/bench_quality_perf.py` runs 128/32 (warm-up 8, 3 repeats) and 512/64
  (warm-up 64, 10 repeats) and reports the **mean** with best/worst alongside.
  It also documented two environment variables, `GEIST_BENCH_PP` and
  `GEIST_BENCH_TG`, that are not in the source at all. The prose now follows
  the driver, names it as the single source of truth, and adds two things the
  file was missing: why `BENCH_THREADS` must stay unset on Apple silicon
  (measured — 8 threads hold a 1.3 % spread, 6 threads 15 %, 4 threads 29 %),
  and how to A/B two commits on a desktop that cannot be quiesced.
  The tok/s drop reported in the issue does not reproduce: a paired,
  order-alternating series of 8 pairs puts `c1e74ad` against today's main at a
  median of −1.1 % prefill and −1.0 % decode, with both signs represented
  (sign test p = 0.73) — inside a noise band of roughly ±5 %. The gap to the
  June comparison table stays unexplained, but it is not the code in that
  range, and not the OS either (that row's `Darwin 25.5.0` is still this
  host's kernel release).
- **Sampler: bounded selection instead of a full vocabulary sort** (#331):
  `top_k`/`top_p` built an (logit, index) pair array — on the heap for any
  vocabulary above 1024 — and `qsort`ed all of it per token, then capped
  `top_k` at 8192 without telling anyone. Both now select through a
  size-k min-heap held in the sampler workspace: O(n log k) instead of
  O(n log n), zero allocations after `geist_sampler_workspace_init`, and
  every `top_k` in [1, n_vocab] keeps the semantics it asked for. Ties
  break by lowest index (`qsort`'s comparator called every NaN equal, so
  the old order was not even well defined). Measured on M1 Max, vocab
  262144: `top_k=40` 23.9 ms → 181 us/token, `top_p=0.9` 24.7 ms →
  1.01 ms/token; end-to-end sampled decode on gemma4-e2b 20.5 → 41.1 tok/s.
  The one regime that loses is `top_k` at a quarter of the vocabulary or
  more (`top_k=40000` at 151936: 13.2 → 15.8 ms) — where the old path was
  silently sampling from the top 8192 instead.
- **Plain temperature sampling no longer allocates per token** (#331):
  `geist_sampler_temperature` heap-allocates a `n_vocab` probability buffer
  for every vocabulary above 8192, and the decode head called it directly
  whenever `temperature > 0` without a top-k/top-p filter — a 1 MB
  malloc/free per token on gemma4. New `geist_sampler_temperature_ws`
  samples out of the workspace, and the session now sizes that workspace
  for every non-greedy mode (about 4 MB at vocab 262144; greedy still skips
  it). Throughput is unchanged — measured 967 vs 962 us/token at vocab
  262144, the allocation is lost in the softmax — so this is the
  allocation-free contract, not a speedup.

### Added
- **Batched Metal embed lookup** (#345): new fused slot
  `embedding_lookup_scaled_rows` — chunk token ids travel via
  `setBytes`, one dispatch embeds the whole prefill chunk instead of
  one tiny dispatch per token (pp512: 513 → 3 dispatches,
  bit-identical logits).
- **Fused silu_mul** (#347): the SwiGLU FFN epilogue in one pass
  (every qwen35 model) — plan-bound via `GEIST_FUSED_SILU_MUL`,
  greedy-generation-gated (register-vs-memory rounding, top-5 stable).
  Together with #340/#345 the #322 program lands the 4B Metal prefill
  at 626 → 734 t/s; the 27B UD re-baselines at 94 pp (was 91.6 —
  protocol noise; `GEIST_M_MAX` 64/256 is a wash at 27B shapes).

## 0.10.7 source milestone — 2026-08-30 (not independently published)

### Fixed
- **Allocation-free linear-kernel contract, batch 2** (#336): the rest of the
  NEON resolver table. Twelve wrappers still discarded `be` and called
  quant.h's allocating convenience entry points; they now quantize into the
  per-thread workspace and call the `_pre` variants. Four `_pre` variants
  existed but had never been declared in `quant.h`, so no caller could reach
  them. Four prefill kernels had none at all — Q4_0, Q4_1, IQ4_XS and the
  Q4_0 x8 prefill — and were split into a `_pre` on caller-owned scratch plus
  a thin allocating wrapper, matching the seventeen that already had that
  shape.
- **IQ2_S / IQ3_S prefill allocated inside an OpenMP loop** (#336):
  `linear_iq2s_w2a8_prefill_pre` and its IQ3_S twin allocated `accs` once per
  output row and `row_acc` once per block per row, *inside* `omp parallel
  for`, and dereferenced both unchecked. A 2048-row layer meant ~16k
  malloc/free pairs contending on the allocator in a single linear call.
  `m` is bounded by `GEIST_QUANT_M_CAP`, so both are stack arrays now, and
  the `m` guard the sibling kernels already carried was added.

  Measured on a quiesced Pi 5 (Cortex-A76 ×4, mean-of-10, reversed-order
  control, every run gated below 56 °C): **iq2s prefill +36.6 % at m=32 and
  +27.3 % at m=8, iq3s prefill +19.5 % at m=8 and +8.7 % at m=32**, against a
  null-control band of +0.06 % (−1.14…+0.40 %) over 13 deliberately untouched
  kernel/shape pairs. On the resolver path `linear_m1` gains +1.07 % (Q4_0),
  +0.49 % (IQ4_XS), +0.32 % (Q4_1), +0.28 % (Q3_K), +0.25 % (Q8_0);
  end-to-end on a Q4_0 model that is +0.32 % decode and +0.32 % prefill.

  After this batch no cpu_neon resolver path allocates per call. What remains
  in the kernels are the `static _Thread_local` high-water buffers AGENT.md
  §3 allows, and the thin convenience wrappers themselves.

### Changed
- `test_kernel_no_alloc_unit` covers eight dtypes instead of one and compares
  the whole workspace rather than the activation scratch alone, so a dtype
  whose M>1 path is rebound to the dequant trampoline is held to the same
  standard.

## 0.10.6 source milestone — 2026-08-30 (not independently published)

### Fixed
- **Allocation-free linear-kernel contract, batch 1** (#336): `geist_weight.h`
  documents `linear_m1` / `linear_mN` as allocation-free; the NEON resolver
  wrappers discarded their `be` argument and called quant.h's convenience
  entry points, which `malloc` a per-call activation buffer. Two of them —
  `linear_q8_0_decode_w8a8` and `linear_q8_0_w8a8_prefill` — dereferenced
  that allocation **without checking it**, so OOM was a null write rather
  than a degraded answer.

  Q8_0, Q3_K and Q5_K (decode) now quantize into the existing per-thread
  workspace and call the `_pre` kernel variants. No new infrastructure was
  needed: the workspace (lock-free, TLS-cached, grow-on-demand via heap.h)
  and the `_pre` variants both already existed and had simply never been
  connected.

  New `test_kernel_no_alloc_unit` guards it by asserting what is
  observable: 200 decode calls plus every prefill shape up to the
  high-water mark leave the workspace pointer *and* capacity untouched.
  Built against the parent it fails; here it passes.

  Throughput is **not** measured and no claim is made — the host was at
  load 119–335 and the reference model contains neither Q3_K nor Q8_0.
  Numbers belong on the quiesced Pi 5 and will be posted to #336.

  Batch 1 of several, per the ticket. Still allocating per call: IQ2_S,
  IQ3_S, IQ4_XS, Q4_0/Q4_1, Q5_K's M>1 path, and the x86 side.

## 0.10.5 source milestone — 2026-08-30 (not independently published)

### Changed
- **C23 length-first migration, batch 3** (#328): twenty helpers across the
  audio, vision, KV and attention layers, 122 call sites — the
  `attention_{int4,int8,kivi}_via_buffers` family (whose lengths were
  scattered through up to twenty parameters), `kivi_drain_one_layer`, the
  audio encoder entry points, the vision tower runners, and the small
  elementwise/FWHT/int4-KV helpers.

  `[static n]` applied to five parameters only — those passing all three
  of AGENT.md's tests (single dimension, no defensive null-check, no
  nullptr call site). The rest keep plain pointers because their extents
  are products over runtime dimensions, which batch 2 established gcc will
  not accept as a contract.

  Codegen: vector instruction count **identical in all eight touched
  objects**, spills net −3, +24 bytes total. No function changed shape.

  Two scanner hits were left alone as false positives:
  `i2s_x4_gemv_pair_m1` and `i2s_t5_gemv_pair_m1` already place `n_out0`
  before the `y0` it sizes.

  After this batch, ~57 pointer-before-length declarations remain, 55 of
  them the `linear_*` GEMV/GEMM family in `quant.h` — deliberately
  deferred, see #328.

## 0.10.4 source milestone — 2026-08-30 (not independently published)

### Added
- **`AGENT.md`** — the coding rules the source already cited. Twenty
  comments across sixteen files deferred to "AGENT.md" (the heap.h
  allocation rule, the hot-path no-allocation rule, "no silent
  truncation", "explicit validation over assertions") and the file did not
  exist. It now does, leading with parameter order, and records what
  `[static len]` measurably buys so nobody has to guess. `CLAUDE.md` and
  an `AGENTS.md` symlink make it discoverable to tooling.

### Changed
- **C23 length-first migration, batch 2** (#328): the 13 shared fp32
  kernels in `gemma4_kernels.h` (rmsnorm, rope, both attention variants,
  the elementwise family, `linear_fp32`, the bf16 helpers) and the ten
  public vtable members that took an array before its length —
  `encode_pcm`, `stream_push/poll/end`, `encode_image/video`,
  `ffn_geglu_q4q6_mN`, `embedding_lookup_scaled_rows`, and the
  `geist_kernel_linear_mN_fn` / `_pair_mN_fn` kernel typedefs. ~340 call
  sites.

  `[static len]` is stated where an extent is expressible and deliberately
  omitted where it would be a lie — three separate reasons, all recorded
  in AGENT.md: a nullable parameter (`linear_fp32`'s `bias`,
  `rmsnorm_fp32`'s `weight`, nullptr at 84 and 12 call sites); a parameter
  the callee defensively null-checks (the encoder vtable entry points,
  which gcc reports as `-Wnonnull-compare`); and a bound that is a product
  over runtime dimensions that may be zero (`linear_fp32`/`rmsnorm_fp32`'s
  x and y, which gcc reports as "region of size 0"). Nothing gained
  `restrict` — these kernels document "y may alias x".

  **ABI:** `geist_arch.h`, `geist_backend.h` and `geist_weight.h` are all
  `@stability EXPERIMENTAL` and absent from `docs/API_CONTRACT.md`, so no
  versioned migration is required. Out-of-tree implementors of the encoder
  or backend vtables must reorder their function signatures to match;
  the compiler reports each one as an incompatible function pointer.

  Codegen: no function changed its vector instruction mix and none gained
  a spill; net +76 bytes on a 1.36 MB archive. `[static n]` itself was
  measured to change nothing — one TU compiled three ways gave 2824
  instructions (old order) vs 2819 (new order) vs 2819 (new order with
  `[static n]`).
- **`xmalloc` in `tests/test_helpers.h`** — 113 unchecked `malloc` call
  sites across four logits/layer tests now abort instead of feeding a
  possibly-null buffer into a kernel. Found by gcc once the kernels
  declared their contracts.
- **`cpu_neon/kernel_catalog.h` names the canonical kernel typedefs**
  instead of re-spelling the signature inline, which had silently drifted
  from `geist_weight.h`.

## 0.10.3 source milestone — 2026-08-30 (not independently published)

### Changed
- **C23 API style, documented and first batch migrated** (#328): the
  contributor guide gains a "C API style" section — lengths before the
  arrays they describe, `T arr[static len]` where the precondition is
  real, `nullptr`/`constexpr`/`[[nodiscard]]`, `restrict` only where
  non-aliasing is proven, subtraction-based cursor bounds, and the rule
  that signature migrations land in bounded, independently benchmarkable
  batches.

  Batch 1 is the 13 `dequant_*_row` codecs, which move to
  `(size_t n_elems, const void *blocks, float out[static n_elems])` — 76
  call sites across 26 files. The `dequant_row_fn` typedef they are
  dispatched through now matches that signature exactly instead of being
  cast to; calling through an incompatible function pointer is undefined
  however compatible the representations look, and the exact typedef
  immediately turned two missed indirect call sites into compile errors.

  Verified as a pure reorder: the optimized disassembly of all 11 dequant
  translation units has an **identical opcode sequence** with only the
  argument registers permuted, `__text` is byte-identical in every one,
  and `libgeist.a` is 88 bytes smaller (the retired casts). Internal
  signatures only — no public ABI change.
- **`NULL` retired from live code**: 81 occurrences across 7 files become
  `nullptr`. The 25 that remain are prose in comments.

## 0.10.2 source milestone — 2026-08-30 (not independently published)

Bug-fix release: the eight open correctness and hardening tickets against
the GGUF reader, the weight resolvers, the transformer forward path, the
audio streaming lifecycle, and the shared profiler.

### Fixed
- **PLE stage and FFN destination decided once** (#326): the FFN chose
  where to write its residual result on `apply_ple` while the PLE stage
  ran on `apply_ple && per-layer input != NULL`. In between, the result
  went to a scratch buffer nothing then read, and
  `transformer_forward_one_layer` returned `GEIST_OK` with `h_out`
  untouched — 1536 zeros on every Gemma 4 layer reached with a null
  per-layer input. One `ctx->run_ple`, read by both. Prefill and decode
  always pass a per-layer input, so shipped inference was unaffected.
- **I2_S per-tensor scale counted as part of the tensor** (#334): the
  reader sized an I2_S tensor from its packed blocks alone, so a file
  four bytes short passed validation and the kernels read the scale from
  whatever followed. In β weight mode (`GEIST_WEIGHT_MMAP=0`, and all GPU
  backends) only `nbytes` was copied into the arena, so the scale was
  never copied at all and BitNet-2B-4T produced fluent garbage; it now
  matches the mmap path token for token.
- **GGUF cursor bounds by subtraction, and checked size arithmetic**
  (#332): bounds were tested by forming `p + len` for an
  attacker-chosen `len` — undefined before the comparison runs — and
  `skip_value` advanced before validating. Tensor dimensions,
  byte counts, offsets and alignment padding are checked; zero and
  non-power-of-two `general.alignment` are rejected.
- **Weight resolvers validate the source extent** (#325): `struct
  geist_weight` gains `raw_nbytes`, and cpu_neon / cpu_scalar / metal /
  vulkan reject a source shorter than (dtype, n_in, n_out) before
  installing a kernel or repacking. The Q4_K predecode hook was
  repacking whole tensors out of short buffers.
- **Odd rotary `head_dim` rejected** (#329): rotary rotates channel *i*
  against *i + head_dim/2*, so an odd `head_dim` left the last channel
  unpaired, its cos/sin table entry unwritten, and an uninitialized
  stack slot copied into the activation. `head_dim` is model metadata
  (`d_model / n_q_heads` for Llama and BitNet), so a malformed file can
  pick it.
- **Checked allocation and tensor-view arithmetic** (#330): the heap
  array macros multiplied `count * sizeof(type)` before the allocator
  could refuse it; the elementwise ops folded `shape[]` unchecked,
  ignored `ndim > 8`, and never compared the resulting byte range with
  the buffer; image and video geometry reached `height * width * 3` and
  an `int` row stride unbounded.
- **Streaming audio turn is failure-atomic and closeable** (#333):
  `audio_begin` committed `stream_begin` before allocating its scratch,
  and only a successful `audio_end` released either. A session destroyed
  mid-turn leaked the scratch (9.3 MB over two turns, measured) and left
  the encoder stream open for the next session. The encoder vtable gains
  `stream_abort`; destruction is idempotent.
- **Profiler and lazy policy caches no longer race** (#335): the shared
  per-stage counters were incremented with a plain `+=` and the
  registration flag read outside its mutex. Four concurrent sessions with
  profiling on produced 34 TSan data races and an abort; now zero.

### Changed
- **Metal DeltaNet sub-chunking** (#322 step 1): `deltanet_mix` encodes
  the chunk recipe in 64-token sub-chunks internally, so DN models keep
  the backend's `preferred_m_max` (256) instead of the arch-level cap —
  the surrounding GEMMs regain their occupancy (4B pp512 626 → ~726
  tok/s on M1 Max; DN math granularity unchanged, top-3 logits stable
  across a 241-token multi-sub-chunk prompt, gemma4 untouched). New
  backend cap `dn_subchunk`. The remaining 4B gap to llama.cpp Metal
  is GEMM-chain tuning (~500 ms of the wall), tracked in #322.

## [0.10.1] — 2026-08-29

### Added
- **IQ4_XS int8 mN prefill tile kernel** (#321): replaces the
  dequant+SGEMM trampoline for M>1 on non-Accelerate hosts — 4-token
  register tile over the `vqtbl1q` LUT decode, rows L1-resident across
  token groups. Pi 5 prefill: 4B IQ4_XS 8.6 → 15.3 t/s, 0.8B 62.3 →
  86.3; decode and RSS unchanged. Batched path pinned bit-equal to the
  m1 GEMV per token. IQ4_NL prefill keeps the trampoline.

## [0.10.0] — 2026-08-29

### Changed
- **x8 layout v2 — pre-transposed pack, zip-free GEMM, lane-SDOT m1
  GEMV** (#324, closes #319): the pack step stores each 4-row group
  4×4-u32-transposed, the mN GEMM drops its 32 in-kernel zips per
  block, and the m1 decode GEMV migrates to lane-SDOT. Bit-identical
  logits and greedy output (pinned on-board, gcc + clang); Pi 5 4B
  prefill 19.4 → 21.1 t/s, decode 4.2 → 4.36. Cumulative Pi 4B
  prefill across #317/#318/#324: 9.1 → 21.1 t/s (llama.cpp on-board:
  24.8; decode ahead 1.32×). New layout regression test
  `test_q4_0_x8_layout_unit`.
- **Lane-SDOT accumulation in the Q4_0 x8 int8 GEMM**: 4×4 u32 row
  transposes + `vdotq_laneq_s32` replace the per-(row,token) `vaddvq`
  horizontal adds — one accumulator carries four output rows in its
  lanes. Bit-identical logits (pinned on-board); Pi 5 4B prefill
  16.5 → 19.4 t/s on top of the x8 default flip.
- **Q4_0 x8 interleave default-on wherever SDOT exists** (was Mac-only,
  Pi opt-in): the Pi 5 4B A/B shows prefill 9.1 → 16.5 t/s via the #295
  int8 mN GEMM at a net +0.5 GB RSS — the cold Q4_0 mmap pages get
  evicted, so the packed copy never doubles residency.
  `GEIST_Q4_0_X8_GEMV=0` opts out on RAM-tight boards.

### Added
- **NEON IQ4_XS/IQ4_NL W4A8 decode GEMVs** (#314): `vqtbl1q` LUT +
  SDOT kernels replace the dequant trampoline on the m=1 path. Pi 5
  0.8B IQ4_XS decode 4.4 → 18.5 tok/s; Mac CPU 18.5 → 101. Logit-gated
  against the f32 scalar reference on both clang and gcc builds.
- **Metal IQ4 LUT-kernel tuning** (#309): 27B UD-Q4_K_M prefill
  78.7 → 91.6 tok/s; 27B q4_0 104.4 pp / 11.6 tg — ahead of llama.cpp
  Metal on both axes.

### Fixed
- **Prefill chunking used the state m_max instead of the session's**
  (#312): scratch overruns for any session m_max below the state
  default; DeltaNet models now cap chunks at 64 (O(C²) per-chunk cost,
  same cap llama.cpp uses). Also voids the #303 m_max A/B (both arms
  had run identical configs).
- **bench_quality used the Llama chat template for qwen archs** (#315):
  qwen3.5 instruct models degenerated into template-token loops; the
  battery now sends ChatML.
- **Metal simdgroup quant kernels + chunked DeltaNet** (#300–#303, #308):
  llama-class GEMV/GEMM kernels for Q4_0/Q4_1/Q8_0/Q5_K, `_fast` interior
  GEMM variants, a chunked DeltaNet prefill (the serial mixer's
  `mem_device` barriers alone carried 1.4 s per 512 tokens), and a fenced,
  lower-traffic decode mixer. Qwen3.8-27B q4_0 on an M1 Max:
  5.3 → 95.4 tok/s prefill, 2.7 → 12.1 decode (llama.cpp Metal: 93.1/8.2).
  `preferred_m_max` 128 → 256 (+5–6 % prefill, model-independent).
- **IQ4_XS / IQ4_NL loader + Metal kernels for mixed quants** (#304, #308):
  the two formats decode end to end (bit-exact vs gguf-py) with cpu and
  Metal kernels; Q3_K/IQ3_S get Metal kernels alongside. The 27B
  UD-Q4_K_M runs at 78.7 pp / 7.8 tg on Metal (llama decode parity).
- **Weekly gemma4-on-Metal smoke** (#305–#307): probe, kernel parity and
  an end-to-end generation on the cached E2B reference on hosted macOS.

### Fixed
- **gemma4 Metal prefill** (#305, also on the qwen35 branch as #303): the
  PLE fused probe accepted any m while the kernel handles rows==1 only —
  under the strict probe-and-bind contract every gemma4 Metal prefill
  hard-failed at layer 0. Probe now mirrors the kernel gate; the
  fused-probe agreement test pins the contract.
- Vanilla-mac (no libomp) build: unused `tq2_0` mt8 helper vs `-Werror`
  (#306).
- **qwen35 hybrid family** (#281): Qwen3.5/3.6/3.8 dense models load and
  generate. The transformer family generalizes from "attention in every
  layer" to a per-layer token mixer: layers dispatch on
  `GEIST_MIXER_ATTN` vs `GEIST_MIXER_DELTANET` above the attention code,
  which stays mixer-agnostic. The DeltaNet mixer (gated delta rule,
  causal depthwise conv, per-head gated RMSNorm) runs its recurrence as
  host-side scalar f32 over backend-projected activations; its conv +
  delta state lives on the session. Speculative verification checkpoints
  that state lazily and restores/replays an accepted prefix transactionally;
  prefix pinning remains unsupported. Attention
  layers gain the joint query+gate projection with a sigmoid output
  gate and partial NEOX RoPE from `rope.dimension_count`. The gpt2
  pretokenizer accepts `pre = "qwen35"` (qwen2 + \p{M}; the scanner's
  letter approximation already covers combining marks — parity pinned).
  MTP/NextN blocks load into a separate layer array and are never traversed
  by normal autoregressive decode; MoE variants stay rejected.
  Fixture: `make fetch-qwen35-model` (Qwen3.5-0.8B Q8_0, SHA-pinned).
  ponytail: sequential per-token recurrence + scalar kernels — chunked
  prefill and NEON/x86 SIMD are the next phase, tracked in #281.
- **Qwen3 family** (#275): `general.architecture = "qwen3"` loads and
  generates — llama-style GQA stack with per-head QK-norm (new
  `has_qk_norms` config flag, distinct from the Gemma norm bundle) and
  head_dim from `qwen3.attention.key_length` (128 on 0.6B, where
  `d_model/n_heads` would give 64; `q_out > d_model` is now an exercised
  geometry). The GPT-2 BPE encoder gains the qwen2 pretokenizer
  (contractions, single-digit splits, punctuation runs, the
  one-codepoint-prefix and trailing-whitespace rules), selected by
  `tokenizer.ggml.pre == "qwen2"` — token-id parity with the HF
  tokenizer is pinned for 10 fixture cases in `test_qwen3_e2e_int`.
  Special tokens directly after whitespace are no longer shredded (a
  `\n<|im_start|>` in any GPT-2-mode GGUF hit this). Fixture:
  `make fetch-qwen3-model` (Qwen3-0.6B Q8_0, SHA-pinned, CI-cached).

### Fixed
- **Gemma 4 E4B loads** (#258): the gemma4 family populator now derives the
  per-layer geometry from GGUF metadata (`attention.sliding_window_pattern`,
  `shared_kv_layers`, `key_length(_swa)`, scalar-or-array
  `feed_forward_length`, dual RoPE bases) instead of E2B hardcodes, and the
  KV-share sources fall out of the pattern. A GGUF whose geometry is not
  derivable fails with a message naming it instead of a downstream
  weight-wiring error. The audio and vision towers read their soft-token
  width from the checkpoint's `embedding_projection` shape (1536 E2B /
  2560 E4B), and the engine drops a tower whose width doesn't match the
  loaded model's `d_model` — same-family-wrong-variant towers can no longer
  inject garbage (extends the #240 family gate). New `make fetch-e4b-model`
  + a weekly `e4b-smoke` CI gate keep the MODELS.md E4B row executable.

### Changed
- **Audio precision policy is resolved once at encoder create** (#251):
  a single `audio_prec_policy` struct (attn/lconv W8A8, layer limit,
  the Apple FORCE_QUANT decision) is read from env exactly once in
  `audio_prec_policy_resolve`, stored on the encoder, and threaded to
  every layer load — the startup banner prints from the same struct the
  loader consumes, so the diagnostic cannot drift by construction. The
  kernel binding became immutable const tables behind a pure
  `audio_linear_resolve(force_scalar)`; the mutable `g_ops`/`g_bound`
  pair, its locking, and the `audio_linear_rebind` test hook are gone —
  the parity test A/Bs bindings through the pure resolver instead.

### Added
- **Incremental LM injection for the streaming audio turn** (#256 phase
  2): new optional `geist_session_audio_poll` — called from the session
  thread between pushes, it injects the soft tokens the encoder has
  already produced into the LM while the user is still speaking, so
  `audio_end()`'s tail shrinks to the final chunk. Never required for
  correctness (end() covers everything un-polled); greedy-equivalence
  with attach_audio and with the poll-free streaming turn is pinned in
  the session equivalence test. `examples/push_to_talk` polls per VAD
  frame; measured on macOS (paced 2.8 s clip): tail 880 → 678 ms — the
  Pi 5, where injection costs ~1.5 s, is the real beneficiary (#263).

### Added
- **Public streaming audio turn** (#256, `@stability EXPERIMENTAL`):
  `geist_session_audio_begin` / `_push` / `_end`. PCM is pushed while the
  user speaks (push is capture-thread-safe); the encoder overlaps its
  work with the arriving audio, and `end()` pays only the tail. Contract:
  greedy-equivalent to `attach_audio` over the concatenated PCM (pinned
  by `test_audio_stream_session_int` in the audio-smoke job; bit-equality
  is explicitly not promised — the overlapped attention reassociates
  float sums). `examples/push_to_talk` streams per VAD frame and prints
  the measured tail. Known limit, next step in #256: the LM injection of
  the soft tokens is not yet overlapped and now dominates the tail.

### Changed
- **W8A8 attention/LConv is the default** for the audio tower (#238
  rollout): every quality gate is green (soft-token parity, chat e2e 6/6
  voice clips, LibriSpeech WER within noise of the high-precision path)
  and the win is −38 % encode on the Pi 5. `GEIST_AUDIO_ATTN_W8A8=0` /
  `GEIST_AUDIO_LCONV_W8A8=0` opt back out; the parity test now pins
  defaults ≡ fully-quantized explicitly.

### Fixed
- `make TARGET=pi5` builds again: the target was missing the
  `_GNU_SOURCE` feature macro the linux target gained in 0.8.0, so
  `-std=c23` hid `mkstemp` from `test_io_malformed_unit.c` (#230) and the
  build died — unseen, because no CI leg built the pi5 flag set. A new
  build-only `pi5-target-build` job on the arm64 runner now compiles
  `TARGET=pi5` on every push, so the primary deployment target can no
  longer bit-rot. (#244)

### Added
- **W8A8 attention/LConv is now a gated, tested option** (#238): the
  existing `GEIST_AUDIO_ATTN_W8A8` / `GEIST_AUDIO_LCONV_W8A8` opt-ins are
  pinned by `tests/test_audio_attn_w8a8_parity_int.c` — soft-token cosine
  parity vs the shipping precision on a synthetic clip, thresholds
  calibrated from measured drift (mean 1−cos ≈ 3.4e-3), run mandatorily
  in the `audio-smoke` CI job. The three env reads in the weight loader
  are no longer process-latched, so one process can load A/B encoders.
  Defaults unchanged (opt-in stays opt-in per the #238 rollout plan).
  Measured on the Pi 5: attn W8A8 −20 % encode, +lconv −38 % (RTF
  0.33× → 0.21×), chat e2e 6/6 clips green.
- **Live streaming worker verified and pinned** (#235): with
  `GEIST_AUDIO_STREAM=1` the Conformer encodes 48-mel-frame batches while
  PCM still arrives (now with the incremental subsample by default —
  re-convolving from frame 0 per kick was O(T²)); on the Pi 5 the
  post-utterance tail on a 10 s clip drops 3 600 → 202 ms
  (0.36× → 0.02× of audio).
  `tests/test_audio_stream_live_parity_int.c` pins bit-identical output
  vs the monolithic path, mandatory in the `audio-smoke` job.

- **AVX-512 VNNI W8A8 kernel for the audio tower** (#237): x86 hosts with
  VNNI no longer run the scalar path for W8A8-tagged layers — the FFN,
  22–35 % of encode time per the Pi 5 baseline. One catalog entry in
  `audio_linear.c` (VPDPBUSD with unsigned-activation shift and
  weight-row-sum correction), function-level `target` attribute over the
  x86-64-v3 baseline, installed only when the runtime probe confirms
  VNNI and `GEIST_FORCE_ISA` doesn't clamp it away. The SDE CI job now
  proves the binding is actually selected (`GEIST_EXPECT_AUDIO_KERNEL`)
  and that it agrees with the scalar kernel.
- **Audio harness CI smoke** (#234): a new `audio-smoke` job builds and RUNS
  `bench_audio_encode` + `test_audio_latency_e2e` on every push, so the
  harness that produces the Pi 5 audio baseline can no longer rot behind a
  skip. Fixtures are fully reproducible: `make fetch-audio-tower` extracts
  the Gemma 4 audio tower (~590 MB) from the public checkpoint via HTTP
  Range requests instead of downloading the 9.7 GB file
  (`tools/fetch_audio_tower.py`, stdlib-only, output SHA-pinned);
  `audio_test_data/mel_constants.bin` is checked in with its generator
  (`tools/gen_mel_constants.py`); the test clip is synthesized
  (`tools/gen_test_wav.py`) — no voice recording enters the repository.
  `test_audio_latency_e2e` accepts `GEIST_AUDIO_WAV=<path>` to run a single
  caller-provided clip.
- `geist_model_modalities()` (**EXPERIMENTAL**): bitmask of modalities a
  loaded model instance can consume beyond text (`GEIST_MOD_AUDIO`,
  `GEIST_MOD_VISION`, `GEIST_MOD_VIDEO`). Lets a host decide up front
  whether to offer e.g. microphone input, instead of learning it from a
  failing `attach_*` call. The mask mirrors exactly the capability checks
  the attach calls perform; the invariant is pinned by
  `tests/test_model_modalities_int.c`. (#233)

### Changed
- **Audio tower matmul kernels are bound at load time from the hardware
  probe** (#236), like the LLM kernel catalogs — the compile-time
  `#if __ARM_NEON` fork is gone from the forward pass (enforced by
  `scripts/check-audio-dispatch.sh` in CI). Consequences: a binary built
  with SIMD flags binds the portable kernels on a host whose probe lacks
  the feature (no SIGILL on lesser ARM cores); `GEIST_AUDIO_KERNEL=scalar`
  forces the portable kernels; and non-NEON hosts now run true W8A8 for
  W8A8-tagged layers (scalar int8) instead of silently widening to W8A32 —
  the x86 VNNI entry (#237) is now one catalog line away. Binding parity
  is pinned by the hermetic `tests/test_audio_linear_parity_unit.c`
  (probed-best vs forced-scalar vs float64 reference).

### Fixed
- `geist_session_attach_audio` no longer silently truncates audio past
  ~10 s: the soft-token buffer was capped at a hardcoded 256 (≈ 10.2 s at
  ~25 tokens/s), so a 28 s clip paid the full 12 s encode and dropped
  everything past the cap with `GEIST_OK`. The bound now derives from the
  audio length via the encoder vtable's new optional `max_soft_tokens`
  op (single formula home: `audio_soft_bound_from_mel`), a full buffer is
  a loud error instead of a silent drop, and
  `tests/test_audio_long_clip_int.c` pins a 12 s clip to ~300 tokens in
  the `audio-smoke` job. (#247)
- The live streaming worker emitted one soft token fewer than the
  monolithic path for the same audio: the final flush did not mirror the
  monolithic path's extra padded mel frame (n_mel = frames + 1). (#235)
- The Gemma 4 audio/vision towers are no longer attached to other model
  families. Previously the encoder search heuristics (cwd `audio_bench/`,
  directory next to the GGUF) could pick up the tower for e.g. a BitNet
  load; `attach_audio` then injected 1536-dim soft tokens into a 2560-dim
  residual stream — out-of-bounds reads, garbage in the KV cache, returned
  as `GEIST_OK`. Tower load is now gated on `general.architecture ==
  "gemma4"`; other families answer `geist_model_modalities() == 0` and
  refuse `attach_*` with `GEIST_E_NOT_FOUND`. (#240)

## [0.9.0] — 2026-08-15

### Changed
- `geist_model_arch` is **STABLE since 0.9.0** and joins the agent-runtime
  contract (`docs/API_CONTRACT.md`, `examples/agent_contract_smoke.c`). Since
  the agent layer moved out of tree in 0.7.0, chat templating is the consumer's
  job — but the model *family* it selects on can only come from the model file,
  so the key is the engine's to promise. Tag and documentation only; no
  signature, behaviour or ABI change.

## [0.8.2] — 2026-08-03

### Added
- **Minimal REPL and batch mode** in the CLI: no prompt argument on a
  terminal drops into an interactive loop (model stays loaded; every line is
  an independent, memory-less completion — geist applies no chat template);
  a `-` prompt reads prompts line-by-line from stdin.
- `docs/PI5_BITNET.md` — user guide for the self-contained Pi 5 binary:
  tested configuration, measured cold/warm start (14 s / 0.6 s), RAM
  (~1.7 GB peak, file-backed), cooling, install/update/uninstall, common
  errors, model limits and full model/license attribution (BitNet MIT
  notice now also in NOTICE).

### Fixed
- README no longer claims `<1 MB` for the slim CLI — the shipped static
  binary is ~2 MB.

## [0.8.1] — 2026-08-03

### Added
- **Prebuilt CLI binaries** on the release page (linux-arm64, fully static
  musl): `geist-linux-arm64` (<1 MB, runs any GGUF) and
  `geist-bitnet-linux-arm64` (~1.2 GB, the MIT-licensed BitNet b1.58 2B-4T
  folded in via `.incbin` — one file, no model setup; weights alias zero-copy
  from `.rodata` and are demand-paged like an mmap).
- `docs/MODELS.md` and `docs/BACKENDS.md` — the model table and the
  experimental GPU backends, moved out of the README.

### Changed
- **README rebuilt around the Pi 5 promise**: install command, run example and
  the three measured numbers (4 GB Pi, 15–18 decode t/s, ~1.2 GB download)
  first; engine internals, SDK and comparisons after. Benchmark methodology
  and the full CPU table live in `benchmark/README.md`; "Why C?" moved to
  `docs/ARCHITECTURE.md`.
- `examples/simple_generate.c` stops at the model's EOS token and defaults to
  256 new tokens when no count is given (an untemplated completion can run to
  the end of the context without ever emitting EOS); supports being built with
  an embedded model (`-DGEIST_EMBED_MODEL`).

## [0.8.0] — 2026-08-02

### Added

- **The CI now executes the architecture it advertises**, rather than merely
  compiling it. Metal builds on every PR and runs a `cpu_scalar` parity test on
  the hosted runner's real GPU (#202). Vulkan runs the registry, buffer and
  linear-parity tests on Mesa lavapipe, through the full loader→ICD→SPIR-V
  chain (#204). AVX-512/VNNI runs the shipped configuration under Intel SDE,
  with a dispatch-proof test that makes a silent downgrade to a lower tier a
  hard failure (#203). In each case a skip is a failure, so a missing device or
  feature can no longer read as a pass.
- **A pinned Llama fixture.** SmolLM2-360M is content-pinned by SHA-256 and
  mandatory on both Linux architectures, so the Llama path is executed rather
  than skipped (#194).
- **A per-subsystem coverage ratchet** (`MODE=cov`, versioned baselines,
  0.5 pp tolerance) with a control test that proves the gate fires (#195).

### Fixed

- **A data race in `cpu_x86` under concurrent sessions.** The shared activation
  scratch raced exactly like the `cpu_neon` bug `test_multi_session_parallel_int`
  caught; the cure is ported — per-(backend, thread) workspaces with a
  generation-checked TLS cache. A `MODE=tsan` CI leg now runs the multi-session
  tests on x86_64 (#193).

- **`geist_version_components()` reported the wrong version.**
  `GEIST_VERSION_MINOR` still read `6` while `GEIST_VERSION_STRING` said
  `"0.7.0"`, so a consumer version-gating on the numeric components saw 0.6.0.
  `scripts/check-version.sh` compared the string against the README but never
  against the components, so nothing caught it; it does now, and the check is
  verified to fail when the two disagree.
- **`CITATION.cff` was two releases behind** (`0.6.0`), which is what the
  repository's "Cite this repository" button reads. Also covered by
  `check-version.sh` now.
- **`make lib` works on a musl system.** `-std=c23` (not `gnu23`) defines
  `__STRICT_ANSI__`, under which musl hides everything outside ISO C —
  `strdup` included — so a plain `make lib` on Alpine died on an implicit
  declaration. `mk/target-linux.mk` now defines `_GNU_SOURCE` itself. The
  release workflow passed that flag by hand, which is why CI was green while
  the documented build was not; the workflow no longer needs to.
- **Target detection works without bash.** `mk/detect-target.sh` carried a
  `#!/usr/bin/env bash` shebang while using no bash feature at all. On a
  container without bash it produced an empty `TARGET`, and the build died on
  `mk/target-.mk: No such file or directory`. It is `#!/bin/sh` now, and an
  unusable `TARGET` fails with a message that names the available targets.

### Removed

- `install.sh`. It downloaded `geist` / `geist-bitnet` from this repository's
  releases, which 0.7.0 stopped publishing. Installing a runnable artefact is a
  consumer's business, not the engine's.
- The tracked `geist` symlink at the repository root. It pointed at the CLI that
  0.7.0 removed, so a fresh clone got a dangling link.

### Changed

- **Documentation is application-neutral.** Every reference to a specific
  downstream consumer is gone from the README, `ROADMAP.md`, `docs/`, `tests/`
  and `examples/`: the engine documents its own boundary and says nothing about
  who links it.
- **The README quick start runs.** It opened by telling the reader that the
  interesting artefact was in another repository; `make lib && make
  fetch-bench-model && make run` now produces text in three commands, and
  `make bench` is documented as the reproducer for every published ratio.
- Documentation describes a library throughout. `QUICKSTART.md`, `DEPLOY.md`,
  `ROADMAP.md`, `tests/README.md` and the Makefile's default-goal comment still
  told readers to build and deploy a CLI that 0.7.0 removed — including a
  `./geist` symlink that no rule creates any more.
- Corrected the BitNet Pi 5 row in the README's full-numbers table: decode was
  listed as 17.4 vs 8.2 t/s without a context length, while the recorded run
  (`benchmark/reference_runs.json`, 2026-08-01) reads 17.9 vs 9.1 at a 32-token
  prompt and 15.0 at 512. All three lengths are now listed.

## [0.7.0] — 2026-07-29

### Removed

- **The agent layer, and with it the `geist` CLI.** `agent.h`, `agent_main.h`,
  the four `dynamic_*_v1.h` headers, `json_schema_v1.h`, `tools/geist.c`, the
  `.incbin` model-embedding machinery, their 11 tests and both agent examples
  moved out of this repository.
  geistlib is an inference engine: it loads models and produces tokens, and
  has no opinion about whether a model may act.
- **The `geist-*` and `geist-bitnet-*` release assets**, which were built from
  that CLI, and the Homebrew job that packaged it. Publishing a runnable
  runtime is a consumer's job now. Existing releases are
  immutable, so anything pinned to `v0.6.0` keeps resolving.
- **The agent headers from the `libgeist` SDK asset.** Shipping them from both
  repositories would have put the security boundary on two include paths, an
  invitation to audit one and compile the other.

### Changed

- `make run` builds and runs `examples/simple_generate` — the smallest useful
  program against the STABLE core — instead of the removed CLI.
- The packaged-SDK release gate now compiles `agent_contract_smoke.c`, which
  links exactly the symbols the out-of-tree runtime links, and both linux SDK
  smokes pass `-fopenmp`: the shipped `libgeist.a` is an OpenMP build and a
  real consumer cannot link it without that ([#144](https://github.com/geisten/geistlib/issues/144)).

### Notes

What the engine still owes its consumer is unchanged and enforced:
[API_CONTRACT.md](docs/API_CONTRACT.md) plus `make agent-contract-smoke`,
which fails here rather than in the consumer's build if a signature moves.

## [0.6.0] — 2026-07-28

Tool-calling release. Every fix here was found by measuring a real toolset
rather than by reading the code: an enum-constrained home toolset — the shape
Home Assistant actually offers — could not be driven at all, and three separate
defects were responsible. Tool accuracy on a 40-case calibration corpus goes
from **0.000** to **0.967** (Gemma 4 E2B), **0.714** (BitNet b1.58 2B-4T) and
**0.524** (Llama 3.2 1B), with decline respect at 1.000 and zero off-list calls
throughout. Harness and raw data moved out with the agent layer.

### Added — agent-runtime API contract (#134)

`docs/API_CONTRACT.md` states what the stability tags promise across a release
boundary and pins the symbols an out-of-tree agent runtime links.
`geist_session_peek_logits`, `geist_session_pin_prefix` and
`geist_session_tokenize` are promoted from `EXPERIMENTAL` to **STABLE since
0.6.0** — constrained decoding is impossible without them. `peek_logits` gains
an explicit ownership clause so an accelerator backend can satisfy it by
staging device memory, rather than the promotion freezing a CPU-only design.
Two guards keep the document honest: `scripts/check-api-contract.sh` binds it
to the headers, `examples/agent_contract_smoke.c` binds it to the built
library; both run in CI.

### Added — configurable routing confidence (#138)

`GEIST_ROUTE_MIN_MARGIN` sets the router's winner-vs-runner-up margin per
deployment. The default stays 0.35, which suits a toolset of distinct tools; a
home toolset of near-synonyms scores too tightly to clear it, and measured at
0.0 tool accuracy doubled with decline respect and off-list calls unchanged.

### Fixed — enum arguments were validated but never generated (#135)

A literal substring test could not fill an enum-constrained argument, because
identifiers carry separators speech does not: neither `kitchen_light` nor
`light.kitchen` appears in "turn on the kitchen light". Enum values now match
per alphanumeric run. Scalar enums resolve to exactly one value and **fail
closed on a tie** — two devices fitting equally well is where the runtime must
ask rather than pick one; array enums still collect every mentioned value.

The masked call grammar constrained the tool name and each argument key but
left VALUES free, so a model-written call failed schema validation. Such values
are now decoded along their permitted set with the same primitive that already
constrained the tool name: the model still chooses, the grammar now bounds.

### Fixed — the router scored only a name's first token (#140)

`agent_score_names` ranked options by the logit of the **first token** of the
tool name, so names sharing that token scored identically and could not be told
apart. `TurnOn` and `TurnOff` both begin `"Turn"`; worse, a uniformly prefixed
toolset collapsed entirely — Home Assistant's `HassTurnOn`, `HassTurnOff`,
`HassGetState` and `HassSetBrightness` all tokenize to `"H"`, one score for the
whole menu, so forced routing could not select among any of its tools. Tied
groups are now separated by walking one token deeper on the route session,
costing one forward pass per extra token and only when a tie exists.


## [0.5.0] — 2026-07-23

Streaming release: `dynamic-tools-v1` gains additive delta streaming for
time-to-first-token on Assist-class consumers, the project identity settles on
**geistlib** (engine + demo CLI; the binary, C API and brew formula keep the
`geist` name), and a repo-wide dead-code sweep removes ~1k lines with no
behavior change. The v0.4.0 compatibility contract is unchanged — clients that
do not opt into `stream` get byte-identical behavior.

### Added — dynamic-tools-v1 additive streaming (#116)

- `health.result` now advertises capabilities: `"features":["streaming"]`
  (generic mechanism — unknown entries are client-ignored, absence means no
  capabilities, activation only ever via the matching request field).
- Opt-in `"stream": true` on the conversation request (strict boolean) makes
  `--serve` emit `{"type":"conversation.delta","text":"…"}` frames while the
  user-visible answer decodes, followed by the unchanged, normative
  `conversation.result`. Deltas are valid UTF-8 per frame (split multibyte
  token pieces are carried), display-only, and never produced by internal
  decodes. A client that disconnects mid-stream aborts the generation; the
  daemon keeps serving. Clients without `stream` get byte-identical behavior.
- SDK: additive `on_delta`/`on_delta_ctx` hook on `struct geist_agent`
  (nullptr = off); no `libgeist` ABI change. The hook fires from both
  user-visible answer decoders (`agent_generate_turn` and
  `agent_generate_reply`), never from internal routing/masked-call decodes.
  The delta writer drops malformed UTF-8 bytes and withholds deltas until the
  answer clears the degenerate threshold, so streamed text never contradicts
  the normative result; `--serve` also sets `SO_SNDTIMEO` so a stalled reader
  cannot wedge the daemon. Spec: `docs/dynamic-tools-v1.md`
  §Streaming. Tests: `test_dynamic_stream_unit`.

### Changed — geistlib identity + docs

- Project renamed **geist → geistlib** (repo `geisten/geistlib`); the binary
  (`./geist`, `geist-bitnet`), the C API (`geist_*`, `include/geist.h`) and
  `brew install geisten/tap/geist` deliberately keep their names. README
  reframed to what the project is — an inference engine + a small demo CLI,
  CPU-first with experimental Metal/Vulkan GPU backends — and the tool-use /
  smart-home narrative moved to the consumer repos. `docs/ARCHITECTURE.md`
  gains explicit dependency rules and a per-directory reading map.
- `src/backends/metal/backend.c` split: MSL shader sources → `metal_shaders.h`,
  the objc runtime shim → `metal_objc.h` (pure move — the rebuilt object file
  was byte-identical).

### Removed — repo-wide dead-code sweep (−1051 lines, #124)

- Dead files: `vision_siglip/video_pipeline.{c,h}`, x86 `kernel_catalog.{c,h}`,
  `engine/session.h`, `engine/allocator.h`. Dead surface: the `memory_arena` /
  `geist_arena` family, alloc-per-call sampler wrappers, exec_plan's
  session-level mirror (flags now read directly, stages called directly), and
  a dozen zero-caller exports across io/formats/backends. Six copy-pasted
  routing evidence scans collapsed into one helper. No behavior change; all
  kernels and every backend (NEON, x86, Metal, Vulkan) untouched.

## [0.4.0] — 2026-07-13

First release of the host-neutral `dynamic-tools-v1` runtime artifact. A consumer
pins the protocol id `dynamic-tools-v1` + a binary SHA-256 (published as
`SHA256SUMS`) and verifies with the startup health handshake
(`{"type":"health"}` → `…"status":"ready"`). Start forms: `geist --serve SOCKET`
runs the internal (baked-in) model; `geist -m MODEL --serve SOCKET` an external
one. Compatibility contract: `docs/dynamic-tools-v1.md`.

### Changed — engine core slimmed to inference + `--serve`

- The `geist` CLI is now inference-only plus the resident dynamic-tools daemon:
  `geist -m model "prompt"` (instruct/`--raw` generation) and
  `geist -m model --serve <socket>`. The `agent` and `chat` subcommands and the
  interactive REPL are removed — a served request supplies its own toolset over
  `dynamic-tools-v1`, and one-shot/REPL tool use belongs in a consumer that links
  libgeist.
- The concrete reference tools (`doc_search`, `summarize_file`, `list_dir`,
  `web_search`, `web_fetch`, `remember`/`recall` + the `mind` palace) and the
  `stock_movers` demo tool moved **out of the engine** into the
  downstream consumer. geist keeps the
  tool-use **interface** (`agent.h`, `agent_main.h`, the `dynamic_*_v1.h` set),
  which continues to ship in the libgeist SDK. See geist#110.
- Removed the `make bench-tooling` / `bench-agent` quality benches and their CI
  quality gate, the `tests/bench_agent_eval` harness + `tests/data/agent_eval`
  corpus, the per-tool unit/integration tests, and `benchmark/AGENT_EVAL.md`
  (agent-layer reliability is now measured in the consumer). `docs/agent.md` is
  slimmed to the interface.

### Added — host-neutral dynamic tools v1

- `geist agent --serve` accepts an immutable per-request `tools` array and
  performs correlated `tool.call` / `tool.result` round trips over the local
  socket. The server accepts only the dynamic JSON protocol.
- Removed the Home Assistant REST/token client, registry-push and line-protocol
  adapters, unused protocol-v2 stack, and their migration-only tests/config.
- Added a fixed-memory JSON parser and documented Schema-v1 subset with strict
  name, type, required/optional field, enum, array, bound and duplicate-key
  validation. Unsupported keywords fail request compilation.
- Typed forced calls now cover multiple arguments, numbers, booleans, scalar
  enums and enum arrays. Low-confidence routes clarify; invalid/off-list calls
  never cross the host boundary.
- Added global call/retry budgets, correlated cancellation, HA-owned dynamic
  execution, and the independent `make dynamic-example-host` reference build.
- Added deterministic security/HA suites and a real BitNet + Unix-socket + C-host
  end-to-end transcript under `docs/benchmarks/`.
- Added a model-free dynamic-tools-v1 health handshake and a UI-only Home
  Assistant Config/Reconfigure Flow with validated socket and DE/EN errors.
- Added a polling HA Health entity, automatically recovering Repairs, and
  config-entry diagnostics that expose no paths, addresses or HA content.
- Added zero-queue HA request admission, fresh-socket reconnect semantics,
  at-most-one correlated cancellation, and content-free lifecycle logging.
- Added explicit request language and bounded request context plus HA-owned,
  in-memory conversation history with turn/byte/conversation LRU limits.
- Added the Home Assistant app repository and protected-compatible multi-arch
  scaffold with AppArmor, `/data`-only persistence, protocol healthcheck and a
  non-publishing `aarch64`/`amd64` CI build matrix.
- Added an agent-executable Home Assistant implementation plan for phases 0–8;
  HTTP/REST server requirements are explicitly out of scope.

## [0.3.3] — 2026-07-01

### Fixed — release embedded-build download resilience

- The embedded release builds fetch the ~1.1 GB BitNet GGUF 3× per release; on
  v0.3.3 HuggingFace rate-limited (HTTP 429) and the `--retry-delay 2` was too
  short, failing the x86 embedded job. Bumped to `--retry 5 --retry-delay 15
  --retry-all-errors` so a transient 429 is ridden out.

### Added — BitNet b1.58 2B-4T on x86 (AVX-512): beats bitnet.cpp

- The `cpu_x86` backend now runs **BitNet-2B-4T (I2_S ternary)** end-to-end and
  **beats Microsoft's bitnet.cpp on both metrics** (AMD Ryzen 9 9950X, Zen 5,
  16T, same `ggml-model-i2_s.gguf`): prefill **pp128 884 vs 679 t/s (+30 %)**,
  decode **tg128 77.9 vs 56.5 t/s (+38 %)**. It was previously non-functional on
  x86 (`cpu_scalar` had no I2_S linear nor an F16 lm_head path → zero tokens).
- **Ternary kernels** (`kernel_i2s*`): biased-u8 `VPDPBUSD` dot over the packed
  0.25 B/wt stream (Zen 5 has no s8×s8 VNNI, so codes {0,1,2} + a per-token
  sum-correction), unpacked in-register. The prefill GEMM uses an **x4
  row-interleaved layout** (`i2s_to_x4`) — 4 output rows packed at 2-bit
  granularity per byte so one activation load feeds 4 rows (4× fewer act loads),
  the decisive prefill win.
- **lm_head**: ported the NEON-only **speculative i8-sketch head** (`spec_head.c`)
  to x86 (AVX2 sketch dot + F16C finalists) — reads a ~82 MB subsampled sketch
  instead of the 657 MB F16 table, greedy output **byte-identical to the exact
  f16 dense head**. A `Q8` lm_head (`f16_to_q8w`) is the sampling /
  `GEIST_SPEC_HEAD=0` fallback (`GEIST_Q8_LMHEAD=0` forces exact F16C). On x86 the
  spec-head is gated to the F16 lm_head; Gemma/Llama keep their exact dense
  Q-decode.
- Cross-validated byte-identical to bitnet.cpp on the packed path; the x4 /
  spec-head paths verified against the scalar oracle / exact f16
  (`test_i2s_gemv_unit`, `test_q8w_gemv_unit`). `cpu_scalar` gained I2_S / F16 /
  BF16 linear (the unblock + test oracle).
- **`GEIST_I2S_PAIR=1`** (opt-in, default off): fuses the gate+up / q+k decode
  GEMVs into one OMP region sharing a single activation quant (5 OMP
  regions/layer → 3). Measured **neutral on the 9950X** — the ternary GEMVs are
  already bandwidth-bound (~73 GB/s aggregate) under both active and passive OMP
  wait — so it stays off by default; exposed for hosts where the caller measures
  a benefit (low memory bandwidth, high core count, costly thread wakeups).
  Bit-identical to the unfused path (`test_i2s_gemv_unit`).

### Added — prebuilt linux-x86_64 release binary (AVX-512)

- `release.yml` now also builds a **`geist-linux-x86_64.tar.gz`** — a dependency-free
  musl-static binary with the native AVX-512/VNNI backend (`BACKENDS="cpu_x86
  cpu_scalar"`, `GEMM_PROVIDER=native`). Baseline `x86-64-v3` (Haswell / Zen+) with
  AVX-512 kernels runtime-dispatched via `hw_probe`, so the one binary runs on any
  x86-64-v3 CPU. Pair it with a Gemma / Llama / BitNet GGUF. Windows still not shipped.
- …and a **`geist-bitnet-linux-x86_64.tar.gz`** single-file (BitNet 2B-4T baked in),
  now that the x86 I2_S ternary + spec-head kernels make BitNet fast on x86 — same
  one-file, no-model-argument deal as the arm64 / macOS embedded builds.

### Changed — docs reflect the landed x86-64 (AVX-512) backend

- README, `install.sh` and ROADMAP no longer say "x86 / Windows wait on the AVX
  backend" — that backend has landed. x86-64 Linux (AVX-512) now builds from source
  and is competitive with llama.cpp; prebuilt binaries stay ARM64 for now, Windows
  is still pending. Platform badge updated to `ARM64 + x86-64`.

### Added — AMD x86 (AVX-512) benchmarks vs llama.cpp

- README now reports the `cpu_x86` backend's measurements on an **AMD Ryzen 9
  9950X** (Zen 5, 16C/32T): Gemma 4 E2B Q4_K_M prefill **512 vs 495** (+3.4 %) and
  decode **48.6 vs 44.1** (+10 %); Llama 3.2 3B prefill **351 vs 346** (+1.4 %),
  decode 34.1 vs 34.5 (parity) — geist matches-to-beats llama.cpp on x86. Added to
  the headline table and the system-grouped scoreboard chart.

### Changed — clearer benchmark charts (geist vs the baseline)

- Replaced the prefill/decode/total matplotlib chart with two focused, dependency-free
  SVGs (pure stdlib, numbers straight from JSON, no matplotlib):
  - **`headline_benchmarks.svg`** — a scoreboard of geist's throughput as a ratio of
    the baseline across model × OS, each row its own headline metric + baseline
    (BitNet decode 2.1× bitnet.cpp; Gemma prefill 1.5× llama.cpp; Gemma decode/total
    ~1.1× llama.cpp). Generated by [`benchmark/chart_headline.py`](benchmark/chart_headline.py).
  - **`pi5_total_tps.svg`** — total tok/s, geist vs llama.cpp (CPU + OpenBLAS) on a
    Pi 5, honest about the long-prompt tie. Generated by
    [`benchmark/total_tps.py`](benchmark/total_tps.py).

### Changed — generation stops on a sentence by default (no `-n` needed)

- `geist <model> "prompt"` treats the token budget as a **soft target**: it rounds
  up to the next sentence end (capped at 2×) instead of cutting mid-word. A base
  model on a bare completion prompt emits no end token, so the old hard 64-token
  default ended like "…Paris is also known". `-n N` is still an exact **hard** cap.
  So you never *need* to pass `-n` for a clean result.

### Fixed — decode HTML entities in fetched/searched text

- `webfetch_strip_html` now decodes HTML entities (`&amp;` → `&`, `&lt;`/`&gt;`,
  `&quot;`, `&#39;`, `&nbsp;`, numeric `&#NN;`/`&#xHH;`), so `web_search` titles and
  `web_fetch` page text read cleanly instead of showing raw `&amp;`. Bare `&` in
  running text is left untouched. Covered by `test_webfetch_unit`.

## [0.3.1] — 2026-06-28

### Added — one-command install + prebuilt single-file binaries

- **`install.sh`** — `curl -fsSL …/install.sh | sh` detects your platform,
  downloads the single-file `geist-bitnet` (BitNet 2B-4T baked in), and drops it on
  your PATH. One command, one file, nothing else to fetch.
- Releases now ship a `geist-bitnet-<platform>.tar.gz` by default — a self-contained
  binary that runs with **no model argument**. The release workflow's
  `EMBED_MODEL_URL` defaults to the BitNet GGUF; clear it to stop shipping them.
- README "Run it now" is now genuinely copy-paste runnable and split into two clear
  paths: ① the single baked-in binary (no model file), ② the < 1 MB engine + a GGUF
  (one model file runs on every platform). All download links are direct.

### Changed — `geist agent` sensible defaults (force + trace on)

- `geist agent` now **forces the tool call by default** (`GEIST_FORCE_CALL=0` to
  opt out). The bundled models (BitNet 2B-4T, Gemma 4 E2B) aren't tool-trained, so
  without forcing the agent would never run a tool — making it the default means
  `geist agent "<request>"` just works, no env prefix. (`geist chat` never forces.)
- The per-step trace (`· routing → calling → running → observed → answering`) also
  prints by default for `geist agent` — it goes to stderr, so the answer on stdout
  stays clean and piping is unaffected. Silence it with `GEIST_AGENT_TRACE=0`.
  `geist chat` is the opposite: trace stays **opt-in** (`GEIST_AGENT_TRACE=1`) so a
  conversation is quiet by default.

### Added — name the embedded binary (`EMBED_NAME`)

- `make EMBED_MODEL=... EMBED_NAME=geist-bitnet` names the self-contained binary
  distinctly. An embedded binary takes **no model-path argument** (the model is
  baked in), unlike the plain `geist` — giving it its own name avoids the "which
  one needs a model?" confusion. Defaults to `geist` (unchanged for normal builds).

### Added — single-file builds get the agent + chat

- A `make EMBED_MODEL=...` build is no longer text-only: `geist agent <request>`
  and `geist chat` now drive the baked-in model (no model-path argument). One
  self-contained binary generates text *and* runs tools — demoed with BitNet
  b1.58 2B-4T embedded, generating and summarizing a file on a Raspberry Pi 5.
  `geist_agent_main` takes the embedded GGUF bounds; `agent_main_parse_args`
  gained `want_model` to drop the model positional when it is baked in.

### Changed — memory tools are opt-in (`GEIST_MIND_DIR`)

- The agent's default toolset dropped from 7 to 5: `remember`/`recall` are
  included only when a palace is configured (`GEIST_MIND_DIR`). On weak models the
  router scores tool names, and the two memory tools made common requests (e.g.
  "summarize report.md") mis-route to `recall` on some CPU backends (BitNet/NEON).
  Fewer default tools → robust routing across backends. `geist chat`'s
  `/remember`,`/recall` slash commands are unaffected (they call `mind.h` directly).

### Changed — bounded chat context (sliding window)

- Multi-turn `geist chat` now evicts the oldest turns once the transcript passes
  a budget (`agent_compact`): it keeps the protected system prompt and the most
  recent whole turns, down to a target size. This bounds per-turn re-prefill (a
  long chat stays O(n) instead of O(n²)) and replaces the old hard "context full"
  stop — the model forgets the evicted turns. The eviction point is a documented
  hook for folding the dropped span into a running summary later (the summarizer
  already exists). Tunable via `GEIST_AGENT_CTX_BUDGET` / `_TARGET`.

### Added — `geist chat` + memory tools

- The interactive chat is now the **`geist chat`** subcommand, rebuilt on the
  agent engine: `geist_agent_run` gained a `conversation` flag that keeps the
  transcript across turns. It carries the full toolset and the memory palace, and
  inherits the engine's chat-template handling (the old hand-rolled inline framing
  and its stop-marker leak are gone). Removed the `geist_chat` binary.
- The memory palace is now model-callable via two tools (`tools/agent_memory.h`):
  `remember(text)` (title auto-derived from the first line — single-arg so it
  works under a forced call) and `recall(slug)`. "Search my notes" reuses
  `doc_search` over `$GEIST_MIND_DIR`. Both tools are in `geist agent` and `geist
  chat`; when memory is present the notes index is injected so `recall` is usable
  one-shot. The `/remember`, `/recall`, `/notes` slash commands stay as the
  reliable manual path on un-tool-trained models.

### Changed — one agent CLI, folded into `geist`

- The tool-use agent is now the **`geist agent`** subcommand of the main CLI, not
  a separate binary. `geist <model> <prompt>` generates text; `geist agent <model>
  <request>` runs the whitelist-gated tool loop (list_dir, summarize_file,
  doc_search, web_search, web_fetch). Both honour `GEIST_FORCE_CALL=1` and
  `GEIST_AGENT_TRACE=1`. This removes the "which binary?" footgun — `./geist` no
  longer silently ignores the agent env vars.
- Removed the `geist_agent` and `geist_shell` demo binaries (merged into the
  subcommand). The reusable engine `agent_main.h` gained a tool-builder callback
  (so a tool's ctx can reference the loaded model) and now owns the force-call +
  trace env knobs, so every CLI built on it behaves identically.

## [0.3.0] — 2026-06-23

### Added — on-device tool-use agent

- A bounded, whitelist-gated tool-use loop lets a small local model read files and
  search the web **in-process**: `list_dir`, `summarize_file`, `doc_search` (local
  keyword RAG, paragraph-granular + overlap-scored), and `web_fetch` (curl, no
  shell, scheme + host gated). Tool routing and the JSON call structure are forced
  from outside the sampler, so even untrained 2 B models drive the tools reliably.
  Full design and security model in `docs/agent.md`.
- A reusable agent CLI engine (`tools/agent_main.h`) with the `geist_agent`
  reference CLI, plus an interactive chat mode with a file-based memory palace.

### Changed — CI hardening

- New jobs: ASan + UBSan unit tests, a musl/Alpine build (tests what we ship),
  real-model integration + e2e tests, and ccache-cached compilation.

### Changed — speculative output head is now on by default

- The speculative int8-sketch lm_head (below) now defaults **on** for greedy
  decode on an eligible tied head; `GEIST_SPEC_HEAD=0` forces the exact dense
  head. Verified byte-identical greedy output on Gemma 4 (Q6_K head, 256 K
  vocab) and BitNet (F16, 128 K) for ~+5 % Pi 5 decode. Non-greedy sampling,
  ineligible dtypes, and non-NEON/dotprod hosts always fall back to the dense
  head, so the default change is a no-op there.

### Added — speculative int8 output head for BitNet 2B-4T decode (Pi 5)

- `GEIST_SPEC_HEAD=1` enables a speculative lm_head for large **tied F16**
  embeddings (`src/archs/transformer/forward/spec_head.c`). On Microsoft's
  BitNet-b1.58-2B-4T `I2_S` model the F16 lm_head is ~656 MB read per token —
  ~50 % of decode. The spec head keeps a stride-4 int8 **sketch** of the
  embedding (`[vocab, hidden/4]`, ~82 MB), rough-ranks the whole 128 K vocab with
  one SDOT pass, takes the top-512, and computes **exact f16 logits** for only
  those. Greedy output is byte-identical to the dense head (the deciding logits
  are unquantized); opt-in, non-greedy sampling falls back automatically.
- Result on a Raspberry Pi 5 (A76, `tests/bench_perf_sweep`, 2 t, 2.4 GHz):
  BitNet 2B-4T `I2_S` **decode 9.83 → 17.4 tok/s** — ahead of both other engines
  built and run on the same box: Cougar (Rust + `ea` SIMD) **12.3** and bitnet.cpp
  **8.2** (~2×). See `benchmark/TERNARY_BITNET.md` for the same-box three-engine
  comparison and the layer-matmul kernel shapes (4-row, fused gate+up) that were
  tried and reverted as A76 regressions.
- The spec head also covers **block-quantized** tied lm_heads (Q3_K/Q4_K/Q5_K/
  Q6_K/Q8_0). Phase 3 builds a one-row view of the embedding and calls the *same*
  `linear_m1` the dense head uses (W6A8 for Q6_K), so finalist logits are
  **bit-exact** — no f32-dequant approximation. The only approximation is sketch
  recall (which rows become finalists), so `GEIST_SPEC_TOPK` is now vocab-aware
  (512 for ≤200 K, 4096 above) and tunable along with `GEIST_SPEC_STRIDE`. On
  **Gemma 4 E2B** (tied Q6_K, 256 K vocab) greedy is byte-identical to the dense
  head at TOP_K 4096 for **+5 % decode** (6.94 → 7.29 t/s, 4 t; or +14 % if a
  smaller TOP_K is allowed to diverge). Opt-in, greedy only.

## [0.2.1]

### Added — embed a model into the binary (single-file deploy)

- `geist_model_load_from_memory(data, size, be, &model)` (`geist.h`): load a GGUF
  that is already in memory. Weights are aliased zero-copy from the buffer (the
  caller keeps it alive); the GGUF must carry its own tokenizer; text-only. Backed
  by a new internal `gguf_open_memory`.
- `make EMBED_MODEL=path/to/model.gguf` bakes a GGUF into the `geist` CLI via an
  `.incbin` stub (portable ELF + Mach-O), so the engine *and* the model ship as
  one binary; the CLI then takes only a prompt. For small models — the binary
  grows by the model size (build warns past ~1.5 GB).
- This **completes the "Single-file app + model" roadmap item** — deployment can
  be literally one binary. Scoped to small models on purpose: beyond the build
  cost, the default `-mcmodel=small` PC-relative addressing range caps an
  embedded blob (~2 GB on x86-64, ~4 GB on AArch64), and a standalone GGUF is
  already `mmap`-aliased zero-copy at runtime — so for large models the
  separate-file form keeps engine/model decoupling with no RAM penalty. A
  streamed `geist pack` format for large models remains future work.

### Added — per-platform mmap hints for large models

- The weight `mmap` now applies best-effort `madvise` hints. Linux:
  `MADV_HUGEPAGE` (transparent huge pages → fewer TLB misses on the big weight
  tables — a real win on **4 KB-page Linux servers**; `GEIST_NO_HUGEPAGE=1` to
  disable). All platforms: opt-in `MADV_WILLNEED` prefault via
  `GEIST_MMAP_PREFETCH=1` (steadier first-token latency, bigger upfront read).
  Honestly measured: **no effect on the Raspberry Pi 5** — it already uses 16 KB
  base pages and has no THP, so the TLB win is moot there; the lever is for
  4 KB-page Linux. No regression (Pi pp256 unchanged within noise).

### Added — docs
- `docs/QUICKSTART.md`: a two-minute guide to running the CLI and embedding the
  library (complete copy-paste C program, clean EOS stop, single-file build,
  performance knobs), linked from the README.

## [0.2.0]

### Changed — public API split by audience (source-compatibility break)

`geist.h` is now the **minimal surface to run a model** (backend → model →
session → `set_prompt` → `decode_step` → `token_to_str`). Helpers and advanced
features moved to new headers. **No signatures changed**; declarations moved.

- `geist_util.h` *(new)* — chat / advanced apps: special tokens
  (`geist_model_eos_token` / `_bos_token` / `_token_by_text`),
  `geist_session_tokenize` / `_prefill_tokens`, multimodal `attach_audio/image/video`,
  `pin_prefix`, `peek_logits`, `decode_speculative`, telemetry, and
  `geist_backend_supports_op`.
- `geist_types.h` *(new)* — backend-author territory: low-level tensor / op /
  dtype / buffer / quant types (previously in `geist.h`). Pulled in by
  `geist_backend.h` and `geist_weight.h`.

**Migration:** pure text generation needs no change (`#include <geist.h>` still
compiles; `examples/simple_generate.c` and `tools/geist.c` are untouched). Apps
using special tokens / multimodal / speculative / telemetry add
`#include <geist_util.h>`. Backend/tensor-type code adds `#include <geist_types.h>`.

### Added
- `geist_model_eos_token`, `geist_model_bos_token`, `geist_model_token_by_text`
  (`geist_util.h`): special-token ids from GGUF metadata, so a chat app stops on
  `tok == eos` instead of string-matching decoded output.

## [0.1.3]

### Changed
- Linux release artifact is a fully static **musl** binary (was glibc): ~40 %
  smaller download, portable across any aarch64 Linux with no libc dependency.
  Both release binaries are stripped.

## [0.1.2]

### Changed
- Parallelized the O(n²) int8 SDPA prefill core (bit-exact) — flat Pi 5 prefill
  curve (pp1024 +35 %). Benchmark re-measured honestly (Pi thermal-throttling
  artifact corrected; matched cool-start protocol; llama.cpp leads Pi prefill).

## [0.1.1]

### Added
- `geist_gemm` abstraction + BLAS-free native NEON fp32 + vendored FFT; fully
  dependency-free static ARM build; CI release matrix; int8-kernel tuning; CLI.

## [0.1.0]

First public release.

### Added
- C23 inference runtime with a stable C ABI (`include/geist.h`), per-symbol
  `STABLE` / `EXPERIMENTAL` stability tags.
- Backends: `cpu_neon` (Apple Silicon + ARM64, OpenMP-parallel kernels) and
  `cpu_scalar` (portable reference). `cpu_x86` is a policy skeleton.
- Quantization: GGUF `Q4_0/Q8_0`, k-quants `Q3_K/Q4_K/Q5_K/Q6_K`, IQ-quants
  `IQ2_S/IQ3_S`, and ternary `TQ2_0` for 1.58-bit models. Zero-dispatch kernel
  binding: every tensor is bound to a specialized kernel at load time.
- Transformer architecture (Gemma 4 family) with RoPE, GQA attention, KV cache,
  and per-session sampler (greedy / top-k / top-p / temperature).
- KV-cache quantization modes (INT8, KIVI), AWQ scale loading, and an n-gram
  speculative-decode path (all `EXPERIMENTAL`).
- Native multimodal: Conformer audio tower (`attach_audio`) and SigLIP vision
  tower for image/video soft-token prefixes (`attach_image` / `attach_video`).
- Build system with per-target/per-mode segregation (`mac`, `mac-omp`, `pi5`,
  `linux`/generic ARM64), `debug`/`asan`/`perf` modes, and on-demand reference
  model fetch (`make fetch-model`).
- Test suite (exit-code contract, `_unit`/`_int`/`_e2e` tiers) and a
  reproducible perf benchmark harness (`make bench-small`).
- `examples/simple_generate` demonstrating the stable text-generation core.

[Unreleased]: https://github.com/geisten/geistlib/compare/v0.21.0...HEAD
[0.21.0]: https://github.com/geisten/geistlib/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/geisten/geistlib/compare/v0.11.0...v0.20.0
[0.11.0]: https://github.com/geisten/geistlib/compare/v0.10.8...v0.11.0
[0.10.8]: https://github.com/geisten/geistlib/compare/v0.10.1...v0.10.8
[0.10.1]: https://github.com/geisten/geistlib/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/geisten/geistlib/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/geisten/geistlib/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/geisten/geistlib/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/geisten/geistlib/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/geisten/geistlib/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/geisten/geistlib/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/geisten/geistlib/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/geisten/geistlib/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/geisten/geistlib/compare/v0.3.3...v0.4.0
[0.3.3]: https://github.com/geisten/geistlib/compare/v0.3.2...v0.3.3
[0.3.1]: https://github.com/geisten/geistlib/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/geisten/geistlib/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/geisten/geistlib/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/geisten/geistlib/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/geisten/geistlib/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/geisten/geistlib/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/geisten/geistlib/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/geisten/geistlib/releases/tag/v0.1.0
