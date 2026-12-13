# Backends

Backends are compiled in with `BACKENDS="..."` at build time (run `make clean`
when you change the list). `geist_backend_create("auto")` picks `metal` on
Apple Silicon when it is compiled in and finds a GPU; otherwise, and on every
other platform, the first compiled CPU backend in preference order —
`cpu_neon`, `cpu_x86`, `cpu_scalar`. Vulkan and CUDA are selected only by name.
`GEIST_BACKEND=<name>` replaces `"auto"` with that name. A model that Metal
picked by `"auto"` cannot run (a weight format it has no kernel for, or a GPU
memory-budget refusal) loads on the CPU backend instead; see
[Auto fallback](#auto-fallback). The CPU backends are the product; the GPU
backends are experimental and never required.

### Auto fallback

When `"auto"` picked Metal, `geist_model_load*` retries on the CPU backend
`"auto"` would otherwise have picked (`cpu_neon`) if Metal

- refuses the model's weight formats: a matrix whose dtype Metal has no kernel
  for (e.g. IQ2_S, TQ1_0; Q5_0 runs there since #376) fails the load with `GEIST_E_UNSUPPORTED`,
  naming the tensor, instead of the first prefill; or
- refuses for memory: the load exceeds the GPU working-set budget
  (`GEIST_E_OOM`, #531), or the model loads but a session of the load's
  `max_seq_len` (default 4096) does not fit — the load allocates one such
  session as a probe and frees it.

The model then creates and owns the CPU backend, prints one line to stderr
(`geist: auto: metal cannot run this model (...); it runs on cpu_neon`), and
`geist_model_backend_name()` returns `"cpu_neon"`. Pass the same `"auto"`
handle to `geist_session_create` / `geist_decision_create` as before. A
session created later that does not fit (a second concurrent one, a larger
`max_seq_len`) still fails at create; the fallback happens only at load.
Explicit names (`"metal"`, `"cpu_neon"`, `GEIST_BACKEND=metal`) never fall
back. Metal's logits are not bit-identical to `cpu_neon`'s; name the CPU
backend where bits matter.

## CPU

| Backend | ISA | Status |
| :-- | :-- | :-- |
| `cpu_neon` | ARM NEON + SDOT (Pi 5, Apple Silicon, any armv8.2+ with dot product) | default on arm64 |
| `cpu_x86` | x86-64-v3 (AVX2) baseline with runtime-dispatched AVX-512/VNNI: one binary, no SIGILL on older CPUs | default on x86-64 |
| `cpu_scalar` | portable C, no SIMD | numerical reference; parity is per dtype (ternary W2A8 is intentionally not bit-exact to scalar W2A32, see [ARCHITECTURE.md](ARCHITECTURE.md#where-the-oracle-stops-ternary)) |

`cpu_neon` has one opt-in for decode at depth:

| Variable | Effect |
| :-- | :-- |
| `GEIST_ATTN_SPLIT_DECODE=1` | split a decode step's attention over long contexts across threads (flash-decoding, #16): with at most 16 grouped items (a decode step; Llama 3.2 3B has 8, Gemma 4 E2B 2) and 256+ keys, each item's keys are cut at multiples of 128 positions and the parts merged in double. M1 Max, decode time at depth 1024 (10 interleaved cycles): −8.6 % on Llama 3.2 3B Q4_K_M (9/10 faster), −8.5 % on Qwen3.5 0.8B Q8_0 (9/10), −7.2 % on Gemma 4 E2B Q4_K_M (7/10, within that run's noise; −8.8 % and −12.1 % in two earlier runs of the same split); depth 128 and prefill unchanged. Off by default because it changes float order: the attention output stays as close to a double reference as the default's, and NLL moves within the noise one ulp on the attention output causes, but cpu_neon's int8 decode activations turn such a difference into a quantization step, so greedy output departs from the default's at near-ties (Llama 3.2 3B at step 26 of 512, top-2 margin 0.09; Gemma 4 E2B at 391, 0.36; Qwen3.5 identical). Deterministic across thread counts. |

A build for armv8.2 refuses a CPU without dot product (Cortex-A72, Pi 4) at
`geist_backend_create`, naming the missing feature. CI runs NEON on arm64,
AVX-512/VNNI under Intel SDE (a silent downgrade fails), scalar everywhere,
and TSan on concurrency: [CI_COVERAGE.md](CI_COVERAGE.md).

### `cpu_xtensa` (ESP32-S3, experimental)

Built with `BACKENDS="cpu_xtensa"`, by the ESP-IDF component in
`ports/esp32s3/` or on any host. It is `cpu_scalar` under a name of its own,
except that I2_S weights (BitNet b1.58) run on int8 activations through a PIE
kernel that reads the weight as stored, a dense F16 weight is copied once to
int8 or FP32, and attention over an FP32 KV cache has a kernel of its own;
`auto` picks it only where no other CPU backend is compiled in. What runs on the chip, what was measured and what is open:
[ESP32S3.md](ESP32S3.md).

## Metal (Apple GPU, experimental)

Built by default on Apple Silicon (`BACKENDS="cpu_neon cpu_scalar metal"` in
`mk/target-mac*.mk`; an Intel Mac builds the x86 pair only) and in the
`macos-arm64` release archive, and `"auto"` picks it (with the CPU fallback
above); `GEIST_BACKEND=cpu_neon` or the name selects the CPU. The backend
dlopens Metal.framework, so neither geistlib nor a consumer of `libgeist.a`
links a framework for it. Simdgroup GEMV/GEMM kernels
cover 13 GGUF dtypes (incl. the IQ4/Q3_K/IQ3_S mixed quants), and a chunked
DeltaNet prefill runs the qwen35 hybrids. On an M1 Max the Qwen3.8-27B decodes
at **1.41× llama.cpp Metal** and prefills at 1.12×; gemma4-e2b reaches 992 pp /
79 tg. CI runs the device probe and quant linear-parity gate on a real GPU for
every PR, and a weekly smoke generates end to end with Gemma. Ledgers:
[`QWEN35.md`](../benchmark/results/QWEN35.md) (current) and
[`METAL.md`](../benchmark/results/METAL.md) (Gemma).

The GPU reads weights from the GGUF mapping in place. What it binds stays
wired for `GEIST_METAL_KEEP_ALIVE_S` seconds after the last token (default
180), so the next request does not pay to wire it again; `0` leaves it to
macOS, which unwires about 2 s after the GPU goes idle.

The dispatches of a prefill chunk or a decode step go into concurrent
compute encoders. A memory barrier precedes a dispatch only when it reads a
buffer that a dispatch since the last barrier wrote, or writes one that such
a dispatch read or wrote; the rest may overlap on the GPU. What a kernel
reads and writes is taken from its pipeline's reflection (`const device`
arguments are read, every other buffer counts as written), and buffers are
compared as whole `MTLBuffer`s. Where that spares almost no barrier (a model
whose steps are one chain of dispatches, such as Llama 3.2 in decode), that
kind of sequence returns to serial encoders after its first 4096 dispatches.
`GEIST_METAL_CONCURRENT=0` selects serial encoders throughout, which run
every dispatch after the one before; the outputs are the same bit for bit
either way (`tests/test_metal_concurrent_unit.c`). `GEIST_METAL_PROFILE=1`
prints how many dispatches kept a barrier.

A decode step commits its first command buffer after 16 dispatches, so the
GPU starts on the step while the rest of it is encoded, and the following
buffers every 192 (`GEIST_METAL_PIPELINE_FIRST=N`, `0` for a full first
buffer; `GEIST_METAL_PIPELINE=N` for the period).

A greedy decode step is not waited for (#590).
`geist_session_decode_step` returns the token the last forward chose; the
forward that appends it is committed to the GPU before the call returns,
and at the next call the forward of the token after it is committed behind
it, in one command buffer, its input token read on the GPU from the
argmax, before the host has that token. The GPU then goes from one step
into the next instead of idling while the host reads a token and encodes a
step. Until the next call takes it over, the forward writes only where no
reader looks: the cache row past the session's length, a second logits row
and a second DeltaNet state. A snapshot, a reset or a batched step
therefore see the session as it was, and any other call takes the forward
as run, as it would have run it itself; the logits, tokens and snapshot
images are those of a session that waits for every step
(`tests/test_decode_ahead_unit.c`). A stop costs at most the one forward in
flight, and only a caller that comes back before it has finished waits for
it. This applies to sessions whose step stays on the GPU from the
embedding to the argmax: greedy without repetition penalties, a dense F16
or FP32 KV cache, a tied embedding table, no per-layer embeddings
(Gemma 4), no mixture of experts, no MTP drafting, no split or offloaded
layers, and a DeltaNet state of at most 64 MiB (the second one costs as
much again: 19 MiB on Qwen3.5 0.8B, 50 MiB on the 4B; Qwen3.8-27B has
150 MiB and a step of 86 ms). Every other session waits for each step as
before, and with `GEIST_DECODE_AHEAD=0` at model load all do.
`GEIST_METAL_PROFILE=1` and `GEIST_METAL_SEQ_TRACE=1` also wait: they read
a command buffer's GPU times when its sequence ends.

### Apple M5/M6 tensor acceleration

On Apple GPU family 10 and later, quantized prefill GEMMs automatically use
Metal 4's `MetalPerformancePrimitives::matmul2d` to reach the GPU Neural
Accelerators. Dispatch checks GPU capabilities rather than the device name;
if the tensor library cannot compile on the installed OS, the backend falls
back to its simdgroup kernels. `GEIST_METAL_TENSOR=0` disables the tensor
path; `=1` requests it on older devices too, where it may be slower.
Single-token decode keeps the specialized quantized matvec kernels.

The GEMM comes as two kernels, of which a backend compiles one. Where the
GPU has matrix units, a simdgroup multiplies 16 x 32 x 16 fragments whose
operands and result it holds in registers, 32 rows x 32 outputs each, as
mlx's quantized GEMM is tiled (#590). The other one, a single cooperative
`matmul2d` of eight simdgroups over tensors in memory (#314), is what
`GEIST_METAL_TENSOR=1` runs on a GPU without matrix units, where it is the
faster of the two. `GEIST_METAL_TC_COOP=1` or `=0` at backend creation picks
the cooperative or the fragment kernel on any GPU. Both compute the same
output bit for bit; `test_backend_metal_parity_unit` compares them on every
Metal device. The fragment kernel loads its operands as vectors where the
device lays a thread's elements out in runs of four along K, which a
one-simdgroup kernel checks when the unit is first compiled. The matrix
units do; where a device does not, the unit is compiled a second time, as
the cooperative kernels, or with element-wise loads if
`GEIST_METAL_TC_COOP=0` asked for fragments (the ALUs' `matmul2d`). Numbers and what else was tried:
[`METAL_PREFILL_GEMM_M6_2026-11-24.md`](../benchmark/results/METAL_PREFILL_GEMM_M6_2026-11-24.md).

With `relaxed_precision`, which both kernels set, as mlx's do (without it
the M6 takes three times as long per GEMM), the matrix units
take FP32 activations as FP16 truncated toward zero: the tensor path's
difference to the scalar backend on one GEMM is that of half weights and
truncated half activations (4.3e-4 of the largest output on a 1024-wide
Q8_0 GEMM, against 2.7e-4 with activations rounded to half as the
simdgroup kernels stage them, and 1.9e-4 with FP32 activations on the
ALUs). The same document has the measurement.

PQ2_0 tensor prefill reads FP32 activations directly and keeps weights in
their packed format, dequantizing tiles to FP16 in threadgroup memory. It
does not allocate the simdgroup path's full FP16 activation scratch for
batches above eight rows. At 320 rows and an input width of 17408 this avoids
11,141,120 bytes (10.625 MiB) of unused GPU scratch. Batches of two to eight
rows still reserve scratch for the specialized short-batch kernel.

The backend currently uses Metal, not Core ML, so it does not dispatch to
the separate Neural Engine. GPU Neural Accelerators and the Neural Engine
are distinct execution resources. There is no FP8 model dtype or FP8 GEMM
path here; converting existing low-bit weights to FP8 would change memory
use and numerical behavior and requires separate quality and performance
validation.

To check both execution paths on a Mac with GPU access:

```sh
make -j8 bin/mac-omp/release/tests/test_backend_metal_parity_unit
GEIST_METAL_TENSOR=0 bin/mac-omp/release/tests/test_backend_metal_parity_unit
GEIST_METAL_TENSOR=1 bin/mac-omp/release/tests/test_backend_metal_parity_unit
```

The parity gate compares against the scalar backend and checks that tensor
prefill leaves scratch absent, or unchanged after a short batch. For model
throughput and greedy-output checks use
[`metal_prefill_tensor.sh`](../tools/probes/metal_prefill_tensor.sh) with a
local GGUF. Measure on the target device before quoting a speedup.

### Opt-in M6 PQ2 tuning

`GEIST_METAL_PQ2_MODE` selects an experimental PQ2-only prefill candidate:
`int8`, `fp8`, `int2`, `half2`, `coop16`, `coop8`, `staged_int8`, or
`staged_fp8`. Unset or `off` retains the existing kernels. M6 GPU family 11
and tensor support are required. Decode, batches below 64, exact weights,
other formats/devices and compilation/workspace failures retain their
previous paths. No new library or workspace is created for non-PQ2 models.

Block modes preserve the original codes and half block scales, preparing
activations once per 128 values. INT2 preserves the code bias through an
exact activation-sum correction. `half2` uses scaled FP16 activations;
`coop16` reads the original FP32 activation tensor directly. Cooperative
input variants avoid threadgroup staging using single-SIMD-group operands.
The FP8/INT8 activation variants change numerical rounding.

`staged_int8` and `staged_fp8` prepare a full temporary matrix pair and use
one full-K dot, with power-of-two row scales applied afterward. They add
weight and activation requantization error and consume
`(rows + n_out) * (n_in + 4)` scratch bytes. INT32 full-K dots are limited
to K<=65536. PQ2-specific preparation finds row maxima from packed code
presence and original block scales, then expands four codes per lane.
There is no model-wide expanded cache. Scratch grows to its high-water
geometry and is reused until backend destruction.

`GEIST_METAL_PQ2_TILE=32|64|128` and
`GEIST_METAL_PQ2_SIMDGROUPS=4|8` select candidate geometry. Full-K staged
modes default to the measured 128-row/four-SIMD-group geometry; other
candidates default to eight SIMD groups.
`GEIST_METAL_PQ2_SHARED_ACC=1` moves block-mode FP32 running sums to
threadgroup memory to compare register pressure; its row tile is capped
at 64 to fit the hardware memory limit. All settings are experimental;
no speed or quality equivalence is implied by enabling them.

Build `tests/bench_metal_pq2` and run `tools/tune_metal_pq2.py --out DIR`
under an exclusive M6 lease for a rotated-order, shape-based exploration.
The matrix fixture and real production dispatch are identical across modes;
64 warmups are discarded and sampled CPU-double dots verify results against
independently decoded/quantized operands. Full-model tests are required
before treating a matrix-level speedup as an application improvement.

## Vulkan (Linux GPU, experimental)

Build with `BACKENDS="vulkan cpu_x86 cpu_scalar"`; `libvulkan` is loaded at run
time (no link-time dependency). Tested on NVIDIA Turing: MMLU-200 0.520 vs
0.490 on the CPU path, 14/14 tool-calling, decode ~86 % of llama.cpp Vulkan
(132.3 vs 154 t/s tg128); prefill is the open front. CI runs the registry,
buffer and linear-parity tests on Mesa lavapipe for every PR. Lab log:
[`VULKAN.md`](../benchmark/results/VULKAN.md).

**Models.** The Qwen3.5/3.6/3.8 hybrids run end to end on the device (DeltaNet
mixer, partial RoPE, SwiGLU/gate epilogues, Q4_0 / Q4_1 / Q8_0 / Q5_K / Q6_K /
TQ2_0 kernels), with logits bit-identical to `cpu_scalar` on an FP32 KV cache.
Llama-family RoPE also runs on the device. Ternary-Bonsai-2-27B (PQ2_0 +
`prism.hadamard`, 7.21 GB) runs fully on the GPU and fits an 11 GiB card: on an
RTX 2080 Ti pp512 ≈ 395 t/s (≈ 517 with `GEIST_M_MAX=128`) and tg ≈ 36 t/s,
0.93× the PrismML fork's prefill and 1.22× its decode
([`TERNARY.md`](../benchmark/results/TERNARY.md)). Devices whose subgroup size
is not 32 (RADV) still prefill PQ2_0 with per-row matvecs (#471).

**Mixtures of experts (#499).** The experts run on the GPU as on Metal: the
router (softmax, GPT-OSS's bias and softmax over the selected, DeepSeek's
sigmoid with selection bias, groups and scale), the experts' GLU with their
biases (SwiGLU, `swiglu_oai`) and Q4_K / Q5_K / Q6_K / Q8_0 / Q5_0 / MXFP4
expert weights. A model whose experts all fit routes and runs them on the
device (`fused->moe_route`, `linear_t_ids`, `glu`, `moe_weighted_sum`): a
decode step through the id-indexed matvecs, a prefill chunk through one
grouped GEMM per projection (`moe_map` buckets the routed slots by expert
once per layer, then 128 x 64 tiles of an expert's rows, llama.cpp's
`mul_mm_id`: on the tensor cores, and since #249 on GPUs without cooperative
matrices, or with another subgroup size, the same tiles multiplied in
registers). One
that does not fit keeps the hot/cold split ([OFFLOAD.md](OFFLOAD.md)), the
hot experts on the GPU with any of these routers and GPT-OSS's routed on the
device (#162). On the RTX 2080 Ti: OLMoE-1B-7B prefills 512 tokens in half
the time (6.1k tok/s, llama.cpp Vulkan 6.0k), and gpt-oss-20b, 620 of 768
experts on the 11 GiB card, prefills 9.6x and decodes 2.1x faster than with
every expert on the CPU (708 / 75 tok/s; llama.cpp Vulkan with three layers'
experts on the CPU: 1132 / 90). DeepSeek-type latent attention runs on the
device too (#504, `caps.mla_device`): the absorbed layout of DeepSeek-V3 and
GigaChat3 (one 576-dim KV head, V read from the K cache; tensor-core prefill
with the q heads folded into each tile so a K chunk serves 16 of them,
split-KV decode) and DeepSeek-V2-Lite's decompressed one
(192-dim heads), with rmsnorm and `scale_f32` on row views and k_b / v_b per
head through `linear_t_ids`. On the RTX 2080 Ti the decompressed files
prefill 512 tokens 34x (V2-Lite) and 130x (GigaChat3) faster than with the
latent attention assembled on the host and decode 2.7x / 4.5x faster;
perplexity stays within 0.4 % of llama.cpp Vulkan in both layouts. Against
llama.cpp Vulkan the absorbed files decode at 0.84-0.92x (V2-Lite at 2048
tokens of context 1.6x); GigaChat3 prefills at 0.74x (512 tokens) and 1.88x
(2048), DeepSeek-V2-Lite's split file at 0.29x / 0.44x, held back by its F32
k_b / v_b (a matvec per token and head) and its host-resident experts.

**Without cooperative matrices (#588).** A GPU without
`VK_KHR_cooperative_matrix` (RDNA2, older cards) has no tensor-core pipelines.
It runs a prefill chunk in register tiles: attention with 16 query rows per
workgroup and 64 keys per step (`attention_f16_rt.comp`; F16 KV cache, heads
up to 256), and Q4_K / Q5_K / Q6_K / Q8_0 GEMMs of 16 batch rows or more in a
128 x 64 tile (`mm_rt.glsl`). A tile reads a key, a value and a batch row
once, where the per-row kernels read them once per query row and once per
weight row; its operands stay f32, so the results are the per-row kernels' up
to the order of the sums, and it uses no subgroup operations. The other
weight types, wider heads and an FP32 cache keep the per-row kernels, and a
GPU with cooperative matrices does not create these pipelines. On the Ryzen
9950X's integrated Radeon (RADV, RDNA2, shared memory) 512 tokens prefill at
124.6 tok/s with OLMoE-1B-7B, 41.0 with Qwen3-30B-A3B and 45.8 with
Qwen3.6-35B-A3B (67.3, 18.7 and 16.2 with the per-row kernels; llama.cpp
Vulkan on the same GPU 123.1, 37.5 and 38.1), decode unchanged. The grouped
expert GEMM is then 71 % and 62 % of the first two models' prefill; the third
spends 40 % in its Q8_0 GEMMs and about half in the GEMMs of single experts
(it does not fit the device-local heap whole, so the host routes its chunks).
`GEIST_VK_NO_COOPMAT=1` takes the same paths on a card with tensor cores: an
RTX 2080 Ti then prefills OLMoE-1B-7B at about 2480 instead of 1540 tok/s.

**Memory.** Weight matrices are read from the GGUF mapping and uploaded once.
Weights go to VRAM until one would leave less than a reserve for the KV cache
and scratch (1/16 of the device, `GEIST_VK_WEIGHT_RESERVE` in bytes with a K/M/G
suffix overrides it, also counting what other processes hold); the rest go to
host memory and the shaders read them over the bus (#466), with a one-line note
on stderr. The 27B Q4_0 (15 GiB) then runs on an 11 GiB RTX 2080 Ti with ~5 GiB
spilled: pp512 18.7 t/s, tg 2.2 t/s, slower than cpu_x86 on the 9950X (32.6 /
4.8), so the spill is for hosts whose CPU is the weaker side. From 32 rows
on (prefill), a spilled weight is copied into one of two VRAM slots by DMA
before its GEMM instead of being read over the bus by the shaders (#78):
Qwen3-14B Q8_0 with 4.7 GB spilled prefills at 550 instead of 177 tok/s
(chunk 512; cpu_x86: 57). Where the GPU has a transfer-only queue family
(its copy engines; the RTX 2080 Ti has one), the copies run there, one
weight ahead of the GEMM that needs them, and overlap the compute: 654-660
instead of 551-553 tok/s, peak VRAM unchanged (#78). Decode still reads the
spilled weights over the bus. The KV cache and
the x ring do not spill: a session that does not fit fails with an
out-of-memory error naming the allocation, the memory in use and the limit.

**Integrated Radeon (RADV).** An integrated GPU has no memory of its own, but
the firmware sets a part of system memory aside for it (the VRAM carve-out,
2 GiB on the Ryzen 9950X), and RADV places its device-local memory types
there first and in ordinary system memory after. The kernel driver keeps each
process's GPU page tables in the carve-out as well, 4 KiB for every 2 MiB
mapped, and does not move the process's own buffers out to make room for
them. A model is thousands of buffers here (one per weight), so the carve-out
filled up to its last holes, the page tables took those, and the next mapping
failed: Qwen3.6-35B-A3B stopped loading after 6-8 GB with `radv/amdgpu: Not
enough memory for command submission`, or hung in the kernel until a reboot
(#249). On RADV with an integrated GPU the backend therefore reads the
carve-out's size and use from the kernel driver (`mem_info_vram_total` and
`mem_info_vram_used` of the device, found through
`VK_EXT_physical_device_drm`) and fills it only up to a reserve of an eighth,
at least 128 MiB, which the page tables always find room in (they need
64 MiB for 32 GiB mapped). The first allocations go there (the x ring and
the dense weights, which every token reads: decode is 3-4 % faster than
with them outside); everything past the budget is allocated from a memory
type outside the device-local heap, which is the same system memory but
never in the carve-out. Where the counters cannot be read, nothing goes into
the carve-out. The limit, the weight reserve and the scratch placement above
still count against the device-local heap as RADV reports it (two thirds of
what the GPU may use). `GEIST_VK_CARVEOUT=<bytes>` (K/M/G suffix) sets the
budget: `0` keeps everything out, a value above the carve-out is the old
placement. Other drivers and discrete Radeons are not affected.

**Scratch placement.** A session's activation scratch is one host-visible
pool. It goes into the BAR window (device-local and mappable) while that has
room — 256 MB without resizable BAR — and past it into system memory, where
every GPU op on it crosses the bus (prefill drops 3×; e.g. `GEIST_M_MAX` ≥ 128
on a 27B). By default every slot the host never maps goes into plain
device-local VRAM instead; only `h_a`, `h_b` and the logits rows stay
host-visible (`GEIST_VK_SCRATCH_DEVICE=0` turns this off). The arch does this
only for sessions with no host loop over those slots (dense FP32/F16 KV, PLE
only with the on-device row lookup, the attention output gate only with the
backend's `attn_qgate_split` and `sigmoid_mul`, no MTP, SubLN/projection
norms or AWQ scales; a `prism.hadamard` rotation and DeltaNet mixers are
fine, the latter's host fallback maps only buffers of its own); the others
keep the host-visible pool, and their default chunk shrinks until it fits
the BAR window. A session with the device-local pool grows its default chunk
to 512 when half the free VRAM covers the bigger pool.
Under it, a CPU fallback that would read a device-local slot fails with
`GEIST_E_BACKEND` instead, so a weight dtype without a Vulkan kernel fails its
first prefill.

**Errors.** A failed submit (device lost, out of memory) is reported at the
next host access: `buffer_map` returns nullptr with `GEIST_E_BACKEND`, and
argmax, downloads and host views return `GEIST_E_BACKEND`. Sizes or offsets
beyond the shaders' 32-bit indices return `GEIST_E_INVALID_ARG`, and a weight
whose `n_in` would not fit the 192 MB activation ring at the 512-row batch
limit fails the load.

| Variable | Effect |
| :-- | :-- |
| `GEIST_VK_DEVICE=<index>` | pick a device (default: first discrete GPU, else device 0) |
| `GEIST_VK_VRAM_BUDGET` | lower the device memory limit (bytes, K/M/G suffix) to reproduce a smaller card |
| `GEIST_VK_PIPELINE_CACHE` | compiled-pipeline cache file (default `$XDG_CACHE_HOME/geist` or `~/.cache/geist`, one file per driver build); `0` turns it off. The NVIDIA driver's own cache is per executable, so without it every new binary spends ~2 s compiling pipelines |
| `GEIST_M_MAX` | prefill chunk rows (Vulkan default 128) |
| `GEIST_MOE_PROFILE=<file>` | the order a mixture-of-experts model's experts get a GPU copy in: the USAGE lines of `tools/moe_usage` ("profile" set), e.g. `benchmark/results/raw/2026-10-15_moe_expert_usage_vulkan_run1225.txt` for Qwen3-30B-A3B; without it the counts of earlier runs from the profile cache (below), else the same share of every layer ([Offload](OFFLOAD.md#mixture-of-experts)) |
| `GEIST_MOE_PROFILE_CACHE=1\|<dir>\|0` | on by default since #621 (#165): a mixture-of-experts model's run-time expert profile. The router's selections are counted while sessions run, added to the cache file's when the model is unloaded, and the next load places its GPU copies by them (`GEIST_MOE_PROFILE` still wins). Unset, empty or `1` = `$XDG_CACHE_HOME/geist/moe-profile` or `~/.cache/geist/moe-profile`; one file per model (`<key>.txt`, the USAGE format; `src/archs/transformer/moe_profile.h`); `0`: off. Unset or empty with `CI` set (CI runners): off, so jobs and A/B pairs do not depend on earlier runs. RTX 2080 Ti, Vulkan, profile counted on another text (#621): Qwen3.6-35B-A3B prefill 621 → 485 ms, decode 70 → 88 tok/s; Qwen4-35B-A3B decode 44 → 55 tok/s, prefill faster too. A foreign or corrupt file is ignored with one line on stderr |
| `GEIST_MOE_HOT=<n>` | exactly n experts with a GPU copy, past the memory budget (tests, measurements; 0 = none) |
| `GEIST_MOE_STAGE=0` | a mixture of experts on a discrete GPU keeps every cold expert of a prefill step on the CPU instead of copying those with many rows to the GPU (#239, default on; [Offload](OFFLOAD.md#mixture-of-experts)) |
| `GEIST_MOE_STAGE_M_MIN=<rows>` | the rows from which a prefill step copies a cold expert to the GPU, instead of the threshold measured at load (`GEIST_VERBOSE` prints it); `0` = off |
| `GEIST_MOE_STAGE_MAX=<n>` | the most cold experts a prefill step copies (default 16, at most 64); their slots come out of the planner's VRAM headroom, past 256 MiB out of the hot experts |
| `GEIST_MOE_STAGE_HOST=<MiB>` | host memory for the cold experts' copies on the GPU backend, which the staging copies from (default: 4 GiB, or a quarter of the host's memory if less; the profile's hottest cold experts first, the rest stay CPU-only) |
| `GEIST_MOE_DEVICE=0` | a mixture of experts whose every expert is on the GPU keeps routing its decode steps on the host instead of on the device (#201: `fused->moe_route`, `linear_t_ids`, `moe_weighted_sum`; Metal, Vulkan since #499) |
| `GEIST_MOE_DEVICE_PREFILL=0` | such a model routes its prefill chunks on the host and runs each expert's rows as GEMMs of their own, instead of on the device (#482: the decode route over the chunk's rows, `linear_t_ids` as grouped GEMMs from 9 rows -- since #486 `moe_ffn_ids`: one bucketing, gate and up with the GLU as one GEMM; Metal, default on; Vulkan since #499: one bucketing per layer, a grouped GEMM per projection, without cooperative matrices since #249) |
| `GEIST_MOE_GPU_ROUTE=0` | a mixture of experts split between a discrete GPU and the CPU keeps routing its decode steps on the host instead of on the GPU (#162: the GPU ranks the router's experts as the host does, `fused->moe_route`, and starts the hot ones by id, `linear_t_sel`, while the host waits for the router alone, `submit_mark` / `map_marked`, and runs the cold ones; Vulkan; #499: GPT-OSS's router bias and softmax over the selected, and its experts' biases, too) |
| `GEIST_VK_STREAM_ASYNC=0` | copy streamed weights in the compute batch instead of on the GPU's transfer-only queue (default: on where the device has one), see Memory |
| `GEIST_VK_STREAM_M_MIN` | rows from which `linear_t` copies a weight that lives in host memory into a VRAM slot before the GEMM (default 32; `0` reads it over the bus as before), see Memory |
| `GEIST_VK_NO_COOPMAT=1` | run as a device without `VK_KHR_cooperative_matrix`: no tensor-core GEMM or attention pipelines, the paths RDNA2 and older GPUs take (#249; for measuring and testing them on a card that has them) |
| `GEIST_VK_PQ2_F32_ACC=1` | f32 instead of f16 accumulation in the PQ2_0 tensor-core GEMM (default folds into f32 every 64 k) |
| `GEIST_VK_CARVEOUT=<bytes>` | RADV on an integrated GPU: how much the backend allocates from the device-local memory types, which fill the VRAM carve-out (default: what is free there less a reserve for the kernel's page tables, #249; `0` nothing, K/M/G suffix), see Memory |
| `GEIST_VK_SCRATCH_DEVICE=0` | keep the scratch pool host-visible (default: device-local where the arch allows it), see above |
| `GEIST_VK_VERBOSE=1` | print scratch placement and, at destroy, counters for work that left the GPU (declined fused ops, host loops, host copies, host-path weights) |
| `GEIST_VK_STRICT=1` | turn each of those host fallbacks into an error naming the site; a host-path weight is refused at load |
| `GEIST_VK_DECKNET_ONLY=1` | a Vulkan backend for decknet streams alone (#533, `DECKNET=1`, [decknet](DECKNET.md#vulkan-and-the-raspberry-pi-5)): the subgroup requirement is not checked and no model pipeline is built, so it comes up on a device the model shaders do not compile on (Mesa V3DV on the Raspberry Pi 5, #92); every weight is refused, so no model loads on it |
| `GEIST_VK_DECKNET_MEMORY=host\|device` | where a decknet stream's buffers on Vulkan live (#533, `DECKNET=1`, [decknet](DECKNET.md#vulkan-on-a-desktop-gpu)): `host` is mapped host memory the device works on in place, `device` is device-local memory with staging buffers for the frame and for what the CPU reads. Unset: `host` on an integrated GPU or a software device, `device` on a discrete one |
| `GEIST_KV_INT8=0 GEIST_KV_F16=0` | FP32 KV cache, for comparing against `cpu_scalar` (CPU defaults to INT8, Vulkan to F16) |

## CUDA (NVIDIA GPU, dense decode)

Status: dense models decode on the GPU (#625 phase 2). Every required
primitive plus `scale_f32` and `add_bias` runs there; `resolve_weight`
copies F32, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K and Q6_K matrices to VRAM and
`fused->linear_t` runs them in place (one warp per output row, dequantized
as read, f32 accumulation); `argmax_f32` picks the greedy token on the
device. Any other weight dtype refuses the load, naming the tensor. Not
yet: fused FFN / attention ops, F16 KV (the KV cache is FP32), the MoE
expert split, streams. Token embedding rows are gathered on the host.

```sh
make TARGET=linux BACKENDS="cuda cpu_x86 cpu_scalar" bin
bin/linux/release/tests/test_backend_cuda_unit   # SKIPs (77) without a device
GEIST_BENCH_BACKEND=cuda bin/linux/release/tests/bench_perf_sweep --gguf model.gguf
```

- **Build:** no CUDA toolkit. `libcuda` is `dlopen`ed at create and the few
  driver API declarations the backend calls live in
  `src/backends/cuda/cu_internal.h`, so the backend compiles on every
  target; without the NVIDIA driver `geist_backend_create("cuda")` returns
  `GEIST_E_UNSUPPORTED`.
- **Kernels:** CUDA C in `src/backends/cuda/kernels/*.cu`, compiled to PTX
  (`compute_75`) by the pinned nvcc and committed as `*_ptx.h`;
  `make cuda-kernels` regenerates them (`NVCC_VERSION` in
  `mk/backend-cuda.mk`). The driver JIT-compiles the PTX for the card when
  the module loads, so the headers run on Turing (RTX 20xx) and every later
  GPU. A `*_ptx.h` that still holds its empty placeholder makes create
  fail with "run `make cuda-kernels`".
- **Runtime:** the NVIDIA driver only (`libcuda.so.1`).
- **Buffers:** host-visible by default (pinned host memory mapped into the
  device, so `buffer_map` works), VRAM for `GEIST_MEMORY_DEVICE` and
  KV-cache buffers, as on Vulkan. The scratch pool is VRAM where the arch
  allows it (#488); `GEIST_CUDA_SCRATCH_DEVICE=0` keeps it host-visible.
  An aliased buffer inside a pinned allocation (scratch slots, weight
  arena tensors) gets its device address; one in the GGUF mapping is
  host-only. Each kernel launch waits for the GPU before it returns;
  streams and CUDA graphs are phase 3.

## Resident memory per backend

What stays in RAM once a model is loaded: the weights in one or more layouts,
plus what each session allocates. Measure with the process's RSS; on Metal,
`geist_backend_resources_snapshot` reports the GPU side (do not add the two).

**How the weights are held.** `geist_model_load(path)` maps the GGUF read-only
and demand-pages it. `geist_model_load_from_memory` aliases the caller's bytes
the same way, never copying or freeing them; those pages are the caller's and
count once whatever the backend does. On top of that:

| Backend | Weights | Extra copies at load | Knobs |
| :-- | :-- | :-- | :-- |
| `cpu_scalar` | read in place from the mapping | none | — |
| `cpu_x86` | in place, except the layouts on the right | **Q4_K** → Q4_Kx8 (+1× Q4_K bytes) only where the AVX-512 prefill panels run; **Q6_K** → W8A8 (≈ +1.8× Q6_K bytes) only with AVX-512 VNNI; **I2_S** x4 + t5 blobs (≈ +0.45 B/weight) with VNNI; a tied F16 `lm_head` → int8 rows (≈ +1 B/weight); F32 matrices → W8A8 (+1.5 or +3 B/weight) | `GEIST_Q4K_RAW=1`, `GEIST_Q6K_RAW=1`, `GEIST_I2S_T5=0`, `GEIST_Q8_LMHEAD=0` keep the source layout (slower prefill) |
| `cpu_neon` | in place, except the layouts on the right | Q4_0 and PQ2_0 x8 GEMV panels (≈ +1×, any SDOT core); on Apple also Q4_K predecode (≈ +2×), Q6_K x8 for the vocabulary head and Q6_K ntile4 for FFN-down | `GEIST_Q4_0_X8_GEMV=0`, `GEIST_PQ2_0_X8_GEMV=0`, `GEIST_Q4K_PREDECODE=0`, `GEIST_Q6K_X8_GEMV=0`, `GEIST_Q6K_NTILE_PREFILL=0` |
| `metal` | wrapped in place (`newBufferWithBytesNoCopy`) when the range is file-backed or read-only | a **writable** `load_from_memory` buffer is copied into a Metal buffer (2×); `mprotect` it read-only to avoid that. Lookup-only tables (PLE, untied `token_embd`) stay on the host | `GEIST_METAL_KEEP_ALIVE_S` |
| `vulkan` | uploaded once to device memory | small tensors (< 1 MiB) are also copied into a host arena; the mapping pages behind uploaded matrices are released after upload (Linux, `load(path)` only); Llama `attn_q`/`attn_k` keep a host copy for the row permutation | `GEIST_WEIGHT_MMAP`, `GEIST_VK_VRAM_BUDGET` |

The repacked CPU layouts replace the source in the hot path, but the source
pages were read once while repacking. With `load(path)` they are clean file
pages the kernel can evict under pressure, so RSS shows them until it does;
with `load_from_memory` they belong to the caller and stay. All backends also
widen non-F32 norm gammas and small F16/BF16 matrices to F32, and Gemma's
`per_layer_model_proj` is dequantized to F32 (≈ 52 MB).

`GEIST_WEIGHT_MMAP=0` copies every tensor into one backend arena and closes
the mapping instead (the Vulkan default); on the CPU that is a full heap copy.

**Per session.** Each session holds its KV cache, sized from its own
`max_seq_len` (S) and allocated in full at create: per attention layer with
E = S × n_kv_heads × head_dim it is 8·E bytes in FP32, 4·E in F16, about
2·E in INT8 (plus 8·S·n_kv_heads of scales), about 1.5·E in INT4 and about E/2 in
KIVI. Shared-KV and DeltaNet layers hold none. The CPU backends default to
INT8 (FP32 on Apple), Metal and Vulkan to F16. The model's default session is
sized from the model cap (`geist_model_load_with_opts`, 4096 without options).
The scratch pool grows with the prefill chunk (`GEIST_M_MAX`; 64 on the CPU,
256 on Metal, 128 on Vulkan) and the vocabulary.

## GPU numbers at a glance

| model | platform | metric | **geistlib** | baseline |
| :-- | :-- | :-- | --: | --: |
| Qwen3.8-27B (Q4_0) | **M1 Max GPU** *(Metal)* | prefill t/s (pp512) | **104.4** | 93.1 *(llama.cpp Metal)* |
| Qwen3.8-27B (Q4_0) | **M1 Max GPU** *(Metal)* | **decode t/s (tg64)** | **11.6** | 8.2 *(llama.cpp Metal)* |
| Gemma 4 E2B-it (Q4_K_M) | **M1 Max GPU** *(Metal)* | prefill t/s (pp512) | 992 | 1540 *(llama.cpp Metal)* |
| Gemma 4 E2B-it (Q4_K_M) | **M1 Max GPU** *(Metal)* | decode t/s (tg64) | 79.3 | 92.8 *(llama.cpp Metal)* |
| Gemma 4 E2B-it (Q4_K_M) | **RTX 2080 Ti** *(Vulkan)* | prefill t/s (pp512) | 1150 | 4639 *(llama.cpp Vulkan)* |
| Gemma 4 E2B-it (Q4_K_M) | **RTX 2080 Ti** *(Vulkan)* | decode t/s (tg128) | 132.3 | 154 *(llama.cpp Vulkan)* |

Sub-parity rows shown too — nothing cherry-picked. CPU numbers and the frozen
methodology: [`../benchmark/README.md`](../benchmark/README.md).
