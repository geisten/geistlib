# Architecture

geistlib is a C23 inference runtime built around one idea: **decide everything
expensive at load time, so the hot path is branch-light.** This page maps the
codebase and the design rationale referenced from
[`include/geist.h`](../include/geist.h).

## Three layers

```
include/geist*.h         public C ABI (geist.h + geist_util.h for consumers)
  │
src/engine/              orchestration: model load, sessions, tokenizers,
  │                      allocators, backend/arch registries
src/archs/               architectures: how a model's forward pass is wired
  │   transformer/         decoder stack: families/ (one unit per model family),
  │                        forward/ (shared blocks, layer loop), weight_load/
  │   audio_conformer/     Conformer audio tower (mel → encoder → soft tokens)
  │   vision_siglip/       SigLIP vision tower (image/video → soft tokens)
  │   decknet/             decknet image network (two camera images → deck state;
  │                        DECKNET=1 only, docs/DECKNET.md)
src/backends/            compute: the kernels that actually run the ops
      common/              shared compute library (GEMM facade, gemma4 kernels, KIVI)
      cpu_neon/            Apple Silicon + ARM64, OpenMP-parallel
      cpu_scalar/          portable reference (correctness oracle)
      cpu_x86/             x86-64-v3 + runtime AVX-512/VNNI dispatch (default on x86)
      cpu_xtensa/          Xtensa LX7 of the ESP32-S3 (experimental; ports/esp32s3, docs/ESP32S3.md)
      metal/               Apple GPU (experimental, built on Apple Silicon; dlopen'd Metal.framework)
      vulkan/              Linux/NVIDIA GPU (opt-in, experimental; dlopen'd libvulkan)
src/sampling/            token sampling on host logits (greedy, top-k/top-p,
                         repetition and DRY penalties); the transformer's head
                         and the engine's sessions both call it
src/formats/             GGUF quant (de)quantization; ptqtp/ holds only the AWQ scale loader
src/quant/               the quantization contract: block layouts, codec declarations
src/io/                  GGUF reader, safetensors reader
src/base/                freestanding utilities: heap, error, hw_probe
```

An **architecture** knows the shape of the computation (which ops, in which
order, with which tensors). A **backend** knows how to execute an op on a given
dtype/layout. The engine binds the two and drives sessions. Archs and backends
are listed in registries (`src/engine/arch_registry.c`,
`src/engine/backend_registry.c`); backend entries sit behind
`GEIST_BACKEND_*` guards, so the set compiled in is a build-time choice
(`make BACKENDS="..."`) and the one used is a runtime choice
(`geist_backend_create("auto" | "cpu_neon" | ...)`).

### Dependency rules

The layers and what each may use are one table, `tools/layers.json`, shown
here; `make check-layers` (part of `make check-static`) proves the tree
against it with `tools/check_layers.py`:

- every **include edge**, read from the compiler's include tree (`-H`) of each
  library source and each internal header, not from the text: with
  `-Isrc/base` and friends, `#include "heap.h"` names a layer only once the
  compiler has resolved it;
- every **undefined symbol** of every built object (`nm`), against the layer
  that defines it, which catches a call that repeats a prototype instead of
  including a header. A function declared in an interface layer's header
  (`include/`, `src/quant/`) belongs to that layer, wherever it is defined;
- every **internal header compiles on its own**, as `check-headers` does for
  the public ones, except the templates the table lists with their reason;
- the **portability `#if`s** per file outside `src/base/` and the backends
  (each backend is the boundary for its own hardware) may only fall
  (AGENT.md §5).

Known violations are listed in `tools/layers_baseline.txt`, which only
shrinks.

<!-- layers:begin (generated from tools/layers.json by tools/check_layers.py --doc) -->
| layer | files | may use | |
| :-- | :-- | :-- | :-- |
| public | `include/` | nothing | the public C ABI; its functions are defined in engine and base (interface) |
| base | `src/base/` | public | freestanding utilities: heap, errors, hardware probe, threads |
| quant | `src/quant/` | base, public | the quantization contract: block layouts and codec declarations, defined in formats (interface) |
| io | `src/io/` | base, public, quant | GGUF and safetensors readers, file mapping |
| formats | `src/formats/` | base, public, quant, io | per-quant decode of GGUF tensors, the AWQ scale loader |
| sampling | `src/sampling/` | base, public | token sampling on host logits: greedy, top-k/top-p, repetition and DRY penalties |
| backend_common | `src/backends/common/` | base, public, quant | the shared compute library: GEMM facade, gemma4 kernels, KIVI, host buffers |
| cpu_neon | `src/backends/cpu_neon/` | base, public, quant, backend_common | backend: Apple Silicon and ARM64 |
| cpu_scalar | `src/backends/cpu_scalar/` | base, public, quant, backend_common | backend: the portable reference |
| cpu_xtensa | `src/backends/cpu_xtensa/` | base, public, quant, backend_common, cpu_scalar | backend: Xtensa LX7 of the ESP32-S3; cpu_scalar's tables under its own name, plus a PIE kernel for I2_S weights (docs/ESP32S3.md) |
| cpu_x86 | `src/backends/cpu_x86/` | base, public, quant, backend_common, cpu_scalar | backend: x86-64-v3 with AVX-512/VNNI dispatch; falls back to cpu_scalar, the portable reference, for the fused table, the resolver and the kernels it has none of its own for (#441) |
| metal | `src/backends/metal/` | base, public, quant, backend_common | backend: Apple GPU |
| vulkan | `src/backends/vulkan/` | base, public, quant, backend_common | backend: Vulkan GPU |
| cuda | `src/backends/cuda/` | base, public, quant, backend_common | backend: NVIDIA GPU through the CUDA driver API (skeleton) |
| transformer | `src/archs/transformer/` | base, public, quant, io, formats, sampling, backend_common | arch: the decoder stack, families, forward blocks, weight loading |
| audio_conformer | `src/archs/audio_conformer/` | base, public, quant, io, formats, backend_common | arch: the Conformer audio tower |
| vision_siglip | `src/archs/vision_siglip/` | base, public, quant, io, formats, backend_common, third_party | arch: the SigLIP vision tower |
| decknet | `src/archs/decknet/` | base, public, quant, io | arch: the decknet image network, built with DECKNET=1 (#532) |
| engine | `src/engine/` | base, public, quant, io, formats, sampling, backend_common | orchestration: model load, sessions, tokenizers, registries |
| third_party | `third_party/` | nothing | vendored stb image headers |

Composition point `src/engine/arch_registry.c` may also use transformer, audio_conformer, vision_siglip.

Composition point `src/engine/decknet.c` may also use decknet, metal, vulkan.

Composition point `src/engine/backend_registry.c` may also use cpu_neon, cpu_scalar, cpu_x86, cpu_xtensa, metal, vulkan, cuda.
<!-- layers:end -->

In words:

- `src/base/` uses nothing but the public types; everyone may use it.
- `src/quant/` is the quantization contract: block layouts and the codec
  declarations. `src/formats/` implements it; `src/io/` reads its block sizes.
- `src/engine/` uses the layers below the archs. It never reaches into an arch
  or backend implementation, with exactly **three composition points**:
  `arch_registry.c` and `backend_registry.c`, the only files that name
  the concrete archs/backends a model runs on, and `decknet.c`, the entry
  points of the optional decknet arch, which is not a model and has no
  registry entry ([DECKNET.md](DECKNET.md)).
- `src/archs/` never uses a concrete backend (`cpu_*`, `metal`, `vulkan`).
  Ops reach compute through the backend vtbl. The one sanctioned shortcut is
  `src/backends/common/`: the shared compute library (GEMM facade, gemma4
  kernels, KIVI) that is always compiled and may be called directly from archs.
- Backends use `base`, `quant` and `backends/common` and never use an arch.
  The explicit exception for cross-backend use is `cpu_x86` falling back to
  `cpu_scalar`, as listed in the table.
- `src/formats/` and `src/io/` sit beside the backends: `base`, `quant`, and
  for `formats` the GGUF reader's types.

A new backend or arch therefore touches its own directory, one `mk/backend-*.mk`
fragment, and one registry entry — nothing else.

## Model families: units composed of blocks

Inside `src/archs/transformer/`, every model family is one **unit**,
`families/<name>.c`: its GGUF metadata and layer geometry (`populate`,
`populate_layers`), any per-layer tensors of its own (`wire_layer`), and its
layer forward (`attention_block`, `ffn_block`). The unit composes **blocks**
from `forward/blocks.h` — `blk_rmsnorm`, `blk_qkv`, `blk_q_prep`/`blk_k_prep`,
`blk_attend`, `blk_o_proj`, `blk_ffn_swiglu`, `blk_ffn_geglu`, … — in the order
the family defines:

```c
/* families/llama.c, the whole attention stage */
enum geist_status s = blk_rmsnorm(ctx, d, ctx->h_in_buf, &L->attn_norm, x);
if (s == GEIST_OK)
    s = transformer_rotate_rows(st, ctx->seq, d, x);
if (s == GEIST_OK)
    s = blk_qkv(ctx, x);
if (s == GEIST_OK)
    s = blk_rope_qk(ctx, 1.0f / sqrtf((float) ctx->hd));
if (s == GEIST_OK)
    s = blk_attend(ctx, true);
if (s == GEIST_OK)
    s = blk_o_proj(ctx);
if (s == GEIST_OK)
    s = blk_add(ctx, d, ctx->h_in_buf, sess->scratch_o, sess->scratch_h_post_attn);
return s;
```

The split is a separation of concerns, checked in review:

- **A block knows how, never who.** It owns tensor views, backend dispatch,
  plan-bound fusions and host fallbacks. It may read **model features** any
  family can carry — AWQ scales, prism rotation, per-projection input norms,
  the SubLN slot, the attention output gate, the KV mode — but never which
  family is running.
- **A unit knows the order, never the mechanics.** It reads no family flag
  (there are none); what the family cannot run is refused at load, not routed
  to some other code path.
- **Errors:** each step runs only while `s` is `GEIST_OK`, so the first
  failure is what the stage returns and nothing after it touches a buffer.

Where shared code needs to know something about a family outside the layer,
it asks the family's capabilities instead of its name: `rotation` (prism
rotated checkpoints are wired), `prefill_delta` (a larger prefill chunk from a
model size on), `towers` (the audio/vision towers fit; the engine reads it
through the decoder hook `supports_towers`) and `decode_batch` (the batched
decode step is proven on the family's layers).

`forward/layer.c` runs `attention_block` (or the DeltaNet block for a DeltaNet
layer) and `ffn_block`, which also owns the layer tail (Gemma 4's PLE and
layer scale). A unit defines its table with `TRANSFORMER_FAMILY(sym,
populate, populate_layers, attention_block, ffn_block, .optional = ...)`
(`arch_family.h`), so a table without one of the four hooks does not compile
(#345).

**Adding a family:** write `families/<name>.c` (copy the closest unit) and
add its line to `family_list.h`. That list is the only one: the externs, the
registry, the `general.architecture` names, the default selection and
`ALL_FAMILIES` in `mk/common.mk` all come from it, and make stops when a unit
has no line or a line no unit. New mechanics go into a block, not the unit.
Shared code that needs a family's behaviour asks a capability in
`struct transformer_family`, never `== &transformer_family_<x>`: a build
without that family has no such table. `make check-static` proves both
(`scripts/check_wiring.py`: the wiring mistakes in `tests/wiring/` fail to
compile, and every family builds and links alone). **Removing a family** is
the reverse: the file and its line.

**Building only some families:** `make FAMILIES="bitnet llama"` compiles and
registers only those units; any other GGUF is refused at load like an unknown
architecture. `make TOWERS=0` leaves out the Gemma 4 audio/vision encoder
towers. A change of either rebuilds what depends on it. On macOS arm64,
`FAMILIES=bitnet TOWERS=0` shrinks `libgeist.a` from 1.22 to 1.07 MB and the
linked `examples/simple_generate` from 892 to 613 kB, with BitNet logits
byte-identical to the full build. The test suite assumes the full default.

Before #37 one generic attention stage and one FFN stage served every family
through feature flags (`layer_attn.c`, `layer_ffn.c`); they are gone. The
change was byte-identical on every family and backend checked and
speed-neutral on the Pi 5, Ryzen 9950X, RTX 2080 Ti and M1 Max (#37).

## Processing pipeline

End-to-end flow of a request, from loading a model to emitting tokens. Load-time
work (parse, kernel binding) happens once; the decode loop is the per-token hot
path. The dense-fp32 `geist_sgemm` node is where the build-time `GEMM_PROVIDER`
(accelerate / openblas / native) plugs in; quantized weights bypass it entirely
via the kernel bound at load time.

```mermaid
flowchart TD
    A["geist_backend_create<br/>auto | cpu_neon | cpu_x86 | metal | vulkan"]
    subgraph LOAD["Model load — decide everything expensive once"]
        B["geist_model_load(path, backend)<br/>GGUF parse · io/"]
        B --> C["arch_registry_lookup<br/>match general.architecture"]
        C --> D["decoder_ops.state_create<br/>load weights · KV layout"]
        D --> E["resolve_weight per tensor<br/>bind (op,dtype,layout) → kernel ptr<br/>backends/*"]
    end

    A --> B
    E --> F["geist_session_create<br/>KV cache · sampler · scratch"]

    F --> G{"input modality"}
    G -->|text| H["geist_session_set_prompt<br/>tokenize"]
    G -->|audio / image / video| I["geist_session_attach_*<br/>tower: mel/patch → encoder → projector<br/>archs/audio_conformer · vision_siglip"]
    I --> J["soft tokens (embeddings)"]
    H --> K["prefill: append tokens to KV cache"]
    J --> K

    K --> L{{"decode step (loop)"}}
    L --> M["per layer: RMSNorm → attention<br/>RoPE · GQA · KV append · fused QK^T·softmax·V"]
    M --> N["residual → RMSNorm → FFN<br/>gate/up linear · SiLU/GELU · down linear"]
    N --> O{"linear weight dtype"}
    O -->|quantized| P["bound backend linear kernel<br/>CPU SIMD or GPU pipeline"]
    O -->|dense fp32| Q["geist_sgemm<br/>GEMM_PROVIDER: accelerate | openblas | native"]
    P --> R["head → logits"]
    Q --> R
    R --> S["sampler: greedy / top-k / top-p"]
    S --> T["geist_session_token_to_str → emit"]
    T -->|"not EOS and under limit"| L
    T -->|"EOS or limit"| U(["done"])
```

Speculative decode (`geist_session_decode_speculative`) replaces the single
`decode step` with an n-gram draft + one batched `verify_forward`; on a miss it
falls back to the sequential path shown above.

## Above the ABI: what the engine deliberately does not do

The boundary is recorded in [ADR 0002](adr/0002-application-neutral-engine.md).

A tool-use agent, a resident daemon and the constrained decoding that forces a
well-formed call out of a model that cannot emit one are **not** in this
repository. They belong above the ABI, built on top of the public API described
here.

The agent layer is where a whitelist decides whether a model may act; the
engine is where tokens are produced. Keeping the loop above the ABI means
constrained decoding is built from the public peek/prefill primitives instead
of buried in the sampler: `libgeist` stays small, and the code that gates
actions stays auditable in one place.

What the engine owes that consumer is written down and enforced:
[API_CONTRACT.md](API_CONTRACT.md) lists the symbols an out-of-tree agent
runtime links across a release boundary, and `make agent-contract-smoke`
fails here — not in the consumer's build — if a signature moves.

## Zero-dispatch kernel binding

The trade-off is recorded in [ADR 0003](adr/0003-bind-compute-paths-at-load.md).

Generic engines walk a layer-dispatch loop every token, switching on dtype and
op. geist instead resolves, **at model-load time**, a direct function pointer
for each tensor's `(op, dtype, layout)` combination
(`src/backends/*/weight_resolve.c`, `kernel_catalog.c`). The decode loop then
calls bound kernels with no vtable walk or format switch. This matters most on
single-core-heavy edge CPUs where dispatch overhead is a real fraction of the
per-token budget.

Capabilities are settled up front rather than discovered mid-forward. Linear
support is answered inside each backend from the same kernel table the resolver
dispatches on, and fused ops are bound at plan-build time through
`geist_backend_vtbl_fused::supported`.

### Where the oracle stops: ternary

`cpu_scalar` is the numerical reference for backend parity, with tolerances
defined per dtype and operation. CPU quant kernels are generally expected to be
bit-exact where they implement the same arithmetic; GPU paths use documented
floating-point tolerances. **For ternary weights (`I2_S`, `TQ2_0`), scalar is
not the numerical oracle and cannot be.**

The two paths bind different arithmetic. `cpu_scalar` dequantizes a weight row
to fp32 and dots it against fp32 activations — W2A32. `cpu_neon` binds
`cpu_neon_w_i2_s_q8a_*`, int8 activations against native ternary weights —
W2A8. Two schemes, two results, by construction rather than by defect.

The precise one is not the reference one. `cpu_scalar` rounds less, but 8-bit
activations are part of the **BitNet b1.58 definition**, not an approximation
of it: `cpu_neon` computes the scheme the model was trained for, and
`cpu_scalar` computes a different model that happens to be arithmetically
tidier. Treat it as a plumbing check on this path — it proves the weights load,
the shapes line up and the forward pass runs — not as a numerical gold
standard.

Measured on BitNet 2B-4T `i2_s`: greedy output agrees for 36 tokens, then
the 37th lands on a near-tie and the trajectories separate. A divergence
outside the tolerance defined for a non-ternary backend/dtype pair is a real bug
and should be treated as one.

## Tensors: dtype vs layout

A `geist_tensor` separates the **logical** dtype (`F32`, `Q4_K`, `TQ2_0`, …)
from the **physical** layout (`DENSE`, `BLOCK_QUANTIZED`, `TERNARY_BITPLANE`,
…). Block-quantized formats carry a `geist_quant_desc` with bits-per-value as an
exact rational (`158/100` for 1.58-bit), block size, and scale/zero offsets.
This is what lets ternary BitNet be a first-class citizen rather than a bolt-on:
the kernel for a `TERNARY` weight does only adds/subtracts, no multiplies.

## Backend operation surface

There is no generic `enum geist_op` dispatch in the forward loop. The backend
vtable exposes typed operations (`rmsnorm`, `add`, `mul`, activations, RoPE,
embedding lookup and attention), while each resolved weight carries its bound
`linear_m1`/`linear_mN` function pointers. Optional fast paths are identified by
`enum geist_fused_op` and selected while the execution plan is built; every
fusion has a decomposed equivalent except `hadamard_rotate`, whose decomposition
would be a host round-trip per call, so a rotated model refuses to load on a
backend that leaves it null. Qwen35's Gated-DeltaNet mixer has a dedicated
optional backend hook and a portable architecture-layer implementation rather
than placeholder SSM enum values. Attention over the INT8 KV cache is the same
kind of hook (`fused->attention_kv_int8`: AVX2 or, where the ISA dispatch
allows it, AVX-512 VNNI on `cpu_x86`, `vdotq_s32` on `cpu_neon`), and over the
INT4 cache (`fused->attention_kv_int4`, `cpu_neon`); Vulkan has both as compute
shaders (a batch of rows, one row, #613) and, with `fused->kv_append_q8`, quantizes the rows into the
cache on the device as well, so neither cache visits the host: the decomposed
equivalent is the architecture's host loop over the same cache bytes, portable
C, not `attention` on dequantized rows, because the scores are integer dots of
an int8-quantized query. `GEIST_KV_INT8_FUSED=0` keeps the host loops.

## Sessions and the KV cache

A `geist_model` is immutable, shared, read-only weights. A `geist_session` owns
the mutable per-conversation state: KV cache, pending logits, sampler config,
stats. Multiple sessions can share one model. The KV cache supports quantized
modes (`INT8`; `INT4` — K at INT8 and V packed at 4 bits, 3/4 of the INT8
footprint; both with a default-on Hadamard rotation, `GEIST_KV_ROT=0` to opt
out; and `KIVI` 2-bit) and prefix pinning (`geist_session_pin_prefix`) to
amortize a constant system prompt across chat turns. Speculative decode drafts
via an n-gram lookup over history and verifies in one batched forward.

A lossy KV cache has to meet a quality bar against FP32 KV on the same
backend: teacher-forced over the last 256 tokens of
`benchmark/prompts/moe-long.txt`, mean Jensen-Shannon divergence of the
next-token distributions at most 0.01 nats and top-1 agreement at least
85 % (`test_kv_quality_int`, Qwen3-0.6B; #53). Qwen3-0.6B, cpu_neon:

| KV cache | mean JS (nats) | top-1 |
| :-- | --: | --: |
| FP32 on another backend (noise floor) | 0.0004 | 95 % |
| INT8, rotated (default) | 0.0013 | 96 % |
| INT4 (K INT8, V 4-bit), rotated | 0.0054 | 91 % |
| INT8 unrotated (`GEIST_KV_ROT=0`) | 0.016 | 82 % |
| K and V both at 4 bits (INT4 before #53) | 0.31 | 35 % |
| KIVI | 0.10 | 62 % |

That is why K stays at 8 bits in INT4: QK-norm models (Qwen3, Gemma) carry
outlier channels in their K rows that a 4-bit grid cannot hold even rotated,
while V at 4 bits costs next to nothing; and why INT8 rotates by default (the
outliers are in Q too, which the kernels quantize to int8). A family on which
INT4 still misses the bar names the cache an INT4 request gets instead
(`transformer_family.kv_int4_instead`): Gemma 4, where a 4-bit V hurts as
well, gets INT8, and Qwen3-MoE, whose routing amplifies any KV error, its F16. KIVI misses the bar on every model measured (Qwen3, Llama
3.2, SmolLM2) and stays an explicit experiment that nothing picks on its own.

Where the backend asks for it (`caps.kv_q8_block` for INT8 and INT4,
`caps.kv_dense_block` for FP32 and F16; set by `cpu_x86`), a layer's K and V
data are one allocation and V starts further into its page than K: half a row
in the INT8 and INT4 caches, one KV head's slice in the dense ones (no offset
with a single KV head). The rows of one KV head lie a cache row apart, so at
the power-of-two row sizes of most models they map to a fraction of the cache
sets; the offset keeps K and V from competing for the same sets.

The rotation and INT4 modes store K post-RoPE and rotated; this is only
safe because geist never re-bases cached positions (the sliding window masks,
it does not re-RoPE the cache). A future KV context-shift feature would have to
un-rotate/unpack before re-RoPE-ing — see the note atop `forward/kv_store.c`.

## Layer split across two backends

A model can run its first N layers on a second backend
(`geist_session_opts.split_backend` / `split_layers`, EXPERIMENTAL, #49): a
GPU for the layers that fit its memory, the CPU for the rest, the embedding
and the head. The placement is fixed at load, like every other decision
here, so the split adds no scheduling at run time.

A split model is two transformer states of the same GGUF, each with one
backend and a layer range `[layer_lo, layer_hi)`. Each loads, plans and
caches only its own layers; the stage holding `[0, N)` (`split_stage`) has
no embedding or head, and its weight arena is sized for its own tensors. A
session on the model owns a session on the stage (`split_sess`).
`transformer_run_all_layers` runs the stage's layers first and moves the
hidden rows across through host memory, one transfer per step and
direction. Family units and blocks do not know about the split: a layer
runs exactly as it would on a single backend, which is why two CPU
instances give byte-identical output at every split point
(`test_layer_split_int`).

Not covered: operations of one layer on two devices, automatic CPU
fallback per operation, more than two backends. Those need a graph
scheduler and contradict load-time binding. A split refuses models whose
layers share state across the boundary or need a pass over every layer at
load: per-layer embeddings, shared KV, DeltaNet layers, MTP blocks, a
rotated basis, AWQ; and KIVI sessions and snapshots on a split model.

**Offload (#78).** A split model on a discrete GPU also loads its
load-backend layers on the split backend (`transformer_offload.twins`,
weights only, `GEIST_W_HOST`: kept in host memory and streamed). A prefill
chunk of at least `m_min` rows then runs every layer on the GPU, and the
chunk's new K/V rows of those layers are written into the load backend's
caches through each layer's own append; decode and small steps run the
split. The choice is per step, from the chunk size and how far the twins'
cache is current (`twin_valid`), with every path bound at load
(`forward/step.c` `run_offload_chunk`). `GEIST_OFFLOAD_M_MIN` sets
`m_min`, `0` turns it off; unset, it is 64 where the host has memory for the
twins' copy. Measurements and limits: [OFFLOAD.md](OFFLOAD.md).

## Multimodal: soft-token prefixes

Instead of a "Whisper → text → LLM" cascade, the audio/vision towers produce
embedding **soft tokens** that are prefixed directly into the LM's KV cache
(`attach_audio` / `attach_image` / `attach_video`). The LM attends to the
modality embeddings directly, cutting latency and preserving information that a
text bottleneck would discard.

## Where to start reading

- The forward pass: `src/archs/transformer/forward/step.c`; one layer of one
  family: `src/archs/transformer/families/llama.c`; the blocks it composes:
  `src/archs/transformer/forward/blocks.h`.
- Kernel binding: `src/backends/cpu_neon/weight_resolve.c`.
- A representative low-bit kernel: `src/backends/cpu_neon/kernels/q4_K.c`.
- The public headers: `include/geist.h` and `include/geist_util.h`; what their
  stability tags promise across a release boundary:
  [API_CONTRACT.md](API_CONTRACT.md).
- Building self-contained binaries and deploying: [DEPLOY.md](DEPLOY.md).

Per directory, the file to open first:

| Directory | Start here | It owns |
| :-- | :-- | :-- |
| `src/base/` | `heap.h` | arenas/allocators, error codes, hw probe |
| `src/engine/` | `session.c` | load → session → decode loop, tokenizers, registries |
| `src/archs/transformer/` | `forward/step.c` | the per-token forward pass |
| `src/archs/transformer/families/` | `llama.c` | one unit per model family: metadata, geometry, layer order |
| `src/archs/transformer/forward/` | `blocks.h` | the shared blocks a unit composes |
| `src/archs/audio_conformer/` | `audio_encoder.c` | mel → Conformer → soft tokens |
| `src/archs/vision_siglip/` | `vision_encoder.c` | image/video → SigLIP → soft tokens |
| `src/backends/common/` | `geist_gemm.c` | shared GEMM facade + gemma4 kernels |
| `src/backends/cpu_neon/` | `weight_resolve.c` | load-time kernel binding, NEON kernels |
| `src/backends/cpu_x86/` | `backend.c` | AVX-512/VNNI kernels, runtime dispatch |
| `src/backends/cpu_scalar/` | `backend.c` | the portable correctness oracle (except ternary — see below) |
| `src/backends/cpu_xtensa/` | `backend.c` | ESP32-S3: cpu_scalar's tables, plus a PIE kernel for I2_S on int8 activations |
| `src/backends/metal/` | `ops.c` | Apple-GPU path (shaders in `metal_shaders.h`) |
| `src/backends/vulkan/` | `ops.c` | Linux/NVIDIA-GPU path (SPIR-V in `shaders/`) |
| `src/formats/gguf/` | `common.c` | per-quant decode (one file per format) |
| `src/io/` | `gguf_reader.c` | GGUF/safetensors file parsing |
| `tools/` | `eval_geist.c` | the eval REPL and the Python bench/eval harnesses |

---

## Why C?

The runtime chooses C23 for its portable ABI, embedding reach and transparent
mapping to machine code. This trades memory safety for interoperability and
control; strict warnings, checked allocation and sanitizer suites address the
cost. The rationale and alternative are recorded in
[ADR 0001](adr/0001-c23-runtime-and-c-abi.md).
