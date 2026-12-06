# ESP32-S3

geistlib on the Xtensa LX7 of the ESP32-S3: the `cpu_xtensa` backend and the
ESP-IDF component in `ports/esp32s3/`. Experimental. This page separates what
was run on a board from what was only built.

## What is there

| Piece | Where | State |
|---|---|---|
| Backend `cpu_xtensa` | `src/backends/cpu_xtensa/` | `cpu_scalar`'s tables under its own name, except I2_S and dense F16 weights, `rmsnorm` and attention over an FP32 KV cache. Host test: `tests/test_backend_cpu_xtensa_unit.c` |
| Dense F16, copied once to int8 (W8A8) or FP32 | `linear_f16.c`, `pie_q8.S` | bound; int8 where n_in is a multiple of 32 (the logits move by the two roundings), else FP32, which matches `cpu_scalar` to rounding (order of additions) |
| I2_S (BitNet b1.58) on int8 activations | `linear_i2s.c`, `pie_i2s.S` | bound; reads the weight as stored, no repack. Bit-identical to the W2A8 oracle of `cpu_x86` (`tests/test_cpu_xtensa_i2s_parity_unit.c`) |
| ESP-IDF component | `ports/esp32s3/components/geist/` | builds the library with ESP-IDF 5.5; sources and `-D` flags come from `make print-lib-sources` / `print-lib-defines`; the units `make print-lib-fp-strict-sources` names (decknet, the sampler's penalties) keep `-ffp-contract=off`, the rest uses the FPU's fused multiply-add |
| `<sys/mman.h>` | `ports/esp32s3/components/geist/shim/` | anonymous `mmap` from PSRAM, page-aligned as `safe_free` expects; no file mapping |
| Example | `ports/esp32s3/examples/decknet_check/` | backend and deck check, each with a verdict on the serial port |
| Example | `ports/esp32s3/examples/bitnet_check/` | I2_S kernel, a synthetic BitNet model against host logits, tokens per second |

## Run on a board

ESP32-S3-DevKitC-1 N16R8 (chip revision 0.2, 240 MHz, 8 MB octal PSRAM),
ESP-IDF 5.5.6, one run of each example, 2026-11-27 and 28.

`decknet_check`:

| Check | Result |
|---|---|
| `geist_backend_create("auto")` | `cpu_xtensa` |
| decknet on `tests/data/decknet_synth` (160 x 120, slots PQR) | largest deviation from `expected.txt` over 11 values: 1.19e-07 |
| Time per deck check | 1210.7 ms (float kernels of `cpu_scalar`, one core) |
| Smallest free internal heap | 150624 bytes |

`bitnet_check`, on the synthetic model its CMakeLists.txt generates (BitNet
b1.58, 2 layers, d 256, ffn 768, 311 tokens, 1.7 M parameters, 573 kB;
weights are noise, so this says nothing about language):

| Check | Result |
|---|---|
| PIE I2_S row dot against a trit-by-trit sum, 200 rows of 768 | exact; 1.12 ns per weight from internal RAM |
| PIE int8 row dot of the head against a plain sum, 200 rows of 768 | exact |
| Top logit of 12 greedy steps against a host run of `cpu_xtensa` | largest deviation 5.96e-07: flash, PSRAM, and PSRAM with an FP32 KV cache |
| Decode, model read from mapped flash | 18.6 ms per token, 53.7 tokens/s (120 MHz: 13.9 ms, 72.1) |
| Decode, model copied to PSRAM | 10.7 ms per token, 93.8 tokens/s (120 MHz: 8.6 ms, 116.4) |
| Decode, PSRAM, KV cache in FP32 instead of int8 | 10.1 ms per token, 98.8 tokens/s (120 MHz: 8.0 ms, 124.8) |
| Prefill of 5 tokens | 240.2 ms from flash (first touch), 30.7 ms from PSRAM |
| Load | 220 ms from flash, 221 ms from PSRAM (the head is quantized at load) |

The tree as merged (#617; same board, PSRAM at 80 MHz, one run of each
example, 2026-11-29) passes every check of both examples: 53.8 tokens/s
from flash, 94.7 from PSRAM and 100.9 from PSRAM with the FP32 KV cache;
1210.8 ms per deck check.

Where the time went one step earlier, before the DCache autoload (11.6 ms
per token, the 85.9 tokens/s row below; 24 decode steps, PSRAM, int8 KV):
the backend's own profile (`cpu_xtensa_profile_report`), and what the arch
layer's profile has beyond it.

| Part | ms per token |
|---|---|
| I2_S row dots (393 kB of weights read from PSRAM) | 6.11 |
| head, int8 in internal RAM (80 kB), W8A8 | 0.13 |
| I2_S activation quantization | 0.64 |
| rmsnorm | 0.45 |
| add, mul, relu_squared, rope_apply | 0.50 |
| arch layer: int8 KV cache and its attention, plumbing | 3.8 |

The same row dots take 2.3 ms from internal RAM (timed alone at these
shapes) and 13.7 ms from mapped flash: the ternary arithmetic is no longer
what limits the rate, the memory the weights are read from is. With the KV
cache in FP32 the attention primitive takes 1.9 ms and the arch layer's
remainder falls to 1.4 ms.

How the rate got here, same board, same model, PSRAM, 2026-11-27/28:

| Step | tokens/s |
|---|---|
| I2_S bound, everything else `cpu_scalar` | 8.0 |
| F16 head decoded once to FP32 | 42.2 |
| rmsnorm in float; data cache 64 kB with 64-byte lines; flash in QIO | 65.5 |
| head as int8 in internal RAM (W8A8) | 85.9 |
| DCache autoload, size 3 | 93.8 |
| PSRAM and flash at 120 MHz (`sdkconfig.psram120`, experimental) | 116.4 |

The 65.5 row is three changes in one run; only the rmsnorm share is
separable (the final norm went from 0.26 to 0.04 ms). From flash the same
run went from 23.2 to 43.6 tokens/s.

## Build

    . $IDF_PATH/export.sh
    cd ports/esp32s3/examples/decknet_check
    idf.py set-target esp32s3 && idf.py build flash monitor

A project of its own adds `ports/esp32s3/components` to `EXTRA_COMPONENT_DIRS`,
requires `geist`, and copies the stack sizes from the example's
`sdkconfig.defaults` (next section). On an x86-64 host (elsewhere leave
`cpu_x86` out; the parity test against its W2A8 oracle is then not built):

    make BACKENDS="cpu_xtensa cpu_x86 cpu_scalar" test-unit FILTER=cpu_xtensa

## Stack sizes: the thread-local error slot

`src/base/error.c` keeps a thread-local error slot; the firmware's `.tdata`
is 528 bytes. FreeRTOS on Xtensa places the thread-local block of every task
on that task's own stack. With the ESP-IDF defaults the `ipc0` task (1280
bytes) overflows before `app_main`:

    ***ERROR*** A stack overflow in task ipc0 has been detected.

The example therefore raises the stacks of the system tasks (`ipc`, idle,
both timer tasks, the event task, the pthread default) in
`sdkconfig.defaults`. A smaller thread-local slot on this target would make
that unnecessary; it is not done.

## The ternary kernel

PIE has no byte shuffle and no population count, so a dense four-per-byte
packing cannot be spread into 16 lanes. A striped one can: the kernel
shifts, masks and feeds `ee.vmulas.s8.accx`; the caller subtracts `sum(x)`.

The first kernel was for a repacked layout (64 weights per 16-byte block,
byte j holding the codes of weights j, j+16, j+32 and j+48). Measured on one
ESP32-S3-DevKitC-1 N16R8 at 240 MHz, one run, in a separate bench firmware
(2026-11-27), per weight: 1.4 to 2.1 ns from internal RAM against about
30 ns for the portable loop. A full pass over 4.7 M weights: 24.6 ms from
PSRAM, 79.7 ms from flash; the memory, not the arithmetic, sets that time.
It served no dtype and is not in the tree: I2_S is striped as stored and
runs through the same instructions.

## I2_S: the weight is read as stored

I2_S packs 128 weights into 32 bytes with byte bb holding weights bb, bb+32,
bb+64 and bb+96: the striped order the kernel wants, with 32 lanes instead
of 16. `pie_i2s.S` loads two weight vectors per group and walks the
activations in order, so a BitNet model runs from the mapped file and its
ternary weights take no RAM. Activations are quantized per row to int8 by
the rule of `cpu_x86` and `cpu_neon`; like theirs the result is W2A8 and not
bit-exact to `cpu_scalar` (W2A32).

A weight the kernel cannot take keeps `cpu_scalar`'s kernel: `raw` not
16-byte aligned (a GGUF aligns tensors to 32 bytes, so the file itself must
start on a 16-byte boundary: a mapped partition does, an embedded file need
not). `bitnet_check` would notice: `cpu_scalar`'s logits differ from the
expected ones by 0.013.

TQ2_0 is not bound: its 66-byte blocks are not aligned, so it needs a repack
into RAM, into a striped layout like the ones above.

## F16: decoded once

The LX7 has no half-precision conversion, so `cpu_scalar`'s F16 kernel
converts every weight in software on every call. `linear_f16.c` decodes a
dense F16 weight to FP32 at load and binds a plain FP32 dot product: the
tied head of the model above went from 107.3 to 5.5 ms per token (3.8 ms
with the larger data cache). It costs
four bytes of heap per weight (318 kB here, about 1 MB for a vocabulary of
1024). A weight flagged exact, or one whose copy cannot be allocated, keeps
`cpu_scalar`'s kernel. That is still 47 ns per weight, far above the FPU's
cost: the copy sits in PSRAM, and the read sets the time.

So an F16 weight whose n_in is a multiple of 32 is now quantized at load
instead: per-row symmetric int8 (scale max|w| / 127, cpu_x86's Q8 head),
taken from internal RAM when it fits and from PSRAM otherwise, multiplied
by the PIE (`pie_q8.S`) against the activations in the W2A8 rule. The head
went from 3.78 to 0.13 ms per token (1.6 ns per weight). The logits move:
on the model above the top logit by at most 0.006 over 12 steps, the same
tokens. `GEIST_Q8_LMHEAD=0` keeps the FP32 path. A vocabulary of 1024 at
d 256 is 257 kB of int8, about all the internal heap has (139 kB stayed free
with this model); whether it fits beside a trained model is untested.

## Reading weights faster

Two settings of the port, no change to the library. Measured on one board,
2026-11-28, the model in PSRAM, one run each:

| Setting | I2_S row dots, ms per token | tokens/s |
|---|---|---|
| PSRAM 80 MHz | 6.11 | 85.9 |
| PSRAM 80 MHz, DCache autoload size 3 | 5.13 | 94.0 |
| PSRAM 120 MHz | 4.83 | 102.4 |
| PSRAM 120 MHz, DCache autoload size 3 | 3.71 | 115.8 |

Autoload sizes 0, 1 and 2 gave 89.9, 92.1 and 93.3 tokens/s at 80 MHz. The
autoload is configured through the ROM (`Cache_Config_DCache_Autoload`),
whose header asks applications not to call it; `bitnet_check` does it for
the model's two regions. 120 MHz PSRAM needs the flash at 120 MHz as well,
since both share the MSPI core clock (`sdkconfig.psram120`). The logits are
unchanged by either setting: largest deviation 5.96e-07 in every run.

## Prefill

`linear_mN` of an I2_S weight reads each row once and dots it with up to
eight tokens (bit-identical to `linear_m1` per token; the unit test checks
11 tokens). Measured on the command model of tern_lm (2 layers, d 256, 30
commands, 2026-11-28): prefill per command from PSRAM 83.3 -> 80.3 ms, from
flash 91.7 -> 78.0 ms. Small from PSRAM because one weight here (16 to
48 kB) already fits the 64 kB data cache, so calling `linear_m1` per token
re-read it from the cache, not from PSRAM.

Longer prompts (tern_lm's closed-loop model B, a command plus a sensor line,
33 tokens on average, 30 decisions, PSRAM 80 MHz, 2026-11-29): per decision
272.3 ms, 198 of it prefill. Over the 30, of 8.2 s in the backend: I2_S row
dots 3.8 s, attention 1.6 s, quantizing activations 0.79 s. What was tried:

| Change | Result |
|---|---|
| Quantization: four max chains, rounding without a branch (bit-identical) | 111 -> 80 ns per value; 0.79 -> 0.64 s |
| Chunks of 16 or 32 tokens instead of 8 | row dots 3.83 -> 3.79 / 3.78 s: bound by the kernel, kept 8 |
| Unpacking a row to int8 once per chunk, then the int8 PIE dot | 4.4x slower (3.8 -> 16.6 s): scalar unpacking costs more than the PIE kernel's in-register one; dropped |
| Attention: own FP32 kernel, four keys at a time, heads outermost (bit-identical to the reference on the chip) | 1.62 -> 1.45 s |

The I2_S kernel spends 17 of its 27 instructions per 128 weights on
unpacking, about 4 weights a cycle. Attention costs 5.0 us a score with the
data in internal RAM and 6.0 us in PSRAM; of that, expf takes 1.4 us and the
double exp sum 0.4 us. Both would need a different arithmetic to go further.
Together 272.3 -> 261.1 ms per decision.

## KV cache

`cpu_xtensa` asks for an FP32 KV cache by default (`preferred_kv_mode`);
`GEIST_KV_INT8=1` or `kv_mode = GEIST_KV_INT8` takes the int8 one. Measured
on one board (2026-11-28, PSRAM 80 MHz, tern_lm's command model, 2 layers,
contexts up to about 30, 30 commands):

| KV cache | ms per command | ms per generated token |
|---|---|---|
| FP32 | 113.6 to 113.7 (three runs) | 8.6 |
| int8, the architecture's host loop | 130.4 to 136.6 (three runs) | 9.4 |

Over the 30 commands the int8 cache spent 412 ms appending (quantization,
newlib's lrintf at 286 ns a value, the rotation) and 114 ms rotating Q and
the output, against 45 ms appending for FP32. A backend kernel for the int8
attention (one core, round.s, PIE dots) was built and equalled the host
loop to 6e-7, but gave no measurable gain (137.0 and 130.9 ms against
130.4 and 135.3, two runs each; the pool's thread count made no
difference either) and is not in the tree. Open: long contexts, where
the cache's size, four times int8's, starts to matter.

## Primitives

`rmsnorm` is the backend's own (`elementwise.c`): `cpu_scalar` sums the
squares in double, which this chip does in software, about 1 us per element.
The float sum is not bit-exact to it; on the model above the logits agree
to six digits. It has no unit test of its own yet. Attention over an FP32
KV cache is the backend's own as well (`attention.c`, see "Prefill"; the
unit test compares it with the shared reference). Every other primitive is
`cpu_scalar`'s.

With `GEIST_PROFILE_FORWARD` set when the backend is created, the backend
counts the time in its primitives and linear kernels;
`cpu_xtensa_profile_report(reset)` prints it and, with `reset`, starts the
counters again.

## Memory

The GGUF reader takes a metadata arena as large as the buffer it is given
from `malloc`. `bitnet_check` therefore lets `malloc` use the PSRAM
(`CONFIG_SPIRAM_USE_MALLOC`); with internal RAM only, the load fails with
"malloc meta_key_arena".

## Open

- The examples in the tree run a synthetic model only. The trained models
  measured on the chip ("Prefill", "KV cache") are small ones from outside
  the tree (2 layers, d 256).
- Reading the weights still sets the token rate: the I2_S row dots take
  3.7 ms per token from PSRAM at 120 MHz with autoload, 2.3 from internal
  RAM. A manual preload of the next weight (`Cache_Start_DCache_Preload`
  of 16 kB after each I2_S linear, 2026-11-28) made the row dots 85 %
  slower (it suspends the autoload) and then stopped the chip with "Dcache
  preload parameter configuration error"; it is not in the tree.
- 120 MHz octal PSRAM is experimental in ESP-IDF 5.5 and can fail after a
  temperature drift of about 20 degrees C; it ran on one board at room
  temperature, not under heat or for long.
- The FP32 KV cache is the default on the strength of short contexts (see
  "KV cache"). Long contexts, where its four times the bytes start to
  matter, are unmeasured.
- A llama-architecture file with I2_S weights does not load on any backend:
  the loader's RoPE row permutation rejects the tensor's 4-byte tail.
- Every `cpu_scalar` kernel is float. The chip has a single-precision FPU and
  no vector float.
- One core is used (`OPENMP=0`).
- No CI job has an Xtensa toolchain. CI builds the backend on an x86-64 host
  and runs its two tests ([CI_COVERAGE.md](CI_COVERAGE.md)); the PIE
  kernels, the `mmap` shim and the component are checked only by building
  the examples with ESP-IDF and running them on a board.
