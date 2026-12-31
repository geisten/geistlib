# Ternary-Bonsai-3-35B-A3B (Qwen4-35B-A3B) against llama.cpp

Controlled comparison on 2026-12-30, Apple M1 Max (64 GB), macOS 27.2.1.
Both engines read the same GGUF
(`Ternary-Bonsai-3-35B-A3B-PTQ1_0-Q8_0.gguf`, sha256 `79144eea…733322`,
arch `qwen4exp`, `PTQ1_0` experts under `prism.hadamard`) and the exact same
token IDs. No chat template, no sampling.

- geistlib: `feat/ptq1_0-qwen4-bonsai` (`717b8a11`), `cpu_neon`, for the
  comparison with llama.cpp; `feat/qwen4exp-metal` for Metal and the speed
  table (its `cpu_neon` logits are bit-identical to `717b8a11`'s).
- llama.cpp: upstream `2bbde6cd1` (2026-12-29), a CPU-only build
  (`-DGGML_METAL=OFF`, Accelerate BLAS) for the numbers below and the
  default Metal build for the second speed row.

## Logits and greedy decode

Next-token logits after the prompt (`tools/compare_logits.py`), then 64
greedy tokens from the same IDs.

| prompt | tokens | top-1 | top-5 | top-10 | centered cosine | centered RMSE | JS (nats) | greedy, identical of 64 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| [`logit-parity.txt`](../prompts/logit-parity.txt) | 31 | same | 5/5 | 8/10 | 0.985515 | 0.359180 | 0.008307 | 64 |
| [`moe-short.txt`](../prompts/moe-short.txt) | 5 | same | 5/5 | 10/10 | 0.998679 | 0.113856 | 0.000644 | 64 |
| [`moe-code.txt`](../prompts/moe-code.txt) | 186 | same | 5/5 | 10/10 | 0.998182 | 0.126532 | 0.001548 | 64 |

All 192 greedy tokens are the same. Over them the two engines' top logits
differ by 0.14 to 0.24 on average (largest 1.27). For scale: Qwen3.8-27B
Q4_0, a model both engines have run for months, sits at centered cosine
0.978 and 0.016 nats on the first prompt
([QWEN35_LOGIT_PARITY.md](QWEN35_LOGIT_PARITY.md)).

So the three things this file needs — the `PTQ1_0` repack, the rotation of
the routed experts' inputs, the unmerged `qwen4exp` tensors — compute what
llama.cpp computes.

## Metal against the CPU

`qwen4exp` on Metal (`feat/qwen4exp-metal`): the same prompts, geistlib
`metal` against geistlib `cpu_neon`.

| prompt | top-1 | top-5 | top-10 | centered cosine | JS (nats) | greedy, identical of 64 |
|---|---|---:|---:|---:|---:|---:|
| `logit-parity.txt` | same | 3/5 | 9/10 | 0.981545 | 0.017193 | 64 |
| `moe-short.txt` | same | 5/5 | 10/10 | 0.998680 | 0.001385 | 45 |
| `moe-code.txt` | same | 5/5 | 10/10 | 0.997831 | 0.001047 | 64 |

That distance is the model's, not Metal's: `cpu_scalar` against `cpu_neon`,
two CPU backends of the same library, is as far apart (`logit-parity.txt`:
cosine 0.986982, 0.016203 nats, and a different top-1, 16 against 19, two
candidates 0.3 logits apart; `moe-short.txt`: 0.999593), and Metal is closer
to `cpu_scalar` than `cpu_neon` is on the first prompt (0.990865). Top-8 of
256 routing turns a rounding difference into another expert. The greedy run
that parts ways does so at step 45, between two candidates 0.4 logits apart.
On the F32 fixture of `test_moe_folded_unit` Metal and `cpu_scalar` agree to
a relative L2 of 5e-6.

## Prefill on Metal, decode on the CPU

`"auto"` (`feat/prefill-twins`): the model on `cpu_neon`, Metal as its
prefill twins (`GEIST_SPLIT_PREFILL`, [OFFLOAD.md](../../docs/OFFLOAD.md)).
The threshold measured on this host is 122 rows, so of the three prompts
only `moe-code.txt` reaches Metal by itself; the other two run on the CPU
and give `cpu_neon`'s bits. To have them here too they were forced onto
the twins with `GEIST_OFFLOAD_M_MIN=2`. Against geistlib `cpu_neon`:

| prompt | prefill on | top-1 | top-5 | top-10 | centered cosine | JS (nats) | greedy, identical of 64 |
|---|---|---|---:|---:|---:|---:|---:|
| `moe-code.txt` | Metal (by itself) | same | 5/5 | 10/10 | 0.997786 | 0.000791 | 64 |
| `logit-parity.txt` | Metal (forced) | same | 3/5 | 9/10 | 0.981460 | 0.016555 | 64 |
| `moe-short.txt` | Metal (forced) | same | 5/5 | 10/10 | 0.998687 | 0.001446 | 27 |

The same distance from `cpu_neon` as Metal alone has (the table above), and
next to Metal alone the three sit at centered cosine 0.999956 to 0.999971:
the handover of the recurrent state, the token history and the n-gram ring
adds nothing that shows. The decode steps after a twin prefill are the
CPU's, so the greedy run on `moe-short.txt` parts from `cpu_neon`'s at
another step than Metal's does (27, not 45). On the F32 fixtures of
`test_prefill_twins_unit` twins on Metal and the CPU alone agree to a
relative L2 of 2e-6, and twins on a second CPU backend give the CPU's bytes.

## Speed

`bench_perf_sweep --seq-lens 512 --decode-n 64 --repeats 3` against
`llama-bench -p 512 -n 64 -r 3`, 8 threads, one after the other under the
host lock, `feat/qwen4exp-metal`. The host was 76 to 83 % idle between the
runs, so these are not quiet-machine numbers; an earlier table here, taken
with a quarter of the CPU busy, had every CPU row at about half of these and
is withdrawn.

| engine | prefill 512 (t/s) | decode 64 (t/s) |
|---|---:|---:|
| geistlib `auto` (`cpu_neon`, Metal prefill twins) | 252 to 261 | 26.9 to 27.0 |
| geistlib `metal` | 256 (255 to 257) | 12.0 |
| geistlib `cpu_neon` | 159 (141 to 173) | 27.0 |
| llama.cpp Metal (`-ngl 99`) | 117.6 ± 0.5 | 15.1 ± 0.2 |
| llama.cpp CPU (`-ngl 0`) | 80.3 ± 1.1 | 25.3 ± 0.4 |

Prefill: geistlib on Metal is 2.2x llama.cpp on Metal, and geistlib on the
CPU is ahead of it too. Decode: the CPU wins in both engines; geistlib's
`cpu_neon` is 7 % ahead of llama.cpp's CPU build. On Metal geistlib's decode
step is the slowest of the four: the residual's steps, the n-gram stage, the
DeltaNet mix and the experts run on the host, and each waits for the card.

The `auto` row (`feat/prefill-twins`, two runs in one lock with `cpu_neon`
alone at 164 / 27.0 beside them, host 92 % idle) takes the better of the
two for each phase in one session: 2.2x llama.cpp's Metal prefill and 7 %
over llama.cpp's CPU decode. Its first load measures the threshold (about
four seconds); a prompt under 122 tokens prefills on the CPU, which is
faster there (64 tokens: 178 against 146 tok/s).

How the two prefill numbers came about (512 tokens, same host):

| change | `metal` | `cpu_neon` |
|---|---:|---:|
| `qwen4exp` allowed on Metal | 42 | 121 to 129 |
| experts' rows handed to the CPU kernels in pieces of their row limit | 175 | same |
| hyper-connection host loops spread over the threads | 256 to 261 | 159 to 163 |

## Reproduction

```sh
L=/path/to/llama.cpp            # built into $L/build-cpu with -DGGML_METAL=OFF
M=Ternary-Bonsai-3-35B-A3B-PTQ1_0-Q8_0.gguf
for t in logits greedy; do
  cc -std=c11 -O2 -I$L/include -I$L/ggml/include -o dump_llamacpp_$t \
     benchmark/dump_llamacpp_$t.c -L$L/build-cpu/bin -lllama -lggml -lggml-base \
     -Wl,-rpath,$L/build-cpu/bin
done

export GEIST_DUMP_BACKEND=cpu_neon
bin/mac-omp/release/tools/dump_geist_logits $M benchmark/prompts/logit-parity.txt ids.bin geist.bin
./dump_llamacpp_logits $M ids.bin llama.bin   # prints "backend=Metal" whatever the build
python3 tools/compare_logits.py geist.bin llama.bin

bin/mac-omp/release/tools/dump_geist_greedy $M ids.bin 64 > geist.txt
./dump_llamacpp_greedy $M ids.bin 64 > llama.txt
```
