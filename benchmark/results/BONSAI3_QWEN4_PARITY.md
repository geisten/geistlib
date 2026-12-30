# Ternary-Bonsai-3-35B-A3B (Qwen4-35B-A3B) against llama.cpp

Controlled comparison on 2026-12-30, Apple M1 Max (64 GB), macOS 27.2.1.
Both engines read the same GGUF
(`Ternary-Bonsai-3-35B-A3B-PTQ1_0-Q8_0.gguf`, sha256 `79144eea…733322`,
arch `qwen4exp`, `PTQ1_0` experts under `prism.hadamard`) and the exact same
token IDs. No chat template, no sampling.

- geistlib: `feat/ptq1_0-qwen4-bonsai` (`717b8a11`), `cpu_neon`.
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

## Speed (indicative)

`bench_perf_sweep --seq-lens 512 --decode-n 128 --repeats 3` against
`llama-bench -p 512 -n 128 -r 3`, 8 threads, three alternating rounds under
the host lock. The host was not idle (about a quarter of the CPU busy with
other work), so read these as a ranking, not as benchmark numbers; a fourth
round, taken while the host was still settling, is left out.

| engine | prefill 512 (t/s) | decode 128 (t/s) |
|---|---:|---:|
| geistlib `cpu_neon` | 55.3 / 56.2 / 58.5 | 21.5 / 21.6 / 22.4 |
| llama.cpp CPU (`-ngl 0`) | 49.9 / 59.4 / 60.3 | 12.4 / 13.6 / 14.5 |
| llama.cpp Metal (`-ngl 99`) | 102.2 / 105.4 / 105.7 | 9.2 / 9.8 / 10.0 |

Decode: geistlib on the CPU is about 1.6x llama.cpp on the CPU and 2.2x
llama.cpp on Metal. Prefill: llama.cpp on Metal is about 1.9x geistlib;
the two CPU paths are within a few percent. geistlib has no GPU path for
`qwen4exp` on macOS, and its folded experts stay on the CPU everywhere.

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
