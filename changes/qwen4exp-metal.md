### Added
- **`qwen4exp` (Qwen4-35B-A3B, Ternary-Bonsai-3) runs on Metal.** The loader
  refused it there. The residual's steps, the n-gram stage and the sigmoid
  DeltaNet mix run on the host between the Metal kernels, as on the CPU
  backends. Prefill is where it pays: 256 tok/s for 512 tokens on an M1 Max
  against 159 on `cpu_neon`; a decode step waits for the card at every host
  stage and is slower than the CPU's (12.0 against 27.0 tok/s), and a
  session cannot change backend between the two
  (`benchmark/results/BONSAI3_QWEN4_PARITY.md`).

### Performance
- **`qwen4exp` prefill on the CPU backends, +29 %** (Ternary-Bonsai-3-35B-A3B,
  512 tokens, M1 Max, alternating runs: 121 to 129 → 159 to 163 tok/s;
  logits bit-identical). The three
  hyper-connection steps were single-threaded host loops over the chunk; a
  chunk's tokens are now spread over the threads.
- **Mixture-of-experts prefill with the model on a GPU: experts on the CPU
  no longer fall to the reference kernel.** The experts' CPU backend got
  the GPU's chunk in one call, past its kernels' row limit (128), where
  `cpu_neon` and `cpu_x86` compute by the scalar reference. `blk_moe_ffn`
  hands the rows over in pieces of that limit (Ternary-Bonsai-3 on Metal,
  512 tokens: 42 → 175 tok/s by this alone).
