### Changed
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
