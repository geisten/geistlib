### Changed
- **CUDA: fused q/k/v and gate/up products, fused SwiGLU (#625).**
  `linear_t_triple` and `linear_t_pair` quantize the shared activations
  once for all two or three int8 products; `silu_mul` runs in one kernel.
  pp512 / tg64 tok/s on an RTX 2080 Ti: Qwen3-14B Q4_K_M 1058/48.2 ->
  1086/49.0, llama-3.2-3b Q4_K_M 4144/161 -> 4282/166, qwen3-0.6b Q8_0
  13355/290 -> 13882/303.
