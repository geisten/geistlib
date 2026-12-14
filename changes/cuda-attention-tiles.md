### Changed
- **CUDA prefill attention: register tiles (#625).** The tiled attention
  takes 64 query rows a block; each thread scores four rows against two
  keys and accumulates those rows' output from shuffled probabilities, in
  50 KB of dynamic shared memory. Qwen3-14B Q4_K_M, 512 tokens: 1.22 ->
  0.71 ms per layer. pp512 qwen3-0.6b Q8_0 13882 -> 16245 tok/s (RTX 2080
  Ti).
