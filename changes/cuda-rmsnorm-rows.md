### Changed
- **CUDA rmsnorm: a warp per short row (#625).** Rows of up to 256
  elements (Qwen3's qk-norm) take one warp each instead of a block, and
  the sum of squares adds four f32 squares per double add (FP64 runs at
  1/32 rate on Turing). Qwen3-14B Q4_K_M prefill rmsnorm 32 -> 12 ms per
  512 tokens; pp512 qwen3-0.6b 11640 -> 13355, Qwen3-14B 1035 -> 1058
  tok/s (RTX 2080 Ti).
