### Changed
- **Vulkan: INT8 and INT4 KV prefill attention on tensor cores (#613).**
  The F16 cache's multi-subgroup cooperative-matrix kernel
  (`attention_f16_mw_body.glsl`) gets a `KV_Q8` variant for head_dim 256
  and 512 on devices with 32-lane subgroups: the query rows are quantized
  to int8 as before and staged as f16, which holds them exactly, K goes
  through the subgroup's staging as its int8 values, and the scores are
  the f32 accumulator's sums of integer products times the two scales. The
  softmax weights and the dequantized V rows are rounded to f16, as that
  kernel rounds them for an F16 cache, so a prefill row is within 1.1e-3
  of the host loop's scale where the row-tile kernel is within 1e-6;
  `GEIST_VK_NO_COOPMAT=1` keeps the row-tile kernel. Gemma 4 E2B Q4_K_M
  on an RTX 2080 Ti, two runs each, the first token the same in every row:

  | KV cache | prefill, 512 tokens | prefill, 1536 | prefill attention at 1536 |
  |---|---|---|---|
  | F16 | 36 ms | 105-131 ms | 14.5 ms |
  | INT8 / INT4, row tiles | 59 ms | 198 ms | 67 ms |
  | INT8 / INT4 | 50 ms | 147-150 ms | 16 ms |
