### Changed
- **Vulkan: the INT8 and INT4 KV caches get a prefill and a decode kernel
  (#613).** #609 gave them one kernel, a workgroup per query row and head.
  A batch of rows now runs 16 to a workgroup (`attention_q8_rt.comp`,
  `attention_f16_rt.comp`'s layout), so a key and a value are read once
  for 16 rows; one row runs as the F16 cache's does, partials over spans
  of the context and `attn_comb` (`attn_part_q8.comp`, a variant of
  `attn_part_f16_body.glsl`). The arithmetic is unchanged: the scores are
  the exact integer dots, summed as floats below 2^24. Gemma 4 E2B Q4_K_M
  on an RTX 2080 Ti, two runs each, INT4 within 1 % of INT8:

  | KV cache | prefill, 512 tokens | decode at 512 | prefill, 1536 | decode at 1536 |
  |---|---|---|---|---|
  | F16 | 37 ms | 6.2 ms/step | 105-138 ms | 6.0 ms/step |
  | INT8, before | 70 ms | 8.2-8.4 ms/step | 271-272 ms | 9.4-9.5 ms/step |
  | INT8 | 59 ms | 6.8 ms/step | 198 ms | 6.8 ms/step |

  The prefill attention of the 1536 tokens takes 67 ms against the F16
  cache's 14.5 ms on its tensor-core kernel, which the quantized caches do
  not have yet. Against the host loop the kernels are within 1.0e-6 of its
  scale on that card; on lavapipe one head of 240 in one case sits a
  quantization step away, the rounding of a division #609 describes.
