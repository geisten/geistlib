### Added
- **Dense models decode on the CUDA backend (#625 phase 2).** Every
  required primitive plus `scale_f32` and `add_bias` runs on the GPU;
  `resolve_weight` copies F32, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K and Q6_K
  matrices to VRAM, `fused->linear_t` runs them there and `argmax_f32`
  picks the greedy token on the device. Other weight dtypes refuse the
  load. The KV cache (FP32) and, by default, the scratch pool live in VRAM
  (`GEIST_CUDA_SCRATCH_DEVICE=0` keeps the pool host-visible). Create fails
  by name when a kernel header still holds its empty placeholder (`make
  cuda-kernels`). `tests/test_backend_cuda_unit.c` checks each primitive
  against `cpu_scalar` and `linear` per dtype against the dequantization.
