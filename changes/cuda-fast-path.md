### Changed
- **CUDA backend: fast linear, unified memory, no wait per launch (#625).**
  Decode multiplies int8 activations by the quantized weights with dp4a;
  prefill on quantized weights runs an int8 tensor-core MMQ
  (`GEIST_CUDA_MMQ=0`: an f16 tensor-core GEMM, which F32/F16 weights use). Host-visible
  buffers are unified memory (`GEIST_CUDA_MANAGED=0`: pinned host memory).
  Launches no longer wait; the CPU waits before it touches memory a kernel
  may use (`GEIST_CUDA_SYNC=1` waits after every launch). Decode attention
  splits the keys over several blocks; prefill attention tiles 32 query
  rows per block over shared key tiles (`GEIST_CUDA_FA=0`: per row).
  RTX 2080 Ti, Qwen3-14B Q4_K_M:
  pp512 46 -> 1035 tok/s, tg64 6.0 -> 48.4 tok/s.
