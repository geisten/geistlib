### Changed
- **CUDA backend: fast linear, unified memory, no wait per launch (#625).**
  Decode multiplies int8 activations by the quantized weights with dp4a;
  prefill runs a tensor-core GEMM (f16 in, f32 accumulate). Host-visible
  buffers are unified memory (`GEIST_CUDA_MANAGED=0`: pinned host memory).
  Launches no longer wait; the CPU waits before it touches memory a kernel
  may use (`GEIST_CUDA_SYNC=1` waits after every launch). Decode attention
  splits the keys over several blocks. RTX 2080 Ti, Qwen3-14B Q4_K_M:
  pp512 46 -> 623 tok/s, tg64 6.0 -> 48.4 tok/s.
