### Added
- **`qwen4exp` (Qwen4-35B-A3B, Ternary-Bonsai-3) runs on Metal.** The loader
  refused it there. The residual's steps, the n-gram stage and the sigmoid
  DeltaNet mix run on the host between the Metal kernels, as on the CPU
  backends. Prefill is where it pays: 256 tok/s for 512 tokens on an M1 Max
  against 159 on `cpu_neon`; a decode step waits for the card at every host
  stage and is slower than the CPU's (12.0 against 27.0 tok/s), and a
  session cannot change backend between the two
  (`benchmark/results/BONSAI3_QWEN4_PARITY.md`). The backend `"auto"`
  therefore keeps the model on the CPU as before; name `metal` to run it
  there.
