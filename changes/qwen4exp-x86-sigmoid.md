### Fixed
- **Qwen4 (`qwen4exp`) runs on x86 gcc builds.** Qwen4-35B-A3B stopped on
  every prompt with "moe: layer 14 router logits are not finite". Its
  sigmoids were `1 / (1 + expf(-x))`, which divides by infinity below -88.72;
  gcc's `-ffast-math` on x86 vectorizes the division as an estimate and a
  Newton-Raphson step, and that gives NaN there, as in #522. The formula was
  written out in seven places (`qwen4exp`, the DeltaNet's output gate and
  beta, the attention's output gate, the audio tower's GLU, Vulkan's host
  fallback); all now call `sigmoidf` in `src/base/sigmoid.h`, whose exp
  argument is never above 0. `test_qwen4exp_unit` runs a Qwen4 fixture with
  saturated gates: before the fix both CPU backends refused its prefill.
  `test_audio_kernels_unit` checks the GLU the same way.
