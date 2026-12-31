### Changed
- **Prefill offload with a dense KV cache copies the CPU steps' K/V rows to
  the GPU copy when the next large chunk runs, not at every step.** The
  mirror at each decode step cost 12 % of the decode speed with the copy on
  Metal (Ternary-Bonsai-3: 21 against 24 tok/s). A quantized cache (INT8,
  INT4, KIVI) mirrors each step as before.
