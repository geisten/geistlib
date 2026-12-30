### Added
- **`GEIST_SPLIT_PREFILL`: prefill on a GPU, decode on the CPU, in one
  session.** `geist_session_opts.split_layers = GEIST_SPLIT_PREFILL` keeps
  the model on a CPU load backend and binds a copy of every layer on
  `split_backend`, which runs the prefill chunks of `GEIST_OFFLOAD_M_MIN`
  rows or more. The session's state passes between the two: K/V rows,
  DeltaNet conv and recurrent state, `qwen4exp`'s n-gram conv history. A
  mixture of experts keeps one copy of its experts, on the CPU. On unified
  memory too: Ternary-Bonsai-3-35B-A3B on an M1 Max prefills 512 tokens at
  229 to 233 tok/s (`cpu_neon` alone: 143 to 156) and decodes as fast as
  `cpu_neon` alone (`docs/OFFLOAD.md`).
