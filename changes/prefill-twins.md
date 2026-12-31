### Added
- **`GEIST_SPLIT_PREFILL`: prefill on a GPU, decode on the CPU, in one
  session.** `geist_session_opts.split_layers = GEIST_SPLIT_PREFILL` keeps
  the model on a CPU load backend and binds a copy of every layer on
  `split_backend`, which runs the prefill chunks of `GEIST_OFFLOAD_M_MIN`
  rows or more. The session's state passes between the two: K/V rows,
  DeltaNet conv and recurrent state, `qwen4exp`'s n-gram conv history. A
  mixture of experts keeps one copy of its experts, on the CPU. On unified
  memory too. The threshold is measured at the first load (the row count
  where the GPU's chunk starts to win, plus a tenth) and kept in
  `~/.cache/geist/offload/`; `GEIST_OFFLOAD_M_MIN` overrides it
  (`docs/OFFLOAD.md`).
- **`"auto"` runs `qwen4exp` (Qwen4-35B-A3B, Ternary-Bonsai-3) on the CPU
  with the GPU as its prefill twins.** Ternary-Bonsai-3-35B-A3B on an M1
  Max, 512 + 64 tokens: prefill 252 to 261 tok/s (`cpu_neon` alone 164,
  Metal alone 256), decode 27.0 tok/s (`cpu_neon` 27.0, Metal 12.0); the
  threshold there is 122 rows, below which a prompt runs on the CPU and
  gives its bits.
