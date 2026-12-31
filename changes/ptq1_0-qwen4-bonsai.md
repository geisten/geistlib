### Added
- **Ternary-Bonsai-3-35B-A3B (Qwen4-35B-A3B, `qwen4exp`) loads and runs on
  the CPU backends.** Three things its GGUF needs:
  - `PTQ1_0` (GGML type 143, 1.75 bpw ternary). No kernel of its own: a
    routed-expert tensor stored as `PTQ1_0` is repacked to `PQ2_0` at load,
    bit-exact (`ptq1_0_to_pq2_0`), and runs on the `PQ2_0` kernels. The
    repacked copy is host memory (34 instead of 28 bytes a block, ~8.6 GB for
    this model) written at every load.
  - `prism.hadamard` over the routed experts alone
    (`blk.N.ffn_{gate,up,down}_exps.weight` of every layer, nothing else).
    The shared MoE block rotates the routed experts' inputs on the host, for
    any family; the router and the shared expert stay in the plain basis.
    Folded experts all stay on the CPU (no GPU expert placement).
  - `qwen4exp` files that keep `attn_qkv` / `attn_gate`, `ssm_beta` /
    `ssm_alpha` and `hc_*_down` / `hc_*_inject` as separate tensors, store
    every tensor with four dimensions (trailing 1s), or bundle an MTP block
    (ignored: no draft head for this family).
  Against llama.cpp on the same token IDs: same top-1 on three prompts,
  192 of 192 greedy tokens identical
  (`benchmark/results/BONSAI3_QWEN4_PARITY.md`).
