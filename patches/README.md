# BeastLlama v2 (Phase 17.1) Clean-Room Source Patch (`ashhart/TensorFold` `dsv41`)

- **License:** Apache-2.0 (matching upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold))
- **File:** [`beastllama_v2_phase17_1_tensorfold_dsv41.patch`](beastllama_v2_phase17_1_tensorfold_dsv41.patch) (`26` files, `+7,146 / -467` lines, `0` binary blobs, `0` private IPs/paths)
- **Upstream Base:** `ashhart/TensorFold` `1.0.2` (`zig/src/families/dsv41/` + `zig/kernels/cuda/` + `zig/src/core/lanes/`)

> **Important Version Note:** Upstream `ashhart/TensorFold` `main` has since refactored `zig/src/families/dsv41/` into `zig/src/families/deepseek_v41/`. This unified diff is published for full transparency, exact Phase 17.1 reproducibility against the `1.0.2` `dsv41` tree, and as reference code for gated upstream integration into `ashhart/TensorFold` `main`.

## Modified Files (26 Total)

### CUDA Kernels (`zig/kernels/cuda/`)
- `dsv41_ops.cu` (`+1,929`): Free-Ride Coalesced Top-K (`Coal2..4`), HotBP Dual-Plane grouped GEMM dispatch, Zero-Sync IG-DREM L15 row masking (`pick = -1`), single-pass warp-shuffle `tf_ds_local_topk64_kernel`, Attn3b `TFDSRK01` / `int16` footer support, HeadK4 draft head, and FP8 prefill dispatch.
- `dsv41/rdma_gather.cu` (`+321 / -10`): Fast single-rail RoCE gather hooks and optional FP16 wire path (defaulted OFF for exact FP32 parity).

### Zig Engine (`zig/src/families/dsv41/` & `zig/src/core/lanes/`)
- `lanes.zig` (`+1,053 / -48`), `round.zig` (`+662 / -60`), `draft.zig` (`+630 / -20`), `weights.zig` (`+599 / -15`), `engram_aio.zig` (`+500 / -222`), `ops.zig` (`+370`), `rdma.zig` (`+273 / -29`), `model.zig` (`+207 / -7`), `cublas.zig` (`+126`), `prompt.zig` (`+90 / -6`), `sampling.zig` (`+84`), `tri_markov.zig` (`+82 / -3`), `markov_tokens.zig` (`+65 / -17`), `tri_attn.zig` (`+46 / -12`), `engram.zig` (`+40`), `rdma_seq.zig` (`+33 / -8`), `windows.zig` (`+18 / -4`), `exl3_experts.zig`, `exl3_prefill.zig`, `config.zig`, `accept.zig`, `engine.zig`, `plan_lanes.zig`, `native.zig`.

## Applying on a Matching `1.0.2` `dsv41` Tree

```bash
git apply --check patches/beastllama_v2_phase17_1_tensorfold_dsv41.patch
git apply patches/beastllama_v2_phase17_1_tensorfold_dsv41.patch
```

For standalone CUDA reference headers and smoke tests decoupled from any TensorFold version, see [`../kernels/`](../kernels/) and [`../docs/PORTING_GUIDE.md`](../docs/PORTING_GUIDE.md).
