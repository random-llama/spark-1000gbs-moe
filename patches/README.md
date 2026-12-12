# BeastLlama v2 (Phase 17.1) Clean-Room Source Patches (`TensorFold` `dsv41`)

- **License:** Apache-2.0 (matching upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) / [`bertholomus/TensorFold`](https://github.com/bertholomus/TensorFold))
- **Handoff Guide:** See [`HANDOFF.md`](HANDOFF.md) for exact base commits, `sm_121a` `nvcc` flags, opt-in `TF_DS_*` defaults, audit fixes, `ashhart/TensorFold` `main` directory mapping, and companion PRs `#54`, `#55`, `#56`.

## Available Verified Patches (`0` errors, `0` `.rej` hunks, `0` whitespace warnings)

| Patch | Base Repo (`bertholomus/TensorFold`) | Base Commit SHA | Scope |
| :--- | :--- | :--- | :--- |
| [`beastllama_v2_phase17_1_tensorfold_dsv41.patch`](beastllama_v2_phase17_1_tensorfold_dsv41.patch) | `TP2 v0.7.5` | `e100ee8b1d806a9f516d7a01cbcbf06ae98d77e1` | 26 files (`+7,474 / -328`) |
| [`beastllama_dsv41_bertholomus_tp2_head.patch`](beastllama_dsv41_bertholomus_tp2_head.patch) | `deepseek-v41-zig-tp2` HEAD | `ea64a870d6e89c8b5876d08857e2dcc80c19ca02` | 26 files (`+7,474 / -328`) |

> **Upstream-Safe Defaults:** All speculative pruning, dual-plane shadowing, probe masking, and FP16 wire flags default to `0` (`OFF`) when `TF_DS_*` / `TF_RDMA_F16` env vars are unset. Out of the box, the patched engine executes 100% exact unpruned Top-6 target verification.

## Quick Apply (3 Commands)

```bash
git clone https://github.com/bertholomus/TensorFold.git && cd TensorFold
git checkout ea64a870d6e89c8b5876d08857e2dcc80c19ca02
git apply --check --whitespace=error /path/to/patches/beastllama_dsv41_bertholomus_tp2_head.patch && git apply /path/to/patches/beastllama_dsv41_bertholomus_tp2_head.patch
```

For `TP2 v0.7.5`, check out `e100ee8b1d806a9f516d7a01cbcbf06ae98d77e1` and apply `patches/beastllama_v2_phase17_1_tensorfold_dsv41.patch`.

## Modified Files (26 Total)

### CUDA Kernels (`zig/kernels/cuda/`)
- `dsv41_ops.cu`: Refill-hardened `tf_ds_local_topk64_kernel` (`0/512` collision errors, `39` regs, `0 B` spills), multi-anchor-safe row-local Free-Ride Coalesced Top-K (`dsv41_p13_igdrem_bitplane_kernel` + guarded `dsv41_p13_igdrem_bitplane_fast6_kernel` at `1,600 B` SMEM / `0 B` spills), HotBP Dual-Plane routing, Zero-Sync IG-DREM L15 (`rank <= 64` guard), Attn3b `TFDSRK01` / `int16`, HeadK4 draft head, and FP8 prefill helpers.
- `dsv41/rdma_gather.cu`: Fast single-rail RoCE gather hooks and optional FP16 wire path (defaulted OFF for exact FP32 parity).

### Zig Engine (`zig/src/families/dsv41/` & `zig/src/core/lanes/`)
- `lanes.zig`, `round.zig`, `draft.zig`, `weights.zig`, `engram_aio.zig`, `ops.zig`, `rdma.zig`, `model.zig`, `cublas.zig`, `prompt.zig`, `sampling.zig`, `tri_markov.zig`, `markov_tokens.zig`, `tri_attn.zig`, `engram.zig`, `rdma_seq.zig`, `windows.zig`, `exl3_experts.zig`, `exl3_prefill.zig`, `config.zig`, `accept.zig`, `engine.zig`, `plan_lanes.zig`, `native.zig`.

For standalone model-agnostic CUDA reference headers and `compute-sanitizer` smoke tests decoupled from any TensorFold version, see [`../kernels/`](../kernels/) and [`../docs/PORTING_GUIDE.md`](../docs/PORTING_GUIDE.md).
