# TensorFold Upstream Handoff Guide (`dsv41` / `deepseek_v41`)

This document gives upstream TensorFold maintainers everything needed to inspect, apply, compile, and selectively port the BeastLlama Phase 17.1 primitives on 2x NVIDIA DGX Spark (`sm_121a`, GB10).

## 1. Exact Base Repository, Commit SHAs, and 3-Line Apply Commands

Both unified patches are verified with `git apply --check --whitespace=error` (`0` errors, `0` `.rej` hunks, `0` whitespace warnings) on brand-new clones of `https://github.com/bertholomus/TensorFold.git`:

| Patch File | Base Repository & Branch | Exact Base Commit SHA | Files / Diff |
| :--- | :--- | :--- | :--- |
| [`beastllama_v2_phase17_1_tensorfold_dsv41.patch`](beastllama_v2_phase17_1_tensorfold_dsv41.patch) | `bertholomus/TensorFold` (`TP2 v0.7.5`) | `e100ee8b1d806a9f516d7a01cbcbf06ae98d77e1` | 26 files (`+7,474 / -328`) |
| [`beastllama_dsv41_bertholomus_tp2_head.patch`](beastllama_dsv41_bertholomus_tp2_head.patch) | `bertholomus/TensorFold` (`deepseek-v41-zig-tp2` HEAD) | `ea64a870d6e89c8b5876d08857e2dcc80c19ca02` | 26 files (`+7,474 / -328`) |

### Apply to `deepseek-v41-zig-tp2` HEAD (`ea64a870`)

```bash
git clone https://github.com/bertholomus/TensorFold.git && cd TensorFold
git checkout ea64a870d6e89c8b5876d08857e2dcc80c19ca02
git apply --check --whitespace=error /path/to/patches/beastllama_dsv41_bertholomus_tp2_head.patch && git apply /path/to/patches/beastllama_dsv41_bertholomus_tp2_head.patch
```

### Apply to `TP2 v0.7.5` (`e100ee8b`)

```bash
git clone https://github.com/bertholomus/TensorFold.git && cd TensorFold
git checkout e100ee8b1d806a9f516d7a01cbcbf06ae98d77e1
git apply --check --whitespace=error /path/to/patches/beastllama_v2_phase17_1_tensorfold_dsv41.patch && git apply /path/to/patches/beastllama_v2_phase17_1_tensorfold_dsv41.patch
```

## 2. `sm_121a` CUDA Build Flags (0 Spills)

Both modified CUDA translation units compile cleanly with CUDA 13.3 (`nvcc`) for GB10 (`sm_121a`) with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` across all kernels:

```bash
nvcc -O3 -arch=sm_121a --fatbin -Xptxas -v zig/kernels/cuda/dsv41_ops.cu -o fatbins/dsv41_ops.fatbin
nvcc -O3 -arch=sm_121a --fatbin -Xptxas -v zig/kernels/cuda/dsv41/rdma_gather.cu -o fatbins/dsv41_rdma.fatbin
```

Full native Zig 0.17.0 build with embedded fatbins:

```bash
zig build -Dnvcc=$(which nvcc) -Doptimize=ReleaseFast fatbins install native
```

## 3. Upstream-Safe Defaults & Opt-In `TF_DS_*` Environment Flags

When all `TF_DS_*` flags are unset, the patched engine runs **100% exact unpruned Top-6 target verification** (`Coal=0`, `HotBP=0`, `IG-DREM=0`, `HeadFast=0`, `FP8 Prefill Shadow=0`, `MTP K2=0`, `RDMA FP32`). Every acceleration primitive is explicitly opt-in:

| Environment Variable | Default | Opt-In Value(s) | Purpose |
| :--- | :--- | :--- | :--- |
| `TF_DS_COAL_MODE` (alias: `TF_DS_COALESCED_TOPK`) | `0` (OFF) | `1..4` (`4` = interior `Coal4`) | Free-Ride Coalesced Top-K (`dsv41_p13_igdrem_bitplane_fast6_kernel` when `top_k==6, R<=32`) |
| `TF_DS_COAL4_LO` / `TF_DS_COAL4_HI` | `4` / `36` | `2` / `36` | Layer band for interior `Coal4` |
| `TF_DS_COAL_ANCHOR_MIN` / `TF_DS_COAL_SPEC_MIN` | `4` / `3` | `4` / `2` (`3` / `1` inside `Coal4`) | Row-local mandatory expert floor for anchor vs speculative rows |
| `TF_DS_HOTBP_MODE` (alias: `TF_DS_HOT_BITPLANE`) | `0` (OFF) | `1..3` | Dual-Plane Hot-64 K=2 shadow routing (protects every `is_anchor` row `r >= 0`) |
| `TF_DS_IGDREM_L15` | `0` (OFF) | `1` | Zero-Sync IG-DREM L15 survival probe (`pick = -1` dead-row masking, `rank <= 64`) |
| `TF_DS_IGDREM_WEIGHTS` | `/hostcal/p12/p12_igdrem_l15_probe.bin` | Path to `P11P1201` pack | Binary probe pack (`665,892` bytes for `D=5120, rank=32`; rejects `rank > 64`) |
| `TF_DS_IGDREM_TAU` / `TF_DS_IGDREM_MIN_R` | pack default / `3` | `0.35` / `4` | Survival threshold and minimum batch row count |
| `TF_DS_TARGET_HEAD_FAST` / `TF_DS_HEAD_MARGIN` | `0` (OFF) / `2.00` | `1` / `0.85` | Margin-bounded fast `lm_head` with exact fallback on tight-margin rows |
| `TF_DS_MTP_K2` | `0` (OFF) | `1` | Load transcoded K=2 MTP routed experts (`experts_k2.*.tr` + `suh`/`svh` alias fallback) |
| `TF_DS_FP8_PREFILL_SHADOW` | `0` (OFF) | `1` | Load prefill-only (`M >= 128`) FP8 attention shadow (`p13_fp8_attn_rank{r}.bin`) |
| `TF_DS_MOE_BUDGET` | `0` (OFF) | `> 0` | Legacy Phase 5A anchor-exact MoE unique-expert budget filter |
| `TF_DS_FULL_LOGITS` | `0` (auto) | `1` | Force full-vocab logit gather (auto-enabled on grammar masks, `top_k == 0`, or `top_k > 56`) |
| `TF_RDMA_F16` | `0` (OFF) | `1` | Optional FP16 wire compression (keep `0` for exact FP32 RoCE parity) |

## 4. Post-Release Audit Fixes Included in These Patches

1. **Exact Refill Top-64 Sampler (`tf_ds_local_topk64_kernel`):** Replaces the fixed `LOC=4` lane list with per-lane refill (`kernels/dsv41_local_topk64_refill.cuh`, `39` regs, `0 B` spills, `0/512` failures on structured/tie/PRNG tests at offsets `0` & `64640`, `compute-sanitizer` `memcheck` + `synccheck` `0` errors). Rounds with grammar masks OR stochastic sampling with `top_k == 0` (unrestricted `top_p`) or `top_k > 56` automatically set `round_full_logits = true` (transmitted in the `.verify` wire frame and keyed into `Graphs.Key.full_logits`) and route through full-vocab gather (`draw` / `drawAllowed`).
2. **Race-Free K2 Transcoder & Scale Aliases (`kernels/k2_transcode_eaq216.cu`, `tools/transcode_eaq216.py`, `weights.zig`):** Production entrypoints (`set_rc_table`, `launch_k2_beam32`, `launch_k2_beam64`) use `merge_tie.cuh` (`0` `racecheck` hazards, `0/46,080` tile byte diffs, `-26.0%` beam-64 runtime). `transcode_eaq216.py` emits zero-copy `experts_k2.*.suh`/`svh` alias entries and `weights.zig` falls back to `.ffn.experts.*` scale keys when loading legacy caches.
3. **Multi-Anchor-Safe & Row-Local Routing (`dsv41_ops.cu`, `ops.zig`):**
   - `dsv41_p13_igdrem_bitplane_fast6_kernel` (`36` regs, `0 B` spills, `1,600 B` SMEM) is guarded strictly behind `top_k == 6 && slots >= 6 && r >= 1 && r <= 32 && coal_mode > 0` in `ops.zig`, falling back to `dsv41_p13_igdrem_bitplane_kernel` for `top_k == 3` MTP layers or `coal_mode == 0`.
   - Every anchor row (`(amask >> r) & 1`, not only `r == 0`) is protected from HotBP shadowing and uses strictly row-local keep decisions (verified invariant under neighbor edits and row permutation in `smoke_anchor_invariance.cu`).
4. **IG-DREM L15 Probe Contract (`dsv41_p13_probe_tree_decide_kernel`, `round.zig`, `tools/train_igdrem_l15_probe.py`):** Clamps probe `rank <= 64` in both GPU kernel and Zig `P11P1201` loader (`665,892` bytes exact for `D=5120, rank=32`: 32 B header + 327,680 B `A` + 327,680 B `B` + 9,984 B `fc1_w` + 256 B `fc1_b` + 256 B `fc2_w` + 4 B `fc2_b`).

## 5. Compatibility Mapping to `ashhart/TensorFold` `main`

`ashhart/TensorFold` `main` refactored `dsv41` into modular `deepseek_v41` files. When porting individual primitives onto `ashhart/TensorFold` `main`, use the standalone headers under [`../kernels/`](../kernels/) and this exact file mapping:

| `bertholomus/TensorFold` (`deepseek-v41-zig-tp2`) | `ashhart/TensorFold` (`main`) |
| :--- | :--- |
| `zig/kernels/cuda/dsv41_ops.cu` (router/Coalesced/HotBP/IG-DREM) | `zig/kernels/cuda/deepseek_v41/router_glue.cu` & `release_moe.cuh` |
| `zig/kernels/cuda/dsv41_ops.cu` (`tf_ds_local_topk64_kernel`) | `zig/kernels/cuda/deepseek_v41/sampling.cu` & `topk_cuda.cu` |
| `zig/kernels/cuda/dsv41/rdma_gather.cu` | `zig/kernels/cuda/roce_gather.cu` (`docs/roce-gather.md`) |
| `zig/src/families/dsv41/{lanes,model,round,weights,ops}.zig` | `zig/src/families/deepseek_v41/{batch*,block*,...}.zig` |

## 6. Companion Upstream PRs (`bertholomus/TensorFold`)

Three focused bugfix PRs separated from the Phase 17.1 performance stack are open and ready on `bertholomus/TensorFold` (`deepseek-v41-zig-tp2`):

- **PR `#54`** (`fix/dsv41-cache-reservation`): Preserve native DeepSeek prompt snapshots when admission is refused — https://github.com/bertholomus/TensorFold/pull/54
- **PR `#55`** (`fix/contextfull-job-backoff`): Scope `ContextFull` admission backoff to the refused request (rebased onto `ea64a870`) — https://github.com/bertholomus/TensorFold/pull/55
- **PR `#56`** (`fix/dsv41-independent-prefix-snapshots`): Retain complete packed prefix backing in prompt snapshots with connect-time rank protocol handshake — https://github.com/bertholomus/TensorFold/pull/56
