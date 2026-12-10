# Verified Negative Results & Hardware Postmortems

Equally valuable to our winning coupled optimizations are the seven engineering
hypotheses that failed empirical verification on dual NVIDIA DGX Spark (GB10,
`sm_121a`, 273 GB/s LPDDR5x per node, 200 Gb/s CX7 RoCE). Each hypothesis below
was implemented, verified for functional correctness (`0` Xids, `0` sanitizer
errors), and falsified by hardware telemetry before being rejected or disabled.

## Summary Table

| # | Hypothesis / Technique | Measured Speed / Delta | Hardware Root Cause | Resolution |
|---|---|---|---|---|
| 1 | **HBP-3 Shared-Memory LUT MoE Kernel** (`dsv41_hbp3_bitplane.cuh`, `256x16` 4D `32 KiB` nested smem LUT) | `55 GB/s` achieved vs `200+ GB/s` target (`3.6x` slower) | 32-bank shared-memory conflicts during random 4D LUT gathers + register-file pressure prevented hiding LPDDR5x latency, whereas EXL3 `mul1` decodes on integer ALU (`imul` + `__dp4a`) with zero smem bank stalls. | Rejected. Replaced by native `Hot-64 K=2` shadow slots (`384..447`) running the stock `mul1` SASS grouped MoE kernel at full wire speed. |
| 2 | **Dual-Wave Compute-Over-RoCE Batch Overlap** (`TF_DS_DUAL_WAVE_BATCH=1`, `R >= 8`) | `-3.8%` to `-6.1%` on C4/C8 | Splitting small decode batches (`R = 8..32`) in half broke `m16n8k16` Tensor Core tile amortization and doubled expert DRAM fan-out (`U(R/2) + U(R/2) > U(R)`), costing far more LPDDR5x bytes than the ~10 us RoCE wire transfer hidden. | Disabled (`TF_DS_DUAL_WAVE_BATCH=0`). |
| 3 | **Replicated Shared-Expert RoCE Overlap** (`TF_DS_SHARED_ROCE_OVERLAP=1`, TP=1 replicated Expert 384) | `-2.1%` to `-4.4%` decode speed, `+469 MiB/rank` VRAM | Doubling Shared Expert 384 weight reads per node (to avoid a single ~12 us `allreduce`) consumed ~1.8 ms of precious LPDDR5x bandwidth across 40 layers, dwarfing the RoCE latency saved. | Disabled (`TF_DS_SHARED_ROCE_OVERLAP=0`). |
| 4 | **Half-Channel Split `wo_b` FP32 Wave Pipelining** (`TF_RDMA_SPLIT_WO=1`, Phase 16 `L3`) | `78.07` vs `78.47` Mar, `204.5` vs `256.5` C4 (`-20.3%` C4) | Bit-exact (`0.000000` max diff), but adding `+160` extra CUDA kernels and RoCE doorbells per round (4 launches/layer instead of 2) inflated graph launch/sync overhead past the hidden ~10 us half-channel wire latency. | Disabled (`TF_RDMA_SPLIT_WO=0`). |
| 5 | **8.0-bpw Unquantized Drafter Head & MTP Dense** (Phase 14 `8b head` + `8b mtp`) | `59.96` vs `66.06` Mar (`-9.2%`), `98.71` vs `110.16` code (`-10.4%`) | Raising `lm_head` (`6b -> 8b`, `+82.7 MB/rank`) and `mtp.0..2` dense layers to `8.0 bpw` added `+1.8 ms/round` of drafter DRAM traffic while delivering negligible acceptance gain on open English prose (where 3-layer MTP accuracy is already near its Bayes ceiling). | Rejected. Replaced by `4.0-bpw` `HeadK4` (`cos=0.9959`, `20.84 dB` SQNR, `165.5 MB/rank`) + `2.0-bpw` `MTP K=2` (`draft_ms = 2.66-2.79 ms`). |
| 6 | **FR-Spec 6-bit Shortlist Draft Head (`128` Blocks/Rank)** (Phase 16 `L4b`) | `73.41` vs `77.40` Mar (`-5.2%`), `92.85` vs `126.55` code (`-26.6%`), `213.3` vs `295.5` C8 (`-27.8%`) | Restricting draft logits to `16,384` frequent tokens/rank dropped `20.8%` of tail tokens on Rank 0 (code identifiers, domain nouns, JSON keys), collapsing acceptance streaks far more than the `0.36 ms` saved in `draft_ms`. | Rejected. Full `129,280`-vocab `HeadK4` (`4.0 bpw`) preserves 100% vocabulary coverage and wins every workload. |
| 7 | **Aggressive Blind Speculation Depth (`c_rej = 0.55..2.0`, `R = 4.8..6.2`) & Post-Layer-3 Adapter Fine-Tuning** (Phase 11 & Phase 17 `M1a`/`T3`) | `65.78-69.94` vs `79.90-83.42` Mar (`-16%` to `-21%` prose) | Two coupled causes: (a) On open prose, 3-layer parallel Block-5 MTP is already near Bayes-optimal (`E[kept] = 2.572 -> 2.589` even with full end-to-end unpacked PyTorch fine-tuning), so pushing `R > 3.3` without collapsing marginal row cost pays `3.5 ms/row` for tail rows with `<15%` survival; (b) `T5` widening `Coal4` onto `L37..38` degraded the exact `rd.taps` (`[37, 38, 39]`) consumed by `mtp.0..2`, regressing short prose (`prose72: 72.55 -> 68.16`). | Fixed via `StockR` (`R_avg ~ 3.2-3.4`) and clamping `Coal4` strictly to `Layers 2..36` so MTP tap layers `L37..39` remain protected at `Coal3`. |

## Bonus Negative Result: Duplicate-Expert Redirection Hazard (`members[maxu, R]` Overflow)

An eighth critical engineering discovery occurred during Phase 15 Gate 2:
naively redirecting pruned routing slots to an already-active Anchor expert ID
(e.g., `pick[r, k] = pick[0, 0], wts[r, k] = 0.0f`) violates the uniqueness
invariant of grouped-MoE scatter kernels (`decode_prep_kernel` allocates
`members[maxu, R]` assuming at most one entry per row per expert). When a row
maps two slots to the same expert ID, `count[u]` exceeds `R`, silently dropping
valid row assignments and leaving stale accumulator values (`max_diff = 9999.0`).

**Hardware-native fix:** Writing sentinel `pick[r, k] = -1, wts[r, k] = 0.0f`
is natively skipped by `decode_prep_kernel`, preserves `count[u] <= R` with
`0.000000` numerical error under `compute-sanitizer`, and eliminates BOTH input
Hadamard rotation and grouped GEMM execution for pruned slots.
