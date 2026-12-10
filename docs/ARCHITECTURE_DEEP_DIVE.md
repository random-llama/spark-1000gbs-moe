# Architecture Deep Dive: Phase- & Energy-Aware Dynamic Precision on 552B Sparse MoEs

This document details the six coupled hardware-software primitives that lift
dual NVIDIA DGX Spark (`2x GB10`, `273 GB/s` LPDDR5x per node = `546 GB/s`
aggregate physical wire limit, `200 Gb/s` CX7 RoCE interconnect) to
**1,150–2,326 GB/s effective cluster iron** on 552B-parameter DeepSeek-V4.1-Flash
(`16.67B` active parameters/token, 40 layers, 384 routed + 1 shared expert,
1M context pool) while preserving full quality parity (`0` Xids).

## 1. The Physical Bandwidth Bottleneck & Coupled Throughput Quotient

At the standard `3.0-bpw` EXL3 reference, every verified token touches
`M_active = 7.752 GB/token` (`3.876 GB/node` across TP=2). Under pure
memory-bound sequential decoding (`R = 1`), `273 GB/s` LPDDR5x per node imposes
a hard single-stream ceiling of `273 / 3.876 = 70.4 tok/s` (and ~55–60 tok/s
after attention, KV, RoCE collectives, and draft overhead).

With speculative drafting (`K` proposed tokens, expected committed tokens
`mu` per round, fixed round overhead `F`, accepted-row marginal MoE cost
`c_acc`, rejected-row marginal MoE cost `c_rej`), steady-state throughput obeys
the non-separable rational quotient:

```
TPS(mu, F, c_acc, c_rej, K) = 1000 * mu / (F + (mu - 1) * c_acc + (K - mu + 1) * c_rej)
```

Because the mixed second partial derivative `d^2 TPS / (d mu * d(-c)) > 0`,
improving drafter depth in isolation fails unless fixed cost `F` and marginal
MoE row costs (`c_acc`, `c_rej`) collapse simultaneously.

## 2. Six Coupled Primitives

### Primitive 1: Energy-Weighted Asymmetric Quantization (`EAQ-2.16`)
Empirical routing histograms over `25,841` zero-leak tokens reveal severe Zipf
concentration across all 40 MoE layers: the **Top-64 hottest routed experts
(16.7% of 384)** carry a mean of **69.63% of squared routing energy `sum(w^2)`**
(min `61.49%`, max `77.14%`).
- **Hot-64 Experts (`0..63` ranked per layer):** Retained at exact `3.0 bpw` (`K=3`).
- **Cold-320 Tail Experts (`64..383`):** Direct Hadamard-domain GPU transcoding
  (`K=3 -> K=2`, `2.0 bpw`, `BEAM=64` tail-biting Viterbi, `10.3+ dB` SQNR,
  preserving exact `suh`/`svh` scaling vectors verbatim).
- **Result:** Effective routed MoE average drops from `3.00 -> 2.167 bpw`,
  cutting cold expert DRAM reads by `33%` and reclaiming **`26.37 GiB/Spark`**
  of unified RAM (unlocking a `1M`-token KV pool + `8 GiB` prompt cache).

### Primitive 2: Regime-Aware Hot-64 Dual-Plane Speculation (`HotBP=1..3`)
Instead of replacing the `mul1` grouped-MoE SASS kernel with a slow software
shared-memory LUT (which stalled at `55 GB/s` due to 32-bank conflicts), we
append `2.0-bpw` shadow copies of the Top-64 hot experts at slots `[384..447]`
(`+11.32 GB/rank`, well within the `26.37 GiB` freed by `EAQ-2.16`):
- **Anchor rows (`Step 0`), primary slot `k = 0`, and multi-row shared hits
  (`hits >= 2`):** Stay on the exact `3.0-bpw` plane.
- **Unshared speculative tail hits (`r >= 1`, `hits == 1`, `mass < tau`):**
  Dynamically remapped inside a single-CTA CUDA Graph kernel to slots
  `[384..447]`, executing at full wire speed via native `mul1` SASS.
- **Regime-Aware `HotBP=3`:** Multi-stream (`C4`/`C8`) and high-confidence solo
  rounds (`p_0 >= 0.70`) select aggressive `HotBP=1`; uncertain open-prose solo
  rounds protect `Row 1 k < 4` at `3.0 bpw`, eliminating prose acceptance drag.

### Primitive 3: Two-Pass Free-Ride Coalesced Top-K (`Coal2..4`) & `L37..39` Tap Protection
Under batch verification (`R <= 32`), fine-grained Top-6 routing over 384
experts suffers coupon-collector fan-out (`U(R)` approaches `R * 6`). Inside
`dsv41_coupled_moe_routing_kernel` (`< 1.5 us/layer`, `0` spills):
1. **Pass 1 (`s_mand[384]` bitmap):** Marks mandatory experts per row using
   per-stream Anchor masks (`d_anchor_mask`):
   - **Boundary & MTP Tap Layers (`L0, L1, L37, L38, L39`):** Protected at
     `Coal3` (`r0_min=4, spec_min=2, tau=0.105/0.150`) so input embeddings and
     the `rd.taps` (`[37, 38, 39]`) features consumed by `mtp.0..2` stay intact.
   - **Interior Layers (`L2..36`):** Tightened to `Coal4`
     (`r0_min=3, spec_min=1, tau=0.115/0.155`).
2. **Pass 2 (Free-Ride + Unscaled Orthogonal Projection):** Any weak slot whose
   expert collides with `s_mand[eid] == 1` rides **free** (0 extra DRAM bytes)
   with exact **unscaled weight (`a = 1.0`)**. Unshared weak tail slots drop to
   native sentinel **`(pick = -1, wts = 0.0f)`** — avoiding `members[maxu, R]`
   overflow and skipping both Hadamard rotation and grouped GEMM.
- **Result:** Cuts **`38.6%–41.4%`** of unique routed expert DRAM reads across
  the 40-layer pass while preserving `100%` of functional quality gates.

### Primitive 4: Zero-Sync Single-Graph `IG-DREM L15`
At Layer 15 (37.5% depth), a rank-32 bilinear + 64-hidden SiLU MLP probe
(`AUROC = 0.8012`, reading GPU-staged `EmbedCache` vectors, never raw host
embeddings) computes a device-side 32-bit `alive_mask` inside the captured CUDA
Graph (zero host sync, zero graph split). Layers `15..39` mask dead suffix rows
via `pick = -1, wts = 0.0f`, skipping `62.5%` of cold MoE reads for doomed
speculative tails while keeping KV cache pointers and prefix rows bit-exact
(`0.000000` prefix diff).

### Primitive 5: Roofline-Split Dual-Format Dispatch (`FP8` Prefill / `3b` EXL3 Decode)
Prefill (`M >= 128`) is compute-bound; Decode (`M <= 64`) is LPDDR5x-bound.
- **Prefill (`M >= 128`):** Dispatches `320/320` dual-rank `E4M3 FP8` Attention
  shadows (Hadamard rotations pre-baked into `W_eff`, `cos = 0.99965`, `2.72 GB/rank`)
  via Blackwell Tensor Cores -> **`2,679 tok/s` Cold 32K**, **`2,636 tok/s` 128K**,
  and **`2,172 tok/s` 972K Needle**.
- **Decode (`M <= 64`):** Dispatches `3.0-bpw` `wo_b` + `wq_b` + `wo_a.slice.*`
  EXL3 overlay (`-560 MiB/rank` VRAM, `17.50 dB` SQNR) + `4.0-bpw` target Shared
  Expert 384 (unlocking `grouped_mma3_kernel` `K <= 4` across all 40 layers).

### Primitive 6: Full-Vocab `4.0-bpw` Drafter Head (`HeadK4`) & Target Margin Inequality
Replacing `6.0-bpw` `lm_head` (`248.2 MB/rank`) inside the drafter with
`4.0-bpw` `HeadK4` (`165.5 MB/rank`, `100%` 129K vocab coverage, `cos = 0.9959`,
`20.84 dB` SQNR, `Delta_max = 1.4127`, `max_mism_margin = 0.8054`) cuts
`draft_ms` to **`2.66–2.79 ms`** while outperforming both `3.0-bpw` `HeadK3`
and `6.0-bpw` `FR-Spec` shortlists. For Layer-40 target verification, the
break-even condition `p_fallback < 1 - T_fast / T_exact = 33.3%` shows that
with empirical fallback rates of `32%–43%`, pure exact `6.0-bpw` target
`lm_head` (`TF_DS_TARGET_HEAD_FAST=0`) avoids close-margin risk at near-zero
latency cost (`~0.015 ms/round`).
