# Breaking the LPDDR5x Memory Wall on 552B Sparse MoEs (`spark-1000gbs-moe`)

**Coupled Roofline-Split Precision, Dual-Plane SASS Speculation, and Free-Ride Expert Coalescing on Dual NVIDIA DGX Sparks**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Paper PDF](https://img.shields.io/badge/Paper-main.pdf-b31b1b.svg)](paper/main.pdf)
[![Turnkey Recipe](https://img.shields.io/badge/Playbook-dgx--spark--dsv41--1000gbs--recipe-1B365D.svg)](https://github.com/random-llama/dgx-spark-dsv41-1000gbs-recipe)
[![ReceiptBench Certified](https://img.shields.io/badge/ReceiptBench-Verify_Live-008080.svg)](https://receiptbench.dev)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-DOI_Pending-475569.svg)](CITATION.cff)

> **1,151–1,272 GB/s single-stream (C1) and 2,188–2,326 GB/s concurrent (C8) effective cluster iron** on a 552B-parameter Sparse MoE (DeepSeek-V4.1-Flash, 16.67B active params/tok, 1M context pool) running across two NVIDIA DGX Sparks whose combined physical LPDDR5x wire limit is **546 GB/s** (`2 x 273 GB/s`) — with **0 kernel Xids**, **15/15 semantic quality parity**, and **+14–16 GiB/Spark** free unified RAM post-972K Needle!

---

## Headline Effective-Iron Scorecard (Dual DGX Spark TP=2, 1M Context Pool, 0 Xids)

Using the standardized $3.0\text{-bpw}$ active-weight equivalence ($M_{\text{active}} = 7.752\text{ GB/tok}$, $\text{BW}_{\text{eff}} = 7.752 \cdot \text{TPS}$):

| Workload | P11 `3.0-bpw` Origin | P16 `L4a` | **P17 `T5` Balanced** | **P17.1 `T7` (`pre-1017`)** | **P17.1 `T7` (`Mia-1017`)** | Effective Cluster Iron (vs 546 GB/s wire) |
|---|---:|---:|---:|---:|---:|---:|
| **C1 Maritime `prose512`** | `59.10 tok/s` | `77.48` | `79.90` | **`83.42 tok/s`** | `77.74 tok/s` | **`647 GB/s`** (`1.18x`) |
| **C1 Raft `prose200`** | `68.31 tok/s` | `93.26` | `92.60` | **`95.85`** (`96.41` T2) | `89.73 tok/s` | **`747 GB/s`** (`1.37x`) |
| **C1 Code (`code200`)** | `97.45 tok/s` | `140.85` | `148.50` | `142.94` | **`164.07 tok/s`** | **`1,272 GB/s`** (`2.33x`) |
| **C1 Peak JSON (`384` tok)** | `105.90 tok/s` | `147.62` | `153.94` | **`156.13 tok/s`** | `142.58 tok/s` | **`1,210 GB/s`** (`2.22x`) |
| **Steady `C4` (4-prose pure)** | `151.71 tok/s` | `213.62` | **`233.50`** (`284.3` pk) | `223.94` | `184.33 tok/s` | **`1,810–2,204 GB/s`** (`4.04x`) |
| **Steady `C8` (8-prose pure)** | `203.91 tok/s` | `262.44` (`295.5` pk) | **`282.24`** (`294.5` w1; `300.1` M3c) | `280.27` | `247.62 tok/s` | **`2,188–2,326 GB/s`** (`4.26x`) |
| **Cold `32K` / `128K` Prefill** | `2,316` / `2,249` | `2,679` / `2,640` | **`2,679` / `2,636 tok/s`** | `2,679` / `2,636` | `2,679` / `2,636` | **`+15.7%` / `+17.2%`** |
| **`972K` Needle (`1M` Pool)** | `1,934 tok/s` PASS | **`2,173 tok/s`** PASS | **`2,172 tok/s`** PASS | `2,172` PASS | PASS | `AMETHYST-FALCON-7492` PASS |
| **Vision PNG / Quality Audit** | `88.65` / PASS | `122.38` / PASS | `125.24` / **6/6 PASS** | `126.58` / PASS | **`127.70`** / **15/15 sem** | `0` Xids, `1.19x` faster parity |

*(See [docs/ARCHITECTURE_DEEP_DIVE.md](docs/ARCHITECTURE_DEEP_DIVE.md) and [paper/main.pdf](paper/main.pdf) for the complete Phase 17.1 `Mia-EAQ-v1.1-1017` apples-to-apples scorecard and 15-prompt `Coal4(2..36)` vs Exact Top-6 parity receipt.)*

---

## Six Coupled Hardware-Software Primitives

1. **Energy-Weighted Asymmetric Quantization (`EAQ-2.16`):** Across `25,841` zero-leak tokens, the **Top-64 routed experts (16.7% of 384)** carry **69.63%** of squared router energy $\sum w^2$ (`min 61.49%, max 77.14%`). Compressing the Cold-320 tail to `2.0 bpw` directly in the Hadamard-rotated domain ([kernels/k2_transcode_eaq216.cu](kernels/k2_transcode_eaq216.cu)) cuts cold DRAM traffic by 33% and reclaims **26.37 GiB/Spark** without downloading BF16 weights.
2. **Regime-Aware Hot-64 Dual-Plane Speculation (`HotBP=3`):** Appends `2.0-bpw` shadow copies of Top-64 hot experts (`[384..447]`) running on native `mul1` SASS kernels; keeps Anchor rows, primary slots, and `hits >= 2` shared hits at exact `3.0 bpw`.
3. **Two-Pass Free-Ride Coalesced Top-K (`Coal2..4`) + `L37..39` MTP Tap Protection:** Single-CTA `<1.5 us` CUDA kernel ([kernels/dsv41_coupled_moe_routing.cuh](kernels/dsv41_coupled_moe_routing.cuh)) builds a 384-expert mandatory bitmap `s_mand[384]`, lets colliding weak tail slots **ride free** at unscaled weight ($a = 1.0$, proven $L_2$/cosine-optimal), drops unshared weak tails via native **`pick = -1, wts = 0.0f`** (eliminating `members[maxu, R]` overflow), and protects `L0, L1` and MTP tap layers `L37..39` at `Coal3` (`38.6%–41.4%` unique expert DRAM reads eliminated).
4. **Zero-Sync Single-Graph `IG-DREM L15`:** Rank-32 bilinear + 64-hidden MLP survival probe (`AUROC = 0.8012`) masks doomed speculative tails at Layer 15 via device memory inside an unbroken CUDA Graph (`0.000000` prefix diff).
5. **Roofline-Split Dual-Format Dispatch (`FP8` Prefill / `3b` EXL3 Decode):** Dispatches `320/320` dual-rank `E4M3 FP8` Attention shadows ($\cos = 0.99965$) strictly for compute-bound Prefill ($M \ge 128$), while Decode ($M \le 64$) uses `3.0-bpw` EXL3 Attention (`-560 MiB/rank`) + `4.0-bpw` Shared Expert 384.
6. **Full-Vocab `4.0-bpw` `HeadK4` Drafting + Target Break-Even Bound:** `HeadK4` (`cos = 0.9959`, `20.84 dB` SQNR, `100%` 129K vocab) accelerates drafting (`2.66–2.79 ms`); we prove $p_{\text{fb}} < 1 - T_{\text{fast}}/T_{\text{exact}} = 33.3\%$ for dual-precision target heads, motivating exact `6.0-bpw` target verification (`TF_DS_TARGET_HEAD_FAST=0`) in clean `T7`.

---

## Repository Structure & Clean-Room Guarantee

- [`paper/main.pdf`](paper/main.pdf) — Full typeset academic whitepaper (`paper/main.tex`, `references.bib`, `generate_figures.py`, vector PDF + 300 DPI PNG figures).
- [`kernels/`](kernels/) — Standalone Apache-2.0 CUDA kernels (`dsv41_coupled_moe_routing.cuh`, `k2_transcode_eaq216.cu`) + `compute-sanitizer` smoke suite (`kernels/smoke_tests/`).
- [`tools/`](tools/) — Standalone Python GPU transcoders, FP8 prefill shadow builder, `HeadK4` calibrator, Layer-15 probe trainer, and GPG/OpenTimestamps helper (`stamp_priority.sh`).
- [`docs/`](docs/) — [`ARCHITECTURE_DEEP_DIVE.md`](docs/ARCHITECTURE_DEEP_DIVE.md), [`NEGATIVE_RESULTS.md`](docs/NEGATIVE_RESULTS.md) (7 empirically falsified hypotheses), and [`PORTING_GUIDE.md`](docs/PORTING_GUIDE.md) (vLLM, SGLang, ExLlamaV3, TRT-LLM).
- [`benchmarks/`](benchmarks/) — Reproducible scorecard harness (`run_ratchet_scorecard.py`) and machine-readable lab telemetry (`phase11_to_17_ledger.json`, `phase17_scorecard_tp2.json`). Independent Ed25519-signed sustained throughput + Tool-Eval Hard Mode verification lives on [receiptbench.dev](https://receiptbench.dev).
- [`CREDITS.md`](CREDITS.md) — Full upstream attributions (`DeepSeek-AI`, `Mia-AiLab`, TensorFold/DSpark, `turboderp`/`ExLlamaV3`, `QTIP`, `EAGLE-3`, `FR-Spec`, Dinkelbach, and NVIDIA).

> **Looking for the 3-command 2x DGX Spark deployment guide?** See the companion turnkey playbook repo: **[`random-llama/dgx-spark-dsv41-1000gbs-recipe`](https://github.com/random-llama/dgx-spark-dsv41-1000gbs-recipe)**.

This repository is strictly **clean-room**: zero proprietary binaries (`.cubin`/`.so`), zero redistributed model weights, and zero private IPs or credentials. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md), [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`CITATION.cff`](CITATION.cff).

---

## Quickstart: Verify Standalone CUDA Kernels (`sm_121a` / `sm_90a` / `sm_89`)

```bash
cd kernels/smoke_tests
make ARCH=sm_121a all test memcheck synccheck
```

All three smoke binaries (`smoke_coalesced_topk`, `smoke_igdrem_l15`, `smoke_head_margin`) compile with `0 bytes spill stores, 0 bytes spill loads` and pass `compute-sanitizer --tool memcheck` and `--tool synccheck` with `0` errors.
