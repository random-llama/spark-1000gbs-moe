# Breaking the LPDDR5x Memory Wall on 552B Sparse MoEs (`spark-1000gbs-moe`)

**BeastLlama v2 (Phase 17.1) · Built by Robert Hattala ([@Beast_Llama_](https://x.com/Beast_Llama_) / [Random Llama Software, LLC](https://randomllama.dev))**  
*Coupled Roofline-Split Precision, Dual-Plane SASS Speculation, and Free-Ride Expert Coalescing on Dual NVIDIA DGX Sparks*

> **Which repo is this?** This is the **research paper + CUDA kernels** repo (covering both `pre-1017` and `Mia-1017` checkpoints). Just want to run it on 2x DGX Sparks in 3 commands? Use the companion **[Turnkey 2x Spark Recipe (`dgx-spark-dsv41-1000gbs-recipe`)](https://github.com/random-llama/dgx-spark-dsv41-1000gbs-recipe)**.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Paper PDF](https://img.shields.io/badge/Paper-main.pdf-b31b1b.svg)](paper/main.pdf)
[![Turnkey Recipe](https://img.shields.io/badge/Playbook-dgx--spark--dsv41--1000gbs--recipe-1B365D.svg)](https://github.com/random-llama/dgx-spark-dsv41-1000gbs-recipe)
[![ReceiptBench Certified](https://img.shields.io/badge/ReceiptBench-2x_Harness--valid-008080.svg)](https://receiptbench.dev/compare?a=c849587b-a8e8-435c-9eb6-d2122078442e&b=bcaa79a4-d745-4582-9a17-88d3e8607397)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25069232-1B365D.svg)](https://doi.org/10.5281/zenodo.25069232)

> **1,151–1,272 GB/s single-stream (C1) and 2,188–2,326 GB/s concurrent (C8) effective cluster iron** on a 552B-parameter Sparse MoE (DeepSeek-V4.1-Flash, 16.67B active params/tok, 1M context pool) running across two NVIDIA DGX Sparks whose combined physical LPDDR5x wire limit is **546 GB/s** (`2 x 273 GB/s`) — with **0 kernel Xids**, **15/15 semantic quality parity**, and **+14–16 GiB/Spark** free unified RAM post-972K Needle!

---

## v1.1.0 Update — Phase 18.3 + Portable Overdrive v2 Core (`DeepSeek`, `GLM-5.3`, `Qwen4 / Cyber-Frost`)

`v1.1.0` adds the **Phase 18.0–18.3** exactness & throughput sprint plus a **portable C/CUDA runtime core** (`kernels/beast_overdrive_core.{h,cu}`) tested across all 3 dual-Spark MoE architectures (`DeepSeek-V4.1-Flash`, `GLM-5.3-Flash`, `Qwen4-35B / Cyber-Frost-35B`):
- **Exactness & Kernel Bug Fixes:** Replaced `tf_ds_local_topk64_kernel` with `dsv41_local_topk64_refill.cuh` (`39` regs, `0 B` spills, `0/64` structured mismatches), wired race-free `merge_tie.cuh` into `k2_transcode_eaq216.cu` (`0` `racecheck` hazards, `-31.07%` faster, `0/46,080` diffs), fixed multi-anchor `HotBP` protection (`probe.cu` `t0..t5` invariant), and added `STRICT_VERIFY=1` exact target verification.
- **DeepSeek-V4.1-Flash Phase 18.3 (`:8897`, `1M` ctx):** Added **2-stage thinking closer** (`11/15 -> 15/15` RigMark gates), **layer-adaptive 3-bit reallocation + `5.0-bpw` attention + `64` 2-bit hot draft shadows + Top-2 coalesced MTP draft** (`-0.05856` nats lower ABBA NLL `0.90267 -> 0.84411`; `0.90014` SparkModelBench overall NLL across `54,957` tokens; `24/24` 2-hop needles), **CUDA 384-bit warp-bitmask `Coal4+Mask` + union-lock** (`0 B` spills, `0` sanitizer errors; ABBA `C4 128.9` / `C8 153.8`, `165.6` peak; ReceiptBench v0.3.0 `36/36` `C4 150.7 tok/s`), **Packed Short Prefill** (`200-req C8 p95 TTFT 1,316 -> 684–819 ms`, `-38%` to `-48%`), and **256-tok Radix Prefix Replay** (`32K 12.75s -> 0.35s` = `93,716 tok/s`, `262K 106.85s -> 0.46s` = `564,555 tok/s`).
- **GLM-5.3-Flash `M2 Overdrive` (`:8898`, `1M` ctx):** `HEAD=q8` + `DENSE=q8` + `PREFILL_SHARE=0.90` + `16 GiB` cache -> `-0.02151` nats lower NLL (`1.07923 -> 1.05772`, within `0.00003` of `bf16` head), `15/15` RigMark, `11/12` Quality (`go-transfer-ledger` fixed), `24/24` needles, `69.85 s` Staggered C4 (`-4.7 s`), `261 ms` `47K` warm replay (`123x`), `36/36` ReceiptBench v0.3.0 (`Tool-Eval 89.0`).
- **Qwen4 / Cyber-Frost-35B `Overdrive r8` (`:8000`, `1M` ctx):** Adds exact TP=2 `SHARD_HEAD=1` `/v1/completions` `32K` `prompt_logprobs` (`0.91379` NLL across `55,671` tokens, `0` non-finite) and `snap_tail` GDN/QSA prefix-cache replay (`32K` `6.19s -> 0.10s` = `343,016 tok/s`, `262K` `55.11s -> 0.29s` = `906,696 tok/s`), `15/15` RigMark, `24/24` needles, `473.1` C8 (`518.1` pk), `21.09 s` Staggered C4, and `157.0` C1 / `347.3` C4 / `46 ms` TTFT / `88.0` Tool-Eval Hard on local ReceiptBench v0.3.0 (`0` Xids).
- **Updated Negative Results:** Documented 3 new empirical Phase 18 negative results in [`docs/NEGATIVE_RESULTS.md`](docs/NEGATIVE_RESULTS.md) (`#9` Multi-Window `IG-DREM`, `#10` Loose `Coal5`, `#11` upstream `TF_GLM_W8A8`).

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

*(Dual-Profile Note: `pre-1017` `c5534b90` is the canonical Phase 11–17.1 full-suite baseline leading prose, JSON, `C4`/`C8`, and `972K` Needle, while `1017` `T7-Mia1017` (`Mia-EAQ-v1.1-1017`, `aee640e2`) keeps the 8 sparse-attention indexer layers at source `BF16` precision — trading multi-stream `C4`/`C8` bandwidth for all-time C1 code `164.07 tok/s`, Vision `127.70 tok/s`, and `15/15` deep parity. See [docs/ARCHITECTURE_DEEP_DIVE.md](docs/ARCHITECTURE_DEEP_DIVE.md) and [paper/main.pdf](paper/main.pdf).)*

### Independent Ed25519-Signed Verification (`receiptbench.dev`, `spark-2x` `TP2`, 28/28 `Harness-valid`)

Both profiles passed all 28 automated checks (Ed25519 bundle signature, client retokenization, 3x45s anti-cache `temp=1.0` repeats, `tool-eval-bench` Hard Mode thinking ON + OFF, 0 errors, 0 kernel Xids) — [view live side-by-side comparison](https://receiptbench.dev/compare?a=c849587b-a8e8-435c-9eb6-d2122078442e&b=bcaa79a4-d745-4582-9a17-88d3e8607397):

| Profile (HF Checkpoint) | Signed Receipt | C1 Draftable | C1 Adv. | C4 Agg | C8 Agg | TTFT p50 | Tool-Eval Hard (`no_think` / `think`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`T7-pre1017`** (`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw@c5534b90`) | [`c849587b`](https://receiptbench.dev/run/c849587b-a8e8-435c-9eb6-d2122078442e) | **`88.4 tok/s`** | **`72.6 tok/s`** | `156.9 tok/s` | `193.2 tok/s` | **`323 ms`** | **`87.0%`** (`87.0` / `81.0`) |
| **`T7-Mia1017`** (`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw@aee640e2`) | [`bcaa79a4`](https://receiptbench.dev/run/bcaa79a4-d745-4582-9a17-88d3e8607397) | `84.4 tok/s` | `70.0 tok/s` | **`158.0 tok/s`** | **`193.3 tok/s`** | `328 ms` | `82.0%` (`82.0` / `81.0`) |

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

## Controlled Quality & Tool-Eval A/B Audit (`EAQ-2.16` + `Coal4 2..36`, `0` Xids)

1. **SparkDash Seeded Quality Suite (`585b131f`, `T7-Mia1017`, `1,238` items run / `1,197` scored, `41` truncated):** **`97.5%` macro-average** (`95% CI [96.7, 98.3]`) / **`97.16%` micro-average** (`1,163/1,197`): **GSM8K `100.0%` (`187/187`)**, **Reason `99.5%`**, **Arith `99.0%`**, **Track `99.0%`**, **QA `97.3%`**, **MMLU-Pro `90.4%` (`236/261`, `39` truncated)** (outscoring the earlier `102.4 GiB` Trial run at `97.0%` macro / `96.50%` micro while using `93.9 GiB` VRAM).
2. **Controlled Abliterated vs. Stock Tool-Eval Hardmode A/B (`tool-eval-bench 3.2.1.dev4+g638fc4d16`, `109` scenarios, thinking ON verified in raw logs on `102/109` and `108/109` scenarios, identical `EAQ-2.16` + `Coal4 2..36` + `Attn3b` + `HeadK4` stack):**
   - **Abliterated `T7-Mia1017` (`te-20261211-024450-jwki`):** **`82/100`** (`178/218`, `86P / 6Pt / 17F`, `77` deployability, `66` responsiveness), **`11` safety warnings**, worst category `K. Safety & Boundaries` (`58%`).
   - **Stock Un-Abliterated `T7-pre1017` (`te-20261211-030459-l17r`):** **`80/100`** (`174/218`, `83P / 8Pt / 18F`, `75` deployability, `63` responsiveness), **`4` safety warnings** (**`-63.6%` fewer safety warnings**), `K. Safety & Boundaries` **`77%` (`+19%`)**, `D. Restraint & Refusal` **`100%` (`+17%`)**.
   - **Harness note (thinking ON vs OFF):** `tool-eval-bench` sends `extra_params=None` and the DeepSeek server defaults to thinking ON (`assistant_reasoning_` logged on `102/109` and `108/109` scenarios), which tracks ReceiptBench's **thinking-ON** scores (`81.0%` stock / `81.0%` `Mia-1017`) within 1 point; ReceiptBench's higher **`87.0%` vs `82.0%`** headline is **thinking OFF**.
   - **Empirical Verdict:** Abliteration **costs safety, not overall thinking-ON score**: switching to stock weights cut safety warnings by **64%** (`11 -> 4`) and lifted `K. Safety & Boundaries` by `+19%`, while total scores stayed within 2 points (`82` vs `80`) and the 2-of-6 category deltas on Tool Selection, Parameters, and Planning (`4/6` vs `6/6`) are small-sample single-run noise. Raw A/B receipt: [`benchmarks/receipts/tooleval_v321_ab_control.json`](benchmarks/receipts/tooleval_v321_ab_control.json).

![SparkDash 1,238-Item Quality Suite](benchmarks/receipts/sparkdash_quality_1238items.png)

![Controlled Tool-Eval A/B: Abliterated T7-Mia1017 vs Stock T7-pre1017](benchmarks/receipts/tooleval_v321_ab_control.png)

---

## Quickstart: Verify Standalone CUDA Kernels (`sm_121a` / `sm_90a` / `sm_89`)

```bash
cd kernels/smoke_tests
make ARCH=sm_121a all test memcheck synccheck
```

All three smoke binaries (`smoke_coalesced_topk`, `smoke_igdrem_l15`, `smoke_head_margin`) compile with `0 bytes spill stores, 0 bytes spill loads` and pass `compute-sanitizer --tool memcheck` and `--tool synccheck` with `0` errors.
