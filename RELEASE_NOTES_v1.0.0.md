# Release `v1.0.0` — Breaking the LPDDR5x Memory Wall on 552B Sparse MoEs

**Author:** Robert Hattala (`Random Llama Software, LLC`, `https://randomllama.dev`)  
**Canonical Checkpoint:** `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw` (`c5534b90602b4090980a1c3ded1eb3b4d99a38d5`) on **Dual NVIDIA DGX Spark (`2x GB10`, `TP=2`, `546 GB/s` physical LPDDR5x wire limit)**  
**Companion Turnkey Playbook:** [`random-llama/dgx-spark-dsv41-1000gbs-recipe`](https://github.com/random-llama/dgx-spark-dsv41-1000gbs-recipe)  
**Companion Calibration Artifacts (HF):** [`randomllama/DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2`](https://huggingface.co/randomllama/DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2)

---

## Six Coupled Hardware-Software Primitives

1. **Energy-Weighted Asymmetric Quantization (`EAQ-2.16`):** Direct Hadamard-domain GPU trellis transcoding (`kernels/k2_transcode_eaq216.cu`) compresses the Cold-320 routed expert tail to `2.0 bpw`, reclaiming **26.37 GiB/Spark** with zero BF16 download.
2. **Regime-Aware Hot-64 Dual-Plane Speculation (`HotBP=3`):** Keeps Anchor rows and shared hits at exact `3.0 bpw` while executing speculative tails on native `mul1` `2.0-bpw` shadow planes.
3. **Two-Pass Free-Ride Coalesced Top-K (`Coal2..4`) + `L37..39` MTP Tap Protection (`kernels/dsv41_coupled_moe_routing.cuh`):** Eliminates `38.6%–41.4%` of unique expert DRAM reads via native `pick = -1, wts = 0.0f` dead-slot skipping and unscaled orthogonal projection ($a = 1.0$).
4. **Zero-Sync Single-Graph `IG-DREM L15`:** Layer-15 bilinear + MLP survival probe (`AUROC = 0.8012`) prunes doomed speculative tails inside an unbroken CUDA Graph.
5. **Roofline-Split Dual-Format Dispatch (`FP8` Prefill / `3.0-bpw` EXL3 Decode):** Pairs `320/320` E4M3 FP8 prefill attention shadows ($\cos = 0.99965$) with `-560 MiB/rank` 3-bit decode attention.
6. **Full-Vocabulary `4.0-bpw` `HeadK4` Drafting + Target Margin Bound:** `20.84 dB` SQNR full-vocab drafter (`129K` tokens) paired with exact `6.0-bpw` target verification in `T7`.

---

## Dual-Spark (`TP=2`) Scorecard Summary (`1M` Context Pool, `0` Xids)

| Workload | P11 `3.0-bpw` Baseline | **Canonical `T7-pre1017` (`c5534b90`)** | `T5` Concurrency (`c5534b90`) | Secondary Transfer `T7-Mia1017` (`45ee5d0f`) |
|---|---:|---:|---:|---:|
| Warm Maritime `prose512` (`temp=0`) | `59.10 tok/s` | **`83.42 tok/s`** (`647 GB/s`) | `79.90 tok/s` | `77.74 tok/s` |
| Warm Raft `prose200` (`temp=0`) | `68.31 tok/s` | **`95.85 tok/s`** (`96.41` T2) | `92.60 tok/s` | `89.73 tok/s` |
| Gauntlet `code200` (`temp=0`) | `97.45 tok/s` | `142.94 tok/s` (`1,108 GB/s`) | `148.50 tok/s` | **`164.07 tok/s`** (`1,272 GB/s`) |
| Peak JSON `384` (`temp=0`) | `105.90 tok/s` | **`156.13 tok/s`** (`1,210 GB/s`) | `153.94 tok/s` | `142.58 tok/s` |
| Steady `C4` / `C8` (pure decode) | `151.7` / `203.9` | `223.9` / `280.3 tok/s` | **`233.5`** / **`282.2 tok/s`** | `184.3` / `247.6 tok/s` |
| Cold `32K` / `972K` Needle | `2,316` / `1,934` | **`2,679`** / **`2,172 tok/s` PASS** | **`2,679`** / **`2,172` PASS** | PASS |
| Vision PNG / Quality Parity | `88.65` / PASS | `126.58` / `6/6` + `13/15` cap | `125.24` / `6/6 PASS` | **`127.70`** / **`15/15` semantic PASS** |

- **Independent Sustained Verification (`sparklab` `temp=1.0`, anti-cache nonces + Tool-Eval Hard Mode):** Signed Ed25519 ReceiptBench Certified `spark-2x` bundle linked directly on [receiptbench.dev](https://receiptbench.dev).

---

## Attached Verification Artifacts

- `paper/main.pdf` — Typeset whitepaper (Type-42 vector figures, 0 warnings)
- `SHA256SUMS.txt` & `SHA256SUMS.txt.ots` — Deterministic SHA-256 manifest + Bitcoin OpenTimestamps proof
- `paper/main.pdf.ots` — Direct Bitcoin OpenTimestamps proof of the whitepaper PDF
- `benchmarks/receipts/phase17_scorecard_tp2.json` — Complete Phase 17/17.1 dual-Spark lab telemetry
- Signed ReceiptBench Certified `.rbz` bundle (`spark-2x`, `TP2`, `EAQ-2.16bpw`, `mtp`)

See [`CREDITS.md`](CREDITS.md), [`NOTICE`](NOTICE), and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for complete upstream attributions and clean-room guarantees.
