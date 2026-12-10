# Credits, Upstream Lineage & Attribution

All original CUDA routing/transcoding kernels, GPU overlay scripts, Layer-15 survival probes, deployment playbooks, benchmark scorecards, and academic documentation in this release are original works by **Robert Hattala (`Random Llama Software, LLC`, `https://randomllama.dev`)**, released under the **Apache License 2.0** (see `LICENSE` and `NOTICE`).

This research stands on the shoulders of extraordinary open-source and academic work. We gratefully acknowledge every upstream project and contributor below.

---

## 1. Upstream Model & Quantized Checkpoint Lineage

- **DeepSeek-AI** — Creators of the `DeepSeek-V4.1-Flash` and `DeepSeek-V4.1-Flash-1017` (`552B` total / `16.67B` active) Sparse Mixture-of-Experts architecture, Multi-Head Latent Attention (MLA), mHC, Engram, and Multi-Token Prediction (MTP) drafter weights (`deepseek-ai/DeepSeek-V4.1-Flash`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, **MIT License**). Base model weights are **not** redistributed in our repositories.
- **Mia-AiLab** — Authors of the public MIT-licensed EXL3 quantized base checkpoints [`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw) (commit `c5534b90602b`) and [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw) (derived from `deepseek-ai/DeepSeek-V4.1-Flash-1017`, MIT License).
- **Upstream TensorFold / DSpark Runtime Contributors** — Authors of the underlying TensorFold / DSpark (`TFDSRK01`) serving engine architecture and container framework that hosted our experimental Phase 1–17.1 TP=2 kernel and routing studies. Our repositories are strictly clean-room: we ship **zero** upstream runtime binaries, **zero** closed-source `.cubin` / `.fatbin` blobs, and **zero** redistributed model weights.

## 2. Quantization, Speculative Decoding & Systems Foundations

- **`turboderp` (`ExLlamaV3`, MIT License)** — Creator of the `EXL3` 16x16 trellis quantization format, Hadamard `mul1` execution pipeline, and LDLQ design upon which our `EAQ-2.16`, `HotBP` Dual-Plane, `Attn3b`, and `HeadK4` direct GPU transcoders build.
- **Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa (`QTIP`, Cornell University)** — Trellis-Quantization with Incoherence Processing.
- **Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang (`EAGLE` / `EAGLE-3`)** — Feature-level speculative drafting and multi-step verification foundations.
- **Weilin Zhao et al. (`FR-Spec`)** — Frequency-ranked vocabulary shortlist drafting (empirically benchmarked and contrasted with full-vocab `HeadK4` in Section 5 / Negative Result #6).
- **Werner Dinkelbach (1967)** — Fractional nonlinear programming framework applied to speculative stopping bounds.
- **NVIDIA Corporation** — `DGX Spark` (`GB10`, `sm_121a`) unified-memory hardware, ConnectX-7 RoCE networking, CUDA Toolkit, and the [`NVIDIA/dgx-spark-playbooks`](https://github.com/NVIDIA/dgx-spark-playbooks) deployment playbook conventions inspiring our turnkey recipe repo.
- **ReceiptBench (`https://receiptbench.dev`, Apache-2.0)** & pinned upstream evaluation harnesses: **`sparklab`** (`harshilmathur/sparklab`, MIT) and **`tool-eval-bench`** (`SeraphimSerapis/tool-eval-bench`, MIT).

## 3. Original Contributions (Robert Hattala / Random Llama Software, LLC)

1. **Energy-Weighted Asymmetric Quantization (`EAQ-2.16`) & Direct Hadamard-Domain GPU Trellis Transcoding (`k2_transcode_eaq216.cu`)** — Reclaims `26.37 GiB/Spark` by transcoding the Cold-320 routed expert tail directly from 3.0-bpw to 2.0-bpw EXL3 without BF16 re-download.
2. **Regime-Aware Hot-64 Dual-Plane Speculation (`HotBP=3`)** — Pairs `3.0-bpw` Anchor/shared-hit execution with `2.0-bpw` native `mul1` SASS speculative shadow planes.
3. **Two-Pass Free-Ride Coalesced Top-K (`Coal2..4`) + `pick=-1` Dead-Slot Skipping + `L37..39` MTP Tap Protection (`dsv41_coupled_moe_routing.cuh`)** — Eliminates `38.6%–41.4%` of unique expert DRAM reads with zero `members[maxu, R]` overflow and an orthogonal unscaled-projection proof ($a = 1.0$).
4. **Zero-Sync Single-Graph Layer-15 Speculative Pruning (`IG-DREM L15`)** — Bilinear + MLP survival probe (`AUROC = 0.8012`) executing inside an unbroken CUDA Graph.
5. **Roofline-Split Dual-Format Dispatch (`FP8` Prefill Shadow / `3.0-bpw` EXL3 Decode)** — Pairs `320/320` E4M3 FP8 prefill attention shadows ($\cos = 0.99965$) with `-560 MiB/rank` 3-bit decode attention.
6. **Full-Vocabulary `4.0-bpw` `HeadK4` Drafting + Margin-Bounded Target Head Break-Even Proof** — Full 129K vocabulary drafting (`20.84 dB` SQNR, $\cos = 0.9959$) plus formal target head fallback inequality.
