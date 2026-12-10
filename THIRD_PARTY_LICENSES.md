# Third-Party Licenses & Clean-Room Boundary Statement

All original CUDA kernels (`kernels/`), standalone GPU transcoding and
calibration scripts (`tools/`), benchmark harnesses (`benchmarks/`),
empirical verification receipts (`benchmarks/receipts/`), and documentation
(`docs/`, `paper/`) in this repository are original works by Robert Hattala /
Random Llama Software, LLC, licensed under the **Apache License, Version 2.0**
(see `LICENSE` and `NOTICE`).

## Clean-Room Boundary

This repository contains **zero** third-party proprietary serving binaries,
**zero** closed-source precompiled `.cubin` / `.fatbin` artifacts, and
**zero** redistributed model weight checkpoints. Users reproduce overlays
locally from officially distributed upstream checkpoints using the clean-room
tools in `tools/` and `reproduce/`.

## Upstream Components & Lineage

| Component | Upstream Project / Author | License | Relationship |
|---|---|---|---|
| **DeepSeek-V4.1-Flash** base weights & architecture (MLA + 384-expert MoE + MTP) | DeepSeek-AI | Upstream DeepSeek Model License / MIT (per Hugging Face repo) | Upstream base model; not redistributed here. Users obtain weights directly under upstream terms. |
| **DeepSeek-V4.1-Flash EXL3** quantized base checkpoints (`c5534b90`, `45ee5d0f`) | Mia-AiLab | MIT License (per `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-3.0bpw`) | Input checkpoints read locally by `tools/transcode_eaq216.py` and `tools/build_fp8_prefill_shadow.py`. Not redistributed here. |
| **TensorFold / DSpark Runtime (`TFDSRK01`)** | Upstream TensorFold / DSpark contributors | Upstream runtime license | Experimental host serving runtime; zero upstream binaries or compiled `.cubin`/`.so` blobs are distributed here. |
| **EXL3 / QTIP** 256-weight 16x16 trellis quantization & Hadamard transform math | `turboderp` (`ExLlamaV3`) / Tseng et al. (`QTIP`, Cornell) | MIT License | Mathematical format lineage and optional `exllamav3` Python helper bindings used during offline transcoding. |
| **Speculative Decoding & Optimal Stopping Literature** | Li et al. (`EAGLE-3`), Zhao et al. (`FR-Spec`), Dinkelbach (1967) | Academic citations | Theoretical foundations cited in `paper/main.tex` and `CREDITS.md`. |
| **CUDA Runtime, DGX Spark & Playbook Conventions** | NVIDIA Corporation (`DGX Spark` GB10, `NVIDIA/dgx-spark-playbooks`) | NVIDIA CUDA Toolkit EULA / Apache-2.0 | System-installed headers linked at compile time; playbook structure conventions. |
| **ReceiptBench Verification Standard** (`receiptbench.dev`, `sparklab`, `tool-eval-bench`) | Random Llama Software, LLC / `harshilmathur` / `SeraphimSerapis` | Apache-2.0 / MIT | Signed hardware-receipt verification standard and pinned evaluation harnesses. |

## Citation & Attribution

If you integrate Free-Ride Coalesced Top-K (`Coal2..4`), Regime-Aware Hot-64
Dual-Plane Speculation (`HotBP`), Zero-Sync Layer-15 Early Speculative Pruning
(`IG-DREM L15` via `pick = -1`), Roofline-Split FP8/EXL3 Dispatch, or
Margin-Bounded Target Head Verification into another serving engine (vLLM,
SGLang, ExLlamaV3, TensorRT-LLM, llama.cpp), please retain `NOTICE` and cite
`CITATION.cff`.
