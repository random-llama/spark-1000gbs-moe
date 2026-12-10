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
| **DeepSeek-V4.1-Flash** base weights & architecture (MLA + 384-expert MoE + MTP) | DeepSeek AI | DeepSeek Model License | Upstream base model; not redistributed here. Users must obtain weights directly under DeepSeek's license terms. |
| **DeepSeek-V4.1-Flash EXL3 EAQ** quantized checkpoints (`c5534b90`, `45ee5d0f`) | Mia-AiLab / DeepSeek community | Upstream checkpoint license | Input checkpoints read locally by `tools/transcode_eaq216.py` and `tools/build_fp8_prefill_shadow.py`. Not redistributed here. |
| **EXL3 / QTIP** 256-weight 16x16 trellis quantization & Hadamard transform math | turboderp (`exllamav3`) / RelaxML (`qtip`) | MIT License | Mathematical format lineage and optional `exllamav3` Python helper bindings used during offline transcoding. |
| **CUDA Runtime & Driver Headers** (`cuda_runtime.h`, `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`) | NVIDIA Corporation | NVIDIA CUDA Toolkit EULA | System-installed headers linked at compile time on user machines; not vendored here. |
| **ReceiptBench Verification Format** (`receiptbench.dev` Spec v0.1) | Random Llama Software, LLC / ReceiptBench | Apache-2.0 | Open hardware-receipt verification schema included under `benchmarks/receipts/`. |

## Citation & Attribution

If you integrate Free-Ride Coalesced Top-K (`Coal2..4`), Regime-Aware Hot-64
Dual-Plane Speculation (`HotBP`), Zero-Sync Layer-15 Early Speculative Pruning
(`IG-DREM L15` via `pick = -1`), Roofline-Split FP8/EXL3 Dispatch, or
Margin-Bounded Target Head Verification into another serving engine (vLLM,
SGLang, ExLlamaV3, TensorRT-LLM, llama.cpp), please retain `NOTICE` and cite
`CITATION.cff`.
