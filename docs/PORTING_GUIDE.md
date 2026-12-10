# Porting Guide: Applying Coupled Roofline-Split MoE Primitives to vLLM, SGLang, ExLlamaV3 & TensorRT-LLM

All six algorithmic and CUDA primitives in `spark-1000gbs-moe` are
architecture-general across any fine-grained Sparse MoE model with a shared
expert and speculative drafter (including DeepSeek-V3/V4, Qwen3/Qwen4-MoE,
GLM-5-MoE, ERNIE-MoE, Kimi-K2/K3, and Mixtral-class models) running on
bandwidth-constrained unified-memory or edge-server GPUs (NVIDIA DGX Spark
GB10, Jetson Thor, Apple Silicon/MLX equivalents, RTX 4090/5090, L40S, H100/B200
small-batch regimes).

## 1. Where to Hook Each Primitive

| Primitive | Engine Hook Point | Required Invariants | Target Models |
|---|---|---|---|
| **Free-Ride Coalesced Top-K (`Coal2..4`)** | Immediately after router `topk` / softmax normalization and BEFORE `moe_align_block_size` (vLLM/SGLang) or `decode_prep_kernel` (ExLlamaV3/TensorFold). | Gate strictly to decode (`R <= 32`); pass per-stream Step-0 `anchor_mask`; keep surviving weights **unscaled (`a = 1.0`)**; emit sentinel `-1` / `0.0f` (never duplicate an expert ID in the same row); protect boundary & MTP tap layers (`L0, L1, L_{N-3}..L_{N-1}`). | Any Top-K MoE (`K >= 4`, `E >= 64`). Largest gains when `E >= 128` (`U(R)` fan-out approaches `R * K`). |
| **Energy-Weighted Asymmetric Quantization (`EAQ-2.16`)** | Offline checkpoint quantization / transcoding pass after running a ~25K-token zero-leak calibration pass to accumulate per-layer `sum(w^2)` per expert. | Retain Top-`H` hottest experts (`H = E / 6`, e.g., Top-64 of 384) at `3.0 bpw` (or `4.0 bpw` for FP4/AWQ), compress remaining cold tail (`83.3%` of experts) to `2.0 bpw` (`mul1` trellis or 2-bit VQ). | Any Zipf-skewed MoE (`sum(w^2)` Top-16.7% share `>= 55%`). |
| **Hot-64 Dual-Plane Speculation (`HotBP=1..3`)** | Offline: append `H` `2.0-bpw` shadow copies of the Top-`H` hot experts at expert slots `[E .. E+H-1]`. Runtime: remap unshared speculative tail hits (`r >= 1`, `hits == 1`, `mass < tau`) inside the single-CTA routing kernel before expert dispatch. | Engine's grouped MoE kernel must support `E + H` expert pointers with per-expert bitwidth metadata (`k2` table). Keep Anchor rows, primary slot `k = 0`, and `hits >= 2` shared experts on the `3.0-bpw` plane. | Speculative decoding (`MTP`, `EAGLE-3`, `DFlash`) on quantized MoEs. |
| **Zero-Sync Single-Graph `IG-DREM`** | Insert the lightweight rank-32 bilinear + 64-hidden MLP probe right after a mid-network layer `L_cut` (~35-40% depth, e.g., Layer 15 of 40) inside the captured CUDA Graph. | Pass GPU-staged draft token embeddings (never host-offloaded tables). Mask pruned suffix rows via `pick[r, k] = -1, wts[r, k] = 0.0f` in Layers `L_cut..L_end` so KV cache layout and CUDA Graph topology stay 100% static. | Any deep MoE (`>= 24` layers) using multi-step speculative verification (`R >= 4`). |
| **Roofline-Split Dual-Format Dispatch** | Offline: bake Hadamard/scale transforms into per-row `E4M3 FP8` shadow copies of Attention weights (`~2.6 GB/rank`). Runtime: dispatch `cublasLt` FP8 GEMM for `M >= 128` (prefill) and `3.0-bpw` EXL3 for `M < 128` (decode). | Never use `8.0-bpw` FP8 for decode `M <= 64` on LPDDR5x GPUs (doubles Attention DRAM bytes and regresses decode by ~5-6 ms/round). | Any GPU with native FP8 Tensor Cores (`sm_89`, `sm_90a`, `sm_100a`, `sm_120a`, `sm_121a`) and sub-500 GB/s DRAM. |
| **Margin-Exact Target Head (`HeadK4` -> `Head6b`)** | Offline: transcode `lm_head` to `4.0 bpw` (`~20.8 dB` SQNR). Runtime: run `HeadK4` in the drafter unconditionally, and optionally in greedy target decode ONLY if `p_fallback < 1 - T_fast / T_exact` (33.3% for 4b vs 6b) with margin `tau > 2 * Delta_max`. | If empirical `p_fallback` approaches 33% (as observed on 129K vocab), keep `HeadK4` strictly in the drafter (`TF_DS_DRAFT_HEAD_MODE=3`) and run exact `6.0-bpw` `lm_head` at target Layer 40 (`TF_DS_TARGET_HEAD_FAST=0`). | Large-vocabulary models (`V >= 100K`). |

## 2. Framework-Specific Integration Notes

### vLLM (`vllm/model_executor/layers/fused_moe/`)
1. Launch `dsv41_coupled_moe_routing_kernel<<<1, 256, 0, stream>>>` right after
   `select_experts()` produces `(topk_weights, topk_ids)` whenever
   `num_tokens <= 32`.
2. In `moe_align_block_size`, treat `topk_ids == -1` as a no-op (do not
   increment `tokens_cnts[expert_id]`). This guarantees zero out-of-bounds
   writes and skips wasted token copies.
3. For CUDA Graph compatibility in `CUDAGraphRunner`, pass `d_anchor_mask` and
   `d_alive_mask` via persistent device-side scratch buffers updated before
   graph replay (never host scalar arguments).

### SGLang (`sglang/srt/layers/moe/` + `eagle_worker.py`)
1. SGLang's `EagleWorker` already maintains exact per-request speculative tree
   or chain row offsets (`verify_input`). Populate `d_anchor_mask` with bit `r`
   set for each request's index-0 root token in the verify batch.
2. When `SGLANG_MOE_COAL_MODE=4` is active, pass `is_interior = (2 <= layer_idx <= num_layers - 4)`
   so the final three layers feeding EAGLE/MTP hidden states stay protected at
   `Coal3` (`r0_min=4, spec_min=2`).

### ExLlamaV3 / Custom C++/CUDA/Zig Serving Engines
1. `kernels/dsv41_coupled_moe_routing.cuh` compiles directly with `nvcc -arch=sm_121a`
   (or `sm_90a` / `sm_89`) with zero external dependencies beyond CUDA runtime
   headers and `0 bytes` register spills.
2. `kernels/k2_transcode_eaq216.cu` produces bit-exact `EXL3 mul1` 2-bit
   trellis tiles (`[kt, nt, 32]` uint16) directly in the Hadamard-rotated domain
   so existing `suh`/`svh` vectors remain valid without downloading BF16 base
   weights.

### TensorRT-LLM (`cpp/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/`)
1. Register `dsv41_coupled_moe_routing_kernel` as a lightweight pre-sort
   routing filter before `moe_softmax_topk` output enters `computeTotalRowsBeforeExpert`.
2. Sentinel `pick = -1` rows can be mapped to a dummy tail bin `num_experts`
   excluded from the CUTLASS grouped GEMM problem-size array so pruned experts
   consume zero tensor-core or DRAM cycles.
