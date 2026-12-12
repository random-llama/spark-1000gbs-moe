// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// dsv41_coupled_moe_routing.cuh
// Clean-room, CUDA-Graph-safe sm_121a / sm_90a / sm_89 coupled MoE routing
// and Roofline-Split FP8 helper kernels (0 register spills, __align__(16) smem):
//
//   1. Two-Pass Free-Ride Coalesced Top-K (Coal1..4):
//      - Pass 1 constructs a 384-expert mandatory bitmap s_mand[384] across all
//        alive rows R <= 32 using per-stream Anchor masks (d_anchor_mask) and
//        layer-boundary protection (protecting L0, L1, and MTP tap layers L37..39).
//      - Pass 2 keeps every weak tail slot whose expert collides with s_mand[eid]
//        at zero extra DRAM cost ("Free-Ride") with unscaled orthogonal weight
//        (a = 1.0), and drops unshared weak tails via native (pick = -1, wts = 0.0f)
//        to avoid members[maxu, R] overflow and skip both Hadamard rotation and GEMM.
//   2. Regime-Aware Hot-64 Dual-Plane Speculation (HotBP=1..3):
//      - Redirects unshared speculative tail hits on Top-64 Zipf hot experts to
//        their 2.0-bpw K=2 shadow slots [384..447], while protecting Anchor rows,
//        primary slots, and multi-row shared hits (hits >= 2) at exact 3.0-bpw.
//   3. Zero-Sync Single-Graph Mid-Pass Speculative Pruning (IG-DREM L15):
//      - Evaluates a rank-32 bilinear + 64-hidden SiLU MLP survival probe at
//        Layer 15 (using staged EmbedCache row vectors, never raw host-offloaded
//        embed tables) and writes a device-side alive bitmask consumed directly
//        inside Layers 15..39 without host synchronization or CUDA Graph breaks.
//   4. Roofline-Split Prefill E4M3 FP8 Quantizer & Post-Scaler (M >= 128).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// 1. IG-DREM Layer-15 Survival Probe (RMSNorm + Bilinear UV + 64-Hidden MLP)
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) dsv41_igdrem_probe_rms_kernel(
    const __nv_bfloat16* __restrict__ h15,       // [R1, D] bf16 Layer-15 residual stream
    const __nv_bfloat16* __restrict__ ec_round,  // [R1, D] bf16 GPU-staged draft embeddings
    const int32_t* __restrict__ d_parents,       // nullable; [R1] (-1 root, 0..r-1 tree parent)
    float* __restrict__ inv_rms_h,               // [n_draft] fp32
    float* __restrict__ inv_rms_e,               // [n_draft] fp32
    int n_draft, int D
) {
    const int r = blockIdx.x;
    if (r >= n_draft) return;
    const int par = (d_parents != nullptr) ? d_parents[r + 1] : r;
    const int h_idx = (par >= 0 && par <= r) ? par : r;
    const uint4* h4 = reinterpret_cast<const uint4*>(h15 + (size_t)h_idx * D);
    const uint4* e4 = reinterpret_cast<const uint4*>(ec_round + (size_t)(r + 1) * D);
    const int d8 = D >> 3;
    float sh = 0.0f, se = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 hv = h4[i];
        const uint4 ev = e4[i];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* eb = reinterpret_cast<const __nv_bfloat162*>(&ev);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 hf = __bfloat1622float2(hb[j]);
            const float2 ef = __bfloat1622float2(eb[j]);
            sh = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, sh));
            se = fmaf(ef.x, ef.x, fmaf(ef.y, ef.y, se));
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sh += __shfl_down_sync(0xFFFFFFFFu, sh, off);
        se += __shfl_down_sync(0xFFFFFFFFu, se, off);
    }
    __shared__ __align__(16) float s_h[8];
    __shared__ __align__(16) float s_e[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_h[wid] = sh;
        s_e[wid] = se;
    }
    __syncthreads();
    if (wid == 0) {
        float vh = (lane < 8) ? s_h[lane] : 0.0f;
        float ve = (lane < 8) ? s_e[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            vh += __shfl_down_sync(0xFFFFFFFFu, vh, off);
            ve += __shfl_down_sync(0xFFFFFFFFu, ve, off);
        }
        if (lane == 0) {
            inv_rms_h[r] = rsqrtf(vh / static_cast<float>(D) + 1e-6f);
            inv_rms_e[r] = rsqrtf(ve / static_cast<float>(D) + 1e-6f);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) dsv41_igdrem_probe_uv_kernel(
    const __nv_bfloat16* __restrict__ h15,       // [R1, D] bf16
    const __nv_bfloat16* __restrict__ ec_round,  // [R1, D] bf16
    const int32_t* __restrict__ d_parents,       // nullable; [R1]
    const float* __restrict__ inv_rms_h,         // [n_draft] fp32
    const float* __restrict__ inv_rms_e,         // [n_draft] fp32
    const __nv_bfloat16* __restrict__ a_proj,    // [rank, D] bf16
    const __nv_bfloat16* __restrict__ b_proj,    // [rank, D] bf16
    float* __restrict__ uv_prod,                 // [n_draft, rank] fp32
    int n_draft, int D, int rank
) {
    const int r = blockIdx.x;
    const int k = blockIdx.y;
    if (r >= n_draft || k >= rank) return;
    const int par = (d_parents != nullptr) ? d_parents[r + 1] : r;
    const int h_idx = (par >= 0 && par <= r) ? par : r;
    const uint4* h4 = reinterpret_cast<const uint4*>(h15 + (size_t)h_idx * D);
    const uint4* e4 = reinterpret_cast<const uint4*>(ec_round + (size_t)(r + 1) * D);
    const uint4* a4 = reinterpret_cast<const uint4*>(a_proj + (size_t)k * D);
    const uint4* b4 = reinterpret_cast<const uint4*>(b_proj + (size_t)k * D);
    const int d8 = D >> 3;
    float su = 0.0f, sv = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 hv = h4[i], ev = e4[i], av = a4[i], bv = b4[i];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* eb = reinterpret_cast<const __nv_bfloat162*>(&ev);
        const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 hf = __bfloat1622float2(hb[j]), af = __bfloat1622float2(ab[j]);
            const float2 ef = __bfloat1622float2(eb[j]), bf = __bfloat1622float2(bb[j]);
            su = fmaf(hf.x, af.x, fmaf(hf.y, af.y, su));
            sv = fmaf(ef.x, bf.x, fmaf(ef.y, bf.y, sv));
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        su += __shfl_down_sync(0xFFFFFFFFu, su, off);
        sv += __shfl_down_sync(0xFFFFFFFFu, sv, off);
    }
    __shared__ __align__(16) float s_u[8];
    __shared__ __align__(16) float s_v[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_u[wid] = su;
        s_v[wid] = sv;
    }
    __syncthreads();
    if (wid == 0) {
        float vu = (lane < 8) ? s_u[lane] : 0.0f;
        float vv = (lane < 8) ? s_v[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            vu += __shfl_down_sync(0xFFFFFFFFu, vu, off);
            vv += __shfl_down_sync(0xFFFFFFFFu, vv, off);
        }
        if (lane == 0) {
            uv_prod[(size_t)r * rank + k] = (vu * inv_rms_h[r]) * (vv * inv_rms_e[r]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) dsv41_igdrem_probe_decide_kernel(
    const float* __restrict__ uv,          // [n_draft, rank]
    const float* __restrict__ confs,       // [n_draft] drafter logit confidences
    const float* __restrict__ fc1_w,       // [64, rank + 7]
    const float* __restrict__ fc1_b,       // [64]
    const float* __restrict__ fc2_w,       // [64]
    float fc2_b,
    float tau,                             // pruning threshold (e.g. 0.35f)
    int n_draft,
    int r1,
    int rank,
    const int32_t* __restrict__ d_parents, // nullable; [r1]
    float* __restrict__ out_probs,         // nullable; [n_draft]
    int32_t* __restrict__ out_r2,          // nullable; [1] linear surviving prefix
    uint32_t* __restrict__ out_alive_mask  // [1] device alive bitmask (bit 0 always 1)
) {
    __shared__ __align__(16) float s_feat[128];
    __shared__ __align__(16) float s_hid[64];
    __shared__ __align__(16) float s_probs[32];
    __shared__ __align__(16) int32_t s_depth[32];

    const int tid = threadIdx.x;
    if (rank <= 0 || rank > 64) return;
    const int in_dim = rank + 7;
    const float inv_sqrt_r = rsqrtf(static_cast<float>(rank));
    const int max_d = (n_draft < 31) ? n_draft : 31;

    if (tid == 0) {
        s_depth[0] = 0;
        const int lim_r = (r1 < 32) ? r1 : 32;
        for (int r = 1; r < lim_r; ++r) {
            if (d_parents != nullptr) {
                const int p = d_parents[r];
                s_depth[r] = (p >= 0 && p < r) ? (s_depth[p] + 1) : r;
            } else {
                s_depth[r] = r;
            }
        }
    }
    __syncthreads();

    for (int j = 0; j < max_d; ++j) {
        if (tid < rank) {
            s_feat[tid] = uv[(size_t)j * rank + tid];
        }
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f;
            for (int k = 0; k < rank; ++k) dot += s_feat[k];
            s_feat[rank] = dot * inv_sqrt_r;
            s_feat[rank + 1] = confs[j];
            const int d_step = s_depth[j + 1] - 1;
            const int st = (d_step < 0) ? 0 : ((d_step < 4) ? d_step : 4);
            for (int s = 0; s < 5; ++s) s_feat[rank + 2 + s] = (s == st) ? 1.0f : 0.0f;
        }
        __syncthreads();

        float acc = fc1_b[tid];
        const float* wrow = fc1_w + (size_t)tid * in_dim;
        for (int k = 0; k < in_dim; ++k) {
            acc = fmaf(wrow[k], s_feat[k], acc);
        }
        const float silu = acc / (1.0f + expf(-acc));
        s_hid[tid] = silu * fc2_w[tid];
        __syncthreads();

        if (tid == 0) {
            float logit = fc2_b;
            for (int k = 0; k < 64; ++k) logit += s_hid[k];
            const float prob = 1.0f / (1.0f + expf(-logit));
            s_probs[j] = prob;
            if (out_probs != nullptr) out_probs[j] = prob;
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t mask = 1u;  // Anchor Row 0 is ALWAYS alive.
        int r2 = 1;
        if (d_parents == nullptr) {
            for (int j = 0; j < max_d; ++j) {
                if (s_probs[j] < tau) break;
                r2 = j + 2;
                mask |= (1u << (j + 1));
            }
            if (r2 > r1) r2 = r1;
        } else {
            const int lim_r = (r1 < 32) ? r1 : 32;
            for (int r = 1; r < lim_r; ++r) {
                const int p = d_parents[r];
                const bool p_alive = (p >= 0 && p < r) && ((mask & (1u << p)) != 0u);
                if (p_alive && (r - 1 < max_d) && s_probs[r - 1] >= tau) {
                    mask |= (1u << r);
                    r2 = r + 1;
                }
            }
        }
        if (out_r2 != nullptr) *out_r2 = r2;
        if (out_alive_mask != nullptr) *out_alive_mask = mask;
    }
}

// ---------------------------------------------------------------------------
// 2. Coupled Free-Ride Coalesced Top-K + HotBP + Zero-Sync IG-DREM L15 Kernel
// ---------------------------------------------------------------------------
// Single-CTA (256 threads), CUDA-Graph-safe, < 1.5 us per MoE layer.
// Shared expert slot (k == top_k, expert 384) is never modified.
extern "C" __global__ void __launch_bounds__(256) dsv41_coupled_moe_routing_kernel(
    int32_t* __restrict__ pick,                   // [R, slots] routed expert IDs (0..383 -> -1 or 384..447)
    float* __restrict__ wts,                      // [R, slots] router weights (unscaled a = 1.0 on kept slots)
    const int32_t* __restrict__ hot_shadow_map,   // nullable; [384] -> shadow slot 384..447 or -1
    const uint32_t* __restrict__ d_alive_mask,    // nullable; [1] Layer-15 survival bitmask
    int32_t* __restrict__ pick6_out,              // nullable; [R, top_k] optional compact routed-only copy
    float* __restrict__ wts6_out,                 // nullable; [R, top_k]
    const uint64_t* __restrict__ d_anchor_mask,   // nullable; [1] bitmask of Step-0 Anchor rows across streams
    int R, int slots, int top_k,
    int do_igdrem,                                // 1 on Layers >= 15 when probe active
    int do_bitplane,                              // 0=off, 1=HotBP1, 2=HotBP2, 3=Regime-Aware HotBP3
    float tau_full_3bpw_mass,                     // priority-weighted mass floor to remain at 3.0-bpw (0.25f)
    int coalesce_mode,                            // 0=Exact Top-6, 1..4=Free-Ride Coalesced Top-K (R <= 32)
    float coalesce_tau_r0,                        // normalized weight floor for Anchor rows (e.g. 0.115f)
    float coalesce_tau_spec,                      // normalized weight floor for Speculative rows (e.g. 0.155f)
    int coal_anchor_min,                          // guaranteed mandatory top-m for Anchor rows (4 boundary / 3 interior)
    int coal_spec_min,                            // guaranteed mandatory top-m for Spec rows (2 boundary / 1 interior)
    unsigned long long* __restrict__ d_coal_stats // nullable; [3]: [0]=calls, [1]=orig_unique, [2]=kept_unique
) {
    // All shared-memory arrays explicitly 16-byte aligned.
    __shared__ __align__(16) float s_mass[384];
    __shared__ __align__(16) int32_t s_hits[384];
    __shared__ __align__(16) uint32_t s_mand[384];
    __shared__ __align__(16) uint32_t s_orig[384];
    __shared__ __align__(16) float s_row_sum[64];
    __shared__ __align__(16) float s_row_w[64][8];
    __shared__ __align__(16) uint8_t s_anchor_mand[64][8];
    __shared__ __align__(16) int32_t s_red_o[8];
    __shared__ __align__(16) int32_t s_red_k[8];
    __shared__ __align__(16) uint64_t s_amask;
    __shared__ __align__(16) uint32_t s_mask;

    const int tid = threadIdx.x;
    const bool do_coal = (coalesce_mode > 0 && R >= 1 && R <= 32 && top_k > 0 && top_k <= 8);

    if (tid == 0) {
        uint32_t m = 0xFFFFFFFFu;
        if (do_igdrem && d_alive_mask != nullptr) {
            m = (*d_alive_mask) | 1u;  // Anchor row 0 always protected.
        }
        s_mask = m;
        s_amask = (d_anchor_mask != nullptr) ? (*d_anchor_mask | 1ULL) : 1ULL;
    }
    if (do_bitplane > 0 || do_coal) {
        for (int e = tid; e < 384; e += 256) {
            s_mass[e] = 0.0f;
            s_hits[e] = 0;
            s_mand[e] = 0u;
            s_orig[e] = 0u;
        }
    }
    if (do_coal) {
        for (int r = tid; r < R && r < 64; r += 256) {
            float rsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float wk = wts[r * slots + k];
                s_row_w[r][k] = wk;
                if (wk > 0.0f) rsum += wk;
            }
            s_row_sum[r] = (rsum > 1e-8f) ? rsum : 1.0f;
        }
    }
    __syncthreads();

    const uint32_t alive_mask = s_mask;
    const uint64_t amask = s_amask;
    const int total = R * top_k;

    // Pass 1: Zero-Sync IG-DREM dead-row masking (pick = -1, wts = 0.0f)
    // and mandatory expert bitmap construction s_mand[384].
    // Anchor rows (is_anchor) are always alive and decide their own keep mask
    // strictly row-locally (immune to neighboring rows or speculative masking).
    for (int idx = tid; idx < total; idx += 256) {
        const int r = idx / top_k;
        const int k = idx - r * top_k;
        const int pos = r * slots + k;
        const bool is_anchor = (r < 64) ? (((amask >> r) & 1ULL) != 0ULL) : (r == 0);
        const bool alive = is_anchor || (r >= 32) || ((alive_mask & (1u << r)) != 0u);
        if (do_coal && r < 64 && k < 8) {
            s_anchor_mand[r][k] = 0u;
        }
        if (!alive) {
            pick[pos] = -1;
            wts[pos] = 0.0f;
        } else if (do_coal) {
            const int eid = pick[pos];
            if (eid >= 0 && eid < 384) {
                s_orig[eid] = 1u;
                const float wk = s_row_w[r][k];
                int rank = 0;
                for (int j = 0; j < top_k; ++j) {
                    const float wj = s_row_w[r][j];
                    if (wj > wk || (wj == wk && j < k)) ++rank;
                }
                const float w_norm = wk / s_row_sum[r];
                const bool mand = is_anchor
                    ? (rank < coal_anchor_min || w_norm >= coalesce_tau_r0)
                    : (rank < coal_spec_min || w_norm >= coalesce_tau_spec);
                if (is_anchor && r < 64 && k < 8) {
                    s_anchor_mand[r][k] = mand ? 1u : 0u;
                }
                if (mand) {
                    s_mand[eid] = 1u;
                }
            }
        }
    }
    __syncthreads();

    // Pass 2: Row-local keep for Anchor rows; Free-Ride Coalescing for Speculative
    // rows (weak slots colliding with s_mand[eid] == 1 survive with exact unscaled
    // weight a = 1.0; unshared weak tails drop to pick = -1, wts = 0.0f) + HotBP
    // priority-weighted hit/mass tally.
    for (int idx = tid; idx < total; idx += 256) {
        const int r = idx / top_k;
        const int k = idx - r * top_k;
        const int pos = r * slots + k;
        const bool is_anchor = (r < 64) ? (((amask >> r) & 1ULL) != 0ULL) : (r == 0);
        const bool alive = is_anchor || (r >= 32) || ((alive_mask & (1u << r)) != 0u);
        if (!alive) continue;
        int eid = pick[pos];
        float w = wts[pos];
        if (do_coal && eid >= 0 && eid < 384) {
            const bool keep = is_anchor
                ? ((r < 64 && k < 8) ? (s_anchor_mand[r][k] != 0u) : true)
                : (s_mand[eid] != 0u);
            if (!keep) {
                eid = -1;
                w = 0.0f;
                pick[pos] = -1;
                wts[pos] = 0.0f;
            }
        }
        if (do_bitplane > 0 && hot_shadow_map != nullptr && w > 0.0f && eid >= 0 && eid < 384) {
            const bool prot_hi = is_anchor ||
                                 (do_bitplane == 2 && r == 1 && k < 3) ||
                                 (do_bitplane == 3 && r == 1 && k < 4);
            const float prio = prot_hi ? 10.0f : ((k == 0) ? 2.0f : 1.0f);
            atomicAdd(&s_mass[eid], prio * w);
            atomicAdd(&s_hits[eid], 1);
        }
    }
    __syncthreads();

    // Pass 3: HotBP 1/2/3 Dual-Plane redirect for unshared speculative Hot-64
    // tail hits -> 2.0-bpw shadow indices [384..447]. Every is_anchor row (r >= 0)
    // is unconditionally protected at full 3.0-bpw.
    for (int idx = tid; idx < total; idx += 256) {
        const int r = idx / top_k;
        const int k = idx - r * top_k;
        const int pos = r * slots + k;
        int eid = pick[pos];
        const float w = wts[pos];
        const bool is_anchor = (r < 64) ? (((amask >> r) & 1ULL) != 0ULL) : (r == 0);
        if (do_bitplane > 0 && hot_shadow_map != nullptr && R > 1 && !is_anchor && w > 0.0f) {
            const bool prot = (do_bitplane == 1) ? (k == 0) :
                              ((do_bitplane == 2) ? (r == 1 && k < 3) : (r == 1 && k < 4));
            if (!prot) {
                const bool alive = (r >= 32) ? true : ((alive_mask & (1u << r)) != 0u);
                if (alive && eid >= 0 && eid < 384) {
                    const int sh_id = hot_shadow_map[eid];
                    if (sh_id >= 384 && s_hits[eid] == 1 && s_mass[eid] < tau_full_3bpw_mass) {
                        eid = sh_id;
                        pick[pos] = eid;
                    }
                }
            }
        }
        if (pick6_out != nullptr && wts6_out != nullptr) {
            pick6_out[idx] = eid;
            wts6_out[idx] = w;
        }
    }

    // Optional zero-sync atomic counter of original vs surviving unique experts.
    if (do_coal && d_coal_stats != nullptr) {
        int lo = 0, lk = 0;
        for (int e = tid; e < 384; e += 256) {
            lo += static_cast<int>(s_orig[e]);
            lk += static_cast<int>(s_mand[e]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            lo += __shfl_down_sync(0xFFFFFFFFu, lo, off);
            lk += __shfl_down_sync(0xFFFFFFFFu, lk, off);
        }
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            s_red_o[wid] = lo;
            s_red_k[wid] = lk;
        }
        __syncthreads();
        if (wid == 0) {
            int vo = (lane < 8) ? s_red_o[lane] : 0;
            int vk = (lane < 8) ? s_red_k[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                vo += __shfl_down_sync(0xFFFFFFFFu, vo, off);
                vk += __shfl_down_sync(0xFFFFFFFFu, vk, off);
            }
            if (lane == 0) {
                atomicAdd(&d_coal_stats[0], 1ULL);
                atomicAdd(&d_coal_stats[1], static_cast<unsigned long long>(vo));
                atomicAdd(&d_coal_stats[2], static_cast<unsigned long long>(vk));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. Guarded Packed-Tally Top-6 Specialization (30 regs, 1,600 B SMEM)
// ---------------------------------------------------------------------------
// Host dispatcher MUST enforce: top_k == 6, slots >= 6, 1 <= R <= 32,
// coalesce_mode > 0, 256 threads/block. All other shapes (including top_k == 3
// MTP layers or coalesce_mode == 0) fall back to dsv41_coupled_moe_routing_kernel.
// Preserves exact multi-anchor HotBP protection and strictly row-local anchor
// keep decisions.
extern "C" __global__ void __launch_bounds__(256) dsv41_coupled_moe_routing_fast6_kernel(
    int32_t* __restrict__ pick,
    float* __restrict__ wts,
    const int32_t* __restrict__ hot_shadow_map,
    const uint32_t* __restrict__ d_alive_mask,
    int32_t* __restrict__ pick6_out,
    float* __restrict__ wts6_out,
    const uint64_t* __restrict__ d_anchor_mask,
    int R, int slots, int top_k,
    int do_igdrem,
    int do_bitplane,
    float tau_full_3bpw_mass,
    int coalesce_mode,
    float coalesce_tau_r0,
    float coalesce_tau_spec,
    int coal_anchor_min,
    int coal_spec_min,
    unsigned long long* __restrict__ d_coal_stats
) {
    (void)top_k;
    (void)coalesce_mode;
    __shared__ __align__(16) uint32_t tally[384];
    __shared__ __align__(16) int32_t s_red_o[8];
    __shared__ __align__(16) int32_t s_red_k[8];
    const int tid = threadIdx.x;
    for (int i = tid; i < 384; i += 256) tally[i] = 0u;
    const uint32_t live = (do_igdrem && d_alive_mask != nullptr) ? (*d_alive_mask | 1u) : ~0u;
    const uint64_t anchor = (d_anchor_mask != nullptr) ? (*d_anchor_mask | 1ULL) : 1ULL;
    const int r = tid / 6;
    const int k = tid - r * 6;
    const bool valid = (tid < R * 6);
    const int pos = r * slots + k;
    int e = valid ? pick[pos] : -1;
    float w = valid ? wts[pos] : 0.0f;
    const bool is_anchor = valid && (((anchor >> r) & 1ULL) != 0ULL);
    __syncthreads();

    if (valid && !is_anchor && (((live >> r) & 1u) == 0u)) {
        e = -1;
        w = 0.0f;
    }
    bool anchor_keep = false;
    if (e >= 0 && e < 384) {
        float s = 0.0f;
        int rk = 0;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            const float x = wts[r * slots + j];
            if (x > 0.0f) s += x;
            rk += (x > w || (x == w && j < k)) ? 1 : 0;
        }
        const float a = w / ((s > 1e-8f) ? s : 1.0f);
        const bool m = is_anchor
            ? (rk < coal_anchor_min || a >= coalesce_tau_r0)
            : (rk < coal_spec_min || a >= coalesce_tau_spec);
        anchor_keep = is_anchor && m;
        // Pack: bits [16..] = mandatory hits, bits [8..15] = orig presence,
        // bits [0..7] = surviving positive hits (anchors only count if row-locally kept).
        const uint32_t pos_hit = (!is_anchor || m) && (w > 0.0f) ? 1u : 0u;
        atomicAdd(&tally[e], (m ? 65536u : 0u) + 256u + pos_hit);
    }
    __syncthreads();

    if (valid) {
        if (e >= 0 && e < 384) {
            const uint32_t t = tally[e];
            const bool keep = is_anchor ? anchor_keep : ((t >> 16) != 0u);
            if (!keep) {
                e = -1;
                w = 0.0f;
            } else if (do_bitplane > 0 && hot_shadow_map != nullptr && R > 1 && !is_anchor && w > 0.0f && (t & 255u) == 1u) {
                const bool prot = (do_bitplane == 1) ? (k == 0) :
                                  ((do_bitplane == 2) ? (r == 1 && k < 3) : (r == 1 && k < 4));
                const float prio = (k == 0) ? 2.0f : 1.0f;
                const int id = hot_shadow_map[e];
                if (!prot && id >= 384 && prio * w < tau_full_3bpw_mass) {
                    e = id;
                }
            }
        }
        pick[pos] = e;
        wts[pos] = w;
        if (pick6_out != nullptr && wts6_out != nullptr) {
            pick6_out[tid] = e;
            wts6_out[tid] = w;
        }
    }

    if (d_coal_stats != nullptr) {
        int lo = 0, lk = 0;
        for (int ei = tid; ei < 384; ei += 256) {
            lo += (tally[ei] != 0u) ? 1 : 0;
            lk += (tally[ei] >= 65536u) ? 1 : 0;
        }
        for (int off = 16; off > 0; off >>= 1) {
            lo += __shfl_down_sync(0xFFFFFFFFu, lo, off);
            lk += __shfl_down_sync(0xFFFFFFFFu, lk, off);
        }
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            s_red_o[wid] = lo;
            s_red_k[wid] = lk;
        }
        __syncthreads();
        if (wid == 0) {
            int vo = (lane < 8) ? s_red_o[lane] : 0;
            int vk = (lane < 8) ? s_red_k[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                vo += __shfl_down_sync(0xFFFFFFFFu, vo, off);
                vk += __shfl_down_sync(0xFFFFFFFFu, vk, off);
            }
            if (lane == 0) {
                atomicAdd(&d_coal_stats[0], 1ULL);
                atomicAdd(&d_coal_stats[1], static_cast<unsigned long long>(vo));
                atomicAdd(&d_coal_stats[2], static_cast<unsigned long long>(vk));
            }
        }
    }
}

inline void launch_dsv41_coupled_moe_routing(
    int32_t* pick, float* wts,
    const int32_t* hot_shadow_map, const uint32_t* d_alive_mask,
    int32_t* pick6_out, float* wts6_out, const uint64_t* d_anchor_mask,
    int R, int slots, int top_k,
    int do_igdrem, int do_bitplane, float tau_full_3bpw_mass,
    int coalesce_mode, float coalesce_tau_r0, float coalesce_tau_spec,
    int coal_anchor_min, int coal_spec_min,
    unsigned long long* d_coal_stats,
    cudaStream_t stream = 0
) {
    if (top_k == 6 && slots >= 6 && R >= 1 && R <= 32 && coalesce_mode > 0) {
        dsv41_coupled_moe_routing_fast6_kernel<<<1, 256, 0, stream>>>(
            pick, wts, hot_shadow_map, d_alive_mask, pick6_out, wts6_out, d_anchor_mask,
            R, slots, top_k, do_igdrem, do_bitplane, tau_full_3bpw_mass,
            coalesce_mode, coalesce_tau_r0, coalesce_tau_spec, coal_anchor_min, coal_spec_min,
            d_coal_stats);
    } else {
        dsv41_coupled_moe_routing_kernel<<<1, 256, 0, stream>>>(
            pick, wts, hot_shadow_map, d_alive_mask, pick6_out, wts6_out, d_anchor_mask,
            R, slots, top_k, do_igdrem, do_bitplane, tau_full_3bpw_mass,
            coalesce_mode, coalesce_tau_r0, coalesce_tau_spec, coal_anchor_min, coal_spec_min,
            d_coal_stats);
    }
}

// ---------------------------------------------------------------------------
// 3. Roofline-Split Prefill E4M3 FP8 Helpers (M >= 128)
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) dsv41_bf16_to_fp8_rows_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, ldx]
    uint8_t* __restrict__ x_fp8,         // [M, K] E4M3
    float* __restrict__ x_scale,         // [M] fp32 per-row scale
    int M, int K, int ldx
) {
    __shared__ __align__(16) float s_max[8];
    const int m = blockIdx.x;
    if (m >= M) return;

    const __nv_bfloat16* row = x + (size_t)m * ldx;
    float local_max = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float v = fabsf(__bfloat162float(row[k]));
        if (v > local_max) local_max = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (o > local_max) local_max = o;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float gmax = s_max[0];
        for (int w = 1; w < 8; ++w) {
            if (s_max[w] > gmax) gmax = s_max[w];
        }
        const float sc = (gmax > 1e-6f ? gmax : 1e-6f) / 448.0f;
        s_max[0] = sc;
        x_scale[m] = sc;
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_max[0];
    uint8_t* dst = x_fp8 + (size_t)m * K;
    for (int k = threadIdx.x; k < K; k += 256) {
        const float v = __bfloat162float(row[k]) * inv_sc;
        dst[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

extern "C" __global__ void __launch_bounds__(256) dsv41_fp8_post_scale_kernel(
    const float* __restrict__ raw,      // [M, N] FP32 GEMM accumulator
    const float* __restrict__ x_scale,  // [M]
    const float* __restrict__ w_scale,  // [N]
    void* __restrict__ out,             // [M, os] bf16 or f32
    int M, int N, int os, int out_f32
) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;
    const float val = raw[(size_t)m * N + n] * x_scale[m] * w_scale[n];
    if (out_f32) {
        reinterpret_cast<float*>(out)[(size_t)m * os + n] = val;
    } else {
        reinterpret_cast<__nv_bfloat16*>(out)[(size_t)m * os + n] = __float2bfloat16_rn(val);
    }
}
