// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
// Portable CUDA Overdrive v2 Core:
//   1. beast_coupled_moe_routing_kernel<NUM_EXPERTS, TOP_K>
//      - STRICT_VERIFY=1: 100% unpruned exact Top-K on every target verify row
//      - STRICT_VERIFY=0: fixed multi-anchor speed mode (row-local anchor keep decisions +
//        unconditional anchor protection from HotBP shadowing across ALL anchor rows r>=0!)
//      - Fast-path specialization guarded strictly behind top_k==6 && slots>=6 && R in [1,32] && coal>0
//   2. beast_chunk_target_logprob_kernel
//      - 1-block-per-row chunked exact local (max, sum_exp, target_logit) over vocab shard
//      - Enables 32K+ /v1/completions echo=true logprobs with only ~33 MiB scratch per rank!
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ void beast_coupled_moe_routing_fast384_k6(
    int32_t* __restrict__ pick,
    float* __restrict__ wts,
    const int32_t* __restrict__ hot_shadow_map,
    const uint32_t* __restrict__ d_alive_mask,
    int32_t* __restrict__ pick6_out,
    float* __restrict__ wts6_out,
    const uint64_t* __restrict__ d_anchor_mask,
    int R, int slots, int do_igdrem, int do_bitplane,
    float tau_full_3bpw_mass,
    float coalesce_tau_r0, float coalesce_tau_spec,
    int coal_anchor_min, int coal_spec_min,
    unsigned long long* __restrict__ d_coal_stats
) {
    // tally[e] packs: bits[16..31]=mandatory_hits, bits[8..15]=total_live_members, bits[0..7]=kept_pos_hits
    __shared__ __align__(16) uint32_t tally[384];
    __shared__ __align__(16) int32_t s_red_o[8];
    __shared__ __align__(16) int32_t s_red_k[8];
    const int tid = threadIdx.x;
    for (int i = tid; i < 384; i += 256) tally[i] = 0u;
    const uint64_t anchor = d_anchor_mask ? (*d_anchor_mask | 1ull) : 1ull;
    // Anchors are ALWAYS alive (IG-DREM never masks any anchor row across multi-window C4/C8 rounds!)
    const uint32_t live = (do_igdrem && d_alive_mask) ? ((*d_alive_mask) | (uint32_t)(anchor & 0xFFFFFFFFull) | 1u) : ~0u;
    const int r = tid / 6;
    const int k = tid % 6;
    const bool valid = (tid < R * 6);
    const int pos = r * slots + k;
    int e = valid ? pick[pos] : -1;
    float w = valid ? wts[pos] : 0.0f;
    const bool is_anchor = (r < 64) ? (((anchor >> r) & 1ull) != 0ull) : false;
    __syncthreads();

    if (valid && r < 32 && (((live >> r) & 1u) == 0u)) {
        e = -1;
        w = 0.0f;
    }
    bool row_local_keep = false;
    if (e >= 0 && e < 384) {
        float s = 0.0f;
        int rk = 0;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            const float x = wts[r * slots + j];
            if (x > 0.0f) s += x;
            rk += (x > w || (x == w && j < k));
        }
        const float a = w / ((s > 1e-8f) ? s : 1.0f);
        const bool m = is_anchor ? (rk < coal_anchor_min || a >= coalesce_tau_r0)
                                 : (rk < coal_spec_min || a >= coalesce_tau_spec);
        row_local_keep = m;
        atomicAdd(&tally[e], (m ? 65536u : 0u) + 256u);
    }
    __syncthreads();

    bool kept = false;
    if (valid && e >= 0 && e < 384) {
        const uint32_t t = tally[e];
        // CRITICAL FIX (probe.cu t0..t3): Anchor keep decision is STRICTLY row-local!
        kept = is_anchor ? row_local_keep : ((t >> 16) != 0u);
        if (!kept) {
            e = -1;
            w = 0.0f;
        } else if (w > 0.0f) {
            atomicAdd(&tally[e], 1u);
        }
    }
    __syncthreads();

    // CRITICAL FIX (probe.cu t4..t5): EVERY anchor row (is_anchor == true, r >= 0) unconditionally protected!
    if (valid) {
        if (kept && do_bitplane > 0 && hot_shadow_map != nullptr && !is_anchor && w > 0.0f && e >= 0 && e < 384) {
            const uint32_t t = tally[e];
            if ((t & 255u) == 1u) {
                const bool prot = (do_bitplane == 1) ? (k == 0)
                                : ((do_bitplane == 2) ? (r == 1 && k < 3) : (r == 1 && k < 4));
                const float prio = prot ? 10.0f : ((k == 0) ? 2.0f : 1.0f);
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
        for (int i = tid; i < 384; i += 256) {
            const uint32_t t = tally[i];
            lo += ((t >> 8) != 0u);
            lk += ((t & 255u) != 0u);
        }
        for (int off = 16; off > 0; off >>= 1) {
            lo += __shfl_down_sync(0xFFFFFFFFu, lo, off);
            lk += __shfl_down_sync(0xFFFFFFFFu, lk, off);
        }
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) { s_red_o[wid] = lo; s_red_k[wid] = lk; }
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
                atomicAdd(&d_coal_stats[1], (unsigned long long)vo);
                atomicAdd(&d_coal_stats[2], (unsigned long long)vk);
            }
        }
    }
}

template <int NUM_EXPERTS, int MAX_TOPK>
__device__ void beast_coupled_moe_routing_generic(
    int32_t* __restrict__ pick,
    float* __restrict__ wts,
    const int32_t* __restrict__ hot_shadow_map,
    const uint32_t* __restrict__ d_alive_mask,
    int32_t* __restrict__ pick_out,
    float* __restrict__ wts_out,
    const uint64_t* __restrict__ d_anchor_mask,
    int R, int slots, int top_k,
    int do_igdrem, int do_bitplane,
    float tau_full_3bpw_mass,
    int coalesce_mode,
    float coalesce_tau_r0, float coalesce_tau_spec,
    int coal_anchor_min, int coal_spec_min,
    int strict_verify,
    unsigned long long* __restrict__ d_coal_stats
) {
    const int tid = threadIdx.x;
    const int total = R * top_k;
    if (strict_verify) {
        if (pick_out != nullptr && wts_out != nullptr) {
            for (int idx = tid; idx < total; idx += 256) {
                const int r = idx / top_k;
                const int k = idx - r * top_k;
                const int pos = r * slots + k;
                pick_out[idx] = pick[pos];
                wts_out[idx] = wts[pos];
            }
        }
        return;
    }

    __shared__ __align__(16) float s_mass[NUM_EXPERTS];
    __shared__ __align__(16) int32_t s_hits[NUM_EXPERTS];
    __shared__ __align__(16) uint32_t s_mand[NUM_EXPERTS];
    __shared__ __align__(16) uint32_t s_orig[NUM_EXPERTS];
    __shared__ __align__(16) float s_row_sum[64];
    __shared__ __align__(16) float s_row_w[64][MAX_TOPK];
    __shared__ __align__(16) int32_t s_red_o[8];
    __shared__ __align__(16) int32_t s_red_k[8];
    __shared__ __align__(16) uint64_t s_amask;
    __shared__ __align__(16) uint32_t s_mask;

    const bool do_coal = (coalesce_mode > 0 && R >= 1 && R <= 32 && top_k > 0 && top_k <= MAX_TOPK);
    if (tid == 0) {
        const uint64_t am = (d_anchor_mask != nullptr) ? (*d_anchor_mask | 1ULL) : 1ULL;
        s_amask = am;
        uint32_t m = 0xFFFFFFFFu;
        if (do_igdrem && d_alive_mask != nullptr) {
            m = (*d_alive_mask) | (uint32_t)(am & 0xFFFFFFFFULL) | 1u;
        }
        s_mask = m;
    }
    if (do_bitplane > 0 || do_coal) {
        for (int e = tid; e < NUM_EXPERTS; e += 256) {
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

    for (int idx = tid; idx < total; idx += 256) {
        const int r = idx / top_k;
        const int k = idx - r * top_k;
        const int pos = r * slots + k;
        const bool alive = (r >= 32) ? true : ((alive_mask & (1u << r)) != 0u);
        if (!alive) {
            pick[pos] = -1;
            wts[pos] = 0.0f;
        } else if (do_coal) {
            const int eid = pick[pos];
            if (eid >= 0 && eid < NUM_EXPERTS) {
                s_orig[eid] = 1u;
                const float wk = s_row_w[r][k];
                int rank = 0;
                for (int j = 0; j < top_k; ++j) {
                    const float wj = s_row_w[r][j];
                    if (wj > wk || (wj == wk && j < k)) ++rank;
                }
                const float w_norm = wk / s_row_sum[r];
                const bool is_anchor = (r < 64) ? (((amask >> r) & 1ULL) != 0ULL) : false;
                const bool mand = is_anchor
                    ? (rank < coal_anchor_min || w_norm >= coalesce_tau_r0)
                    : (rank < coal_spec_min || w_norm >= coalesce_tau_spec);
                if (mand) s_mand[eid] = 1u;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += 256) {
        const int r = idx / top_k;
        const int k = idx - r * top_k;
        const int pos = r * slots + k;
        const bool alive = (r >= 32) ? true : ((alive_mask & (1u << r)) != 0u);
        if (!alive) continue;
        int eid = pick[pos];
        float w = wts[pos];
        const bool is_anchor = (r < 64) ? (((amask >> r) & 1ULL) != 0ULL) : false;
        if (do_coal && eid >= 0 && eid < NUM_EXPERTS) {
            bool keep = false;
            if (is_anchor) {
                const float wk = s_row_w[r][k];
                int rank = 0;
                for (int j = 0; j < top_k; ++j) {
                    const float wj = s_row_w[r][j];
                    if (wj > wk || (wj == wk && j < k)) ++rank;
                }
                const float w_norm = wk / s_row_sum[r];
                keep = (rank < coal_anchor_min || w_norm >= coalesce_tau_r0);
            } else {
                keep = (s_mand[eid] != 0u);
            }
            if (!keep) {
                eid = -1;
                w = 0.0f;
                pick[pos] = -1;
                wts[pos] = 0.0f;
            }
        }
        if (do_bitplane > 0 && hot_shadow_map != nullptr && w > 0.0f && eid >= 0 && eid < NUM_EXPERTS) {
            const bool prot_hi = is_anchor ||
                                 (do_bitplane == 2 && r == 1 && k < 3) ||
                                 (do_bitplane == 3 && r == 1 && k < 4);
            const float prio = prot_hi ? 10.0f : ((k == 0) ? 2.0f : 1.0f);
            atomicAdd(&s_mass[eid], prio * w);
            atomicAdd(&s_hits[eid], 1);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < total; idx += 256) {
        const int r = idx / top_k;
        const int k = idx - r * top_k;
        const int pos = r * slots + k;
        int eid = pick[pos];
        const float w = wts[pos];
        const bool is_anchor = (r < 64) ? (((amask >> r) & 1ULL) != 0ULL) : false;
        if (do_bitplane > 0 && hot_shadow_map != nullptr && R > 1 && !is_anchor && w > 0.0f) {
            const bool prot = (do_bitplane == 1) ? (k == 0) :
                              ((do_bitplane == 2) ? (r == 1 && k < 3) : (r == 1 && k < 4));
            if (!prot) {
                const bool alive = (r >= 32) ? true : ((alive_mask & (1u << r)) != 0u);
                if (alive && eid >= 0 && eid < NUM_EXPERTS) {
                    const int sh_id = hot_shadow_map[eid];
                    if (sh_id >= NUM_EXPERTS && s_hits[eid] == 1 && s_mass[eid] < tau_full_3bpw_mass) {
                        eid = sh_id;
                        pick[pos] = eid;
                    }
                }
            }
        }
        if (pick_out != nullptr && wts_out != nullptr) {
            pick_out[idx] = eid;
            wts_out[idx] = w;
        }
    }

    if (do_coal && d_coal_stats != nullptr) {
        int lo = 0, lk = 0;
        for (int e = tid; e < NUM_EXPERTS; e += 256) {
            lo += (int)s_orig[e];
            lk += (int)s_mand[e];
        }
        for (int off = 16; off > 0; off >>= 1) {
            lo += __shfl_down_sync(0xFFFFFFFFu, lo, off);
            lk += __shfl_down_sync(0xFFFFFFFFu, lk, off);
        }
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) { s_red_o[wid] = lo; s_red_k[wid] = lk; }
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
                atomicAdd(&d_coal_stats[1], (unsigned long long)vo);
                atomicAdd(&d_coal_stats[2], (unsigned long long)vk);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) beast_dsv41_coupled_moe_routing_kernel(
    int32_t* __restrict__ pick, float* __restrict__ wts,
    const int32_t* __restrict__ hot_shadow_map, const uint32_t* __restrict__ d_alive_mask,
    int32_t* __restrict__ pick6_out, float* __restrict__ wts6_out,
    const uint64_t* __restrict__ d_anchor_mask,
    int R, int slots, int top_k, int do_igdrem, int do_bitplane,
    float tau_full_3bpw_mass, int coalesce_mode,
    float coalesce_tau_r0, float coalesce_tau_spec,
    int coal_anchor_min, int coal_spec_min,
    unsigned long long* __restrict__ d_coal_stats
) {
    const int strict_verify = (coalesce_mode < 0) ? 1 : 0;
    if (!strict_verify && top_k == 6 && slots >= 6 && R >= 1 && R <= 32 && coalesce_mode > 0) {
        beast_coupled_moe_routing_fast384_k6(
            pick, wts, hot_shadow_map, d_alive_mask, pick6_out, wts6_out, d_anchor_mask,
            R, slots, do_igdrem, do_bitplane, tau_full_3bpw_mass,
            coalesce_tau_r0, coalesce_tau_spec, coal_anchor_min, coal_spec_min, d_coal_stats
        );
        return;
    }
    beast_coupled_moe_routing_generic<384, 8>(
        pick, wts, hot_shadow_map, d_alive_mask, pick6_out, wts6_out, d_anchor_mask,
        R, slots, top_k, do_igdrem, do_bitplane, tau_full_3bpw_mass,
        strict_verify ? 0 : coalesce_mode, coalesce_tau_r0, coalesce_tau_spec,
        coal_anchor_min, coal_spec_min, strict_verify, d_coal_stats
    );
}

extern "C" __global__ void __launch_bounds__(256) beast_glm53_coupled_moe_routing_kernel(
    int32_t* __restrict__ pick, float* __restrict__ wts,
    const uint32_t* __restrict__ d_alive_mask, const uint64_t* __restrict__ d_anchor_mask,
    int R, int slots, int top_k, int do_igdrem, int coalesce_mode,
    float coalesce_tau_r0, float coalesce_tau_spec,
    int coal_anchor_min, int coal_spec_min, int strict_verify,
    unsigned long long* __restrict__ d_coal_stats
) {
    beast_coupled_moe_routing_generic<288, 8>(
        pick, wts, nullptr, d_alive_mask, nullptr, nullptr, d_anchor_mask,
        R, slots, top_k, do_igdrem, 0, 0.0f,
        coalesce_mode, coalesce_tau_r0, coalesce_tau_spec,
        coal_anchor_min, coal_spec_min, strict_verify, d_coal_stats
    );
}

extern "C" __global__ void __launch_bounds__(256) beast_qwen4_coupled_moe_routing_kernel(
    int32_t* __restrict__ pick, float* __restrict__ wts,
    const uint32_t* __restrict__ d_alive_mask, const uint64_t* __restrict__ d_anchor_mask,
    int R, int slots, int top_k, int do_igdrem, int coalesce_mode,
    float coalesce_tau_r0, float coalesce_tau_spec,
    int coal_anchor_min, int coal_spec_min, int strict_verify,
    unsigned long long* __restrict__ d_coal_stats
) {
    beast_coupled_moe_routing_generic<256, 8>(
        pick, wts, nullptr, d_alive_mask, nullptr, nullptr, d_anchor_mask,
        R, slots, top_k, do_igdrem, 0, 0.0f,
        coalesce_mode, coalesce_tau_r0, coalesce_tau_spec,
        coal_anchor_min, coal_spec_min, strict_verify, d_coal_stats
    );
}

extern "C" __global__ void __launch_bounds__(256) beast_chunk_target_logprob_kernel(
    const float* __restrict__ logits,
    unsigned long long ld,
    int n,
    int vocab_lo,
    const int32_t* __restrict__ target_ids,
    float* __restrict__ out_stats
) {
    const int row_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* row = logits + (unsigned long long)row_idx * ld;
    const float ninf = -__int_as_float(0x7f800000);

    __shared__ float s_buf[8];
    float lmax = ninf;
    for (int c = tid; c < n; c += 256) {
        const float v = row[c];
        if (v == v && v > lmax) lmax = v;
    }
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0) s_buf[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_buf[lane] : ninf;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) s_buf[0] = m;
    }
    __syncthreads();
    const float rmax = s_buf[0];

    double lsum = 0.0;
    for (int c = tid; c < n; c += 256) {
        const float v = row[c];
        if (v == v) {
            const double d = (double)v - (double)rmax;
            if (d > -745.0) lsum += exp(d);
        }
    }
    __shared__ double s_dsum[8];
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    if (lane == 0) s_dsum[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        double sm = (lane < 8) ? s_dsum[lane] : 0.0;
        for (int off = 4; off > 0; off >>= 1) sm += __shfl_down_sync(0xFFFFFFFFu, sm, off);
        if (lane == 0) {
            const int tgt = target_ids[row_idx];
            float tval = ninf;
            if (tgt >= vocab_lo && tgt < vocab_lo + n) {
                tval = row[tgt - vocab_lo];
            }
            float* o = out_stats + row_idx * 4;
            o[0] = rmax;
            o[1] = (float)sm;
            o[2] = tval;
            o[3] = 0.0f;
        }
    }
}

