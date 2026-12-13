#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

// Include exact production P18.3 kernel logic
__device__ __forceinline__ void beast_p183_warp_bitmask_coal_384(
    int32_t* __restrict__ pick, float* __restrict__ wts,
    const int32_t* __restrict__ hot_shadow_map, const uint32_t* __restrict__ d_alive_mask,
    int32_t* __restrict__ pick6_out, float* __restrict__ wts6_out,
    const uint64_t* __restrict__ d_anchor_mask,
    int R, int slots, int top_k, int do_igdrem, int do_bitplane,
    float tau_full_3bpw_mass, float tau_solo,
    int coal_anchor_min, int coal_spec_min, unsigned long long* __restrict__ d_coal_stats
) {
    __shared__ __align__(16) uint32_t s_mask[12];
    __shared__ __align__(16) uint32_t s_hits[384];
    const int tid = threadIdx.x;
    if (tid < 12) s_mask[tid] = 0u;
    for (int i = tid; i < 384; i += 256) s_hits[i] = 0u;
    const uint64_t anchor = d_anchor_mask ? (*d_anchor_mask | 1ull) : 1ull;
    const uint32_t live = (do_igdrem && d_alive_mask) ? ((*d_alive_mask) | (uint32_t)(anchor & 0xFFFFFFFFull) | 1u) : ~0u;
    __syncthreads();
    const bool bypass_coal = (top_k >= 6 && R < 8);
    const int K = (top_k <= 6) ? top_k : 6;
    int e_reg[6]; float w_reg[6]; int rk_reg[6];
    float w_sum_orig = 0.0f; bool is_anchor = false, is_tail = false, row_alive = false;
    if (tid < R && tid < 64) {
        row_alive = (tid >= 32) ? true : (((live >> tid) & 1u) != 0u);
        is_anchor = (d_anchor_mask != nullptr) ? (((anchor >> tid) & 1ull) != 0ull) : false;
        const bool is_d1 = (!is_anchor && tid >= 1 && d_anchor_mask != nullptr) ? (((anchor >> (tid - 1)) & 1ull) != 0ull) : false;
        is_tail = (d_anchor_mask != nullptr) && (!is_anchor && !is_d1);
        if (!row_alive) {
            for (int k = 0; k < 6; ++k) { e_reg[k] = -1; w_reg[k] = 0.0f; rk_reg[k] = k; }
        } else {
            const int base = tid * slots;
            for (int k = 0; k < 6; ++k) {
                if (k < K) { e_reg[k] = pick[base + k]; w_reg[k] = wts[base + k]; if (w_reg[k] > 0.0f) w_sum_orig += w_reg[k]; }
                else { e_reg[k] = -1; w_reg[k] = 0.0f; }
            }
            for (int k = 0; k < 6; ++k) {
                int rk = 0;
                if (k < K) {
                    const float wk = w_reg[k];
                    for (int j = 0; j < 6; ++j) if (j < K) { const float wj = w_reg[j]; rk += (wj > wk || (wj == wk && j < k)); }
                }
                rk_reg[k] = rk;
            }
            if (!bypass_coal) {
                const int n_anc = (top_k >= 6 && is_tail) ? coal_spec_min : coal_anchor_min;
                for (int k = 0; k < 6; ++k) if (k < K && rk_reg[k] < n_anc) {
                    const int eid = e_reg[k];
                    if (eid >= 0 && eid < 384) atomicOr(&s_mask[eid >> 5], 1u << (eid & 31));
                }
            }
        }
    }
    __syncthreads();
    if (tid < R && tid < 64) {
        if (row_alive && !bypass_coal) {
            const int n_anc = (top_k >= 6 && is_tail) ? coal_spec_min : coal_anchor_min;
            const float thresh = (top_k >= 6 && is_tail) ? 1.0f : tau_solo;
            const float inv_orig = (w_sum_orig > 1e-8f) ? (1.0f / w_sum_orig) : 1.0f;
            float w_kept = 0.0f;
            for (int k = 0; k < 6; ++k) if (k < K) {
                const int eid = e_reg[k];
                const float wn = w_reg[k] * inv_orig;
                const bool in_mask = (eid >= 0 && eid < 384) && ((s_mask[eid >> 5] & (1u << (eid & 31))) != 0u);
                const bool keep = (rk_reg[k] < n_anc) || in_mask || (wn >= thresh);
                if (!keep) { e_reg[k] = -1; w_reg[k] = 0.0f; } else { w_kept += w_reg[k]; }
            }
            if (w_kept > 1e-8f && w_kept < w_sum_orig) {
                const float scale = w_sum_orig / w_kept;
                for (int k = 0; k < 6; ++k) if (k < K && e_reg[k] >= 0) w_reg[k] *= scale;
            }
        }
        if (row_alive && do_bitplane > 0 && hot_shadow_map != nullptr) {
            for (int k = 0; k < 6; ++k) if (k < K && e_reg[k] >= 0 && e_reg[k] < 384 && w_reg[k] > 0.0f) atomicAdd(&s_hits[e_reg[k]], 1u);
        }
    }
    __syncthreads();
    if (tid < R && tid < 64) {
        const int base = tid * slots;
        const bool can_shadow = row_alive && (do_bitplane > 0) && (hot_shadow_map != nullptr) && !is_anchor && (top_k >= 6);
        for (int k = 0; k < 6; ++k) if (k < K) {
            int eid = e_reg[k]; const float wk = w_reg[k];
            if (can_shadow && eid >= 0 && eid < 384 && wk > 0.0f && s_hits[eid] == 1u) {
                const float prio = (rk_reg[k] == 0) ? 2.0f : 1.0f;
                const int sh_id = hot_shadow_map[eid];
                if (sh_id >= 384 && prio * (wk / ((w_sum_orig > 1e-8f) ? w_sum_orig : 1.0f)) < tau_full_3bpw_mass) eid = sh_id;
            }
            pick[base + k] = eid; wts[base + k] = wk;
            if (pick6_out && wts6_out) { pick6_out[tid * K + k] = eid; wts6_out[tid * K + k] = wk; }
        }
    }
}

__global__ void test_launch(
    int32_t* pick, float* wts, const int32_t* hmap, const uint64_t* amask,
    int R, int slots, int top_k, int do_bp, float tau_solo, int am, int sm
) {
    beast_p183_warp_bitmask_coal_384(pick, wts, hmap, nullptr, nullptr, nullptr, amask, R, slots, top_k, 0, do_bp, 0.25f, tau_solo, am, sm, nullptr);
}

int main() {
    int32_t *d_pick, *d_hmap; float *d_wts; uint64_t *d_amask;
    cudaMalloc(&d_pick, 32 * 7 * 4); cudaMalloc(&d_wts, 32 * 7 * 4);
    cudaMalloc(&d_hmap, 384 * 4); cudaMalloc(&d_amask, 8);
    std::vector<int32_t> hmap(384, -1);
    for (int i = 0; i < 64; ++i) hmap[i] = 384 + i;
    cudaMemcpy(d_hmap, hmap.data(), 384 * 4, cudaMemcpyHostToDevice);

    // Test 1: C1 bypass (R=4 < 8) -> 0 experts dropped
    std::vector<int32_t> pick(32 * 7, -1); std::vector<float> wts(32 * 7, 0.0f);
    for (int r = 0; r < 4; ++r) for (int k = 0; k < 6; ++k) { pick[r*7+k] = 100 + r*6 + k; wts[r*7+k] = 0.5f / (k + 1); }
    uint64_t am1 = 1ull;
    cudaMemcpy(d_pick, pick.data(), 32*7*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, wts.data(), 32*7*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_amask, &am1, 8, cudaMemcpyHostToDevice);
    test_launch<<<1, 256>>>(d_pick, d_wts, d_hmap, d_amask, 4, 7, 6, 0, 0.065f, 4, 2);
    cudaDeviceSynchronize();
    std::vector<int32_t> out_p(32 * 7); std::vector<float> out_w(32 * 7);
    cudaMemcpy(out_p.data(), d_pick, 32*7*4, cudaMemcpyDeviceToHost);
    for (int r = 0; r < 4; ++r) for (int k = 0; k < 6; ++k) if (out_p[r*7+k] != pick[r*7+k]) { printf("FAIL C1 bypass!\n"); return 1; }

    // Test 2: C8 M=32 (8 lanes x 4 tokens, anchor bits 0,4,8,12,16,20,24,28)
    // Verify: (a) depth 2..3 tail experts unshared are dropped (union-locked), (b) weight sum preserved, (c) anchors NEVER redirected to 2-bit shadow >=384!
    uint64_t am8 = 0;
    for (int l = 0; l < 8; ++l) am8 |= (1ull << (l * 4));
    for (int r = 0; r < 32; ++r) {
        for (int k = 0; k < 6; ++k) {
            pick[r*7+k] = (k < 2) ? (r % 8) : (64 + r * 6 + k); // unique unshared tail experts >= 64
            if (r % 4 == 0 && k == 5) pick[r*7+k] = 10 + (r/4); // hot shadow candidate on anchor row -> MUST NOT redirect!
            wts[r*7+k] = (k == 0) ? 0.50f : (k == 1) ? 0.25f : (k == 2) ? 0.10f : (k == 3) ? 0.08f : (k == 4) ? 0.04f : 0.03f;
        }
    }
    cudaMemcpy(d_pick, pick.data(), 32*7*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, wts.data(), 32*7*4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_amask, &am8, 8, cudaMemcpyHostToDevice);
    test_launch<<<1, 256>>>(d_pick, d_wts, d_hmap, d_amask, 32, 7, 6, 3, 0.065f, 4, 2);
    cudaDeviceSynchronize();
    cudaMemcpy(out_p.data(), d_pick, 32*7*4, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_w.data(), d_wts, 32*7*4, cudaMemcpyDeviceToHost);
    int dropped_tail = 0;
    for (int r = 0; r < 32; ++r) {
        float s = 0.0f;
        for (int k = 0; k < 6; ++k) {
            s += out_w[r*7+k];
            if (r % 4 == 0 && out_p[r*7+k] >= 384) { printf("FAIL anchor shadow leak r=%d k=%d\n", r, k); return 1; }
            if ((r % 4 >= 2) && k >= 2 && out_p[r*7+k] == -1) dropped_tail++;
        }
        if (fabsf(s - 1.0f) > 1e-4f) { printf("FAIL renorm r=%d sum=%f\n", r, s); return 1; }
    }
    if (dropped_tail < 60) { printf("FAIL union-lock dropped_tail=%d\n", dropped_tail); return 1; }
    printf("P183_COAL384_UNIT_PASS c1_exact=OK union_lock_dropped=%d/64 renorm=OK anchor_protected=OK\n", dropped_tail);
    return 0;
}
