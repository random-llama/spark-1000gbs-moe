// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// smoke_coalesced_topk.cu
// Verifies dsv41_coupled_moe_routing_kernel under compute-sanitizer:
//   1. Two-Pass s_mand[384] Free-Ride bitmap across R in {1, 6, 16, 32}
//   2. Exact unscaled orthogonal router weights (a = 1.0) on kept & free-ride slots
//   3. Boundary protection (L0, L1, L37..39: Coal3 r0=4, sp=2) vs Interior Coal4 (L2..36: r0=3, sp=1)
//   4. Native pick = -1, wts = 0.0f drop (verifying zero duplicate-expert members[maxu, R] overflow)
//   5. Regime-Aware HotBP=3 shadow redirection (Hot-64 -> [384..447]) preserving anchors & shared hits.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <set>
#include <vector>

#include "dsv41_coupled_moe_routing.cuh"

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static void run_case(int R, int is_interior, uint32_t alive_mask, uint64_t anchor_mask) {
    const int slots = 7;  // 6 routed + 1 shared expert (slot 6 = expert 384)
    const int top_k = 6;
    const float tau0 = is_interior ? 0.115f : 0.105f;
    const float taus = is_interior ? 0.155f : 0.150f;
    const int amin = is_interior ? 3 : 4;
    const int smin = is_interior ? 1 : 2;

    std::vector<int32_t> h_pick(R * slots);
    std::vector<float> h_wts(R * slots);
    std::vector<int32_t> h_hot(384, -1);
    for (int e = 0; e < 64; ++e) h_hot[e * 5] = 384 + e;

    // Deterministic routing with deliberate Free-Ride collisions onto Row 0's mandatory experts 10 & 11.
    for (int r = 0; r < R; ++r) {
        const int base_e = (r == 0) ? 10 : (20 + r * 7);
        const float ws[6] = {0.36f, 0.24f, 0.16f, 0.10f, 0.08f, 0.06f};
        for (int k = 0; k < top_k; ++k) {
            int eid = (base_e + k) % 384;
            if (r >= 1 && k == 4) eid = 10;  // Free-Ride collision on mandatory expert 10
            if (r >= 1 && k == 5) eid = 11;  // Free-Ride collision on mandatory expert 11
            h_pick[r * slots + k] = eid;
            h_wts[r * slots + k] = ws[k];
        }
        h_pick[r * slots + 6] = 384;
        h_wts[r * slots + 6] = 1.0f;
    }

    // Exact CPU reference (with strictly row-local Anchor keep and multi-anchor protection)
    std::vector<int> mand(384, 0), orig(384, 0);
    std::vector<std::vector<int>> anc_mand(R, std::vector<int>(top_k, 0));
    std::vector<int32_t> ref_pick = h_pick;
    std::vector<float> ref_wts = h_wts;
    for (int r = 0; r < R; ++r) {
        const bool is_anc = ((anchor_mask >> r) & 1ULL) != 0ULL;
        const bool alive = is_anc || (r >= 32) || (((alive_mask >> r) & 1u) != 0u);
        if (!alive) {
            for (int k = 0; k < top_k; ++k) {
                ref_pick[r * slots + k] = -1;
                ref_wts[r * slots + k] = 0.0f;
            }
            continue;
        }
        float rsum = 0.0f;
        for (int k = 0; k < top_k; ++k) rsum += h_wts[r * slots + k];
        for (int k = 0; k < top_k; ++k) {
            const int eid = h_pick[r * slots + k];
            orig[eid] = 1;
            int rk = 0;
            for (int j = 0; j < top_k; ++j) {
                if (h_wts[r * slots + j] > h_wts[r * slots + k] ||
                    (h_wts[r * slots + j] == h_wts[r * slots + k] && j < k)) {
                    ++rk;
                }
            }
            const float wn = h_wts[r * slots + k] / rsum;
            const bool m = is_anc ? (rk < amin || wn >= tau0) : (rk < smin || wn >= taus);
            if (is_anc && m) anc_mand[r][k] = 1;
            if (m) mand[eid] = 1;
        }
    }
    for (int r = 0; r < R; ++r) {
        const bool is_anc = ((anchor_mask >> r) & 1ULL) != 0ULL;
        const bool alive = is_anc || (r >= 32) || (((alive_mask >> r) & 1u) != 0u);
        if (!alive) continue;
        for (int k = 0; k < top_k; ++k) {
            const int eid = ref_pick[r * slots + k];
            const bool keep = is_anc ? (anc_mand[r][k] != 0) : (mand[eid] != 0);
            if (eid >= 0 && !keep) {
                ref_pick[r * slots + k] = -1;
                ref_wts[r * slots + k] = 0.0f;
            }
        }
    }

    int32_t *d_pick = nullptr, *d_hot = nullptr;
    float *d_wts = nullptr;
    uint32_t *d_alive = nullptr;
    uint64_t *d_anc = nullptr;
    unsigned long long *d_stats = nullptr;
    CK(cudaMalloc(&d_pick, R * slots * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts, R * slots * sizeof(float)));
    CK(cudaMalloc(&d_hot, 384 * sizeof(int32_t)));
    CK(cudaMalloc(&d_alive, sizeof(uint32_t)));
    CK(cudaMalloc(&d_anc, sizeof(uint64_t)));
    CK(cudaMalloc(&d_stats, 3 * sizeof(unsigned long long)));

    CK(cudaMemcpy(d_pick, h_pick.data(), R * slots * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wts, h_wts.data(), R * slots * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hot, h_hot.data(), 384 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_alive, &alive_mask, sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anc, &anchor_mask, sizeof(uint64_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_stats, 0, 3 * sizeof(unsigned long long)));

    dsv41_coupled_moe_routing_kernel<<<1, 256>>>(
        d_pick, d_wts, d_hot, d_alive, nullptr, nullptr, d_anc,
        R, slots, top_k, 1, 3, 0.25f,
        4, tau0, taus, amin, smin, d_stats
    );
    CK(cudaDeviceSynchronize());

    std::vector<int32_t> out_pick(R * slots);
    std::vector<float> out_wts(R * slots);
    unsigned long long h_stats[3] = {0, 0, 0};
    CK(cudaMemcpy(out_pick.data(), d_pick, R * slots * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_wts.data(), d_wts, R * slots * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost));

    int ref_o = 0, ref_k = 0;
    for (int e = 0; e < 384; ++e) {
        ref_o += orig[e];
        ref_k += mand[e];
    }
    if ((int)h_stats[0] != 1 || (int)h_stats[1] != ref_o || (int)h_stats[2] != ref_k) {
        fprintf(stderr, "FAIL stats R=%d int=%d got=(%llu,%llu,%llu) ref=(1,%d,%d)\n",
                R, is_interior, h_stats[0], h_stats[1], h_stats[2], ref_o, ref_k);
        exit(1);
    }

    // Verify members[maxu, R] safety: no expert ID appears more than once in the same row,
    // and total occurrences across rows for every expert <= R!
    std::vector<int> expert_counts(448, 0);
    for (int r = 0; r < R; ++r) {
        if (out_pick[r * slots + 6] != 384 || out_wts[r * slots + 6] != 1.0f) {
            fprintf(stderr, "FAIL shared expert slot 6 corrupted at r=%d\n", r);
            exit(1);
        }
        std::set<int> row_seen;
        for (int k = 0; k < top_k; ++k) {
            const int p = out_pick[r * slots + k];
            const float w = out_wts[r * slots + k];
            const int rp = ref_pick[r * slots + k];
            const float rw = ref_wts[r * slots + k];
            if (fabsf(w - rw) > 1e-6f) {
                fprintf(stderr, "FAIL weight mismatch R=%d int=%d r=%d k=%d got=%.5f ref=%.5f\n", R, is_interior, r, k, w, rw);
                exit(1);
            }
            if (rp == -1 && p != -1) {
                fprintf(stderr, "FAIL drop mismatch R=%d int=%d r=%d k=%d got=%d ref=-1\n", R, is_interior, r, k, p);
                exit(1);
            }
            if (rp >= 0 && p != rp && !(p >= 384 && p == h_hot[rp])) {
                fprintf(stderr, "FAIL eid mismatch R=%d int=%d r=%d k=%d got=%d ref=%d\n", R, is_interior, r, k, p, rp);
                exit(1);
            }
            if (p >= 0) {
                if (row_seen.count(p)) {
                    fprintf(stderr, "FAIL duplicate expert %d in row %d (members[maxu,R] hazard!)\n", p, r);
                    exit(1);
                }
                row_seen.insert(p);
                expert_counts[p]++;
            }
        }
        const bool is_anc = ((anchor_mask >> r) & 1ULL) != 0ULL;
        const bool alive = is_anc || (r >= 32) || (((alive_mask >> r) & 1u) != 0u);
        if (alive && !is_anc && (out_pick[r * slots + 4] < 0 || fabsf(out_wts[r * slots + 4] - 0.08f) > 1e-6f)) {
            fprintf(stderr, "FAIL Free-Ride expert 10 dropped or rescaled at spec row r=%d\n", r);
            exit(1);
        }
    }
    for (int e = 0; e < 448; ++e) {
        if (expert_counts[e] > R) {
            fprintf(stderr, "FAIL members[maxu,R] overflow on expert %d (%d > %d)\n", e, expert_counts[e], R);
            exit(1);
        }
    }
    const double saved = 100.0 * (1.0 - static_cast<double>(ref_k) / static_cast<double>(ref_o));
    printf("  COAL4 R=%2d interior=%d alive=0x%08x: orig_u=%2d kept_u=%2d saved=%4.1f%% PASS\n",
           R, is_interior, alive_mask, ref_o, ref_k, saved);

    CK(cudaFree(d_pick));
    CK(cudaFree(d_wts));
    CK(cudaFree(d_hot));
    CK(cudaFree(d_alive));
    CK(cudaFree(d_anc));
    CK(cudaFree(d_stats));
}

int main() {
    printf("=== SMOKE_COALESCED_TOPK ===\n");
    run_case(1,  0, 0xFFFFFFFFu, 0x1ULL);
    run_case(1,  1, 0xFFFFFFFFu, 0x1ULL);
    run_case(6,  0, 0x0000000Fu, 0x1ULL);        // Boundary Coal3 (L0,L1,L37..39) + IG-DREM rows 4..5 pruned
    run_case(6,  1, 0x0000000Fu, 0x1ULL);        // Interior Coal4 (L2..36) + IG-DREM rows 4..5 pruned
    run_case(6,  1, 0xFFFFFFFFu, 0x1ULL);        // Interior Coal4 all alive
    run_case(16, 1, 0xFFFFFFFFu, 0x1111ULL);     // C4 multi-stream Anchor mask
    run_case(32, 1, 0xFFFFFFFFu, 0x11111111ULL); // C8 multi-stream Anchor mask
    printf("SMOKE_COALESCED_TOPK_PASS\n");
    return 0;
}
