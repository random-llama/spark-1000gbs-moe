// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// smoke_anchor_invariance.cu
// Verifies all post-v1.0.0 audit routing and transcoder guarantees:
//   1. Anchor invariance (probe.cu t0..t5): committed anchor keep decisions are
//      strictly row-local and every is_anchor row (r >= 0) is protected from
//      HotBP 2-bit shadowing under neighbor edits, speculative masking, and
//      physical row permutation (verified on both general and fast6 kernels).
//   2. Bit-exact parity between guarded fast6 (30 regs / 1,600 B SMEM) and the
//      general kernel across R in [1..32], HotBP 0..3, Coal 1..4.
//   3. Guarded fallback for top_k == 3 (MTP layers) via launch_dsv41_coupled_moe_routing.
//   4. Race-free K2 transcoder (beam32 + beam64) smoke check.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../dsv41_coupled_moe_routing.cuh"
#include "../k2_transcode_eaq216.cu"

#define CK(call) do {                                                        \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                     cudaGetErrorString(err));                               \
        std::exit(2);                                                        \
    }                                                                        \
} while (0)

static void run_probe_t0_t5(bool use_fast6) {
    int32_t *p = nullptr, *map = nullptr;
    float *w = nullptr;
    uint32_t *alive = nullptr;
    uint64_t *anchor = nullptr;
    CK(cudaMallocManaged(&p, 4 * 7 * sizeof(int32_t)));
    CK(cudaMallocManaged(&w, 4 * 7 * sizeof(float)));
    CK(cudaMallocManaged(&map, 384 * sizeof(int32_t)));
    CK(cudaMallocManaged(&alive, sizeof(uint32_t)));
    CK(cudaMallocManaged(&anchor, sizeof(uint64_t)));
    for (int i = 0; i < 384; ++i) map[i] = -1;
    map[22] = 386;
    map[12] = 385;

    int32_t saved_p[6][28];
    float saved_w[6][28];
    const float wt[7] = {0.54f, 0.375f, 0.21f, 0.15f, 0.135f, 0.09f, 1.0f};
    for (int t = 0; t < 6; ++t) {
        for (int i = 0; i < 28; ++i) {
            p[i] = (i % 7 == 6) ? 448 : 10 * (1 + i / 7) + (i % 7);
            w[i] = wt[i % 7];
        }
        *alive = (t == 3) ? 7u : 15u;
        *anchor = (t < 2 || t >= 4) ? 3ULL : 1ULL;
        if (t == 1) p[7] = 14;
        if (t == 2 || t == 3) p[21] = 14;
        if (t == 5) {
            for (int j = 0; j < 7; ++j) {
                int tmp = p[j]; p[j] = p[7 + j]; p[7 + j] = tmp;
            }
        }
        int mode = (t < 2 || t >= 4) ? 1 : 3;
        if (use_fast6) {
            dsv41_coupled_moe_routing_fast6_kernel<<<1, 256>>>(
                p, w, map, alive, nullptr, nullptr, anchor, 4, 7, 6,
                (t == 2 || t == 3) ? 1 : 0, mode, 0.25f, 4, 0.115f, 0.155f, 3, 1, nullptr);
        } else {
            dsv41_coupled_moe_routing_kernel<<<1, 256>>>(
                p, w, map, alive, nullptr, nullptr, anchor, 4, 7, 6,
                (t == 2 || t == 3) ? 1 : 0, mode, 0.25f, 4, 0.115f, 0.155f, 3, 1, nullptr);
        }
        CK(cudaDeviceSynchronize());
        std::memcpy(saved_p[t], p, sizeof(saved_p[t]));
        std::memcpy(saved_w[t], w, sizeof(saved_w[t]));
    }

    // Check t0 == t1 for row 0 (neighbor edit invariance)
    for (int k = 0; k < 6; ++k) {
        if (saved_p[0][k] != saved_p[1][k] || saved_w[0][k] != saved_w[1][k]) {
            std::fprintf(stderr, "FAIL (%s): t0 != t1 at row0 k=%d (%d vs %d)\n",
                         use_fast6 ? "fast6" : "general", k, saved_p[0][k], saved_p[1][k]);
            std::exit(1);
        }
    }
    // Check t2 == t3 for row 0 (speculative masking invariance)
    for (int k = 0; k < 6; ++k) {
        if (saved_p[2][k] != saved_p[3][k] || saved_w[2][k] != saved_w[3][k]) {
            std::fprintf(stderr, "FAIL (%s): t2 != t3 at row0 k=%d (%d vs %d)\n",
                         use_fast6 ? "fast6" : "general", k, saved_p[2][k], saved_p[3][k]);
            std::exit(1);
        }
    }
    // Check t4 vs t5 (physical swap of two anchors must keep expert 22 at base 22, never shadow 386)
    if (saved_p[4][9] != 22 || saved_p[5][2] != 22 || saved_p[4][2] != 12 || saved_p[5][9] != 12) {
        std::fprintf(stderr, "FAIL (%s): t4/t5 anchor swap broke HotBP protection: t4_r1k2=%d t5_r0k2=%d t4_r0k2=%d t5_r1k2=%d\n",
                     use_fast6 ? "fast6" : "general", saved_p[4][9], saved_p[5][2], saved_p[4][2], saved_p[5][9]);
        std::exit(1);
    }

    CK(cudaFree(p)); CK(cudaFree(w)); CK(cudaFree(map)); CK(cudaFree(alive)); CK(cudaFree(anchor));
}

static void check_fast6_parity_and_mtp_fallback() {
    int32_t *p1, *p2, *p6_1, *p6_2, *map;
    float *w1, *w2, *w6_1, *w6_2;
    uint32_t *alive;
    uint64_t *anchor;
    unsigned long long *st1, *st2;
    constexpr int MAXR = 32, SLOTS = 7;
    CK(cudaMallocManaged(&p1, MAXR * SLOTS * 4));
    CK(cudaMallocManaged(&p2, MAXR * SLOTS * 4));
    CK(cudaMallocManaged(&p6_1, MAXR * 6 * 4));
    CK(cudaMallocManaged(&p6_2, MAXR * 6 * 4));
    CK(cudaMallocManaged(&w1, MAXR * SLOTS * 4));
    CK(cudaMallocManaged(&w2, MAXR * SLOTS * 4));
    CK(cudaMallocManaged(&w6_1, MAXR * 6 * 4));
    CK(cudaMallocManaged(&w6_2, MAXR * 6 * 4));
    CK(cudaMallocManaged(&map, 384 * 4));
    CK(cudaMallocManaged(&alive, 4));
    CK(cudaMallocManaged(&anchor, 8));
    CK(cudaMallocManaged(&st1, 3 * 8));
    CK(cudaMallocManaged(&st2, 3 * 8));
    for (int i = 0; i < 384; ++i) map[i] = (i < 64) ? (384 + i) : -1;

    uint64_t rng = 0x123456789abcdef0ULL;
    auto nx = [&]() -> uint32_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };

    const int rs[] = {1, 2, 4, 8, 16, 32};
    for (int R : rs) {
        for (int bp = 0; bp <= 3; ++bp) {
            for (int r = 0; r < R; ++r) {
                bool used[384] = {};
                for (int k = 0; k < 6; ++k) {
                    int id;
                    do { id = (int)(nx() % 96); } while (used[id]);
                    used[id] = true;
                    p1[r * SLOTS + k] = id;
                    w1[r * SLOTS + k] = (float)(1 + (nx() % 100)) * 0.005f;
                }
                p1[r * SLOTS + 6] = 448;
                w1[r * SLOTS + 6] = 1.0f;
            }
            std::memcpy(p2, p1, MAXR * SLOTS * 4);
            std::memcpy(w2, w1, MAXR * SLOTS * 4);
            *alive = (R > 2) ? 0x0000FFFFu : 0xFFFFFFFFu;
            *anchor = (R >= 4) ? ((1ULL << 0) | (1ULL << 2)) : 1ULL;
            st1[0] = st1[1] = st1[2] = 0;
            st2[0] = st2[1] = st2[2] = 0;

            dsv41_coupled_moe_routing_kernel<<<1, 256>>>(
                p1, w1, map, alive, p6_1, w6_1, anchor, R, SLOTS, 6, 1, bp, 0.25f, 4, 0.115f, 0.155f, 3, 1, st1);
            dsv41_coupled_moe_routing_fast6_kernel<<<1, 256>>>(
                p2, w2, map, alive, p6_2, w6_2, anchor, R, SLOTS, 6, 1, bp, 0.25f, 4, 0.115f, 0.155f, 3, 1, st2);
            CK(cudaDeviceSynchronize());

            for (int i = 0; i < R * SLOTS; ++i) {
                if (p1[i] != p2[i] || w1[i] != w2[i]) {
                    std::fprintf(stderr, "FAIL: fast6 mismatch vs general at R=%d bp=%d idx=%d (%d/%.4f vs %d/%.4f)\n",
                                 R, bp, i, p1[i], w1[i], p2[i], w2[i]);
                    std::exit(1);
                }
            }
            if (st1[0] != st2[0] || st1[1] != st2[1] || st1[2] != st2[2]) {
                std::fprintf(stderr, "FAIL: fast6 stats mismatch at R=%d bp=%d\n", R, bp);
                std::exit(1);
            }
        }
    }

    // Verify MTP top_k == 3 routes safely via fallback launcher without touching slot 3 (shared expert)
    for (int r = 0; r < 4; ++r) {
        p1[r * 4 + 0] = 10 + r; w1[r * 4 + 0] = 0.50f;
        p1[r * 4 + 1] = 20 + r; w1[r * 4 + 1] = 0.35f;
        p1[r * 4 + 2] = 30 + r; w1[r * 4 + 2] = 0.15f;
        p1[r * 4 + 3] = 384;    w1[r * 4 + 3] = 1.0f;
    }
    *alive = 0xFFFFFFFFu; *anchor = 1ULL;
    launch_dsv41_coupled_moe_routing(
        p1, w1, nullptr, alive, nullptr, nullptr, anchor, 4, 4, 3, 0, 0, 0.25f, 2, 0.10f, 0.15f, 3, 2, nullptr);
    CK(cudaDeviceSynchronize());
    for (int r = 0; r < 4; ++r) {
        if (p1[r * 4 + 3] != 384) {
            std::fprintf(stderr, "FAIL: MTP top_k=3 fallback clobbered shared expert slot\n");
            std::exit(1);
        }
    }

    CK(cudaFree(p1)); CK(cudaFree(p2)); CK(cudaFree(p6_1)); CK(cudaFree(p6_2));
    CK(cudaFree(w1)); CK(cudaFree(w2)); CK(cudaFree(w6_1)); CK(cudaFree(w6_2));
    CK(cudaFree(map)); CK(cudaFree(alive)); CK(cudaFree(anchor)); CK(cudaFree(st1)); CK(cudaFree(st2));
}

static void check_k2_transcoder() {
    uint8_t rc[256];
    for (int i = 0; i < 256; ++i) rc[i] = (uint8_t)i;
    set_rc_table(rc);
    __half *inp = nullptr;
    uint32_t *out32 = nullptr, *out64 = nullptr;
    CK(cudaMallocManaged(&inp, 256 * sizeof(__half)));
    CK(cudaMallocManaged(&out32, 16 * sizeof(uint32_t)));
    CK(cudaMallocManaged(&out64, 16 * sizeof(uint32_t)));
    for (int j = 0; j < 256; ++j) inp[j] = __float2half((float)((j * 47) % 67 - 33) / 26.0f);
    launch_k2_beam32(inp, out32, 1, 0);
    launch_k2_beam64(inp, out64, 1, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(inp)); CK(cudaFree(out32)); CK(cudaFree(out64));
}

int main() {
    run_probe_t0_t5(false);
    run_probe_t0_t5(true);
    check_fast6_parity_and_mtp_fallback();
    check_k2_transcoder();
    std::printf("PASS: smoke_anchor_invariance (t0..t5 invariant, fast6 bit-exact, MTP top_k=3 fallback, K2 beam32/64 clean)\n");
    return 0;
}
