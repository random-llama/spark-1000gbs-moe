// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// smoke_head_margin.cu
// Verifies the Margin-Exact Dual-Precision Target Head theorem:
//   If |z_fast[i] - z_exact[i]| <= Delta_max for all vocabulary entries i,
//   then z_fast^(1) - z_fast^(2) > 2 * Delta_max implies argmax(z_fast) == argmax(z_exact).
// Also verifies TP=2 cross-rank global top-2 reduction, tie-breaking, and
// guaranteed-mismatch early stop for tight-row fallback collection.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <random>
#include <vector>

static void eval_tp2_margin(
    const std::vector<float>& top_pairs, int world, int R,
    const std::vector<uint32_t>& held, float tau,
    std::vector<uint32_t>& sampled, std::vector<uint32_t>& tight
) {
    sampled.assign(R, 0);
    tight.clear();
    bool gmiss = false;
    for (int r = 0; r < R; ++r) {
        float b1_v = -1e30f, b2_v = -1e30f;
        uint32_t b1_id = 0;
        for (int rk = 0; rk < world; ++rk) {
            const int base = (rk * R + r) * 128;
            for (int ji = 0; ji < 64; ++ji) {
                const float lg = top_pairs[base + 2 * ji];
                uint32_t id_u = 0;
                memcpy(&id_u, &top_pairs[base + 2 * ji + 1], 4);
                if (lg > b1_v || (lg == b1_v && id_u < b1_id)) {
                    if (b1_v > -1e29f && b1_id != id_u && b1_v > b2_v) b2_v = b1_v;
                    b1_v = lg;
                    b1_id = id_u;
                } else if (id_u != b1_id && lg > b2_v) {
                    b2_v = lg;
                }
            }
        }
        sampled[r] = b1_id;
        const float margin = b1_v - b2_v;
        if (!gmiss) {
            if (margin < tau) {
                tight.push_back(static_cast<uint32_t>(r));
            } else if (r < static_cast<int>(held.size()) && b1_id != held[r]) {
                gmiss = true;
            }
        }
    }
}

static void put_pair(std::vector<float>& tp, int R, int rk, int r, int ji, float v, uint32_t id) {
    const int base = (rk * R + r) * 128 + 2 * ji;
    tp[base] = v;
    memcpy(&tp[base + 1], &id, 4);
}

int main() {
    printf("=== SMOKE_HEAD_MARGIN ===\n");

    // 1. Monte Carlo verification of the 2 * Delta_max exact-argmax sufficiency theorem
    std::mt19937 rng(20261209);
    std::normal_distribution<float> dist_z(0.0f, 3.0f);
    std::uniform_real_distribution<float> dist_e(-1.4127f, 1.4127f);  // HeadK4 empirical Delta_max
    const float delta_max = 1.4127f;
    const float safe_tau = 2.0f * delta_max;  // 2.8254
    const int V = 2048;
    int n_certified = 0, n_violations = 0;

    std::vector<float> z_exact(V), z_fast(V);
    for (int trial = 0; trial < 500; ++trial) {
        int arg_ex = 0, arg_f1 = 0;
        for (int i = 0; i < V; ++i) {
            z_exact[i] = dist_z(rng);
            if (i == trial % V) z_exact[i] += 5.5f;  // realistic peaked distribution
            z_fast[i] = z_exact[i] + dist_e(rng);
            if (z_exact[i] > z_exact[arg_ex]) arg_ex = i;
        }
        float v1 = -1e30f, v2 = -1e30f;
        for (int i = 0; i < V; ++i) {
            if (z_fast[i] > v1) { v2 = v1; v1 = z_fast[i]; arg_f1 = i; }
            else if (z_fast[i] > v2) { v2 = z_fast[i]; }
        }
        if (v1 - v2 > safe_tau) {
            n_certified++;
            if (arg_f1 != arg_ex) n_violations++;
        }
    }
    if (n_certified == 0 || n_violations != 0) {
        fprintf(stderr, "FAIL theorem check: certified=%d violations=%d\n", n_certified, n_violations);
        exit(1);
    }
    printf("  Theorem 2*Delta_max (tau=%.4f): %d certified / %d violations PASS\n", safe_tau, n_certified, n_violations);

    // 2. TP=2 cross-rank top-2 reduction + guaranteed-miss early-stop cases
    const int R = 5, W = 2;
    std::vector<float> tp(W * R * 128, -1e30f);
    put_pair(tp, R, 0, 0, 0, 15.0f, 10); put_pair(tp, R, 0, 0, 1, 10.0f, 11); put_pair(tp, R, 1, 0, 0, 12.0f, 70000);
    put_pair(tp, R, 0, 1, 0, 14.0f, 20); put_pair(tp, R, 1, 1, 0, 18.0f, 99000);
    put_pair(tp, R, 0, 2, 0, 10.1f, 30); put_pair(tp, R, 1, 2, 0, 10.0f, 80000);
    put_pair(tp, R, 0, 3, 0, 10.1f, 40); put_pair(tp, R, 1, 3, 0, 10.0f, 80001);
    put_pair(tp, R, 0, 4, 0, 10.1f, 50); put_pair(tp, R, 1, 4, 0, 10.0f, 80002);

    std::vector<uint32_t> held = {10, 20, 30, 40}, sampled, tight;
    eval_tp2_margin(tp, W, R, held, 2.0f, sampled, tight);
    if (sampled[0] != 10 || sampled[1] != 99000 || !tight.empty()) {
        fprintf(stderr, "FAIL Case 1 (guaranteed-miss early stop) tight=%zu\n", tight.size());
        exit(1);
    }

    held[1] = 99000;
    eval_tp2_margin(tp, W, R, held, 2.0f, sampled, tight);
    if (tight.size() != 3 || tight[0] != 2 || tight[1] != 3 || tight[2] != 4) {
        fprintf(stderr, "FAIL Case 2 (matched draft collects downstream tight rows) tight=%zu\n", tight.size());
        exit(1);
    }

    put_pair(tp, R, 0, 0, 0, 12.0f, 5); put_pair(tp, R, 1, 0, 0, 12.0f, 70000);
    eval_tp2_margin(tp, W, R, held, 2.0f, sampled, tight);
    if (sampled[0] != 5 || tight.empty() || tight[0] != 0) {
        fprintf(stderr, "FAIL Case 3 (cross-rank tie break + tight mark)\n");
        exit(1);
    }

    printf("  TP=2 cross-rank margin & early-stop cases: 3/3 PASS\n");
    printf("SMOKE_HEAD_MARGIN_PASS\n");
    return 0;
}
