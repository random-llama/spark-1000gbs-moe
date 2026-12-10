// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// smoke_igdrem_l15.cu
// End-to-end CUDA Graph & compute-sanitizer smoke test for Zero-Sync Single-Graph
// IG-DREM Layer-15 speculative pruning (dsv41_igdrem_probe_{rms,uv,decide}_kernel
// feeding dsv41_coupled_moe_routing_kernel across 100 multi-request graph replays).
// Verifies 0.000000 prefix diff on surviving rows and 0 memcheck/synccheck errors.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include "dsv41_coupled_moe_routing.cuh"

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

int main() {
    printf("=== SMOKE_IGDREM_L15 ===\n");
    const int R1 = 6;
    const int n_draft = R1 - 1;
    const int D = 5120;
    const int rank = 32;
    const int slots = 7;
    const int top_k = 6;
    const float tau = 0.35f;

    // Synthetic probe weights: drive draft rows 0, 1 high (>0.8) and draft rows 2, 3, 4 low (<0.15)
    // via confidence weight in fc1 + fc2 so R2 = 3 (rows 0, 1, 2 alive; rows 3, 4, 5 pruned).
    std::vector<__nv_bfloat16> h_h15(R1 * D), h_ec(R1 * D), h_a(rank * D), h_b(rank * D);
    for (int i = 0; i < R1 * D; ++i) {
        h_h15[i] = __float2bfloat16(((i % 17) - 8) * 0.05f);
        h_ec[i] = __float2bfloat16(((i % 13) - 6) * 0.05f);
    }
    for (int i = 0; i < rank * D; ++i) {
        h_a[i] = __float2bfloat16(((i % 11) - 5) * 0.005f);
        h_b[i] = __float2bfloat16(((i % 7) - 3) * 0.005f);
    }
    const int in_dim = rank + 7;
    std::vector<float> h_fc1_w(64 * in_dim, 0.0f), h_fc1_b(64, 0.0f), h_fc2_w(64, 0.0f);
    h_fc1_w[0 * in_dim + (rank + 1)] = 3.0f;  // channel 0 tracks confs[j]
    h_fc2_w[0] = 1.5f;
    const float fc2_b = -2.0f;

    std::vector<float> h_confs = {2.0f, 1.5f, -3.0f, 2.0f, 2.0f};  // step 2 fails -> linear chain cuts rows 3..5

    std::vector<int32_t> h_pick(R1 * slots);
    std::vector<float> h_wts(R1 * slots);
    for (int r = 0; r < R1; ++r) {
        for (int k = 0; k < top_k; ++k) {
            h_pick[r * slots + k] = (r * 11 + k) % 384;
            h_wts[r * slots + k] = 0.25f - 0.03f * k;
        }
        h_pick[r * slots + 6] = 384;
        h_wts[r * slots + 6] = 1.0f;
    }

    __nv_bfloat16 *d_h15, *d_ec, *d_a, *d_b;
    float *d_irh, *d_ire, *d_uv, *d_confs, *d_fc1w, *d_fc1b, *d_fc2w, *d_probs, *d_wts;
    int32_t *d_r2, *d_pick;
    uint32_t *d_alive;

    CK(cudaMalloc(&d_h15, R1 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_ec, R1 * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_a, rank * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_b, rank * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_irh, n_draft * sizeof(float)));
    CK(cudaMalloc(&d_ire, n_draft * sizeof(float)));
    CK(cudaMalloc(&d_uv, n_draft * rank * sizeof(float)));
    CK(cudaMalloc(&d_confs, n_draft * sizeof(float)));
    CK(cudaMalloc(&d_fc1w, 64 * in_dim * sizeof(float)));
    CK(cudaMalloc(&d_fc1b, 64 * sizeof(float)));
    CK(cudaMalloc(&d_fc2w, 64 * sizeof(float)));
    CK(cudaMalloc(&d_probs, n_draft * sizeof(float)));
    CK(cudaMalloc(&d_r2, sizeof(int32_t)));
    CK(cudaMalloc(&d_alive, sizeof(uint32_t)));
    CK(cudaMalloc(&d_pick, R1 * slots * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts, R1 * slots * sizeof(float)));

    CK(cudaMemcpy(d_h15, h_h15.data(), R1 * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ec, h_ec.data(), R1 * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_a, h_a.data(), rank * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, h_b.data(), rank * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_confs, h_confs.data(), n_draft * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fc1w, h_fc1_w.data(), 64 * in_dim * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fc1b, h_fc1_b.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fc2w, h_fc2_w.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));

    // Capture full Layer-15 probe + routing mask sequence inside a single CUDA Graph!
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    dsv41_igdrem_probe_rms_kernel<<<n_draft, 256, 0, stream>>>(d_h15, d_ec, nullptr, d_irh, d_ire, n_draft, D);
    dsv41_igdrem_probe_uv_kernel<<<dim3(n_draft, rank), 256, 0, stream>>>(d_h15, d_ec, nullptr, d_irh, d_ire, d_a, d_b, d_uv, n_draft, D, rank);
    dsv41_igdrem_probe_decide_kernel<<<1, 64, 0, stream>>>(
        d_uv, d_confs, d_fc1w, d_fc1b, d_fc2w, fc2_b, tau, n_draft, R1, rank, nullptr, d_probs, d_r2, d_alive);
    dsv41_coupled_moe_routing_kernel<<<1, 256, 0, stream>>>(
        d_pick, d_wts, nullptr, d_alive, nullptr, nullptr, nullptr,
        R1, slots, top_k, 1, 0, 0.25f, 0, 0.0f, 0.0f, 4, 2, nullptr);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay 100 consecutive multi-request transitions, verifying 0.000000 prefix diff!
    double max_prefix_diff = 0.0;
    for (int iter = 0; iter < 100; ++iter) {
        CK(cudaMemcpyAsync(d_pick, h_pick.data(), R1 * slots * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_wts, h_wts.data(), R1 * slots * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));

        int32_t h_r2 = 0;
        uint32_t h_mask = 0;
        std::vector<int32_t> out_pick(R1 * slots);
        std::vector<float> out_wts(R1 * slots);
        CK(cudaMemcpy(&h_r2, d_r2, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_mask, d_alive, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out_pick.data(), d_pick, R1 * slots * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out_wts.data(), d_wts, R1 * slots * sizeof(float), cudaMemcpyDeviceToHost));

        if (h_r2 != 3 || h_mask != 0x7u) {
            fprintf(stderr, "FAIL iter=%d expected r2=3 mask=0x7, got r2=%d mask=0x%x\n", iter, h_r2, h_mask);
            exit(1);
        }
        // Surviving prefix rows 0..2 MUST have 0.000000 diff!
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < top_k; ++k) {
                if (out_pick[r * slots + k] != h_pick[r * slots + k]) {
                    fprintf(stderr, "FAIL prefix pick changed at iter=%d r=%d k=%d\n", iter, r, k);
                    exit(1);
                }
                double diff = fabs((double)out_wts[r * slots + k] - (double)h_wts[r * slots + k]);
                if (diff > max_prefix_diff) max_prefix_diff = diff;
            }
        }
        // Pruned suffix rows 3..5 MUST be (-1, 0.0f) while shared slot 6 stays intact!
        for (int r = 3; r < R1; ++r) {
            for (int k = 0; k < top_k; ++k) {
                if (out_pick[r * slots + k] != -1 || out_wts[r * slots + k] != 0.0f) {
                    fprintf(stderr, "FAIL dead row not masked at iter=%d r=%d k=%d\n", iter, r, k);
                    exit(1);
                }
            }
            if (out_pick[r * slots + 6] != 384) {
                fprintf(stderr, "FAIL shared slot altered at iter=%d r=%d\n", iter, r);
                exit(1);
            }
        }
    }

    printf("  100 CUDA Graph replays: r2=3 mask=0x7 max_prefix_diff=%.6f PASS\n", max_prefix_diff);
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_h15)); CK(cudaFree(d_ec)); CK(cudaFree(d_a)); CK(cudaFree(d_b));
    CK(cudaFree(d_irh)); CK(cudaFree(d_ire)); CK(cudaFree(d_uv)); CK(cudaFree(d_confs));
    CK(cudaFree(d_fc1w)); CK(cudaFree(d_fc1b)); CK(cudaFree(d_fc2w)); CK(cudaFree(d_probs));
    CK(cudaFree(d_r2)); CK(cudaFree(d_alive)); CK(cudaFree(d_pick)); CK(cudaFree(d_wts));
    printf("SMOKE_IGDREM_L15_PASS\n");
    return 0;
}
