// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// smoke_local_topk64_refill.cu
// Verifies tf_ds_local_topk64_kernel (dsv41_local_topk64_refill.cuh) against
// exact CPU partial_sort at both rank-0 (vocab_lo=0) and rank-1 (vocab_lo=64640)
// offsets across 256 rows (64 structured LOC>4 collision rows, 64 tie rows,
// 128 pseudorandom rows). Exits nonzero on any mismatch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../dsv41_local_topk64_refill.cuh"

#define CK(call) do {                                                        \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                     cudaGetErrorString(err));                               \
        std::exit(2);                                                        \
    }                                                                        \
} while (0)

struct Pair {
    float v;
    unsigned int id;
};

static int run_offset(int vocab_lo) {
    constexpr int ROWS = 256;
    constexpr int N = 64640;
    std::vector<float> h_logits((size_t)ROWS * N, -100.0f);
    std::vector<float> h_out((size_t)ROWS * 128, 0.0f);

    // Row 0: top-5 all land on thread 0 (stride 4096), 6th on thread 0 col 1
    {
        float* r = h_logits.data();
        r[0] = 50.0f;
        r[4096] = 49.0f;
        r[8192] = 48.0f;
        r[12288] = 47.0f;
        r[16384] = 46.0f;
        r[1] = 45.0f;
    }
    // Rows 1..63: all 64 winners concentrated in one thread (with ties on even rows)
    for (int row = 1; row < 64; ++row) {
        float* r = h_logits.data() + (size_t)row * N;
        int owner = (row * 37) & 1023;
        for (int k = 0; k < 64; ++k) {
            int block = k / 4;
            int lane4 = k % 4;
            int idx = block * 4096 + owner * 4 + lane4;
            if (idx < N) {
                r[idx] = (row % 2 == 0) ? (40.0f - (float)(k / 2) * 0.25f) : (40.0f - (float)k * 0.25f);
            }
        }
    }
    // Rows 64..127: ties across random threads
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)vocab_lo;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    for (int row = 64; row < 128; ++row) {
        float* r = h_logits.data() + (size_t)row * N;
        for (int c = 0; c < N; ++c) {
            r[c] = (float)(int)(next_u32() % 31) * 0.5f - 7.5f;
        }
    }
    // Rows 128..255: continuous pseudorandom logits
    for (int row = 128; row < ROWS; ++row) {
        float* r = h_logits.data() + (size_t)row * N;
        for (int c = 0; c < N; ++c) {
            r[c] = ((float)(next_u32() & 0xFFFFFFu) / (float)0x1000000u) * 20.0f - 10.0f;
        }
    }

    float* d_logits = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CK(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
    CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    tf_ds_local_topk64_kernel<<<ROWS, 1024>>>(d_logits, (unsigned long long)N, N, vocab_lo, d_out);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int bad_struct = 0, bad_ties = 0, bad_rand = 0;
    std::vector<Pair> cpu(N);
    for (int row = 0; row < ROWS; ++row) {
        const float* r = h_logits.data() + (size_t)row * N;
        for (int c = 0; c < N; ++c) cpu[c] = {r[c], (unsigned int)(vocab_lo + c)};
        std::partial_sort(cpu.begin(), cpu.begin() + 64, cpu.end(), [](const Pair& a, const Pair& b) {
            return (a.v > b.v) || (a.v == b.v && a.id < b.id);
        });
        bool mismatch = false;
        for (int k = 0; k < 64; ++k) {
            float gv = h_out[(size_t)row * 128 + 2 * k];
            uint32_t gid_u = 0;
            float raw_id = h_out[(size_t)row * 128 + 2 * k + 1];
            std::memcpy(&gid_u, &raw_id, sizeof(uint32_t));
            if (gv != cpu[k].v || gid_u != cpu[k].id) {
                mismatch = true;
                break;
            }
        }
        if (mismatch) {
            if (row < 64) ++bad_struct;
            else if (row < 128) ++bad_ties;
            else ++bad_rand;
        }
    }

    CK(cudaFree(d_logits));
    CK(cudaFree(d_out));
    std::printf("[smoke_local_topk64_refill] vocab_lo=%d | mismatches: structured=%d/64 ties=%d/64 rand=%d/128\n",
                vocab_lo, bad_struct, bad_ties, bad_rand);
    return bad_struct + bad_ties + bad_rand;
}

int main() {
    int errs = 0;
    errs += run_offset(0);
    errs += run_offset(64640);
    if (errs != 0) {
        std::fprintf(stderr, "FAIL: %d mismatched rows\n", errs);
        return 1;
    }
    std::printf("PASS: smoke_local_topk64_refill (0/512 mismatched rows across offsets 0 and 64640)\n");
    return 0;
}
