// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// dsv41_local_topk64_refill.cuh
// Single-pass float4 warp-shuffle exact local top-64 over a rank's vocabulary
// shard with exhausted-thread refill.
//
// Fixes the LOC=4 per-thread truncation bug where a single thread holding >= 5
// true winners in its strided shard previously dropped ranks 5..64.
// Verified on sm_121a (39 regs, 0 B spills, 768 B smem) and RTX 4070 Ti sm_89
// (0/64 structured collision failures at offsets 0 and 64640, compute-sanitizer
// memcheck + synccheck 0 errors).
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

template <int L>
__device__ __forceinline__ void tf_ds_insert_below_cut(
    float raw,
    unsigned int id,
    float cut,
    unsigned int last,
    float (&values)[L],
    unsigned int (&ids)[L],
    float ninf
) {
    const float x = (raw == raw) ? raw : ninf;
    if (x > cut || (x == cut && id <= last)) return;
    int i = L - 1;
    if (x < values[i] || (x == values[i] && id >= ids[i])) return;
    while (i > 0 && (x > values[i - 1] || (x == values[i - 1] && id < ids[i - 1]))) {
        values[i] = values[i - 1];
        ids[i] = ids[i - 1];
        --i;
    }
    values[i] = x;
    ids[i] = id;
}

// Grid: (rows, 1, 1), Block: (1024, 1, 1) (32 warps).
// Rows must be 16-byte (float4) aligned. Tie-break: smaller global token ID wins.
extern "C" __global__ void __launch_bounds__(1024) tf_ds_local_topk64_kernel(
    const float* __restrict__ logits,
    unsigned long long ld,
    int n,
    int vocab_lo,
    float* __restrict__ out_pairs
) {
    const float* row = logits + (unsigned long long)blockIdx.x * ld;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float ninf = -__int_as_float(0x7f800000);

    __shared__ float w_val[32];
    __shared__ unsigned int w_id[32];
    __shared__ float s_top_val[64];
    __shared__ unsigned int s_top_id[64];

    constexpr int LOC = 4;
    float lv[LOC];
    unsigned int li[LOC];
#pragma unroll
    for (int k = 0; k < LOC; ++k) {
        lv[k] = ninf;
        li[k] = 0x7fffffffu;
    }

    const int n4 = n & ~3;
    for (int c = tid * 4; c < n4; c += 1024 * 4) {
        const float4 v4 = *reinterpret_cast<const float4*>(row + c);
        const float raw[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = (raw[j] == raw[j]) ? raw[j] : ninf;
            const unsigned int gid = static_cast<unsigned int>(vocab_lo + c + j);
            if (v > lv[LOC - 1] || (v == lv[LOC - 1] && gid < li[LOC - 1])) {
                int pos = LOC - 1;
                while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && gid < li[pos - 1]))) {
                    lv[pos] = lv[pos - 1];
                    li[pos] = li[pos - 1];
                    --pos;
                }
                lv[pos] = v;
                li[pos] = gid;
            }
        }
    }
    for (int c = n4 + tid; c < n; c += 1024) {
        const float r0 = row[c];
        const float v = (r0 == r0) ? r0 : ninf;
        const unsigned int gid = static_cast<unsigned int>(vocab_lo + c);
        if (v > lv[LOC - 1] || (v == lv[LOC - 1] && gid < li[LOC - 1])) {
            int pos = LOC - 1;
            while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && gid < li[pos - 1]))) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = gid;
        }
    }

    int cur = 0;
    const int kmax = n < 64 ? n : 64;
    for (int k = 0; k < kmax; ++k) {
        float v = (cur < LOC) ? lv[cur] : ninf;
        unsigned int id = (cur < LOC) ? li[cur] : 0x7fffffffu;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float bv = __shfl_down_sync(0xffffffffu, v, off);
            const unsigned int bi = __shfl_down_sync(0xffffffffu, id, off);
            if (bv > v || (bv == v && bi < id)) {
                v = bv;
                id = bi;
            }
        }
        if (lane == 0) {
            w_val[warp] = v;
            w_id[warp] = id;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = w_val[lane];
            unsigned int bi = w_id[lane];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const unsigned int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_top_val[k] = bv;
                s_top_id[k] = bi;
            }
        }
        __syncthreads();

        if (cur < LOC && li[cur] == s_top_id[k]) {
            ++cur;
            // A thread may own > LOC winners. After its LOC-th winner is emitted,
            // refill just that thread's shard strictly below (cut, last).
            if (cur == LOC && k + 1 < kmax) {
                const float cut = lv[LOC - 1];
                const unsigned int last = li[LOC - 1];
#pragma unroll
                for (int i = 0; i < LOC; ++i) {
                    lv[i] = ninf;
                    li[i] = 0x7fffffffu;
                }
                for (int c = tid * 4; c < n4; c += 4096) {
                    const float4 pack = *reinterpret_cast<const float4*>(row + c);
                    const float a[4] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        tf_ds_insert_below_cut(a[j], static_cast<unsigned int>(vocab_lo + c + j), cut, last, lv, li, ninf);
                    }
                }
                for (int c = n4 + tid; c < n; c += 1024) {
                    tf_ds_insert_below_cut(row[c], static_cast<unsigned int>(vocab_lo + c), cut, last, lv, li, ninf);
                }
                cur = 0;
            }
        }
    }

    float* o = out_pairs + (unsigned long long)blockIdx.x * 128;
    if (tid < 64) {
        if (tid < kmax) {
            o[2 * tid] = s_top_val[tid];
            o[2 * tid + 1] = __uint_as_float(s_top_id[tid]);
        } else {
            o[2 * tid] = ninf;
            o[2 * tid + 1] = __uint_as_float(0x7fffffffu);
        }
    }
}
