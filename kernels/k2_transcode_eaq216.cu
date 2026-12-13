// Modified for audit. Added warp/block barriers and single-writer step 0. Renamed symbols for A/B.
// Performance notes below refer to the original release only.
// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
//
// k2_transcode_eaq216.cu
// Direct Hadamard-domain GPU tail-biting Viterbi transcoder for EXL3 mul1
// 16x16 trellis tiles (K=3 -> K=2, K=4 -> K=2, K=6 -> K=2).
//
// Key properties:
//   - Zero BF16 base download required: unpacks source EXL3 trellis tiles in the
//     rotated Hadamard domain and preserves exact suh / svh scaling vectors
//     verbatim (unitary Hadamard transform preserves L2 error and cosine sim).
//   - 1-warp BEAM=32 kernel: 32 threads/CTA, 8.7 KB smem, 0 spills, 0 barriers,
//     ~17.5 ms per [5120, 1152] expert matrix on GB10 (~9.86 dB SQNR).
//   - 2-warp BEAM=64 kernel: 64 threads/CTA, 17.5 KB smem, 0 spills, 1 barrier
//     cross-warp top-64 beam exchange (~10.3+ dB SQNR).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float mul1_decode_f32(uint32_t s16) {
    uint32_t h = (s16 & 0xFFFFu) * 0x83dcd12du;
    uint32_t s4 = __dp4a(h, 0x01010101u, 0u);
    return fmaf(1024.0f + static_cast<float>(s4), 0.00676727294921875f, -10.3828125f);
}

__constant__ uint8_t c_t_to_rc[256];

__device__ __forceinline__ void warp_bitonic_sort32(float& e, uint32_t& k, int lane, bool asc_all) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = ((lane & size) == 0) == asc_all;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float oe = __shfl_xor_sync(0xFFFFFFFFu, e, stride);
            const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, k, stride);
            const bool swap = ((lane & stride) == 0)
                ? (dir ? (e > oe) : (e < oe))
                : (dir ? (e < oe) : (e > oe));
            if (swap) {
                e = oe;
                k = ok;
            }
        }
    }
}

// Additional experimental change. Each sorted ascending and descending pair forms
// a bitonic sequence. After the split, each half only needs a 5-step merge.
__device__ __forceinline__ void merge32(float& e, uint32_t& k, int lane, bool) {
    const float start_e=e; const uint32_t start_k=k;
#pragma unroll
    for(int stride=16;stride>0;stride>>=1) {
        const float oe=__shfl_xor_sync(0xffffffffu,e,stride);
        const uint32_t ok=__shfl_xor_sync(0xffffffffu,k,stride);
        if((lane&stride)?(e<oe):(e>oe)){e=oe; k=ok;}
    }
    // Preserve the original network's equal-cost key ordering.
    const float prev = __shfl_up_sync(0xffffffffu,e,1);
    if (__any_sync(0xffffffffu,lane!=0 && e==prev)) {
        e=start_e; k=start_k;
        warp_bitonic_sort32(e,k,lane,true);
    }
}

__device__ __forceinline__ void warp_top32_from_64(float& e0, uint32_t& k0, float e1, uint32_t k1, int lane) {
    warp_bitonic_sort32(e0, k0, lane, true);
    warp_bitonic_sort32(e1, k1, lane, false);
    if (e1 < e0) {
        e0 = e1;
        k0 = k1;
    }
}

// 1-warp BEAM=32 kernel (32 threads/CTA, 8.7 KB smem, 0 spills, 0 barriers)
__global__ void __launch_bounds__(32, 16) k2_transcode_beam32_kernel(
    const __half* __restrict__ w_tiles,  // [n_tiles, 256] fp16 row-major 16x16 tiles
    uint32_t* __restrict__ out_words,    // [n_tiles, 16] uint32 packed K=2 trellis
    int n_tiles
) {
    const int tile_id = blockIdx.x;
    if (tile_id >= n_tiles) return;
    const int lane = threadIdx.x;

    __shared__ __align__(16) __half s_tgt[256];
    __shared__ __align__(16) uint8_t s_bp[256][32];

    const __half* tile_in = w_tiles + (size_t)tile_id * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        s_tgt[idx] = tile_in[c_t_to_rc[idx]];
    }
    __syncwarp();

    float b_err = 0.0f;
    uint32_t b_st = ((uint32_t)(lane * 513u) & 0x3FFFu) << 2;

    // 16-step tail-biting warm-up pass (steps 240..255) to estimate initial ring state
    for (int step = 240; step < 256; ++step) {
        const float wt = __half2float(s_tgt[step]);
        float e0 = 1e30f, e1 = 1e30f;
        uint32_t k0 = 0, k1 = 0;
        const uint32_t bs = b_st >> 2;
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t nst = bs | (c << 14);
            const float d = mul1_decode_f32(nst) - wt;
            const float e = b_err + d * d;
            const uint32_t key = (nst << 16) | ((uint32_t)lane << 2) | c;
            if (e < e0) { e1 = e0; k1 = k0; e0 = e; k0 = key; }
            else if (e < e1) { e1 = e; k1 = key; }
        }
        warp_top32_from_64(e0, k0, e1, k1, lane);
        float emin = e0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) emin = fminf(emin, __shfl_xor_sync(0xFFFFFFFFu, emin, off));
        b_err = e0 - emin;
        b_st = k0 >> 16;
    }

    {
        uint32_t kk = b_st << 16;
        warp_bitonic_sort32(b_err, kk, lane, true);
        b_st = kk >> 16;
    }
    const uint32_t init_st16 = __shfl_sync(0xFFFFFFFFu, b_st, 0);
    const uint32_t init_low14 = (init_st16 >> 2) & 0x3FFFu;
    b_err = (lane == 0) ? 0.0f : 1e20f;
    b_st = init_st16;

    // Full 256-step tail-biting beam Viterbi pass (steps 249..255 close the ring)
    for (int step = 0; step < 256; ++step) {
        const float wt = __half2float(s_tgt[step]);
        float e0 = 1e20f, e1 = 1e20f;
        uint32_t k0 = ((uint32_t)lane << 2), k1 = ((uint32_t)lane << 2);
        const uint32_t bs = b_st >> 2;
        if (step < 249) {
            if (step == 0) {
                const uint32_t ps = __shfl_sync(0xFFFFFFFFu, bs, 0);
                if (lane < 4) {
                    const uint32_t nst = ps | ((uint32_t)lane << 14);
                    const float d = mul1_decode_f32(nst) - wt;
                    e0 = d * d;
                    k0 = (nst << 16) | (uint32_t)lane;
                }
            } else if (step == 1) {
                const int p = lane >> 2;
                const uint32_t c = (uint32_t)(lane & 3);
                const uint32_t ps = __shfl_sync(0xFFFFFFFFu, bs, p);
                const float pe = __shfl_sync(0xFFFFFFFFu, b_err, p);
                if (lane < 16) {
                    const uint32_t nst = ps | (c << 14);
                    const float d = mul1_decode_f32(nst) - wt;
                    e0 = pe + d * d;
                    k0 = (nst << 16) | ((uint32_t)p << 2) | c;
                }
            } else {
                if (b_err < 1e19f) {
#pragma unroll
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint32_t nst = bs | (c << 14);
                        const float d = mul1_decode_f32(nst) - wt;
                        const float e = b_err + d * d;
                        const uint32_t key = (nst << 16) | ((uint32_t)lane << 2) | c;
                        if (e < e0) { e1 = e0; k1 = k0; e0 = e; k0 = key; }
                        else if (e < e1) { e1 = e; k1 = key; }
                    }
                }
                warp_top32_from_64(e0, k0, e1, k1, lane);
            }
        } else {
            const uint32_t req = (init_low14 >> (2 * (step - 249))) & 3u;
            if (b_err < 1e19f) {
                const uint32_t nst = bs | (req << 14);
                const float d = mul1_decode_f32(nst) - wt;
                e0 = b_err + d * d;
                k0 = (nst << 16) | ((uint32_t)lane << 2) | req;
            }
        }
        float emin = e0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) emin = fminf(emin, __shfl_xor_sync(0xFFFFFFFFu, emin, off));
        b_err = (e0 < 1e19f) ? (e0 - emin) : 1e20f;
        b_st = k0 >> 16;
        s_bp[step][lane] = static_cast<uint8_t>(k0 & 0xFFu);
    }

    __syncwarp();
    uint32_t bk = static_cast<uint32_t>(lane);
    warp_bitonic_sort32(b_err, bk, lane, true);
    int cur = static_cast<int>(__shfl_sync(0xFFFFFFFFu, bk, 0));

    if (lane == 0) {
        uint32_t words[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) words[i] = 0u;
        for (int step = 255; step >= 0; --step) {
            const uint8_t bp = s_bp[step][cur];
            const uint32_t c_sym = bp & 3u;
            cur = bp >> 2;
            const int bpos = (2 * step + 14) & 511;
            const int k_ring = bpos >> 5;
            const int bit_in_w = bpos & 31;
            const int w_idx = (16 - k_ring) & 15;
            words[w_idx] |= (c_sym << bit_in_w);
        }
        uint32_t* dst_w = out_words + (size_t)tile_id * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) dst_w[i] = words[i];
    }
}

// 2-warp BEAM=64 kernel (64 threads/CTA, 17.5 KB smem, 0 spills, 10.3+ dB SQNR)
__global__ void __launch_bounds__(64, 8) k2_transcode_beam64_kernel(
    const __half* __restrict__ w_tiles,
    uint32_t* __restrict__ out_words,
    int n_tiles
) {
    const int tile_id = blockIdx.x;
    if (tile_id >= n_tiles) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_tgt[256];
    __shared__ __align__(16) float s_e[128];
    __shared__ __align__(16) uint32_t s_k[128];
    __shared__ __align__(16) uint8_t s_bp[256][64];

    const __half* tile_in = w_tiles + (size_t)tile_id * 256;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 64;
        s_tgt[idx] = tile_in[c_t_to_rc[idx]];
    }
    __syncthreads();

    float b_err = 0.0f;
    uint32_t b_st = ((uint32_t)(tid * 257u) & 0x3FFFu) << 2;

    for (int step = 240; step < 256; ++step) {
        const float wt = __half2float(s_tgt[step]);
        float e0 = 1e30f, e1 = 1e30f;
        uint32_t k0 = 0, k1 = 0;
        const uint32_t bs = b_st >> 2;
#pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t nst = bs | (c << 14);
            const float d = mul1_decode_f32(nst) - wt;
            const float e = b_err + d * d;
            const uint32_t key = (nst << 16) | ((uint32_t)tid << 2) | c;
            if (e < e0) { e1 = e0; k1 = k0; e0 = e; k0 = key; }
            else if (e < e1) { e1 = e; k1 = key; }
        }
        warp_bitonic_sort32(e0, k0, lane, true);
        warp_bitonic_sort32(e1, k1, lane, false);
        float a_e = (e0 <= e1) ? e0 : e1; uint32_t a_k = (e0 <= e1) ? k0 : k1;
        float b_e = (e0 <= e1) ? e1 : e0; uint32_t b_k = (e0 <= e1) ? k1 : k0;
        merge32(a_e, a_k, lane, true);
        merge32(b_e, b_k, lane, true);
        s_e[wid * 32 + lane] = a_e; s_k[wid * 32 + lane] = a_k;
        s_e[64 + wid * 32 + lane] = b_e; s_k[64 + wid * 32 + lane] = b_k;
        __syncthreads();
        const int ow = wid ^ 1;
        const float ob_e = s_e[64 + ow * 32 + (31 - lane)];
        const uint32_t ob_k = s_k[64 + ow * 32 + (31 - lane)];
        if (ob_e < a_e) { a_e = ob_e; a_k = ob_k; }
        const float emin = fminf(s_e[0], s_e[32]);
        b_err = a_e - emin;
        b_st = a_k >> 16;
        __syncthreads();
    }

    s_e[tid] = b_err;
    s_k[tid] = b_st;
    __syncthreads();
    if (tid == 0) {
        int bi = 0;
        for (int i = 1; i < 64; ++i) if (s_e[i] < s_e[bi]) bi = i;
        s_k[0] = s_k[bi];
    }
    __syncthreads();
    const uint32_t init_st16 = s_k[0];
    __syncthreads();
    const uint32_t init_low14 = (init_st16 >> 2) & 0x3FFFu;

    b_err = (tid == 0) ? 0.0f : 1e20f;
    b_st = init_st16;

    for (int step = 0; step < 256; ++step) {
        const float wt = __half2float(s_tgt[step]);
        float a_e = 1e20f;
        uint32_t a_k = ((uint32_t)tid << 2);
        const uint32_t bs = b_st >> 2;
        if (step < 249) {
            if (step == 0) {
                if (tid == 0) s_k[0] = bs;
                __syncthreads();
                const uint32_t ps = s_k[0];
                if (tid < 4) {
                    const uint32_t nst = ps | ((uint32_t)tid << 14);
                    const float d = mul1_decode_f32(nst) - wt;
                    a_e = d * d;
                    a_k = (nst << 16) | (uint32_t)tid;
                }
                __syncthreads();
            } else if (step == 1) {
                s_k[tid] = bs; s_e[tid] = b_err;
                __syncthreads();
                if (tid < 16) {
                    const int p = tid >> 2;
                    const uint32_t c = (uint32_t)(tid & 3);
                    const uint32_t nst = s_k[p] | (c << 14);
                    const float d = mul1_decode_f32(nst) - wt;
                    a_e = s_e[p] + d * d;
                    a_k = (nst << 16) | ((uint32_t)p << 2) | c;
                }
                __syncthreads();
            } else if (step == 2) {
                s_k[tid] = bs; s_e[tid] = b_err;
                __syncthreads();
                const int p = tid >> 2;
                const uint32_t c = (uint32_t)(tid & 3);
                const uint32_t nst = s_k[p] | (c << 14);
                const float d = mul1_decode_f32(nst) - wt;
                a_e = s_e[p] + d * d;
                a_k = (nst << 16) | ((uint32_t)p << 2) | c;
                __syncthreads();
            } else {
                float e0 = 1e20f, e1 = 1e20f;
                uint32_t k0 = ((uint32_t)tid << 2), k1 = k0;
                if (b_err < 1e19f) {
#pragma unroll
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint32_t nst = bs | (c << 14);
                        const float d = mul1_decode_f32(nst) - wt;
                        const float e = b_err + d * d;
                        const uint32_t key = (nst << 16) | ((uint32_t)tid << 2) | c;
                        if (e < e0) { e1 = e0; k1 = k0; e0 = e; k0 = key; }
                        else if (e < e1) { e1 = e; k1 = key; }
                    }
                }
                warp_bitonic_sort32(e0, k0, lane, true);
                warp_bitonic_sort32(e1, k1, lane, false);
                a_e = (e0 <= e1) ? e0 : e1; a_k = (e0 <= e1) ? k0 : k1;
                float b_e = (e0 <= e1) ? e1 : e0; uint32_t b_k = (e0 <= e1) ? k1 : k0;
                merge32(a_e, a_k, lane, true);
                merge32(b_e, b_k, lane, true);
                s_e[wid * 32 + lane] = a_e; s_k[wid * 32 + lane] = a_k;
                s_e[64 + wid * 32 + lane] = b_e; s_k[64 + wid * 32 + lane] = b_k;
                __syncthreads();
                const int ow = wid ^ 1;
                const float ob_e = s_e[64 + ow * 32 + (31 - lane)];
                const uint32_t ob_k = s_k[64 + ow * 32 + (31 - lane)];
                if (ob_e < a_e) { a_e = ob_e; a_k = ob_k; }
                __syncthreads();
            }
        } else {
            const uint32_t req = (init_low14 >> (2 * (step - 249))) & 3u;
            if (b_err < 1e19f) {
                const uint32_t nst = bs | (req << 14);
                const float d = mul1_decode_f32(nst) - wt;
                a_e = b_err + d * d;
                a_k = (nst << 16) | ((uint32_t)tid << 2) | req;
            }
        }
        float emin = a_e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) emin = fminf(emin, __shfl_xor_sync(0xFFFFFFFFu, emin, off));
        if (lane == 0) s_e[wid] = emin;
        __syncthreads();
        const float gmin = fminf(s_e[0], s_e[1]);
        b_err = (a_e < 1e19f) ? (a_e - gmin) : 1e20f;
        b_st = a_k >> 16;
        s_bp[step][tid] = static_cast<uint8_t>(a_k & 0xFFu);
        __syncthreads();
    }

    s_e[tid] = b_err;
    __syncthreads();
    if (tid == 0) {
        int cur = 0;
        for (int i = 1; i < 64; ++i) if (s_e[i] < s_e[cur]) cur = i;
        uint32_t words[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) words[i] = 0u;
        for (int step = 255; step >= 0; --step) {
            const uint8_t bp = s_bp[step][cur];
            const uint32_t c_sym = bp & 3u;
            cur = bp >> 2;
            const int bpos = (2 * step + 14) & 511;
            const int k_ring = bpos >> 5;
            const int bit_in_w = bpos & 31;
            const int w_idx = (16 - k_ring) & 15;
            words[w_idx] |= (c_sym << bit_in_w);
        }
        uint32_t* dst_w = out_words + (size_t)tile_id * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) dst_w[i] = words[i];
    }
}

extern "C" void set_rc_table(const uint8_t* h_tbl) {
    cudaMemcpyToSymbol(c_t_to_rc, h_tbl, 256);
}
extern "C" void launch_k2_beam32(const void* w_tiles, void* out_words, int n_tiles, cudaStream_t s) {
    k2_transcode_beam32_kernel<<<n_tiles, 32, 0, s>>>(
        reinterpret_cast<const __half*>(w_tiles), reinterpret_cast<uint32_t*>(out_words), n_tiles);
}
extern "C" void launch_k2_beam64(const void* w_tiles, void* out_words, int n_tiles, cudaStream_t s) {
    k2_transcode_beam64_kernel<<<n_tiles, 64, 0, s>>>(
        reinterpret_cast<const __half*>(w_tiles), reinterpret_cast<uint32_t*>(out_words), n_tiles);
}

