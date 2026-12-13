#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include "beast_overdrive_core.h"
#include "beast_overdrive_core.cu"

#define CK(x) do { auto e = (x); if (e != cudaSuccess) { printf("CUDA ERR %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(7); } } while(0)

int main() {
    int *p, *map;
    float *w;
    uint32_t *alive;
    uint64_t *anchor;
    CK(cudaMallocManaged(&p, 4 * 7 * 4));
    CK(cudaMallocManaged(&w, 4 * 7 * 4));
    CK(cudaMallocManaged(&map, 384 * 4));
    CK(cudaMallocManaged(&alive, 4));
    CK(cudaMallocManaged(&anchor, 8));
    for (int i = 0; i < 384; ++i) map[i] = -1;
    map[22] = 386; map[12] = 385;

    int row0_res[6][6];
    int row1_k2[6];
    int row0_k2[6];
    for (int t = 0; t < 6; ++t) {
        const float wt[7] = {0.54f, 0.375f, 0.21f, 0.15f, 0.135f, 0.09f, 1.f};
        for (int i = 0; i < 28; ++i) {
            p[i] = (i % 7 == 6) ? 448 : 10 * (1 + i / 7) + i % 7;
            w[i] = wt[i % 7];
        }
        *alive = (t == 3) ? 7u : 15u;
        *anchor = (t < 2 || t >= 4) ? 3ull : 1ull;
        if (t == 1) p[7] = 14;
        if (t == 2 || t == 3) p[21] = 14;
        if (t == 5) {
            for (int j = 0; j < 7; ++j) { std::swap(p[j], p[7 + j]); }
        }
        int mode = (t < 2 || t >= 4) ? 1 : 3;
        beast_dsv41_coupled_moe_routing_kernel<<<1, 256>>>(
            p, w, map, alive, nullptr, nullptr, anchor, 4, 7, 6,
            (t == 2 || t == 3), mode, 0.25f, 4, 0.115f, 0.155f, 3, 1, nullptr);
        CK(cudaDeviceSynchronize());
        for (int k = 0; k < 6; ++k) row0_res[t][k] = p[k];
        row0_k2[t] = p[2];
        row1_k2[t] = p[9];
        printf("probe t=%d row0=[%d,%d,%d,%d,%d,%d] row1_k2=%d\n",
               t, p[0], p[1], p[2], p[3], p[4], p[5], p[9]);
    }
    for (int k = 0; k < 6; ++k) {
        if (row0_res[0][k] != row0_res[1][k]) { printf("FAIL t0!=t1 at k=%d\n", k); return 1; }
        if (row0_res[2][k] != row0_res[3][k]) { printf("FAIL t2!=t3 at k=%d\n", k); return 2; }
    }
    if (row1_k2[4] != 22 || row0_k2[5] != 22 || row1_k2[5] != 12) {
        printf("FAIL t4/t5 anchor HotBP protection: t4_r1k2=%d t5_r0k2=%d t5_r1k2=%d\n",
               row1_k2[4], row0_k2[5], row1_k2[5]);
        return 3;
    }
    printf("PROBE_T0_T5_INVARIANCE_PASS\n");

    for (int i = 0; i < 28; ++i) { p[i] = 10 * (1 + i / 7) + i % 7; w[i] = 0.1f * (7 - (i % 7)); }
    *alive = 1u; *anchor = 1ull;
    beast_dsv41_coupled_moe_routing_kernel<<<1, 256>>>(
        p, w, map, alive, nullptr, nullptr, anchor, 4, 7, 6, 1, 3, 0.25f, -1, 0.115f, 0.155f, 3, 1, nullptr);
    CK(cudaDeviceSynchronize());
    for (int r = 0; r < 4; ++r) for (int k = 0; k < 6; ++k) {
        if (p[r * 7 + k] != 10 * (1 + r) + k) { printf("FAIL STRICT_VERIFY modified r=%d k=%d\n", r, k); return 4; }
    }
    printf("STRICT_VERIFY_EXACT_PASS\n");

    int *p8; float *w8;
    CK(cudaMallocManaged(&p8, 8 * 8 * 4));
    CK(cudaMallocManaged(&w8, 8 * 8 * 4));
    for (int i = 0; i < 64; ++i) { p8[i] = (i * 7) % 250; w8[i] = 1.0f / float(1 + (i % 8)); }
    beast_dsv41_coupled_moe_routing_kernel<<<1, 256>>>(p8, w8, nullptr, alive, nullptr, nullptr, anchor, 4, 8, 3, 0, 0, 0.f, 1, 0.1f, 0.15f, 3, 2, nullptr);
    beast_glm53_coupled_moe_routing_kernel<<<1, 256>>>(p8, w8, alive, anchor, 4, 8, 8, 0, 1, 0.1f, 0.15f, 5, 3, 0, nullptr);
    beast_qwen4_coupled_moe_routing_kernel<<<1, 256>>>(p8, w8, alive, anchor, 4, 8, 8, 0, 1, 0.1f, 0.15f, 5, 3, 0, nullptr);
    CK(cudaDeviceSynchronize());
    printf("TEMPLATED_FAMILIES_384_288_256_PASS\n");

    const int ROWS = 16, N = 64640, V = 129280;
    std::vector<float> full(ROWS * V);
    std::mt19937 rng(42);
    for (auto& v : full) v = (float(rng() % 20000) - 10000.f) / 1000.f;
    std::vector<int32_t> tgts(ROWS);
    for (int r = 0; r < ROWS; ++r) tgts[r] = (r % 2 == 0) ? (r * 137) : (N + r * 251);
    float *d_s0, *d_s1, *d_o0, *d_o1; int32_t *d_t;
    CK(cudaMalloc(&d_s0, ROWS * N * 4)); CK(cudaMalloc(&d_s1, ROWS * N * 4));
    CK(cudaMalloc(&d_o0, ROWS * 3 * 4)); CK(cudaMalloc(&d_o1, ROWS * 3 * 4));
    CK(cudaMalloc(&d_t, ROWS * 4));
    std::vector<float> h0(ROWS * N), h1(ROWS * N);
    for (int r = 0; r < ROWS; ++r) {
        std::copy(&full[r * V], &full[r * V + N], &h0[r * N]);
        std::copy(&full[r * V + N], &full[r * V + V], &h1[r * N]);
    }
    CK(cudaMemcpy(d_s0, h0.data(), h0.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s1, h1.data(), h1.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_t, tgts.data(), ROWS * 4, cudaMemcpyHostToDevice));
    beast_chunk_target_logprob_kernel<<<ROWS, 256>>>(d_s0, N, N, 0, d_t, d_o0);
    beast_chunk_target_logprob_kernel<<<ROWS, 256>>>(d_s1, N, N, N, d_t, d_o1);
    CK(cudaDeviceSynchronize());
    std::vector<float> o0(ROWS * 3), o1(ROWS * 3);
    CK(cudaMemcpy(o0.data(), d_o0, ROWS * 3 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o1.data(), d_o1, ROWS * 3 * 4, cudaMemcpyDeviceToHost));
    double max_err = 0.0;
    for (int r = 0; r < ROWS; ++r) {
        double gmax = std::max(o0[r*3], o1[r*3]);
        double gsum = o0[r*3+1] * exp((double)o0[r*3] - gmax) + o1[r*3+1] * exp((double)o1[r*3] - gmax);
        double tval = (tgts[r] < N) ? o0[r*3+2] : o1[r*3+2];
        double gpu_lp = tval - gmax - log(gsum);
        double cmax = -1e30;
        for (int c = 0; c < V; ++c) cmax = std::max(cmax, (double)full[r*V + c]);
        double csum = 0.0;
        for (int c = 0; c < V; ++c) csum += exp((double)full[r*V + c] - cmax);
        double cpu_lp = (double)full[r*V + tgts[r]] - cmax - log(csum);
        max_err = std::max(max_err, fabs(gpu_lp - cpu_lp));
    }
    printf("CHUNK_LOGPROB_MAX_ERR=%.3e\n", max_err);
    if (max_err > 1e-5) { printf("FAIL logprob err too large\n"); return 5; }

    double peaked[64], flat[64];
    for (int i = 0; i < 64; ++i) { peaked[i] = 20.0 - 0.8 * i; flat[i] = 1.0 - 0.001 * i; }
    double rf_p[2] = {peaked[63], peaked[63]}, rf_f[2] = {flat[63], flat[63]};
    int vn[2] = {64640, 64640};
    auto cp = beast_certify_top_p(peaked, 64, rf_p, vn, 2, 64, 1.0, 0.95);
    auto cf = beast_certify_top_p(flat, 64, rf_f, vn, 2, 64, 1.0, 0.95);
    printf("TOPP_CERT peaked=%d (keep=%d) flat=%d\n", cp.certified, cp.keep_count, cf.certified);
    if (cp.certified != 1 || cf.certified != 0) { printf("FAIL top-p cert\n"); return 6; }

    cudaFree(p); cudaFree(w); cudaFree(map); cudaFree(alive); cudaFree(anchor);
    cudaFree(p8); cudaFree(w8); cudaFree(d_s0); cudaFree(d_s1); cudaFree(d_o0); cudaFree(d_o1); cudaFree(d_t);
    printf("ALL_OVERDRIVE_CORE_TESTS_PASS\n");
    return 0;
}

