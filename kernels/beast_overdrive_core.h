// Copyright 2026 Robert Hattala / Random Llama Software, LLC
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
// Portable C/CUDA Overdrive v2 Core shared across DeepSeek (TF 1.0.2),
// GLM-5.3 (TF 1.3.0), and Qwen4 (TF flashnext).
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Portable monotonic committed-token counter (wall & common-window telemetry)
typedef struct beast_commit_counter {
    uint64_t committed_tokens;
    uint64_t rejected_drafts;
    uint64_t verified_rounds;
    uint64_t total_requests;
    uint64_t skipped_sse_lines;
} beast_commit_counter_t;

// Portable 256-token page-aligned Radix Prefix Cache contract key
typedef struct beast_radix_key {
    uint64_t model_overlay_hash;
    uint64_t template_hash;
    uint64_t numerical_policy_hash; // strict_verify | quant | kv_fmt | attn_mode
    uint64_t tenant_id;
    uint32_t page_tokens;           // default 256
    uint32_t strict_only;           // 1 = never reuse approximate KV
} beast_radix_key_t;

// Certified top-64/128 nucleus (top_p) mass coverage check result
typedef struct beast_topp_cert {
    int certified;          // 1 = mathematically exact within top-K pairs; 0 = fallback to full logits
    int keep_count;         // number of top pairs in nucleus when certified == 1
    double top_mass;        // sum exp((v - M)/T) over merged candidates
    double tail_upper_mass; // outward-rounded upper bound on omitted vocab mass
} beast_topp_cert_t;

static inline beast_topp_cert_t beast_certify_top_p(
    const double* sorted_vals,
    int n_merged,
    const double* rank_floor,
    const int* rank_vocab_n,
    int world,
    int k_per_rank,
    double temperature,
    double top_p
) {
    beast_topp_cert_t res = {0, 0, 0.0, 0.0};
    if (n_merged <= 0 || world <= 0 || temperature <= 0.0 || !(top_p > 0.0 && top_p < 1.0)) {
        return res;
    }
    double inv_t = 1.0 / (temperature > 1e-6 ? temperature : 1e-6);
    double mx = sorted_vals[0] * inv_t;
    double top_sum = 0.0;
    for (int i = 0; i < n_merged; ++i) {
        double d = sorted_vals[i] * inv_t - mx;
        if (d > -745.0) top_sum += __builtin_exp(d);
    }
    double tail_ub = 0.0;
    for (int r = 0; r < world; ++r) {
        int rem = rank_vocab_n[r] - k_per_rank;
        if (rem > 0) {
            double d = rank_floor[r] * inv_t - mx;
            if (d > -745.0) tail_ub += (double)rem * __builtin_exp(d);
        }
    }
    tail_ub *= 1.000001;
    double z_lo = top_sum * 0.999999;
    double z_hi = top_sum + tail_ub;
    double acc = 0.0;
    for (int i = 0; i < n_merged; ++i) {
        double d = sorted_vals[i] * inv_t - mx;
        double p_i = (d > -745.0) ? __builtin_exp(d) : 0.0;
        double prev = acc;
        acc += p_i;
        if (acc >= top_p * z_hi) {
            if (i == 0 || prev < top_p * z_lo) {
                res.certified = 1;
                res.keep_count = i + 1;
                res.top_mass = top_sum;
                res.tail_upper_mass = tail_ub;
                return res;
            }
            res.certified = 0;
            res.top_mass = top_sum;
            res.tail_upper_mass = tail_ub;
            return res;
        }
    }
    res.certified = 0;
    res.top_mass = top_sum;
    res.tail_upper_mass = tail_ub;
    return res;
}

#ifdef __cplusplus
}
#endif

