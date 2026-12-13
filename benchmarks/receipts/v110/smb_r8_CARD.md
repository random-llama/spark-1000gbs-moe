# Cyber-Frost-35B-TP2 · SparkModelBench

2x NVIDIA DGX Spark (GB10, 128 GB LPDDR5x unified memory each, 256 GB total, stock active air cooling, 3.0 GHz Cortex-X925 cap) · TensorFold Native + BeastLlama Overdrive r8 (sm_121a NVFP4 + Dual-HCA tp_roce ibverbs + SHARD_HEAD=1 + exact TP=2 32K prompt_logprobs + snap_tail GDN/QSA warm cache)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `6696aedff9e3`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 7.80 | 1224 |
| node-idempotency | True | True | 13.30 | 3333 |
| go-worker-pool | True | True | 49.00 | 3694 |
| go-transfer-ledger | True | True | 66.90 | 5233 |
| statement-redact | False | False | 43.40 | 8374 |
| stock-transfer | True | True | 6.20 | 328 |
| payment-recovery | True | True | 4.90 | 652 |
| ticket-routing | True | True | 2.10 | 216 |
| evidence-revisions | True | True | 2.70 | 325 |
| multilingual-evidence | True | True | 2.40 | 318 |
| long-context-retrieval | True | True | 5.60 | 108 |
| security-boundary | False | True | 9.00 | 801 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 24,205 | 1.31100 | 3.71 | 0 | 10.47 |
| Long 32K doc | 31,466 | 0.60823 | 1.84 | 0 | 11.23 |
| Overall | 55,671 | 0.91379 | 2.49 | 0 | 21.69 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 290.91 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 19,113 | 6/6 | 13.72 |
| 32768 | 38,153 | 6/6 | 32.33 |
| 65536 | 76,233 | 6/6 | 39.82 |
| 131072 | 144,573 | 6/6 | 205.04 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 166.92 | 22.15 | 3497 | 5/5 |
| prose | 63.68 | 21.30 | 1382 | 5/5 |
| structured | 210.34 | 6.33 | 1307 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 119.94 | 128.50 | 0.15 |
| 2 | 165.58 | 102.14 | 0.24 |
| 4 | 252.53 | 79.37 | 0.39 |
| 8 | 473.08 | 79.44 | 0.73 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 21.02 | 16.66, 11.90, 14.61, 3.50 | 0.80 | True |
| 1 | 21.07 | 3.35, 13.09, 15.82, 5.15 | 0.81 | True |
| 2 | 21.20 | 3.38, 13.17, 15.91, 5.21 | 0.81 | True |
| 3 | 21.09 | 3.36, 13.11, 15.83, 5.16 | 0.81 | True |

Median measured wall time **21.09 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 2.17 | 3,784.37 | 0.07 | 110,773.06 | zero cached tokens reported |
| 32768 | 8.59 | 3,813.14 | 0.10 | 343,016.26 | zero cached tokens reported |
| 65536 | 16.48 | 3,976.86 | 0.12 | 539,599.68 | zero cached tokens reported |
| 131072 | 34.95 | 3,750.62 | 0.17 | 785,318.42 | zero cached tokens reported |
| 262144 | 76.15 | 3,442.41 | 0.29 | 906,696.18 | zero cached tokens reported |
