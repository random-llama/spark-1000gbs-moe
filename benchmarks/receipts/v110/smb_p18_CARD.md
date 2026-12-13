# DeepSeek-V4.1-Flash · SparkModelBench

2x NVIDIA DGX Spark (GB10, 128 GB LPDDR5x unified memory each, 256 GB total, stock active air cooling, 3.0 GHz Cortex-X925 cap) · TensorFold 1.0.2 + BeastLlama Phase 18 Overdrive v2 (refill.cuh Top-64 + race-free merge_tie K2 + anchor-invariant router + Packed Short Prefill + 256-tok Radix Cache + Decode-Graph Suffix + 665KB IG-DREM L15 + /v1/completions 32K logprobs)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `6696aedff9e3`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | False | True | 17.60 | 984 |
| node-idempotency | False | True | 30.60 | 2152 |
| go-worker-pool | False | True | 92.20 | 5202 |
| go-transfer-ledger | False | True | 81.80 | 4375 |
| statement-redact | False | False | 107.20 | 8522 |
| stock-transfer | False | True | 7.30 | 359 |
| payment-recovery | False | True | 12.90 | 768 |
| ticket-routing | False | True | 5.90 | 209 |
| evidence-revisions | False | True | 6.60 | 300 |
| multilingual-evidence | False | True | 6.30 | 317 |
| long-context-retrieval | False | True | 8.20 | 99 |
| security-boundary | False | True | 20.80 | 1493 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.32752 | 3.77 | 0 | 69.16 |
| Long 32K doc | 31,430 | 0.58023 | 1.79 | 0 | 73.90 |
| Overall | 54,957 | 0.90014 | 2.46 | 0 | 143.06 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 187.35 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 22.75 |
| 32768 | 19,115 | 6/6 | 31.11 |
| 65536 | 38,155 | 6/6 | 48.37 |
| 131072 | 72,325 | 6/6 | 85.12 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 93.97 | 87.59 | 8192 | 0/5 |
| prose | 64.16 | 34.06 | 2108 | 5/5 |
| structured | 132.63 | 4.20 | 476 | 5/5 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 43.03 | 6.77, 13.46, 20.71, 28.23 | 0.91 | True |
| 1 | 41.82 | 6.59, 13.30, 20.34, 27.67 | 0.90 | True |
| 2 | 42.08 | 6.60, 13.27, 20.29, 27.57 | 0.90 | True |
| 3 | 42.49 | 6.69, 13.41, 20.46, 27.86 | 0.96 | True |

Median measured wall time **42.08 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 3.38 | 2,419.99 | 0.33 | 24,727.13 | zero cached tokens reported |
| 32768 | 12.75 | 2,570.74 | 0.35 | 93,716.31 | zero cached tokens reported |
| 65536 | 25.40 | 2,579.87 | 0.36 | 179,433.68 | zero cached tokens reported |
| 131072 | 51.74 | 2,533.04 | 0.40 | 332,189.47 | zero cached tokens reported |
| 262144 | 106.85 | 2,453.39 | 0.46 | 564,555.48 | zero cached tokens reported |
