# GLM-5.3-Flash · SparkModelBench

2x NVIDIA DGX Spark (GB10, 128 GB LPDDR5x unified memory each, 256 GB total, stock active air cooling, 3.0 GHz Cortex-X925 cap) · TensorFold 1.3.0 (81de26f6) + MiaAI-Lab 1104 + BeastLlama M2 Overdrive (q8 dense + q8 head + Coal6 margin=0.85 + Exact Top-8 prefill/logprobs + PREFILL_SHARE=0.90/4096 + KV_SHARD=1 + 15.6 GiB Radix prompt cache + L2PF)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `6696aedff9e3`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 13.10 | 560 |
| node-idempotency | True | True | 33.00 | 1425 |
| go-worker-pool | True | True | 62.80 | 1611 |
| go-transfer-ledger | True | True | 81.20 | 2273 |
| statement-redact | False | True | 56.80 | 2068 |
| stock-transfer | True | True | 5.00 | 140 |
| payment-recovery | True | True | 6.90 | 275 |
| ticket-routing | True | True | 3.20 | 90 |
| evidence-revisions | True | True | 3.10 | 102 |
| multilingual-evidence | True | True | 3.80 | 139 |
| long-context-retrieval | True | True | 12.40 | 41 |
| security-boundary | True | True | 7.60 | 281 |

## Enntity · distribution fidelity (prompt-logprob NLL)

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 22,380 | 1.52403 | 4.59 | 0 | 26.91 |
| Long 32K doc | 28,868 | 0.69622 | 2.01 | 0 | 22.59 |
| Overall | 51,248 | 1.05772 | 2.88 | 0 | 49.50 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 368.47 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 13,281 | 6/6 | 26.59 |
| 32768 | 26,436 | 6/6 | 50.83 |
| 65536 | 52,880 | 6/6 | 103.70 |
| 131072 | 100,064 | 6/6 | 187.35 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 65.73 | 33.24 | 2184 | 5/5 |
| prose | 35.85 | 28.33 | 1017 | 5/5 |
| structured | 93.21 | 5.07 | 437 | 5/5 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 69.17 | 11.84, 41.19, 50.05, 25.23 | 1.83 | True |
| 1 | 69.85 | 11.85, 41.35, 50.25, 25.35 | 1.82 | True |
| 2 | 70.00 | 11.86, 41.31, 50.25, 25.28 | 1.83 | True |
| 3 | 69.41 | 11.87, 41.48, 50.45, 25.43 | 1.84 | True |

Median measured wall time **69.85 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 5.97 | 1,372.51 | 5.97 | 1,372.66 | zero cached tokens reported |
| 32768 | 22.76 | 1,439.55 | 22.72 | 1,442.02 | zero cached tokens reported |
| 65536 | 45.22 | 1,449.16 | 45.21 | 1,449.54 | zero cached tokens reported |
| 131072 | 91.05 | 1,439.54 | 91.06 | 1,439.41 | zero cached tokens reported |
| 262144 | 184.21 | 1,423.10 | 183.90 | 1,425.48 | zero cached tokens reported |
