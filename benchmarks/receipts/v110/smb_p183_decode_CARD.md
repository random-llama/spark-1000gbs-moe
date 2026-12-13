# DeepSeek-V4.1-Flash · SparkModelBench

2x NVIDIA DGX Spark (GB10, 128 GB LPDDR5x unified memory each, 256 GB total, stock active air cooling, 3.0 GHz Cortex-X925 cap) · TensorFold 1.0.2 + BeastLlama Phase 18 Overdrive v2 (refill.cuh Top-64 + race-free merge_tie K2 + anchor-invariant router + Packed Short Prefill + 256-tok Radix Cache + Decode-Graph Suffix + 665KB IG-DREM L15 + /v1/completions 32K logprobs)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt-logprob fidelity, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `6696aedff9e3`

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 84.57 | 68.51 | 5812 | 5/5 |
| prose | 56.88 | 37.55 | 2190 | 5/5 |
| structured | 112.13 | 5.81 | 608 | 5/5 |
