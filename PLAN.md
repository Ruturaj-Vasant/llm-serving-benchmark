# Plan

Public models and synthetic prompts only.

## Experiment matrix

| Factor | Levels |
|---|---|
| Model | Qwen3-4B, Qwen3-8B (public weights) |
| Precision | bf16, fp8 (weight-only on A100), 4-bit AWQ |
| GPU | A100 40 GB (Slurm); RTX 4070 later |
| Batch limit (`--max-num-seqs`) | 16, 64, 256 |
| Workload shape | short (512 in / 128 out), long (2048 in / 256 out) |
| Concurrency | 1, 2, 4, 8, 16, 32, 64, 128 |

## Milestones

1. **Baseline.** Qwen3-4B bf16 on one A100. Check the harness numbers against vLLM's own metrics endpoint (`/metrics`). Plot latency against throughput and find the knee.
2. **The matrix on A100.** Precision × batch limit × workload shape. Record GPU memory, KV-cache usage and preemptions from vLLM's metrics.
3. **Model and write-up.**
   - Fit a simple capacity model: Little's law for queueing, plus a decode-step cost that grows with batch size. Use it to predict the concurrency where p99 TTFT crosses a target, such as 500 ms, then check that prediction on a held-out configuration.
   - Results table, charts, and the answer to "how much traffic can one GPU serve at p99 < X".

## Lessons so far

- **Run 1 reused prompts.** Every load level used the same seed, so vLLM's prefix cache served most prompt tokens at low concurrency and TTFT looked far better than real traffic would see. Fix: each level now seeds its own prompts, and the load generator reads vLLM's prefix-cache counters before and after each level and records the hit rate (`prefix_cache_hit_pct`), warning above 5%.
