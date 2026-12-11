# LLM serving capacity on one A100

**Question:** at what load does one GPU stop meeting its p99 latency target, and how do model size, precision and vLLM's batch limit move that point?

The matrix: Qwen3-4B and Qwen3-8B, in bf16, fp8 and 4-bit AWQ, at three batch limits (16, 64, 256), two request shapes (512 in / 128 out and 2048 in / 256 out), and 1 to 128 concurrent users, served with vLLM on an A100 40 GB.

## Status

- **Run 1 finished** on an A100: 18 configurations, 288 summary rows, 0 failed requests.
- **It had a flaw, now fixed.** Every load level reused the same prompts, and vLLM's prefix-cache counters showed about 97% of prompt tokens served from cache at 2 to 16 users. Latency at low load looked unrealistically good. The harness now gives every level its own prompts and records the prefix-cache hit rate per level, warning above 5%.
- **Run 2 is pending.** Full latency and throughput results will be added here.

## What run 1 can already say

Single-user decode speed is not affected by the cache problem. Output tokens per second at concurrency 1, 512 prompt / 128 output tokens:

| Model | bf16 | fp8 | AWQ (4-bit) |
|---|---|---|---|
| Qwen3-4B | 118 | 166 | 206 |
| Qwen3-8B | 75 | 112 | 156 |

fp8 on an A100 is weight-only (vLLM's Marlin kernels), since the A100 has no fp8 tensor cores.

## What it measures

For every model × precision × batch limit × shape × concurrency level:

| Metric | Why it matters |
|---|---|
| **TTFT** p50/p95/p99 (time to first token) | What users feel. Grows with queueing and prefill. |
| **TPOT** p50/p95/p99 (time per output token) | Decode speed. Grows as batches get bigger. |
| **End-to-end latency** p50/p95/p99 | The SLO most teams actually set. |
| **Output tokens/s and requests/s** | Capacity. |
| **$ per 1M output tokens** | Throughput combined with the GPU's hourly price. |
| **Prefix-cache hit rate** | Proof that the benchmark is not being flattered by cached prompts. |

The Slurm runs also save vLLM's `/metrics` after every level (KV-cache usage, preemptions, queue length) and sample `nvidia-smi` once a second (GPU utilization, memory, power).

## How it works

- `bench/loadgen.py`: async load generator for any OpenAI-compatible server (vLLM, SGLang, TGI). Streams responses and timestamps the first and last token. Fixed prompt and output lengths (`ignore_eos`) keep runs comparable. Writes per-request JSONL and a summary CSV.
- `bench/mock_server.py`: a fake batching server, so the harness can be tested without a GPU.
- `scripts/`: start vLLM for one configuration and run the standard sweep on any GPU machine.
- `slurm/`: the full A100 matrix as resumable Slurm jobs. See [slurm/README.md](slurm/README.md).

## Run it

```bash
uv sync
# Test without a GPU
uv run python -m bench.mock_server --port 8000 &
uv run python -m bench.loadgen --url http://localhost:8000 --model mock --concurrency 1 8 --requests 24 --max-tokens 20

# One configuration on a GPU machine with vLLM installed
MODEL=Qwen/Qwen3-4B MAX_SEQS=64 ./scripts/serve_vllm.sh &
TAG=a100-bf16-qwen3-4b MODEL=Qwen/Qwen3-4B GPU_HOUR_USD=1.10 ./scripts/sweep.sh
```

`GPU_HOUR_USD` is whatever your GPU costs per hour; it only feeds the $ per 1M tokens column.

## Next

1. Run 2 with the fixed harness, then the latency against throughput curves and where each configuration's p99 crosses a target.
2. A simple capacity model (Little's law for queueing plus a decode cost that grows with batch size) that predicts that point before running the sweep.
3. Check the model's prediction on a configuration it has not seen.

See [PLAN.md](PLAN.md) for the full matrix and milestones.
