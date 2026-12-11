#!/bin/bash
#SBATCH --job-name=llm-serve-bench
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch --export=MODEL=Qwen/Qwen3-4B,QUANT=none,TAG=a100-bf16 scripts/slurm_a100.sbatch
set -euo pipefail
mkdir -p logs
./scripts/serve_vllm.sh > "logs/server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER=$!
until curl -sf http://localhost:8000/health >/dev/null; do sleep 5; done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "results/${TAG}-gpu.csv"
./scripts/sweep.sh
kill "$SERVER"
