#!/usr/bin/env bash
# Run the standard concurrency sweep against a running server.
# Usage: TAG=a100-bf16-qwen3-4b MODEL=Qwen/Qwen3-4B GPU_HOUR_USD=1.10 ./scripts/sweep.sh
set -euo pipefail
: "${TAG:?set TAG}" "${MODEL:?set MODEL}"
URL="${URL:-http://localhost:8000}"
for shape in "512 128" "2048 256"; do
  set -- $shape
  uv run python -m bench.loadgen --url "$URL" --model "$MODEL" \
    --concurrency 1 2 4 8 16 32 64 128 --requests 256 \
    --prompt-tokens "$1" --max-tokens "$2" \
    --gpu-hour-usd "${GPU_HOUR_USD:-0}" --tag "${TAG}-p$1-o$2" --out results
done
