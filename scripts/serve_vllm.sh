#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server for one configuration.
# Usage: MODEL=Qwen/Qwen3-4B QUANT=none MAX_SEQS=256 ./scripts/serve_vllm.sh
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-4B}"
QUANT="${QUANT:-none}"            # none | fp8 | awq | bitsandbytes
MAX_SEQS="${MAX_SEQS:-256}"       # vLLM --max-num-seqs: the batch-size ceiling
MAX_LEN="${MAX_LEN:-4096}"
PORT="${PORT:-8000}"
EXTRA=()
[ "$QUANT" != "none" ] && EXTRA+=(--quantization "$QUANT")
exec vllm serve "$MODEL" --port "$PORT" --max-num-seqs "$MAX_SEQS" \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization 0.90 "${EXTRA[@]}"
