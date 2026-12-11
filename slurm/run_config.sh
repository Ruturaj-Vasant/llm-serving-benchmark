#!/bin/bash
# Runs inside the container on the GPU node. For each batch limit: start vLLM, warm up,
# run both workload shapes across all concurrency levels, save metrics and GPU samples.
set -uo pipefail
cd "$B"
export HF_HOME=$B/hf HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONNOUSERSITE=1
export TMPDIR=$B/tmp; mkdir -p "$TMPDIR" results/done results/metrics results/gpu results/warmup logs
PORT=8000
QARGS=(); [ "$QUANT" != none ] && QARGS=(--quantization "$QUANT")
python -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__)' > "results/env-$NAME.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv >> "results/env-$NAME.txt"

metrics() {  # save vLLM's Prometheus metrics (KV-cache use, preemptions, queue)
  python - "$1" <<'PY'
import sys, httpx
open(sys.argv[1], "w").write(httpx.get("http://localhost:8000/metrics", timeout=30).text)
PY
}

for SEQS in 16 64 256; do
  TAG="$NAME-s$SEQS"
  if [ -f "results/done/$TAG" ]; then echo "SKIP $TAG (already done)"; continue; fi
  echo "== $TAG: starting vLLM $(date)"
  vllm serve "$MODEL" --port $PORT --max-num-seqs $SEQS --max-model-len 4096 \
    --gpu-memory-utilization 0.90 ${QARGS[@]+"${QARGS[@]}"} > "logs/server-$TAG.log" 2>&1 &
  SERVER=$!
  ready=0
  for i in $(seq 1 180); do  # up to 15 minutes to load
    if ! kill -0 $SERVER 2>/dev/null; then break; fi
    python -c 'import httpx,sys; sys.exit(0 if httpx.get("http://localhost:8000/health",timeout=5).status_code==200 else 1)' 2>/dev/null && { ready=1; break; }
    sleep 5
  done
  if [ $ready != 1 ]; then
    echo "FAILED $TAG: server did not start. Last lines of logs/server-$TAG.log:"; tail -20 "logs/server-$TAG.log"
    kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; sleep 15; continue
  fi
  echo "== $TAG: ready $(date)"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > "results/gpu/$TAG.csv" 2>/dev/null &
  SMI=$!
  python -m bench.loadgen --model "$MODEL" --concurrency 8 --requests 16 --prompt-tokens 512 \
    --max-tokens 32 --tag "warmup-$TAG" --out results/warmup > /dev/null
  ok=1
  for shape in "512 128" "2048 256"; do
    set -- $shape
    for C in 1 2 4 8 16 32 64 128; do
      N=$(( C * 4 > 64 ? C * 4 : 64 ))
      python -m bench.loadgen --model "$MODEL" --concurrency $C --requests $N \
        --prompt-tokens $1 --max-tokens $2 --tag "$TAG-p$1-o$2" --out results | tail -1 || ok=0
      metrics "results/metrics/$TAG-p$1-o$2-c$C.prom" || true
    done
  done
  kill $SMI $SERVER 2>/dev/null; wait $SERVER 2>/dev/null
  pkill -f "vllm serve" 2>/dev/null; sleep 15  # let helper processes free GPU memory before the next start
  [ $ok = 1 ] && { date > "results/done/$TAG"; echo "== $TAG: done $(date)"; } || echo "FAILED $TAG: a sweep step failed"
done
echo "== $NAME finished $(date)"
