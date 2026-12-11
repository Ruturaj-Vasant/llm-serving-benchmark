#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# CPU only (0 GPU hours): checks the vLLM environment, tests the harness against the mock
# server, and downloads every model in configs.txt so GPU jobs never download.
set -uo pipefail
# Needs B, SIF and OV2 in the environment (slurm/start_all.sh exports them).
[ -n "${B:-}" ] && [ -n "${SIF:-}" ] && [ -n "${OV2:-}" ] || { echo "SETUP FAILED: B, SIF or OV2 not set"; exit 1; }
rm -f "$B/SETUP_OK"
singularity exec --overlay "$OV2:ro" "$SIF" /bin/bash -c "
  source /ext3/env.sh; cd $B
  export HF_HOME=$B/hf HF_HUB_OFFLINE=0 PYTHONNOUSERSITE=1
  python -c 'import vllm, httpx, torch; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__)' || exit 2
  python -m bench.mock_server --port 8199 >/dev/null 2>&1 & M=\$!; sleep 3
  python -m bench.loadgen --url http://localhost:8199 --model mock --concurrency 1 4 --requests 8 --max-tokens 8 --out /tmp/llmb_selftest_\$\$ >/dev/null || { kill \$M; echo 'HARNESS TEST FAILED'; exit 3; }
  kill \$M; rm -rf /tmp/llmb_selftest_\$\$; echo 'harness test ok'
  ok=1
  for m in \$(grep -v '^#' slurm/configs.txt | awk '{print \$2}' | sort -u); do
    echo \"== downloading \$m\"
    hf download \"\$m\" >/dev/null && echo \"ok \$m\" || { echo \"DOWNLOAD FAILED \$m\"; ok=0; }
  done
  [ \$ok = 1 ]
" && { date > "$B/SETUP_OK"; echo "SETUP OK"; } || { echo "SETUP FAILED (see above)"; exit 1; }
