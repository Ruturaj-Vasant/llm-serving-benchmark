#!/bin/bash
# One command for the whole A100 matrix: send the setup job (CPU) and one GPU job per line of
# slurm/configs.txt. GPU jobs wait for setup to succeed. Safe to run again: it sends only what is
# missing or unfinished, and a resent GPU job continues where the last one stopped.
#
# Required environment:
#   ACCT   your Slurm account
#   SIF    path to a Singularity/Apptainer image with CUDA
#   OV2    path to an ext3 overlay whose /ext3/env.sh activates a Python env with vllm and httpx
# Optional: B (work dir, default: current dir), GPU_PARTITION, CPU_PARTITION, MAIL_USER
set -uo pipefail
B=${B:-$PWD}
cd "$B" || exit 1
mkdir -p logs results/done
: "${ACCT:?set ACCT to your Slurm account}" "${SIF:?set SIF to the container image}" "${OV2:?set OV2 to the overlay}"
export B SIF OV2
unset TMPDIR PYTHONPATH PYTHONHOME CUDA_VISIBLE_DEVICES; export PYTHONNOUSERSITE=1
GPU_P=(); [ -n "${GPU_PARTITION:-}" ] && GPU_P=(--partition="$GPU_PARTITION")
CPU_P=(); [ -n "${CPU_PARTITION:-}" ] && CPU_P=(--partition="$CPU_PARTITION")
MAIL=(); [ -n "${MAIL_USER:-}" ] && MAIL=(--mail-type=END,FAIL --mail-user="$MAIL_USER")
Q=$(squeue -h -u "$USER" -o "%i %j") || { echo "COULD NOT READ QUEUE: nothing was sent"; exit 1; }

DEP=()
S=$(echo "$Q" | awk '$2=="llmb-setup"{print $1}' | head -1)
if [ -f SETUP_OK ]; then
  echo "setup: already done"
elif [ -n "$S" ]; then
  echo "setup: already in queue (job $S)"; DEP=(--dependency=afterok:$S)
else
  S=$(sbatch --parsable --account="$ACCT" ${CPU_P[@]+"${CPU_P[@]}"} ${MAIL[@]+"${MAIL[@]}"} \
      --export=ALL --job-name=llmb-setup slurm/setup.sbatch) || { echo "SETUP NOT SENT: nothing else was sent"; exit 1; }
  S=${S%%;*}; echo "setup: sent (job $S)"; DEP=(--dependency=afterok:$S)
fi

grep -v '^#' slurm/configs.txt | while read -r NAME MODEL QUANT; do
  [ -z "$NAME" ] && continue
  if echo "$Q" | awk '{print $2}' | grep -qx "llmb-$NAME"; then echo "$NAME: already in queue"
  elif [ -f results/done/$NAME-s16 ] && [ -f results/done/$NAME-s64 ] && [ -f results/done/$NAME-s256 ]; then echo "$NAME: already finished"
  else
    J=$(sbatch --parsable --account="$ACCT" ${GPU_P[@]+"${GPU_P[@]}"} ${DEP[@]+"${DEP[@]}"} ${MAIL[@]+"${MAIL[@]}"} \
        --job-name=llmb-$NAME --export=ALL,NAME=$NAME,MODEL=$MODEL,QUANT=$QUANT slurm/gpu.sbatch) \
      && echo "$NAME: sent (job ${J%%;*})" || echo "$NAME: NOT SENT"
  fi
done
echo; squeue -u "$USER" -o "%i %j %T %r %M"
