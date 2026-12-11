#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
# One model and precision (NAME, MODEL, QUANT from configs.txt), all batch limits. Resumable:
# finished batch limits are skipped, so a resubmitted job continues where it stopped.
# Needs B, SIF and OV2 in the environment (slurm/start_all.sh exports them).
set -uo pipefail
: "${B:?}" "${SIF:?}" "${OV2:?}"
[ -f "$B/SETUP_OK" ] || { echo "SETUP_OK missing: setup did not finish, nothing was run"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
singularity exec --nv --overlay "$OV2:ro" "$SIF" /bin/bash -c "
  source /ext3/env.sh
  export B=$B NAME=$NAME MODEL=$MODEL QUANT=$QUANT
  bash $B/slurm/run_config.sh"
