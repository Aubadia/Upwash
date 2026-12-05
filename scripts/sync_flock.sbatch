#!/usr/bin/env bash
#SBATCH --job-name=upwash-flock-sync
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=14:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
if [[ ${SLURM_JOB_PARTITION:-} == h200_256gpu ]]; then
    source scripts/h200_env.sh
else
    source scripts/gb200_env.sh
fi
set -a
source .env
set +a
export WANDB_MODE=online
exec "$UPWASH_PYTHON" scripts/sync_dclm_flock.py "$@" --verify-summary
