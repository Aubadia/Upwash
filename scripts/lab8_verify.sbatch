#!/usr/bin/env bash
#SBATCH --partition=h200_256gpu
#SBATCH --account=ACD115198
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --job-name=lab8-verify
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/lab8_env.sh
exec .venv/bin/python -m pytest -q -p no:cacheprovider --tb=short "$@"

