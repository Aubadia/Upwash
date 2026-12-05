#!/usr/bin/env bash
#SBATCH --job-name=paloma-hash-ab
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/gb200_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true
"$UPWASH_PYTHON" scripts/paloma_hash_snapshot_ab.py "$@"
