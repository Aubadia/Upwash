#!/usr/bin/env bash
#SBATCH --job-name=paloma-mix-5b
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/gb200_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=28 TOKENIZERS_PARALLELISM=true
export HF_HOME=/work/asciibase64/upwash/datasets/.hf-cache
export TMPDIR=/work/asciibase64/upwash/tmp/paloma-mix-"$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
exec "$UPWASH_PYTHON" scripts/paloma_mix_5b.py "$@"
