#!/usr/bin/env bash
#SBATCH --job-name=upwash-fa4-bench
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/gb200_env.sh
export OMP_NUM_THREADS=2
export TRITON_CACHE_DIR="$UPWASH_GB200_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$UPWASH_GB200_ROOT/cache/inductor"
exec "$UPWASH_PYTHON" scripts/benchmark_fa4.py
