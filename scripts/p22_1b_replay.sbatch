#!/usr/bin/env bash
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --constraint=GB200A
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
unset PYTHONPATH SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
source scripts/gb200_env.sh
export OMP_NUM_THREADS=2 RAYON_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2
export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
if [[ "${1:-}" == check ]]; then
    exec "$UPWASH_PYTHON" -m pytest -q -p no:cacheprovider tests/unit/test_paloma_flock_stream.py \
        tests/unit/test_dclm_150m.py tests/unit/test_flock_checkpoints.py tests/unit/test_paloma_mixture.py
fi
if [[ "${1:-}" == track ]]; then
    set -a
    source .env
    set +a
    export WANDB_MODE=online
fi
exec "$UPWASH_PYTHON" -m scripts.p22_1b_replay "$@"
