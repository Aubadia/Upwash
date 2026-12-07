#!/usr/bin/env bash
#SBATCH --job-name=lab8-arch-8gpu
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --constraint=H200
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:35:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/lab8_env.sh
.venv/bin/python -m scripts.lab8_worker check-gpus
exec .venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
    tests/integration/slurm_lab8_architecture_distributed.py
