#!/usr/bin/env bash
#SBATCH --job-name=bench-lab8-ns
#SBATCH --account=ACD115198
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# Compare ways to split Lab 8 Muon Newton-Schulz across eight ranks (optimizer step only).
#   sbatch scripts/bench_lab8_ns_variants.sbatch <source tree with upwash.mobilemoe> <MobileMoE assets dir>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="${1:?source tree}/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
echo "[$(date +%T)] node=$(hostname)"
.venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
    scripts/bench_lab8_ns_variants.py --assets "${2:?assets dir}"
