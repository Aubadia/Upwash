#!/usr/bin/env bash
#SBATCH --job-name=bench-lab8-opt
#SBATCH --account=ACD115198
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Time the phases of a Lab 8 MobileMoE-S step on one 8-GPU node: campaign optimizers vs distributed ones.
#   sbatch scripts/bench_lab8_optimizer.sbatch <source tree with upwash.mobilemoe> <MobileMoE assets dir> [batch...]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source_tree="${1:?source tree}"
assets="${2:?assets dir}"
shift 2
batches=("${@:-128 32}")
export PYTHONPATH="$source_tree/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
echo "[$(date +%T)] node=$(hostname) source=$source_tree"
nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
# Baseline (the campaign's optimizers) against DistributedMuon + BucketedExpertMuon.
for batch in ${batches[@]}; do
    for pair in "torch expert" "distributed bucketed"; do
        set -- $pair
        .venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
            scripts/bench_lab8_optimizer.py --assets "$assets" --batch "$batch" --dense "$1" --experts "$2"
    done
done
