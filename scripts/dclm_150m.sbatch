#!/usr/bin/env bash
#SBATCH --job-name=upwash-dclm150m
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --constraint=GB200A
#SBATCH --cpus-per-task=16
#SBATCH --time=05:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/gb200_env.sh
run_root=/work/asciibase64/upwash/dclm-150m
mkdir -p "$run_root"/{cache,runs,logs} "$run_root/tmp/$SLURM_JOB_ID"
export TMPDIR="$run_root/tmp/$SLURM_JOB_ID"
export HF_HOME="$run_root/cache/huggingface"
export DCLM_EXISTING_HF_CACHE="/work/asciibase64/.cache/huggingface/hub"
export TRITON_CACHE_DIR="$run_root/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run_root/cache/inductor"
export RAYON_NUM_THREADS=8 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

python="$UPWASH_PYTHON"

if [[ "${1:-}" == --test ]]; then
    shift
    "$python" -m pytest -q -p no:cacheprovider tests/unit/test_dclm_150m.py "$@"
    exit
fi

if [[ "${1:-}" == --prepare-pile ]]; then
    shift
    exec "$python" scripts/pile_150m.py "$@"
fi

if [[ "${1:-}" == --prepare-dolma ]]; then
    shift
    exec "$python" scripts/dolma_150m.py "$@"
fi

if [[ "${1:-}" == --prepare-datadecide ]]; then
    shift
    exec "$python" scripts/prepare_datadecide_recipes.py "$@"
fi

if [[ "${1:-}" == --preflight ]]; then
    "$python" scripts/train_dclm_150m.py "$@"
    exit
fi

if [[ "${1:-}" == --eval-checkpoint ]]; then
    "$python" scripts/train_dclm_150m.py "$@"
    exit
fi

launch() {
    export UPWASH_RDZV_HOST UPWASH_RDZV_PORT
    local nodes=${UPWASH_TRAIN_NODES:-$SLURM_JOB_NODELIST}
    local placement=()
    if [[ -n ${UPWASH_TRAIN_NODES:-} ]]; then
        placement=(--exact --nodelist="$nodes" --gpus-per-node=4 --cpus-per-task=16)
    fi
    UPWASH_RDZV_HOST=$(scontrol show hostnames "$nodes" | sed -n '1p')
    UPWASH_RDZV_PORT=$((20000 + SLURM_JOB_ID % 20000))
    exec srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=1 "${placement[@]}" bash -c '
        printf "torchrun node=%s node_rank=%s rendezvous=%s:%s\n" \
            "$(hostname)" "$SLURM_NODEID" "$UPWASH_RDZV_HOST" "$UPWASH_RDZV_PORT"
        export TRITON_CACHE_DIR="$TRITON_CACHE_DIR/gb200/${SLURM_NODEID}"
        export TORCHINDUCTOR_CACHE_DIR="$TORCHINDUCTOR_CACHE_DIR/gb200/${SLURM_NODEID}"
        exec "$UPWASH_PYTHON" -m torch.distributed.run --nnodes=2 --nproc-per-node=4 \
            --node-rank="$SLURM_NODEID" --master-addr="$UPWASH_RDZV_HOST" \
            --master-port="$UPWASH_RDZV_PORT" "$@"
    ' torchrun "$@"
}

if [[ "${1:-}" == --train-recipe || "${1:-}" == --train-datadecide ]]; then
    shift
    export FLOCK_EVAL_HUB="$run_root/cache/eval-hub"
    export RAYON_NUM_THREADS=8
    set -- --attention flash_attention_4 "$@"
    for arg in "$@"; do
        if [[ "$arg" == --resume ]]; then
            code=0
            "$python" scripts/train_datadecide_recipes.py --recover "$@" || code=$?
            if [[ "$code" == 75 ]]; then
                exit 0
            fi
            if [[ "$code" != 0 ]]; then
                exit "$code"
            fi
            break
        fi
    done
    launch scripts/train_datadecide_recipes.py "$@"
fi
launch scripts/train_dclm_150m.py --attention flash_attention_4 "$@"
