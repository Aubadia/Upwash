#!/usr/bin/env bash
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:30:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root=/work/asciibase64/upwash/paloma-flock-bpb1-20261130
runs=/work/asciibase64/upwash/dclm-150m/runs
unset PYTHONPATH
if [[ "$SLURM_JOB_PARTITION" == h200_256gpu ]]; then
    source scripts/h200_env.sh
else
    unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
    source scripts/gb200_env.sh
    export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=16

train() {
    if [[ "$SLURM_JOB_PARTITION" == h200_256gpu ]]; then
        "$UPWASH_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
            scripts/train_dclm_150m.py --attention upwash_fa3 "$@"
    else
        bash scripts/dclm_150m.sbatch "$@"
    fi
}

local_cache() {
    cache=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/upwash-flock-$SLURM_JOB_ID.XXXXXX")
    trap 'rm -rf -- "$cache"' EXIT
    export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
    export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0
}

experiment() {
    local spec="$1" name mode manifest parent done_file fold
    name=$(jq -er .run_id "$spec")
    mode=$(jq -er .input "$spec")
    manifest=$(jq -er .manifest "$spec")
    parent=$(jq -r '.extend_from // ""' "$spec")
    done_file="$runs/$name/dev-eval/training-done.json"
    local args=(--run-id "$name" --model-size "$(jq -er .model_size "$spec")"
                --max-train-tokens "$(jq -er .budget "$spec")"
                --eval-policy paloma-validation --warmup-steps 76 --seed 42 --muon-lr 0.003
                --checkpoint-every 5000)
    case "$mode" in
        stream) args+=(--flock-stream "$manifest") ;;
        packed) args+=(--packed-lance "$manifest") ;;
        *) return 2 ;;
    esac
    if [[ $(jq -r '.save_decay_fork // false' "$spec") == true ]]; then args+=(--save-decay-fork); fi
    if [[ -n "$parent" ]]; then args+=(--extend-from "$parent"); fi
    while read -r step; do
        args+=(--checkpoint-step "$step")
    done < <(jq -r '(.checkpoints // [])[]' "$spec")
    if [[ ! -s "$done_file" ]]; then
        if [[ -s "$runs/$name/latest.pt" ]]; then
            args+=(--resume)
        elif [[ -d "$runs/$name" ]]; then
            mkdir -p "$root/failed"
            mv -T -- "$runs/$name" "$root/failed/$name-$SLURM_JOB_ID-$(date +%s%N)"
        fi
        train "${args[@]}" || return "$?"
    fi
    while read -r fold; do
        local eval_args=()
        if [[ "$fold" == b ]]; then eval_args=(--final-only); fi
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_dev run "$root/dev.json" "$runs/$name" \
            --fold "$fold" "${eval_args[@]}" || return "$?"
    done < <(jq -er '.folds[]' "$spec")
}

action="${1:?Specify the study stage}"
shift
case "$action" in
    prepare|refine|compare|decision)
        exec "$UPWASH_PYTHON" -m scripts.paloma_flock_study "$action" "$@"
        ;;
    smoke)
        local_cache
        label="paloma-flock-smoke-$SLURM_JOB_ID"
        parent="${1:-$label}"
        base=(--model-size 150m --flock-stream "$root/recipes/p00-stream.json" --muon-lr 0.003
              --warmup-steps 76 --eval-policy paloma-validation --save-decay-fork)
        if [[ "$parent" == "$label" ]]; then
            train "${base[@]}" --run-id "$label" --max-train-tokens $((300*131072)) --stop-after 150
            train "${base[@]}" --run-id "$label" --max-train-tokens $((300*131072)) --stop-after 195 --resume
        fi
        train "${base[@]}" --run-id "$label-extend" --max-train-tokens $((400*131072)) --stop-after 195 \
            --extend-from "$runs/$parent/forks/step-000000180.pt"
        printf 'STREAM_SMOKE %s reached the extended endpoint\n' "$label"
        ;;
    wave)
        # Give each worker the submitted launcher snapshot for its entire lifetime.
        worker_script=$(<"$0")
        mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
        (( $# == ${#nodes[@]} ))
        pids=()
        for node in "${nodes[@]}"; do
            srun --exact --nodes=1 --ntasks=1 --nodelist="$node" --gpus-per-node=8 --cpus-per-task=32 --mem=128G \
                --output="$root/logs/%j-$(basename "$1" -run.json).out" \
                bash -c "$worker_script" paloma-flock-worker train "$1" &
            pids+=("$!")
            shift
        done
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        exit "$rc"
        ;;
    train)
        if [[ "$SLURM_JOB_PARTITION" == h200_256gpu ]]; then
            local_cache
            if [[ "${SLURM_STEP_ID:-}" =~ ^[0-9]+$ ]]; then
                sleep "$(( (SLURM_STEP_ID % 16) / 4 * 25 ))"
            fi
        fi
        experiment "$1" || experiment "$1"
        ;;
    track)
        set -a
        source .env
        set +a
        export WANDB_MODE=online
        exec "$UPWASH_PYTHON" -m scripts.paloma_mixture_flock --root "$root" \
            --group paloma-flock-bpb1-20261130 "$@"
        ;;
    check)
        exec "$UPWASH_PYTHON" -m pytest -q -p no:cacheprovider tests/unit/test_paloma_flock_stream.py \
            tests/unit/test_paloma_mixture.py tests/unit/test_dclm_150m.py tests/unit/test_flock_checkpoints.py
        ;;
    stream-probe)
        exec "$UPWASH_PYTHON" - "$root" "$1" <<'PY'
import hashlib
import sys
from pathlib import Path

from scripts.flock_checkpoints import read
from scripts.paloma_flock_stream import make_stream

root, expected = Path(sys.argv[1]), sys.argv[2]
manifest = read(root / "recipes" / "p00-stream.json")
windows, cursor = next(make_stream(manifest, None, root))
observed = hashlib.sha256(windows.tobytes()).hexdigest()
if observed != expected:
    raise RuntimeError(f"Unexpected Flock stream batch hash: {observed}")
print(f"STREAM_PROBE hash={observed} tokens={sum(cursor['counts'])}")
PY
        ;;
    *) exit 2 ;;
esac
