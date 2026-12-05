#!/usr/bin/env bash
#SBATCH --job-name=upwash-filled-30b
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --constraint=GB200A
#SBATCH --cpus-per-task=16
#SBATCH --time=28:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
size="${1:?Specify 500m or 750m}"
run_id="${2:?Specify the existing run ID}"
[[ "$size" == 500m || "$size" == 750m ]]
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
shift 2
root=/work/asciibase64/upwash/dclm-150m
run="$root/runs/$run_id"
manifest=/work/asciibase64/upwash/datasets/paloma-mix-30b-v1/filled-30b/manifest.json
[[ -s "$run/latest.pt" && ! -e "$run/flock-eval/training-done.json" ]]
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#nodes[@]} == 3 ]]
export UPWASH_TRAIN_NODES="${nodes[0]},${nodes[1]}"
export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
printf 'train_nodes=%s eval_node=%s\n' "$UPWASH_TRAIN_NODES" "${nodes[2]}"

pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

srun --exact --nodes=1 --ntasks=1 --nodelist="${nodes[2]}" --cpus-per-task=8 \
    --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 \
    --output="$root/logs/%x-%j-eval.out" \
    bash scripts/flock_checkpoints.sbatch "$run" "$SLURM_JOB_ID" --in-allocation &
eval_pid=$!
pids+=("$eval_pid")

bash scripts/dclm_150m.sbatch --resume --run-id "$run_id" --packed-lance "$manifest" \
    --model-size "$size" --muon-lr 0.002 "$@" &
train_pid=$!
pids+=("$train_pid")

wait -n -p finished "$eval_pid" "$train_pid"
if [[ "$finished" == "$train_pid" ]]; then
    pids=("$eval_pid")
else
    pids=("$train_pid")
fi
wait "${pids[0]}"
pids=()
