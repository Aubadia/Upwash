#!/usr/bin/env bash
# Invoke from the Upwash repository root to submit the 1B training and evaluation chain.
set -euo pipefail

config="${1:?Specify a final configuration JSON}"
field() { jq -er "$1" "$config"; }
partition=$(field .partition)
run_id=$(field .run_id)
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
manifest=$(field .manifest)
[[ "$(sha256sum "$manifest" | cut -d' ' -f1)" == "$(field .manifest_sha256)" ]]
[[ "$(field .model_size)" == 1b ]]
root=/work/asciibase64/upwash/dclm-150m/runs
run="$root/$run_id"
original="${3:-}"
mode=()
case "${2:-}" in
    "") [[ ! -e "$run" && -z "$original" ]] ;;
    --resume) [[ -s "$run/latest.pt" && "$original" =~ ^d[0-9]+$ ]]; mode=(--resume) ;;
    *) exit 2 ;;
esac
case "$partition" in
    h200_256gpu)
        constraint=H200
        shape=(--nodes=1 --gpus-per-node=8 --cpus-per-task=32 --mem=128G)
        ;;
    gb200_72gpu)
        constraint=GB200A
        shape=(--nodes=2 --gpus-per-node=4 --cpus-per-task=16 --mem=128G)
        ;;
    *) exit 2 ;;
esac
sbatch --test-only --partition="$partition" --constraint="$constraint" --mem=32G --time=02:00:00 \
    scripts/flock_checkpoints.sbatch "$run" 1
train=$(sbatch --parsable --partition="$partition" --constraint="$constraint" "${shape[@]}" \
    --time="$(field .walltime)" scripts/paloma_mixture_final.sbatch "$config" "${mode[@]}")
printf 'training=%s\n' "$train"
eval_job=$(sbatch --parsable --partition="$partition" --constraint="$constraint" --mem=32G \
    --time=02:00:00 --dependency="afterok:$train" --kill-on-invalid-dep=yes \
    scripts/flock_checkpoints.sbatch "$run" "$train")
printf 'paloma=%s\n' "$eval_job"
track_args=()
if [[ -n "$original" ]]; then track_args=(--flock-run-id "$original"); fi
sync_job=$(sbatch --parsable --partition="$partition" --time=36:00:00 \
    --dependency="after:$train" --kill-on-invalid-dep=yes scripts/sync_flock.sbatch \
    "$run" "$train" --eval-job-id "$eval_job" "${track_args[@]}")
printf 'tracker=%s flock=d%s\n' "$sync_job" "$train"
