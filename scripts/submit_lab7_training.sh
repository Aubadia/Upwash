#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    printf 'Usage: bash scripts/submit_lab7_training.sh RUN_ID [--after-job JOB_ID] [training arguments]\n' >&2
    exit 2
fi
root=/work/asciibase64/upwash/dclm-150m
run_id="$1"
shift
training_flags=(--job-name="lab7-$run_id" --time="${LAB7_TRAIN_TIME:-08:00:00}")
sidecar_flags=()
if [[ -n ${LAB7_SIDECAR_TIME:-} ]]; then
    sidecar_flags+=(--time="$LAB7_SIDECAR_TIME")
fi
if [[ "${1:-}" == --after-job ]]; then
    if [[ ! "${2:-}" =~ ^[0-9]+$ ]]; then
        printf 'Usage: --after-job requires a Slurm job ID\n' >&2
        exit 2
    fi
    training_flags+=(--dependency="afterok:$2" --kill-on-invalid-dep=yes)
    shift 2
fi
run="$root/runs/$run_id"
ledger="$root/flock-submissions/$run_id"
mkdir -p "$ledger"
exec 9>"$ledger/lock"
flock -n 9

submit() {
    local slot="$1"
    shift
    if [[ ! -s "$ledger/$slot" ]]; then
        local result
        result=$(sbatch --parsable "$@")
        result=${result%%;*}
        [[ "$result" =~ ^[0-9]+$ ]]
        printf '%s\n' "$result" > "$ledger/$slot"
    fi
    cat "$ledger/$slot"
}

if [[ ! -s "$ledger/training" ]]; then
    [[ ! -e "$run" && -r .env ]]
    available=$(df -PB1 "$root" | awk 'NR==2 {print $4}')
    if (( available < 40 * 1024 * 1024 * 1024 )); then
        printf 'Flock evaluation needs 40 GiB of available scratch space per new run.\n' >&2
        exit 1
    fi
    sbatch --test-only "${sidecar_flags[@]}" scripts/flock_checkpoints.sbatch "$run" 1 >&2
    sbatch --test-only "${sidecar_flags[@]}" scripts/sync_flock.sbatch "$run" 1 --eval-job-id 1 >&2
fi
train_job=$(submit training "${training_flags[@]}" scripts/dclm_150m.sbatch "$@" --run-id "$run_id")
eval_job=$(submit evaluation "${sidecar_flags[@]}" --dependency="after:$train_job" --kill-on-invalid-dep=yes scripts/flock_checkpoints.sbatch "$run" "$train_job")
sync_job=$(submit tracking "${sidecar_flags[@]}" --dependency="after:$train_job" --kill-on-invalid-dep=yes scripts/sync_flock.sbatch "$run" "$train_job" --eval-job-id "$eval_job")
printf 'train=%s eval=%s sync=%s\n' "$train_job" "$eval_job" "$sync_job" >&2
printf '%s\n' "$train_job"
