#!/usr/bin/env bash
#SBATCH --job-name=upwash-replay-fork-ready
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
run="${1:?Specify the T0 run directory}"
step="${2:?Specify the checkpoint step}"
training_job="${3:?Specify the source training job}"
[[ "$step" =~ ^[0-9]+$ && "$training_job" =~ ^[0-9]+$ ]]
printf -v checkpoint '%s/forks/step-%09d.pt' "$run" "$step"

if [[ -n "${4:-}" ]]; then
    prefix_tracker="$4"
    [[ "$prefix_tracker" =~ ^[0-9]+$ ]]
    jq -e --argjson step "$step" '.step == $step' "$run/flock-eval/training-done.json"
    [[ -s "$run/latest.pt" && ! -e "$run/latest.tmp" ]]
    mkdir -p "$run/forks"
    if [[ ! -e "$checkpoint" ]]; then
        ln -- "$run/latest.pt" "$checkpoint"
    fi
    [[ "$checkpoint" -ef "$run/latest.pt" ]]
    if timeout 15s squeue -h -j "$prefix_tracker" -o '%T' | grep -qE '^(PENDING|RUNNING|COMPLETING)$'; then
        scancel "$prefix_tracker"
    fi
else
    until [[ -s "$checkpoint" ]]; do
        state=$(timeout 15s sacct -j "$training_job" -X -n -P -o State | cut -d' ' -f1 | head -1) || state=
        case "$state" in
            COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED)
                [[ -s "$checkpoint" ]] || { printf 'Missing fork checkpoint after %s\n' "$state" >&2; exit 1; }
                ;;
        esac
        sleep 5
    done
fi
printf 'Fork checkpoint ready: %s\n' "$checkpoint"
