#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -ne 1 || ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    printf 'Usage: bash scripts/submit_datadecide_training.sh batch-name\n' >&2
    exit 2
fi

root=/work/asciibase64/upwash/dclm-150m
batch="$1"
manifest="$root/datadecide-top5/manifest-v1.json"
jobs="$root/datadecide-top5/$batch.tsv"
[[ -s "$manifest" && -r .env ]]
exec 9>"$jobs.lock"
flock -n 9

recipes=(
    falcon-and-cc-qc-orig-10p
    falcon-and-cc-qc-10p
    falcon-and-cc-qc-20p
    dclm-baseline-qc-20p
    dclm-baseline-qc-10p
)
ranks=(1 2 3 5 6)
partition=gb200_72gpu
touch "$jobs"
for index in "${!recipes[@]}"; do
    recipe="${recipes[index]}"
    rank="${ranks[index]}"
    run_id="$batch-$recipe"
    job_id=$(awk -F '\t' -v recipe="$recipe" '$2 == recipe { print $4 }' "$jobs")
    if [[ -z "$job_id" ]]; then
        job_id=$(bash scripts/submit_lab7_training.sh "$run_id" --train-datadecide \
            --manifest "$manifest" --recipe "$recipe")
        [[ "$job_id" =~ ^[0-9]+$ ]]
        printf '%s\t%s\t%s\t%s\n' "$rank" "$recipe" "$partition" "$job_id" >> "$jobs"
    fi
    printf 'Paloma rank %s  %s  %s  job %s\n' "$rank" "$recipe" "$partition" "$job_id"
done
