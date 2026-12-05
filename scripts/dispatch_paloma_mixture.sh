#!/usr/bin/env bash
# Submit experiment stages after the validation-derived configurations are ready.
set -euo pipefail

stage="${1:?Specify refine, compare or extend}"
baseline="${2:-}"
root=/work/asciibase64/upwash/paloma-mixture-20261130
launch="$root/$stage-launch.json"
cpu=scripts/paloma_mixture_cpu.sbatch
experiment=scripts/paloma_mixture_experiment.sbatch
gb=(--partition=gb200_72gpu --constraint=GB200A --nodes=2 --gpus-per-node=4 --cpus-per-task=16 --mem=128G)
valid=(--kill-on-invalid-dep=yes)
task() { jq -er "$1" "$launch"; }

submit_training() {
    local spec="$1"
    shift
    local name
    name=$(jq -er .run_id "$spec")
    [[ "$(jq -er .model_size "$spec")" =~ ^(60m|150m|750m)$ ]]
    sbatch --parsable --job-name="${name%-20261130}" "$@" "$experiment" train "$spec"
}

case "$stage" in
    refine)
        opt_pack=$(sbatch --parsable --job-name=paloma-mix-cal-opt-pack "$cpu" pack \
            "$(task .proposed.recipe)" "$(task .proposed.dataset)")
        base_refine=$(submit_training "$(task .runs.p00)")
        measured_refine=$(submit_training "$(task '.runs | to_entries[] | select(.key != "p00" and .key != "opt").value')")
        opt_refine=$(submit_training "$(task .runs.opt)" "${valid[@]}" --dependency="afterok:$opt_pack")
        compare=$(sbatch --parsable --job-name=paloma-mix-compare \
            --dependency="afterany:$base_refine:$measured_refine:$opt_refine" "$cpu" dispatch compare "$baseline")
        printf 'pack=%s baseline=%s measured=%s proposed=%s compare=%s\n' \
            "$opt_pack" "$base_refine" "$measured_refine" "$opt_refine" "$compare"
        ;;
    compare)
        [[ "$baseline" =~ ^[0-9]+$ ]]
        manifest=$(task .candidate.manifest)
        needs_pack=()
        if [[ ! -s "$manifest" ]]; then
            pack=$(sbatch --parsable --job-name=paloma-mix-cal-pack "$cpu" pack \
                "$(task .candidate.recipe)" "$(task .candidate.dataset)")
            needs_pack=("${valid[@]}" --dependency="afterok:$pack")
            printf 'pack=%s\n' "$pack"
        fi
        calibrated=$(submit_training "$(task .candidate.run)" "${gb[@]}" "${needs_pack[@]}")
        small_jobs=
        while IFS= read -r small; do
            small_id=$(submit_training "$small" "${needs_pack[@]}")
            small_jobs="$small_jobs:$small_id"
            printf 'small=%s spec=%s\n' "$small_id" "$small"
        done < <(task '.small[]')
        extend=$(sbatch --parsable --job-name=paloma-mix-extend "${valid[@]}" \
            --dependency="afterok:$baseline:$calibrated,afterany$small_jobs" "$cpu" dispatch extend)
        printf 'calibrations=%s,%s extend=%s\n' "$baseline" "$calibrated" "$extend"
        ;;
    extend)
        extended=$(submit_training "$(task .run)" "${gb[@]}")
        finalize=$(sbatch --parsable --job-name=paloma-mix-finalize \
            --dependency="afterany:$extended" "$cpu" finalize)
        report=$(sbatch --parsable --job-name=paloma-mix-flock-report --kill-on-invalid-dep=yes \
            --dependency="afterok:$finalize" "$cpu" track --report)
        printf 'winner=%s extension=%s finalize=%s report=%s\n' "$(task .winner)" "$extended" "$finalize" "$report"
        ;;
    *) exit 2 ;;
esac
