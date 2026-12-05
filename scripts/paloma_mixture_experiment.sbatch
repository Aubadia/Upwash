#!/usr/bin/env bash
#SBATCH --job-name=paloma-mixture
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
root=/work/asciibase64/upwash/paloma-mixture-20261130
runs=/work/asciibase64/upwash/dclm-150m/runs
unset PYTHONPATH
if [[ "$SLURM_JOB_PARTITION" == h200_256gpu ]]; then
    source scripts/h200_env.sh
else
    unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
    source scripts/gb200_env.sh
    export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
fi
export OMP_NUM_THREADS=2
action="${1:?Specify wave, proxies, or train}"
shift

train_spec() {
    local spec="$1" run_id size budget seed manifest fork fold mark
    run_id=$(jq -er .run_id "$spec")
    size=$(jq -er .model_size "$spec")
    budget=$(jq -er .budget "$spec")
    seed=$(jq -er '.seed // 42' "$spec")
    manifest=$(jq -er .manifest "$spec")
    fork=$(jq -r '.extend_from // ""' "$spec")
    mark=$(jq -r '.save_decay_fork // false' "$spec")
    [[ "$size" == 60m || "$size" == 150m || "$size" == 750m ]]
    local args=(--max-train-tokens "$budget" --muon-lr 0.003 --warmup-steps 76 --seed "$seed"
                --packed-lance "$manifest" --eval-policy paloma-validation --checkpoint-every 5000)
    if [[ -n "$fork" ]]; then args+=(--extend-from "$fork"); fi
    if [[ "$mark" == true ]]; then args+=(--save-decay-fork); fi
    while read -r step; do
        args+=(--checkpoint-step "$step")
    done < <(jq -r '(.checkpoints // [])[]' "$spec")
    if [[ "$SLURM_JOB_PARTITION" == h200_256gpu ]]; then
        (
            cache=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/upwash-paloma-$SLURM_JOB_ID.XXXXXX")
            trap 'rm -rf -- "$cache"' EXIT
            export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
            bash scripts/filled_30b_h200.sbatch "$size" "$run_id" --fresh "${args[@]}"
        )
    else
        bash scripts/dclm_150m.sbatch --model-size "$size" --run-id "$run_id" "${args[@]}"
    fi
    while read -r fold; do
        local eval_args=()
        if [[ "$fold" == b ]]; then eval_args=(--final-only); fi
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_dev run "$root/dev.json" "$runs/$run_id" \
            --fold "$fold" "${eval_args[@]}"
    done < <(jq -r '(.folds // ["a"])[]' "$spec")
}

proxy() {
    local id="$1" recipe spec
    recipe="$root/recipes/$id-mixture.json"
    spec="$root/recipes/$id-150m-run.json"
    jq -ce --arg id "$id" '.[] | select(.id == $id)' "$root/swarm.json" > "$recipe"
    "$UPWASH_PYTHON" -m scripts.paloma_mixture pack "$recipe" "$root/datasets/$id"
    jq -n --arg run_id "paloma-mix-$id-150m-20261130" --arg manifest "$root/datasets/$id/manifest.json" \
        '{run_id:$run_id,model_size:"150m",budget:600000000,manifest:$manifest,
          role:"swarm",held_out:(($run_id | capture("p(?<i>[0-9]+)").i | tonumber) >= 28),
          checkpoints:[1144,2288],save_decay_fork:true}' > "$spec"
    train_spec "$spec"
}

case "$action" in
    wave)
        mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
        width=${#nodes[@]}
        pids=()
        for ((slot=0; slot<width; slot++)); do
            work=()
            for ((i=slot; i<$#; i+=width)); do
                index=$((i+1))
                work+=("${!index}")
            done
            if (( ${#work[@]} )); then
                srun --exact --nodes=1 --ntasks=1 --nodelist="${nodes[slot]}" --gpus-per-node=8 --cpus-per-task=32 \
                    --output="$root/logs/%j-slot$slot.out" \
                    bash scripts/paloma_mixture_experiment.sbatch proxies "${work[@]}" &
                pids+=("$!")
            fi
        done
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
        exit "$rc"
        ;;
    proxies)
        rc=0
        for id in "$@"; do
            # Run each experiment in a shell with errexit active while allowing other
            # mixtures on the same node to proceed after a failed run.
            (set -e; proxy "$id") &
            pid=$!
            wait "$pid" || rc=1
        done
        exit "$rc"
        ;;
    train) train_spec "$1" ;;
    *) exit 2 ;;
esac
