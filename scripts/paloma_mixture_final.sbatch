#!/usr/bin/env bash
#SBATCH --job-name=paloma-mixture-final-1b
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --constraint=GB200A
#SBATCH --cpus-per-task=16
#SBATCH --time=18:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
unset PYTHONPATH SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
config="${1:?Specify a final configuration JSON}"
field() { jq -er "$1" "$config"; }
manifest=$(field .manifest)
[[ "$(field .model_size)" == 1b && "$(field .partition)" == "$SLURM_JOB_PARTITION" ]]
[[ "$(sha256sum "$manifest" | cut -d' ' -f1)" == "$(field .manifest_sha256)" ]]
run_id=$(field .run_id)
[[ "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
args=(--packed-lance "$manifest" --max-train-tokens "$(field .tokens)" --muon-lr "$(field .muon_lr)"
      --warmup-steps "$(field .warmup_steps)" --checkpoint-every "$(field .checkpoint_every)"
      --eval-policy flock-paloma-test --eval-final-only)
resume=()
if [[ "${2:-}" == --resume ]]; then resume=(--resume); fi
if [[ "$SLURM_JOB_PARTITION" == h200_256gpu ]]; then
    h200_mode=(--fresh)
    if (( ${#resume[@]} )); then h200_mode=(); fi
    exec bash scripts/filled_30b_h200.sbatch 1b "$run_id" "${h200_mode[@]}" "${args[@]}"
fi
export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
exec bash scripts/dclm_150m.sbatch --model-size 1b --run-id "$run_id" "${resume[@]}" "${args[@]}"
