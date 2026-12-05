#!/usr/bin/env bash
#SBATCH --job-name=upwash-flock-paloma
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --constraint=GB200A
#SBATCH --time=12:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
if [[ ${SLURM_JOB_PARTITION:-} == h200_256gpu ]]; then
    source scripts/h200_env.sh
else
    source scripts/gb200_env.sh
fi
root=/work/asciibase64/upwash/dclm-150m
export TMPDIR="$root/tmp/$SLURM_JOB_ID"
export HF_HOME="$root/cache/huggingface"
export FLOCK_EVAL_HUB="$root/cache/eval-hub"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
pin=65cd6fc59dba021b21db414fa5e8d7765ffbe5e6
if [[ ! -d "$FLOCK_EVAL_HUB/allenai/paloma/$pin" ]]; then
    "$UPWASH_PYTHON" -c 'from flock.cli.main import main; main()' eval hub pull "cerulean-labs/allenai/paloma@$pin" --to "$FLOCK_EVAL_HUB"
fi
exec "$UPWASH_PYTHON" scripts/flock_checkpoints.py "$@"
