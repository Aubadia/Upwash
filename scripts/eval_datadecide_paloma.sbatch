#!/usr/bin/env bash
#SBATCH --job-name=datadecide-paloma
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/work/asciibase64/upwash/datadecide-paloma/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/gb200_env.sh
root=/work/asciibase64/upwash/datadecide-paloma
export HF_HOME="$root/cache/huggingface"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export HF_HUB_ETAG_TIMEOUT=30 HF_HUB_DOWNLOAD_TIMEOUT=60
export TMPDIR="$root/tmp/$SLURM_JOB_ID"
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
python="${UPWASH_OLMO_PYTHON:-$UPWASH_GB200_ROOT/olmo-venv/bin/python}"
if [[ ! -x "$python" ]]; then
    printf 'OLMo ARM64 environment unavailable. Submit scripts/setup_gb200.sbatch --olmo first.\n' >&2
    exit 1
fi
exec "$python" scripts/datadecide_paloma.py score "$@"
