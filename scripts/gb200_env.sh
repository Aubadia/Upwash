# Source from a Slurm job after entering the repository root.
export UPWASH_GB200_ROOT="${UPWASH_GB200_ROOT:-/work/asciibase64/upwash/gb200}"
export UPWASH_PYTHON="$UPWASH_GB200_ROOT/venv/bin/python"
export UPWASH_FLOCK_SOURCE="${UPWASH_FLOCK_SOURCE:-/home/asciibase64/flock}"
export PYTHONPATH="$PWD/src:$PWD:$UPWASH_FLOCK_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [[ $(uname -m) != aarch64 || ! -x "$UPWASH_PYTHON" ]]; then
    printf 'GB200 ARM64 environment unavailable. Submit scripts/setup_gb200.sbatch first.\n' >&2
    exit 1
fi
