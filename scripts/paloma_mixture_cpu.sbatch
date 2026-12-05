#!/usr/bin/env bash
#SBATCH --job-name=paloma-mixture-cpu
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
if [[ "$SLURM_JOB_PARTITION" == gb200_72gpu ]]; then
    source scripts/gb200_env.sh
else
    source scripts/h200_env.sh
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
root=/work/asciibase64/upwash/paloma-mixture-20261130
mkdir -p "$root"/{recipes,logs,datasets}
case "${1:?Specify stage, check, pack or fit}" in
    stage)
        "$UPWASH_PYTHON" -m scripts.paloma_mixture swarm "$root/swarm.json"
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_dev stage "$root/dev.json"
        ;;
    check)
        "$UPWASH_PYTHON" -m pytest -q -p no:cacheprovider tests/unit/test_paloma_mixture.py \
            tests/unit/test_dclm_150m.py tests/unit/test_flock_checkpoints.py
        ;;
    pack)
        "$UPWASH_PYTHON" -m scripts.paloma_mixture pack "$2" "$3"
        ;;
    fit)
        shift
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_fit --root "$root" "$@"
        ;;
    finalize)
        # Finish training by 21:59, reserving 90m for Slurm, 30m for handoff and 15m for packing.
        rate=474000
        deadline=$(TZ=Asia/Taipei date --date='2026-12-01 21:59:00' +%s)
        available=$((deadline - $(date +%s) - 8100))
        (( available > 0 ))
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_fit --root "$root" final \
            --maximum "$((available * rate))" --partition gb200_72gpu
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_promote materialize --throughput "$rate"
        ;;
    prepare)
        shift
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_promote "$@"
        ;;
    calibration-baseline)
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_promote baseline
        launch="$root/baseline-launch.json"
        "$UPWASH_PYTHON" -m scripts.paloma_mixture pack "$(jq -er .recipe "$launch")" "$(jq -er .dataset "$launch")"
        ;;
    dispatch)
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_promote "$2"
        bash scripts/dispatch_paloma_mixture.sh "$2" "${3:-}"
        ;;
    score-probe)
        fold="${3:-a}"
        "$UPWASH_PYTHON" -m scripts.paloma_mixture_dev checkpoint "$root/dev.json" "$2" --fold "$fold" --out "$root/probe-$fold.json"
        ;;
    track)
        shift
        set -a
        source .env
        set +a
        export WANDB_MODE=online
        exec "$UPWASH_PYTHON" -m scripts.paloma_mixture_flock "$@"
        ;;
    *) exit 2 ;;
esac
