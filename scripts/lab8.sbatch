#!/usr/bin/env bash
#SBATCH --partition=h200_256gpu
#SBATCH --account=ACD115198
#SBATCH --ntasks-per-node=1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source scripts/lab8_env.sh
case "$1" in
    eval-data)
        exec .venv/bin/python -m scripts.lab8_worker stage-eval-data ;;
    check-cpu)
        export CUDA_VISIBLE_DEVICES=""
        shift
        exec .venv/bin/python -m pytest -q -p no:cacheprovider --tb=short "${@:-tests/}" ;;
    submit-architecture)
        export LAB8_EXPERIMENT=architecture
        shift
        exec .venv/bin/python -m scripts.lab8_campaign submit --max-jobs 6 "$@" ;;
    control)
        exec .venv/bin/python -m scripts.lab8_campaign tick ;;
    recover)
        shift
        exec .venv/bin/python -m scripts.lab8_campaign recover "$@" ;;
    step)
        export LAB8_USED_HOURS="$4"
        if [[ "$2" == train ]]; then
            .venv/bin/python -m scripts.lab8_worker check-gpus
            exec .venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
                --module scripts.lab8_worker train "$3"
        fi
        exec .venv/bin/python -m scripts.lab8_worker eval "$3" ;;
    train|eval)
        exec .venv/bin/python -m scripts.lab8_campaign allocation "$1" "$2" ;;
    *) exit 2 ;;
esac

