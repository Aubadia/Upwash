#!/usr/bin/env bash
#SBATCH --job-name=smoke-lab8-dist
#SBATCH --account=ACD115198
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Lab 8 smoke run: campaign optimizers (twice, for run-to-run noise), distributed optimizers, and
# distributed optimizers resumed from a campaign checkpoint. No Flock or wandb logging.
#   sbatch scripts/smoke_lab8_distributed.sbatch <MobileMoE assets dir> <output dir>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
assets="${1:?assets dir}"
out="${2:?output dir}"
mkdir -p "$out"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo WANDB_MODE=disabled
run() {
    .venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
        scripts/smoke_lab8_distributed.py --assets "$assets" "$@"
}
echo "[$(date +%T)] node=$(hostname) commit=$(git rev-parse --short HEAD)"
run --save-at 200 --checkpoint "$out/campaign-200.pt" --log "$out/campaign.json"
run --checkpoint "$out/unused.pt" --log "$out/campaign-repeat.json"
run --distributed --checkpoint "$out/unused.pt" --log "$out/distributed.json"
run --distributed --resume "$out/campaign-200.pt" --checkpoint "$out/unused.pt" --log "$out/resumed.json"
.venv/bin/python - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
runs = {name: {int(k): v for k, v in json.loads((out / f"{name}.json").read_text()).items()}
        for name in ("campaign", "campaign-repeat", "distributed", "resumed")}
base = runs["campaign"]
for name in ("campaign-repeat", "distributed", "resumed"):
    steps = sorted(runs[name])
    diffs = [abs(runs[name][s] - base[s]) for s in steps]
    exact = all(runs[name][s] == base[s] for s in steps)
    tail = steps[-50:]
    print(f"{name:16s} vs campaign: steps {steps[0]}-{steps[-1]} max|diff| {max(diffs):.2e} "
          f"last-50 mean {sum(runs[name][s] for s in tail) / 50:.4f} vs {sum(base[s] for s in tail) / 50:.4f} "
          f"identical={exact}")
print("campaign cross entropy: step 1 %.3f, 200 %.3f, 400 %.3f" % (base[1], base[200], base[400]))
PY
