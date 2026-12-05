#!/usr/bin/env bash
#SBATCH --job-name=upwash-filled-30b-h200
#SBATCH --account=ACD115198
#SBATCH --partition=h200_256gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=32:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/h200_env.sh
root=/work/asciibase64/upwash/dclm-150m
export TMPDIR="$root/tmp/$SLURM_JOB_ID" HF_HOME="$root/cache/huggingface"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$root/cache/triton/h200}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$root/cache/inductor/h200}"
export TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0
export RAYON_NUM_THREADS=8 OMP_NUM_THREADS=2
mkdir -p "$TMPDIR"

if [[ "${1:-}" == --preflight ]]; then
    "$UPWASH_PYTHON" -m pytest -q -p no:cacheprovider tests/unit/test_dclm_150m.py tests/unit/test_flock_checkpoints.py
    "$UPWASH_PYTHON" - <<'PY'
import torch
from flash_attn_interface import flash_attn_func

assert torch.cuda.get_device_capability() == (9, 0)
print(torch.cuda.get_device_name(), torch.__version__, flush=True)
for heads, kv_heads in ((12, 3), (24, 6), (28, 7)):
    tensors = [
        torch.randn(1, 4096, size, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for size in (heads, kv_heads, kv_heads)
    ]
    result = torch.compile(lambda q, k, v: flash_attn_func(q, k, v, causal=True))(*tensors)
    result.float().square().mean().backward()
    assert all(x.grad is not None and x.grad.isfinite().all() for x in tensors)
    print(f"FA3 forward/backward verified heads={heads} kv_heads={kv_heads}", flush=True)
PY
    exit
fi

if [[ "${1:-}" == --fork-smoke || "${1:-}" == --replay-smoke ]]; then
    export UPWASH_SMOKE_ROOT
    UPWASH_SMOKE_ROOT=$(mktemp -d "/tmp/upwash-fork-${SLURM_JOB_ID}.XXXXXX")
    trap 'rm -rf -- "$UPWASH_SMOKE_ROOT"' EXIT
    mkdir "$UPWASH_SMOKE_ROOT/runs"
    cat > "$UPWASH_SMOKE_ROOT/runner.py" <<'PYTHON'
import os
from pathlib import Path

from scripts import train_dclm_150m as runner

runner.ROOT = Path(os.environ["UPWASH_SMOKE_ROOT"])
runner.main()
PYTHON
    manifest=/work/asciibase64/upwash/datasets/paloma-mix-30b-v1/filled-30b/manifest.json
    smoke_tokens=1572864
    if [[ "$1" == --replay-smoke ]]; then
        smoke_tokens=5242880
    fi
    launch_smoke() {
        "$UPWASH_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
            "$UPWASH_SMOKE_ROOT/runner.py" --attention upwash_fa3 --packed-lance "$manifest" \
            --model-size 150m --muon-lr 0.002 --max-train-tokens "$smoke_tokens" "$@"
    }
    if [[ "$1" == --replay-smoke ]]; then
        launch_smoke --run-id t0 --stop-after 24
        launch_smoke --run-id t0 --resume --replay-treatment t0
        launch_smoke --run-id t1 --replay-treatment t1
        launch_smoke --run-id t2 --replay-treatment t2
        launch_smoke --run-id t3 --replay-treatment t3 --fork-from "$UPWASH_SMOKE_ROOT/runs/t0"
        launch_smoke --run-id t4 --replay-treatment t4 --fork-from "$UPWASH_SMOKE_ROOT/runs/t0"
        "$UPWASH_PYTHON" - <<'PYTHON'
import json
import os
from pathlib import Path

root = Path(os.environ["UPWASH_SMOKE_ROOT"]) / "runs"
for i in range(5):
    done = json.loads((root / f"t{i}" / "flock-eval/training-done.json").read_text())
    assert done["step"] == 40 and done["tokens"] == 5_242_880
    assert done["replay_tokens"] == (524_288 if i else 0)
    assert done["fresh_tokens"] + done["replay_tokens"] == done["tokens"]
    print(f"REPLAY_SMOKE t{i} {done}", flush=True)
PYTHON
        exit
    fi
    launch_smoke --run-id prefix --stop-after 8
    launch_smoke --run-id decay --fork-from "$UPWASH_SMOKE_ROOT/runs/prefix"
    launch_smoke --run-id hold --fork-from "$UPWASH_SMOKE_ROOT/runs/prefix" --hold-lr
    "$UPWASH_PYTHON" - <<'PYTHON'
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

root = Path(os.environ["UPWASH_SMOKE_ROOT"]) / "runs"
for name, lr in (("prefix", 0.002), ("decay", 0), ("hold", 0.002)):
    run = root / name
    metric = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert metric["step"] == (8 if name == "prefix" else 12)
    assert math.isfinite(metric["train/loss"]) and metric["train/learning_rate/muon"] == lr
    with ZipFile(run / "latest.pt") as checkpoint:
        assert checkpoint.read("archive/data.pkl")
    print(f"FORK_SMOKE {name} step={metric['step']} lr={lr} loss={metric['train/loss']:.6f}")
PYTHON
    exit
fi

size="${1:?Specify 60m, 150m, 500m, 750m or 1b}"
run_id="${2:?Specify the run ID}"
shift 2
[[ "$size" == 60m || "$size" == 150m || "$size" == 500m || "$size" == 750m || "$size" == 1b ]]
resume=(--resume --migrate-to-fa3)
if [[ "${1:-}" == --fresh ]]; then
    resume=()
    shift
fi
manifest=/work/asciibase64/upwash/datasets/paloma-mix-30b-v1/filled-30b/manifest.json
exec "$UPWASH_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 \
    scripts/train_dclm_150m.py "${resume[@]}" --attention upwash_fa3 \
    --run-id "$run_id" --packed-lance "$manifest" --model-size "$size" --muon-lr 0.002 "$@"
