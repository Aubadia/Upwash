#!/usr/bin/env bash
#SBATCH --job-name=upwash-paloma-snapshot
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --constraint=GB200A
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/work/asciibase64/upwash/dclm-150m/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/gb200_env.sh
root=/work/asciibase64/upwash/dclm-150m
export HF_HOME="$root/cache/huggingface"
export FLOCK_EVAL_HUB="$root/cache/eval-hub"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
set -a
source .env
set +a
export WANDB_MODE=online

exec "$UPWASH_PYTHON" - "$@" <<'PY'
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
import wandb

from scripts.flock_checkpoints import digest, export_hf, read, summarize, write
from scripts.paloma_mixture_flock import SETTINGS, verify_summary
from scripts.sync_dclm_flock import ENTITY, PROJECT

snapshot, out = map(Path, sys.argv[1:3])
source_run, eval_run = sys.argv[3:5]
options = sys.argv[5:]
if options not in ([], ["--oj"]):
    raise ValueError("Unexpected evaluation options")
publish_oj = bool(options)
checkpoint = read(snapshot / "checkpoint.json")
weights = snapshot / "weights.pt"
config = read(snapshot.parent.parent / "config.json")
if (checkpoint["step"], checkpoint["tokens"], checkpoint["model"]) != (
    config["planned_steps"], config["planned_tokens"], config["model"]
):
    raise ValueError("Expected the terminal checkpoint of the training run")
if digest(weights) != checkpoint["sha256"]:
    raise ValueError("Checkpoint checksum mismatch")
if publish_oj:
    done = read(snapshot.parent / "training-done.json")
    replay = config.get("replay", {})
    fresh = done["fresh_tokens"]
    repeated = done["replay_tokens"]
    if (config["model_size"] != "1b" or replay.get("treatment") != "t4"
            or (done["step"], done["tokens"]) != (checkpoint["step"], checkpoint["tokens"])
            or (fresh, repeated) != (replay["fresh_tokens"], replay["replay_tokens"])
            or repeated != (checkpoint["step"] // 10) * config["tokens_per_step"]
            or fresh + repeated != checkpoint["tokens"]
            or fresh != sum(done["source_tokens"].values())):
        raise ValueError("Inconsistent replay accounting for the selected 1B checkpoint")

out.mkdir(parents=True, exist_ok=True)
result = out / "result"
with wandb.init(
    entity=ENTITY, project=PROJECT,
    group=source_run.rsplit("-", 1)[0] if publish_oj else "paloma-flock-bpb1-20261130",
    id=eval_run, name=eval_run, job_type="paloma-test", resume="allow", dir=out,
    config={"source_run": source_run, "checkpoint_sha256": checkpoint["sha256"],
            "step": checkpoint["step"], "tokens": checkpoint["tokens"],
            "model_size": config["model_size"], "suite": "paloma", "dtype": "float32"},
    settings=SETTINGS,
) as run:
    if run.offline:
        raise RuntimeError("Flock evaluation run did not start online")
    print(f"FLOCK live {ENTITY}/{PROJECT}/{run.id}", flush=True)
    if not result.exists():
        with TemporaryDirectory(prefix=".attempt-", dir=out) as scratch:
            model_dir, output = Path(scratch) / "model", Path(scratch) / "result"
            export_hf(torch.load(weights, map_location="cpu", weights_only=True, mmap=True),
                      checkpoint["model"], model_dir)
            subprocess.run(
                [sys.executable, "-c", "from flock.cli.main import main; main()",
                 "eval", "run", "--model", f"{model_dir}@{checkpoint['sha256'][:40]}",
                 "--suite", "paloma", "--dtype", "float32", "--batch-tokens", "8192",
                 "--out", str(output)], check=True,
            )
            summarize(output, checkpoint)
            output.rename(result)
    score = summarize(result, checkpoint)
    write(out / "score.json", score)
    metrics = {"eval/global_step": score["step"], "eval/total_tokens": score["tokens"],
               "eval/paloma_test_macro_bpb": score["macro_bpb"]}
    metrics.update({f"eval/paloma_test/{name.removeprefix('paloma:')}_bpb": bpb
                    for name, bpb in score["sources"].items()})
    if publish_oj:
        metrics.update(paloma_bpb=score["macro_bpb"], total_tokens=score["tokens"],
                       oj_total_tokens=fresh, replay_tokens=repeated)
    if run.step == 0:
        run.log(metrics)
    run.summary.update(metrics)

verify_summary(eval_run, metrics)
print(f"FLOCK verified {eval_run} macro_bpb={score['macro_bpb']:.8f}", flush=True)
PY
