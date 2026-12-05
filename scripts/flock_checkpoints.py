"""Queue immutable model snapshots and evaluate them with the Flock CLI."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

POLICY = "flock-paloma-test"
DEV_POLICY = "paloma-validation"
TOKENIZER = Path("/work/asciibase64/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/"
                 "snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def enqueue(run_dir, saved, *, queue_name="flock-eval"):
    import torch

    step, tokens, config = (saved[key] for key in ("step", "tokens", "config"))
    if not 0 < step <= config["planned_steps"] or tokens != step * config["tokens_per_step"]:
        raise ValueError("Inconsistent checkpoint step and tokens")
    queue = run_dir / queue_name
    queue.mkdir(exist_ok=True)
    dest = queue / f"step-{step:09d}"
    identity = {"step": step, "tokens": tokens, "model": config["model"]}
    if config.get("eval_policy") == DEV_POLICY:
        identity["eval_policy"] = DEV_POLICY
    with TemporaryDirectory(prefix=".staging-", dir=queue) as scratch:
        directory = Path(scratch) / dest.name
        directory.mkdir()
        weights = directory / "weights.pt"
        torch.save(saved["model"], weights)
        identity["sha256"] = digest(weights)
        if dest.exists():
            if read(dest / "checkpoint.json") != identity:
                raise ValueError(f"Existing evaluation snapshot disagrees at step {step}")
            return
        write(directory / "checkpoint.json", identity)
        directory.rename(dest)


def export_hf(weights, config, directory, tokenizer_dir=TOKENIZER):
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM

    from upwash.adaptor import config_adaptor, output_multiplier
    from upwash.config import ModelConfig

    config = ModelConfig(**config)
    # Projection outputs are linear. The final RMSNorm gain can carry the
    # logits multiplier while the embedding and LM head remain tied.
    state = {key: tensor.float() for key, tensor in weights.items()}
    for name, tensor in state.items():
        if re.fullmatch(r"model\.layers\.\d+\.(?:self_attn\.o_proj|mlp\.down_proj)\.weight", name):
            state[name] = tensor / config.n_layers
    state["model.norm.weight"] = state["model.norm.weight"] * output_multiplier(config)
    model = LlamaForCausalLM(config_adaptor(config))
    model.load_state_dict(state, strict=True)
    model.save_pretrained(directory)
    AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True).save_pretrained(directory)


def summarize(directory, manifest):
    from flock.eval.tasks.paloma import PALOMA

    result = read(directory / "results.json")
    expected_tasks = {task.name: task.dataset for task in PALOMA.tasks}
    tasks = {task["task"]: task for task in result["tasks"]}
    if tasks.keys() != expected_tasks.keys() or len(tasks) != len(result["tasks"]):
        raise ValueError("Incomplete Paloma task results")
    for name, task in tasks.items():
        pin = expected_tasks[name]
        if (task["limit"] is not None or task["num_docs"] <= 0
                or any(task["dataset"][key] != getattr(pin, key)
                       for key in ("repo", "revision", "subset", "split"))):
            raise ValueError(f"Unexpected dataset or limit for {name}")
    expected = {suite.name for suite in PALOMA.suites if suite.scored}
    scores = {suite["suite"]: suite["score"] for suite in result["suites"] if suite["score"] is not None}
    if scores.keys() != expected or len(scores) != 9 or not all(map(math.isfinite, scores.values())):
        raise ValueError("Expected the nine finite Paloma source scores")
    return {
        "step": manifest["step"], "tokens": manifest["tokens"],
        "checkpoint_sha256": manifest["sha256"], "sources": scores,
        "macro_bpb": fmean(scores.values()),
    }


def score_snapshot(path):
    import torch

    marker = path / "score.json"
    weights = path / "weights.pt"
    manifest = read(path / "checkpoint.json")
    if manifest.get("eval_policy") == DEV_POLICY:
        raise ValueError("Dev snapshots must use the validation evaluator")
    if marker.exists():
        recorded = read(marker)
        computed = summarize(path / "result", manifest)
        recorded_bpb = recorded.pop("macro_bpb")
        computed_bpb = computed.pop("macro_bpb")
        if recorded != computed or not math.isclose(recorded_bpb, computed_bpb, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Saved result disagrees with its provenance at {path}")
        weights.unlink(missing_ok=True)
        return
    if digest(weights) != manifest["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch at {path}")
    result = path / "result"
    if not result.exists():
        for abandoned in path.glob(".attempt-*"):
            shutil.rmtree(abandoned)
        with TemporaryDirectory(prefix=".attempt-", dir=path) as scratch:
            scratch = Path(scratch)
            model_dir, output = scratch / "model", scratch / "output"
            export_hf(torch.load(weights, map_location="cpu", weights_only=True, mmap=True),
                      manifest["model"], model_dir)
            # Flock accepts a local HF directory with a 40-hex revision without
            # a Hub lookup. The complete weight SHA-256 stays in checkpoint.json.
            subprocess.run(
                [sys.executable, "-c", "from flock.cli.main import main; main()",
                 "eval", "run", "--model", f"{model_dir}@{manifest['sha256'][:40]}",
                 "--suite", "paloma", "--dtype", "float32", "--batch-tokens", "8192",
                 "--out", str(output)], check=True,
            )
            output.rename(result)
    write(marker, summarize(result, manifest))
    weights.unlink()


def expected_steps(limit, interval, *, after=0, extra=()):
    first = (after // interval + 1) * interval
    return tuple(sorted(set(range(first, limit, interval)) | {limit}
                        | {step for step in extra if after < step < limit}))


def scheduled_steps(limit, config):
    if config.get("eval_final_only"):
        return (limit,)
    return expected_steps(limit, config["checkpoint_every"],
                          after=config.get("fork", {}).get("step", 0),
                          extra=config.get("extra_checkpoint_steps", ()))

def work(run_dir, train_job, *, in_allocation=False):
    from scripts.sync_dclm_flock import ACTIVE_STATES, job_state

    queue = run_dir / "flock-eval"
    while not queue.exists():
        state = job_state(train_job)
        if state and state not in ACTIVE_STATES:
            raise RuntimeError(f"Training job ended in {state} without an evaluation queue")
        time.sleep(15)
    with (queue / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = set()
        while True:
            for snapshot in sorted(queue.glob("step-*")):
                if snapshot not in completed:
                    score_snapshot(snapshot)
                    completed.add(snapshot)
            state = job_state(train_job)
            if state and state not in ACTIVE_STATES and state != "COMPLETED":
                raise RuntimeError(f"Training job ended in {state}")
            done_path = queue / "training-done.json"
            if state == "COMPLETED" or (in_allocation and done_path.is_file()):
                config = read(run_dir / "config.json")
                done = read(done_path)
                for step in scheduled_steps(done["step"], config):
                    snapshot = queue / f"step-{step:09d}"
                    if snapshot not in completed:
                        score_snapshot(snapshot)
                return
            time.sleep(15)


def verify_export(directory, checkpoint):
    import torch
    from transformers import AutoModelForCausalLM

    from scripts.train_dclm_150m import build_model
    from upwash.config import ModelConfig

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    directory.mkdir(parents=True, exist_ok=True)
    enqueue(directory, saved)
    snapshot = directory / "flock-eval" / f"step-{saved['step']:09d}"
    torch.set_float32_matmul_precision("highest")
    with TemporaryDirectory(dir=directory) as scratch, torch.inference_mode():
        export_hf(saved["model"], saved["config"]["model"], Path(scratch))
        reference = build_model(ModelConfig(**saved["config"]["model"]))
        reference.load_state_dict(saved["model"])
        # Compare the algebraic transform above the FP32 accumulation noise.
        # The subsequent end-to-end Flock score exercises the real FP32 path.
        reference = reference.double().cuda()
        reference.set_attn_implementation("sdpa")
        exported = AutoModelForCausalLM.from_pretrained(
            scratch, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
        ).double().cuda()
        ids = torch.randint(0, reference.config.vocab_size, (2, 128),
                            generator=torch.Generator().manual_seed(42)).cuda()
        expected = reference.eval()(ids).logits
        actual = exported.eval()(ids).logits
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)
        print(f"EXPORT max_logit_delta={(actual - expected).abs().max().item():.9g}", flush=True)
    del reference, exported, saved
    score_snapshot(snapshot)
    bpb = read(snapshot / "score.json")["macro_bpb"]
    if not math.isclose(bpb, 1.0738636646327098, rel_tol=0, abs_tol=1e-5):
        raise ValueError(f"Dolma reference BPB drift: {bpb}")
    print(f"VERIFIED {bpb}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("training_job", type=int, nargs="?")
    parser.add_argument("--verify-dolma-export", type=Path)
    parser.add_argument("--in-allocation", action="store_true",
                        help="Exit on the training completion marker in a shared Slurm job.")
    args = parser.parse_args()
    if args.verify_dolma_export:
        verify_export(args.directory, args.verify_dolma_export)
    elif args.training_job:
        work(args.directory, args.training_job, in_allocation=args.in_allocation)
    else:
        score_snapshot(args.directory)


if __name__ == "__main__":
    main()
