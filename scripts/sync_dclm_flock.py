"""Backfill and follow a running DCLM job's JSONL metrics in Flock."""

import argparse
import fcntl
import json
import math
import subprocess
import time
from pathlib import Path

import wandb

from scripts.flock_checkpoints import POLICY, read, scheduled_steps

ENTITY = "cerulean-labs"
PROJECT = "lab7-data-curation"
ACTIVE_STATES = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "REQUEUED", "SUSPENDED"}


def job_state(job_id):
    try:
        result = subprocess.run(
            ["sacct", "-j", str(job_id), "-X", "-n", "-P", "-o", "State"],
            text=True, check=True, capture_output=True, timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return ""
    return next((line.split()[0].rstrip("+|") for line in result.stdout.splitlines() if line.strip()), "")


def drain_metrics(source, run, next_step):
    while True:
        offset = source.tell()
        line = source.readline()
        if not line.endswith("\n"):
            # Leave an incomplete final record for the next read.
            source.seek(offset)
            return next_step
        metrics = json.loads(line)
        step = metrics.pop("step")
        if step >= next_step:
            run.log({"train/global_step": step, **metrics}, step=step)
            next_step = step + 1


def final_summary(run_dir, config, observed):
    tokens = observed["train/total_tokens_seen"]
    step = observed["step"]
    if "recipe" not in config:
        if (not (run_dir / "final.pt").is_file()
                or step != config["planned_steps"] or tokens != config["planned_tokens"]):
            raise RuntimeError("Training exited without the expected final checkpoint and metrics")
        return {"total_tokens": tokens}

    completion = json.loads((run_dir / "completion.json").read_text())
    final = run_dir / "final.pt"
    metrics = completion["metrics"]
    official = metrics["paloma/macro_bpb"]
    local = metrics["eval/bpb"]
    threshold = config["paloma_threshold"]
    qualified = local <= threshold and official <= threshold
    early = qualified and step < config["planned_steps"]
    reason = "paloma_threshold" if early else "token_limit"
    if (not final.is_file() or Path(completion["checkpoint"]) != final
            or not final.samefile(run_dir / "latest.pt")
            or step != completion["step"] or not 0 < step <= config["planned_steps"]
            or (not early and step != config["planned_steps"])
            or tokens != step * config["tokens_per_step"] or tokens != completion["tokens"]
            or not math.isfinite(official) or not math.isfinite(local)
            or observed["paloma/macro_bpb"] != official or observed["eval/bpb"] != local
            or completion["qualified"] != qualified or observed["paloma/qualified"] != qualified
            or completion["stop_reason"] != reason):
        raise RuntimeError("Recipe completion disagrees with the checkpoint or Paloma metrics")
    # The recipe sampler traverses its source positions once, so no epoch
    # repetition discount applies to the tokens that reached the optimizer.
    return {
        "oj_total_tokens": tokens, "total_tokens": tokens, "paloma_ppl": official,
        "paloma_bpb": official, "upwash_paloma_bpb": local,
        "paloma_qualified": qualified, "stop_reason": reason,
    }


def verify_flock_summary(run_id, values):
    from flock.cli.api import Api
    from flock.cli.credentials import resolve

    credentials = resolve()
    if credentials is None:
        raise RuntimeError("A Flock CLI sign-in is required to verify the published summary")
    api = Api(credentials.host, credentials.token)
    for _ in range(12):
        response = api.get(f"projects/{ENTITY}/{PROJECT}/runs/{run_id}")
        response.raise_for_status()
        remote = response.json()["summary"]
        if all(remote.get(key) == value for key, value in values.items()):
            print(f"FLOCK verified OJ summary {values}", flush=True)
            return
        time.sleep(5)
    raise RuntimeError(f"Flock did not return the published OJ summary for {run_id}")


def read_flock_run(run_id, history=False):
    from flock.cli.api import Api
    from flock.cli.credentials import resolve

    credentials = resolve()
    if credentials is None:
        raise RuntimeError("A Flock CLI sign-in is required")
    api = Api(credentials.host, credentials.token)
    path = f"projects/{ENTITY}/{PROJECT}/runs/{run_id}"
    if history:
        path += "/history?keys=eval/total_tokens,eval/paloma_test_macro_bpb&x=eval/global_step"
    with api.client:
        response = api.get(path)
        response.raise_for_status()
        return response.json()


def publish_eval_events(queue, run, after_step):
    for path in sorted(queue.glob("step-*/score.json")):
        result = read(path)
        step = result["step"]
        if step <= after_step:
            continue
        run.log({
            "eval/global_step": step, "eval/total_tokens": result["tokens"],
            "eval/paloma_test_macro_bpb": result["macro_bpb"],
            **{f"eval/paloma_test/{name.removeprefix('paloma:')}_bpb": value
               for name, value in result["sources"].items()},
        })
        after_step = step
    return after_step


def sync_official(run_dir, run, config, training_job, eval_job, after_step):
    queue = run_dir / "flock-eval"
    if run.resumed:
        remote = read_flock_run(run.id)["summary"]
        after_step = max(after_step, remote.get("train/global_step", 0))
        eval_step = remote.get("eval/global_step", 0)
    else:
        eval_step = 0
    run.define_metric("eval/total_tokens")
    run.define_metric("eval/*", step_metric="eval/total_tokens")
    terminal_reads = 0
    while True:
        with (run_dir / "metrics.jsonl").open() as source:
            for line in source:
                if not line.endswith("\n"):
                    break
                metrics = json.loads(line)
                step = metrics.pop("step")
                if step > after_step:
                    run.log({"train/global_step": step, **metrics})
                    after_step = step
        eval_step = publish_eval_events(queue, run, eval_step)
        train_state, eval_state = job_state(training_job), job_state(eval_job)
        for label, state in (("training", train_state), ("evaluation", eval_state)):
            if state and state != "COMPLETED" and state not in ACTIVE_STATES:
                raise RuntimeError(f"Slurm {label} ended in {state}")
        if train_state == eval_state == "COMPLETED":
            done = read(queue / "training-done.json")
            step, tokens = done["step"], done["tokens"]
            if after_step < step or eval_step < step:
                # A final record can arrive between reading files and checking Slurm.
                terminal_reads += 1
                if terminal_reads > 3:
                    raise RuntimeError("Slurm completed without all checkpoint metrics")
                time.sleep(1)
                continue
            if after_step != step or eval_step != step or tokens != step * config["tokens_per_step"]:
                raise RuntimeError("Flock metrics must end at the saved checkpoint")
            expected = {}
            for path in sorted(queue.glob("step-*/score.json")):
                score = read(path)
                saved_step = score["step"]
                if (path.parent.name != f"step-{saved_step:09d}" or not 0 < saved_step <= step
                        or score["tokens"] != saved_step * config["tokens_per_step"]
                        or not math.isfinite(score["macro_bpb"])):
                    raise RuntimeError(f"Invalid evaluation for checkpoint {saved_step}")
                expected[saved_step] = (score["tokens"], score["macro_bpb"])
            scheduled = scheduled_steps(step, config)
            if not set(scheduled).issubset(expected):
                raise RuntimeError("Missing Flock scores for one or more scheduled checkpoints")
            summary = {}
            if step == config["planned_steps"]:
                final = run_dir / "final.pt"
                if not final.samefile(run_dir / "latest.pt") or tokens != config["planned_tokens"]:
                    raise RuntimeError("Flock OJ results require the final training checkpoint")
                summary = {"paloma_ppl": expected[step][1], "total_tokens": tokens, "oj_total_tokens": tokens}
                if config.get("model_size") == "1b":
                    summary["paloma_bpb"] = expected[step][1]
                if (replay := config.get("replay")) is not None:
                    fresh, repeated = done["fresh_tokens"], done["replay_tokens"]
                    if (fresh != replay["fresh_tokens"] or repeated != replay["replay_tokens"]
                            or min(fresh, repeated) < 0 or fresh + repeated != tokens):
                        raise RuntimeError("Replay token counts disagree with the run configuration")
                    summary.update(paloma_bpb=expected[step][1], oj_total_tokens=fresh, replay_tokens=repeated)
                run.summary.update(summary)
            return expected, summary
        time.sleep(15)


def verify_official_metrics(run_id, expected, summary):
    for _ in range(12):
        result = read_flock_run(run_id, history=True)["series"]
        matches = True
        for key, index in (("eval/total_tokens", 0), ("eval/paloma_test_macro_bpb", 1)):
            series = result.get(key, {"x": [], "y": []})
            if series["x"] != list(expected) or series["y"] != [pair[index] for pair in expected.values()]:
                matches = False
        if matches:
            if summary:
                verify_flock_summary(run_id, summary)
            print(f"FLOCK verified {len(expected)} checkpoint evaluations", flush=True)
            return
        time.sleep(5)
    raise RuntimeError(f"Flock evaluation history disagrees with {len(expected)} checkpoint results")


def sync(run_dir, job_id, flock_run_id=None, after_step=-1, *, verify_summary=False, eval_job=None):
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.jsonl"
    resume_marker = run_dir / f".resume-{job_id}.ready"
    while not (config_path.is_file() and metrics_path.is_file()
               and (not flock_run_id or resume_marker.is_file())):
        state = job_state(job_id)
        if state and state not in ACTIVE_STATES:
            raise RuntimeError(f"Slurm job {job_id} ended in {state} before writing metrics")
        time.sleep(15)
    config = json.loads(config_path.read_text())
    new_policy = config.get("eval_policy") == POLICY
    if new_policy and eval_job is None:
        raise ValueError("Flock checkpoint runs require --eval-job-id")
    sync_dir = run_dir / "flock"
    sync_dir.mkdir(exist_ok=True)
    tags = ["upwash", config.get("model_size", "150m")]
    if "recipe" in config:
        recipe = config["recipe"]
        source = {"dolma-v1_7": "dolma", "pile-uncopyrighted": "pile",
                  "filled-5b": "paloma", "filled-30b": "paloma"}.get(recipe, "datadecide")
        tags.extend([source, recipe])
    else:
        tags.extend(["dclm", "baseline"])
    lock = (sync_dir / "writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run = wandb.init(
        entity=ENTITY, project=PROJECT, id=flock_run_id or f"d{job_id}", name=run_dir.name,
        config={**config, "slurm_job_id": int(flock_run_id[1:]) if flock_run_id else job_id},
        tags=tags,
        dir=sync_dir, resume="must" if flock_run_id else "allow",
        settings=wandb.Settings(x_disable_stats=True, disable_git=True, save_code=False, console="off"),
    )
    if run is None or run.offline:
        raise RuntimeError("Flock run did not start online")
    print(f"FLOCK run={ENTITY}/{PROJECT}/{run.id} resumed={run.resumed} next_step={run.step}", flush=True)
    if flock_run_id:
        run.config.update({"active_slurm_job_id": job_id, "paloma_policy": "full_horizon"},
                          allow_val_change=True)
    run.define_metric("train/global_step")
    run.define_metric("*", step_metric="train/global_step")
    if new_policy:
        exit_code = 1
        try:
            expected, summary = sync_official(run_dir, run, config, job_id, eval_job, after_step)
            exit_code = 0
        finally:
            run.finish(exit_code=exit_code)
        verify_official_metrics(run.id, expected, summary)
        return 0
    exit_code = 1
    summary = None
    try:
        next_step = max(run.step, after_step + 1)
        with metrics_path.open() as source:
            while True:
                before = next_step
                next_step = drain_metrics(source, run, next_step)
                if next_step != before:
                    print(f"SYNC through_step={next_step - 1}", flush=True)

                state = job_state(job_id)
                if not state or state in ACTIVE_STATES:
                    time.sleep(15)
                    continue

                # Slurm can report terminal status while the final log is in flight.
                next_step = drain_metrics(source, run, next_step)
                if state == "COMPLETED":
                    observed = json.loads(metrics_path.read_text().splitlines()[-1])
                    if next_step != observed["step"] + 1:
                        raise RuntimeError("Final metrics were not synchronized")
                    summary = final_summary(run_dir, config, observed)
                    run.summary.update(summary)
                    exit_code = 0
                print(f"END training_state={state} through_step={next_step - 1}", flush=True)
                break
    finally:
        run.finish(exit_code=exit_code)
    if summary is not None and verify_summary:
        verify_flock_summary(run.id, summary)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("slurm_job_id", type=int)
    parser.add_argument("--flock-run-id", help="Resume the original Flock run under a replacement Slurm job.")
    parser.add_argument("--after-step", type=int, default=-1, help="Skip steps already verified in Flock.")
    parser.add_argument("--verify-summary", action="store_true")
    parser.add_argument("--eval-job-id", type=int)
    args = parser.parse_args()
    if args.flock_run_id and not (args.flock_run_id.startswith("d") and args.flock_run_id[1:].isdigit()):
        parser.error("--flock-run-id must be the original Slurm-backed Flock ID")
    raise SystemExit(sync(args.run_dir.resolve(), args.slurm_job_id, args.flock_run_id,
                          args.after_step, verify_summary=args.verify_summary, eval_job=args.eval_job_id))


if __name__ == "__main__":
    main()
