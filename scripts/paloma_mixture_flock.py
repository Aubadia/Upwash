"""Backfill and follow validation-only Paloma experiments in Flock."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import httpx
import wandb

from scripts.flock_checkpoints import DEV_POLICY, digest, read, scheduled_steps, write
from scripts.paloma_mixture import ROOT
from scripts.paloma_mixture_fit import RUNS
from scripts.sync_dclm_flock import ENTITY, PROJECT, read_flock_run

GROUP = "paloma-mixture-dev-20261130"
SETTINGS = wandb.Settings(x_disable_stats=True, disable_git=True, save_code=False, console="off")
PROBES = tuple({"run_id": f"paloma-mix-750m-{partition}-probe-20261130", "model_size": "750m",
                "role": "benchmark", "stop": 800, "folds": []} for partition in ("h200", "gb200"))


def sync_inputs(root):
    if root == ROOT:
        yield from PROBES
    for path in sorted((root / "recipes").glob("*-run.json")):
        try:
            yield read(path)
        except json.JSONDecodeError:
            # Wave launch writes the spec before creating its training directory.
            continue


def sync_id(spec):
    return spec["run_id"].replace("paloma-mix-", "pm-", 1)


def verify_summary(run_id, expected):
    for attempt in range(5):
        try:
            remote = read_flock_run(run_id)["summary"]
            if all(remote.get(key) == value for key, value in expected.items()):
                return
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in (404, 429, 500, 502, 503, 504):
                raise
        except httpx.TransportError:
            pass
        if attempt < 4:
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Flock read-back disagrees for {run_id}")


def start(spec, config, root, *, group=GROUP):
    name = spec["run_id"]
    settings = {**config, "experiment_role": spec["role"], "held_out_mixture": spec.get("held_out", False)}
    if "manifest" in spec:
        manifest = Path(spec["manifest"])
        if digest(manifest) != config["recipe_manifest_sha256"]:
            raise ValueError(f"Unexpected dataset manifest: {manifest}")
        dataset = read(manifest)
        settings["mixture"] = dataset.get("mixture_id", spec.get("mixture"))
        if "weights" in dataset:
            settings["mixture_weights"] = dict(zip(dataset["mixture_group_order"], dataset["weights"], strict=True))
    run = wandb.init(entity=ENTITY, project=PROJECT, group=group, job_type=spec["role"],
                     id=sync_id(spec), name=name, resume="allow", reinit="create_new",
                     tags=["upwash", "paloma-mixture", "validation-only", spec["model_size"]],
                     dir=root / "flock", config=settings, settings=SETTINGS)
    if run is None or run.offline:
        raise RuntimeError(f"Flock run did not start online: {name}")
    for prefix in ("train", "dev/a", "dev/b"):
        run.define_metric(f"{prefix}/global_step")
        run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/global_step")
    print(f"FLOCK live {ENTITY}/{PROJECT}/{run.id} next_step={run.step}", flush=True)
    return run


def synchronize(run, spec, config, directory, dev_sha):
    metrics = directory / "metrics.jsonl"
    if not metrics.is_file():
        return None
    observed = None
    for line in metrics.read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            break
        observed = json.loads(line)
        step = observed["step"]
        if step >= run.step:
            fields = {key: value for key, value in observed.items() if key.startswith("train/")
                      and isinstance(value, (int, float)) and math.isfinite(value)}
            run.log({**fields, "train/global_step": step}, step=step, commit=True)
    final_step = spec.get("stop", config["planned_steps"])
    if observed is None or observed["step"] != final_step:
        return None
    queue = directory / "dev-eval"
    summary = {"train/observed_tokens": int(observed["train/total_tokens_seen"])}
    done = queue / "training-done.json"
    if config.get("data_input") == "flock_stream":
        if not done.is_file():
            return None
        completion = read(done)
        summary.update({f"train/source_tokens/{name}": count for name, count in completion["source_tokens"].items()})
        for key in ("fresh_tokens", "replay_tokens"):
            if key in completion:
                summary[f"train/{key}"] = completion[key]
    checkpoints = []
    for fold in spec.get("folds", ["a"]):
        steps = (final_step,) if fold == "b" else scheduled_steps(final_step, config)
        checkpoints.extend((fold, step) for step in steps)
    scores_done = True
    for i, (fold, step) in enumerate(checkpoints, start=final_step + 1):
        snapshot = queue / f"step-{step:09d}"
        path = snapshot / f"dev-{fold}.json"
        if not path.is_file():
            scores_done = False
            break
        score = read(path)
        if (score["dev_sha256"] != dev_sha or score["step"] != step
                or score["checkpoint_sha256"] != read(snapshot / "checkpoint.json")["sha256"]):
            raise ValueError(f"Unexpected development score: {path}")
        fields = {f"dev/{fold}/macro_bpb": score["macro_bpb"],
                  f"dev/{fold}/global_step": step, f"dev/{fold}/tokens": score["tokens"]}
        fields.update({f"dev/{fold}/bpb/{key}": value for key, value in score["suites"].items()})
        if i >= run.step:
            run.log(fields, step=i, commit=True)
        if step == final_step:
            summary[f"dev/{fold}/final_macro_bpb"] = score["macro_bpb"]
    run.summary.update(summary)
    return summary if scores_done else None


def follow(root, *, only=None, group=GROUP):
    sync_dir = root / "flock"
    sync_dir.mkdir(exist_ok=True)
    lock_path = sync_dir / ("writer.lock" if only is None else f"{only}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dev_sha = digest(root / "dev.json")
        active = {}
        try:
            while True:
                waiting = 0
                for spec in sync_inputs(root):
                    name = spec["run_id"]
                    if only is not None and only != name:
                        continue
                    receipt = sync_dir / f"{name}.json"
                    if receipt.is_file():
                        continue
                    stop = root / "stopped" / f"{name}.json"
                    if stop.is_file():
                        if name in active:
                            run = active.pop(name)
                            run.summary.update(read(stop))
                            run.finish()
                        continue
                    waiting += 1
                    path = RUNS / name
                    if not (path / "config.json").is_file():
                        continue
                    try:
                        config = read(path / "config.json")
                    except json.JSONDecodeError:
                        # The training process may still be writing its startup configuration.
                        continue
                    if config.get("eval_policy") != DEV_POLICY:
                        raise ValueError(f"The research tracker accepts development runs only: {path}")
                    if name not in active:
                        active[name] = start(spec, config, root, group=group)
                    run = active[name]
                    summary = synchronize(run, spec, config, path, dev_sha)
                    if summary is None:
                        continue
                    run.finish()
                    del active[name]
                    verify_summary(run.id, summary)
                    write(receipt, {"run_id": run.id, "summary": summary})
                    waiting -= 1
                    print(f"FLOCK verified {run.id} {summary}", flush=True)
                if not waiting and (only is not None or (root / "final-1b.json").is_file()
                                    or (root / "study-done.json").is_file()
                                    or (root / "sweep-stopped.json").is_file()):
                    return
                time.sleep(20)
        finally:
            for run in active.values():
                run.finish(exit_code=1)


def publish_report(root, *, decision_path=None):
    swarm = read(root / "swarm-fit.json")
    decision = None
    run_id, name = "pm-search-20261130", "Paloma mixture search"
    if decision_path is not None:
        decision = read(decision_path)
        target = str(decision["target_bpb"])
        run_id = f"pm-search-bpb-{target.replace('.', '-')}-20261130"
        name = f"Paloma mixture search / BPB <= {target}"
    elif (root / "final-1b.json").exists():
        decision = read(root / "decision.json")
    run = wandb.init(entity=ENTITY, project=PROJECT, group=GROUP, job_type="selection",
                     id=run_id, name=name, resume="allow",
                     dir=root / "flock", settings=SETTINGS)
    if run is None or run.offline:
        raise RuntimeError("The Flock selection report did not start online")
    result = {
        "search/fit_runs": swarm["train_runs"], "search/holdout_runs": swarm["holdout_runs"],
        "search/holdout_macro_mae": swarm["holdout_macro_mae"],
        "search/baseline_proxy_bpb": swarm["baseline_dev_bpb"],
        "search/best_proxy_bpb": swarm["best_measured_dev_bpb"],
        "search/best_proxy_mixture": swarm["best_measured"],
    }
    if run.step <= 0:
        run.log(result, step=0, commit=True)
    if decision_path is None and (root / "interim-fit.json").exists():
        interim = read(root / "interim-fit.json")
        projected = interim["candidate_predictions"].get(interim["selected"], {}).get("first_passing_budget")
        interim_metrics = {
            "search/interim_mixture": interim["selected"],
            "search/interim_calibration_runs": interim["validation"]["calibration_runs"],
            "search/interim_max_mixture_tokens": interim["budget"],
        }
        if projected:
            interim_metrics.update(
                {"search/interim_diagnostic_tokens": projected["tokens"],
                 "search/interim_diagnostic_upper_bpb": projected["upper"]})
        if run.step <= 1:
            run.log(interim_metrics, step=1, commit=True)
        result.update(interim_metrics)
    if decision is not None:
        selection = {
            "search/selected_mixture": decision["selected"], "search/selected_budget": decision["budget"],
            "search/fit_validated": decision["reliable"], "search/calibration_mae": decision["validation"].get("calibration_mae"),
            "search/selected_weights": dict(zip(decision["groups"], decision["weights"], strict=True)),
        }
        if "target_bpb" in decision:
            selection.update({"search/target_bpb": decision["target_bpb"],
                              "search/target_met_in_prediction": decision["target_met_in_prediction"]})
        if prediction := decision["prediction"]:
            selection.update({f"search/predicted_{key}": prediction[key] for key in ("point", "lower", "upper")})
        stage = 2
        if extension := decision["validation"].get("extension_prediction"):
            selection["search/four_b_extrapolation_error"] = extension["error"]
            stage = 3
        if run.step <= stage:
            run.log(selection, step=stage, commit=True)
        result.update(selection)
    run.summary.update(result)
    run.finish()
    print(f"FLOCK report {ENTITY}/{PROJECT}/{run.id}", flush=True)


def publish_stream_report(root, group):
    fit = read(root / "swarm-fit.json")
    result = read(root / "study-done.json")
    run = wandb.init(entity=ENTITY, project=PROJECT, group=group, job_type="selection",
                     id="paloma-flock-bpb1-selection-20261130", name="Paloma Flock stream selection",
                     resume="allow", dir=root / "flock", settings=SETTINGS)
    if run is None or run.offline:
        raise RuntimeError("The Flock stream selection report did not start online")
    values = {
        "search/proxy_fit_runs": fit["train_runs"], "search/proxy_holdout_runs": fit["holdout_runs"],
        "search/proxy_holdout_mae": fit["holdout_macro_mae"], "search/target_bpb": result["target_bpb"],
        "search/calibration_tokens": result["tokens"], "search/verdict": result["verdict"],
        "search/candidate_mixture": result["champion"]["mixture"],
        "search/candidate_weights": dict(zip(fit["groups"], result["champion"]["weights"], strict=True)),
        "search/delta_a": result["delta_a"], "search/delta_b": result["delta_b"],
        "search/delta_b_quantile_10": result["delta_b_quantile_10"],
        "search/delta_b_quantile_90": result["delta_b_quantile_90"],
    }
    if run.step == 0:
        run.log(values, step=0, commit=True)
    run.summary.update(values)
    run.finish()
    verify_summary(run.id, values)
    print(f"FLOCK verified stream report {ENTITY}/{PROJECT}/{run.id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--only")
    parser.add_argument("--group", default=GROUP)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--decision", type=Path, help="Publish a separate report for this target decision")
    args = parser.parse_args()
    if args.decision is not None and not args.report:
        parser.error("--decision requires --report")
    if args.report:
        publish_report(args.root, decision_path=args.decision)
    else:
        follow(args.root, only=args.only, group=args.group)
        if args.only is None and (args.root / "study-done.json").is_file():
            publish_stream_report(args.root, args.group)


if __name__ == "__main__":
    main()
