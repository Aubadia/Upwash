"""Schedule and score the direct-stream Flock mixture study."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import fmean, median
import subprocess

import numpy as np

from scripts.flock_checkpoints import digest, read
from scripts.paloma_flock_stream import SOURCES, clean_encoder, estimate_sources, holdout_files, open_sources, source_pins
from scripts.paloma_mix_5b import PALOMA
from scripts.paloma_mixture import BATCH, CORPUS, ROOT as ORIGINAL, apportion, full_batches
from scripts.paloma_mixture_fit import (
    BOOTSTRAP_SAMPLES, RUNS, SUITES, collect, export, fit_mixture, optimize, predict_mixture,
    resampled_scores,
)
from scripts.paloma_mixture_promote import pre_decay, record

ROOT = Path("/work/asciibase64/upwash/paloma-flock-bpb1-20261130")
PROXY = full_batches(1_500_000_000)
REFINE = full_batches(3_000_000_000)
PAIR = full_batches(4_000_000_000)
LONG = full_batches(8_000_000_000)
H200 = ["--partition=h200_256gpu", "--ntasks-per-node=1", "--gpus-per-node=8", "--cpus-per-task=32",
        "--mem=128G", "--time=01:30:00"]
GB200 = ["--partition=gb200_72gpu", "--constraint=GB200A", "--nodes=2", "--ntasks=2", "--ntasks-per-node=1",
         "--gpus-per-node=4", "--cpus-per-task=16", "--mem=128G"]
CPU = ["--partition=gb200_72gpu", "--mem=32G"]


def feasible(weights, caps, budget):
    quotas = apportion(BATCH, weights)
    return min(quotas) > 0 and all(quota * (budget // BATCH) <= cap
                                  for quota, cap in zip(quotas, caps, strict=True))


def draw(caps):
    rng = np.random.default_rng(42)
    natural = np.asarray(caps, dtype=float) / sum(caps)
    balanced = np.asarray([weight for _, weight in SOURCES.values()]) / 100
    if not feasible(balanced, caps, LONG):
        raise ValueError("The fixed reference mix has insufficient sampled capacity for 8B")
    training = [{"weights": balanced.tolist(), "prior": "fixed", "held_out": False}]
    validation = []
    for name, prior, strength, size in (("natural", natural, 8, 8), ("natural", natural, 30, 8),
                                        ("balanced", balanced, 8, 8), ("balanced", balanced, 30, 7)):
        accepted = []
        # Small natural-prior components rarely survive one-token batch rounding
        # at concentration 8. Keep sampling from the same prior.
        for _ in range(300_000):
            weights = rng.dirichlet(prior * strength)
            if feasible(weights, caps, PROXY):
                accepted.append({"weights": weights.tolist(), "prior": name, "concentration": strength,
                                 "held_out": len(accepted) == size - 1})
                if len(accepted) == size:
                    break
        if len(accepted) != size:
            raise ValueError(f"Insufficient feasible draws for {name} prior with concentration {strength}")
        training.extend(accepted[:-1])
        validation.append(accepted[-1])
    return [{**row, "id": f"p{i:02d}"} for i, row in enumerate(training + validation)]


def stream_manifest(root, name, weights, audit):
    return record(root / "recipes" / f"{name}-stream.json", {
        "dataset": "flock-raw-paloma-v1", "mixture_id": name, "mixture_group_order": list(SOURCES),
        "weights": list(weights), "sources": source_pins(), "data_seed": 42, "index_dir": str(root),
        "holdout_hashes": audit["holdout_hashes"], "estimated_caps": audit["caps"],
    })


def run_spec(root, label, kind, label_mix, manifest, *, budget, size="150m", fold_b=False, **options):
    spec = {"run_id": f"paloma-flock-{label}-20261130", "model_size": size, "budget": budget,
            "folds": ["a", "b"] if fold_b else ["a"], "role": kind, "mixture": label_mix,
            "manifest": manifest, "input": "packed" if manifest == str(CORPUS) else "stream", **options}
    return record(root / "recipes" / f"{label}-run.json", spec)


def prepare(root):
    for path in (root, root / "recipes", root / "logs"):
        path.mkdir(parents=True, exist_ok=True)
    if not (root / "dev.json").exists():
        shutil.copyfile(ORIGINAL / "dev.json", root / "dev.json")
    if digest(root / "dev.json") != digest(ORIGINAL / "dev.json"):
        raise ValueError("Development folds differ from the frozen folds")
    index = root / "source-audit.json"
    if index.exists():
        audit = read(index)
    else:
        *tables, paloma = open_sources([*source_pins(), [PALOMA, 1]])
        hashes = holdout_files(root, paloma)
        audit = {"caps": estimate_sources(tables, clean_encoder(root, hashes)), "holdout_hashes": hashes}
        record(index, audit)
    swarm = draw(audit["caps"])
    record(root / "swarm.json", swarm)
    for row in swarm:
        name = row["id"]
        manifest = stream_manifest(root, name, row["weights"], audit)
        run_spec(root, f"{name}-proxy", "swarm", name, manifest, budget=PROXY,
                 held_out=row["held_out"], save_decay_fork=True)
    print(f"READY sources={len(SOURCES)} proxy_recipes={len(swarm)} root={root}", flush=True)


def launch(root, label, options, action, *args, after=()):
    receipt = root / f"{label}-job.json"
    if receipt.exists():
        return read(receipt)["job"]
    dependency = []
    if after:
        dependency = ["--dependency=afterok:" + ":".join(after), "--kill-on-invalid-dep=yes"]
    command = ["sbatch", "--parsable", f"--job-name=paloma-flock-{label}", *options, *dependency,
               "scripts/paloma_flock_study.sbatch", action, *(str(arg) for arg in args)]
    job = subprocess.check_output(command, text=True).strip().split(";")[0]
    record(receipt, {"job": job, "command": command})
    print(f"SUBMITTED {label} {job}", flush=True)
    return job


def endpoints(root, role, fold, budget):
    rows = collect(root, groups=tuple(SOURCES))
    export(root, rows, groups=tuple(SOURCES))
    return [row for row in rows if row["role"] == role and row["fold"] == fold
            and row["at_endpoint"] and row["tokens"] == budget]


def training_rate(row):
    """Summarize measured update-interval rates after startup."""
    with (RUNS / row["run"] / "metrics.jsonl").open() as source:
        intervals = [json.loads(line)["train/tokens_per_second"] for line in source]
    return median(intervals[1:] or intervals)


def refine(root):
    rows = endpoints(root, "swarm", "a", PROXY)
    if len(rows) != 32:
        if (root / "proxy-recovery-job.json").exists():
            raise ValueError(f"Expected 32 completed proxy runs after recovery, found {len(rows)}")
        complete = {row["mixture"] for row in rows}
        missing = [root / "recipes" / f"{row['id']}-proxy-run.json" for row in read(root / "swarm.json")
                   if row["id"] not in complete]
        job = launch(root, "proxy-recovery", [*H200, f"--nodes={len(missing)}", f"--ntasks={len(missing)}"],
                     "wave", *missing)
        launch(root, "refine-recovery", CPU, "refine", after=[job])
        return
    audit = read(root / "source-audit.json")
    caps = np.asarray(audit["caps"])
    train = [row for row in rows if not row["held_out"]]
    held_out = [row for row in rows if row["held_out"]]
    if len(held_out) != 4:
        raise ValueError("Expected four held-out mixtures")
    fit = fit_mixture(train, caps.astype(float) / caps.sum())
    predictions = predict_mixture(fit, [row["weights"] for row in held_out]).mean(axis=1)
    validation = [{"mixture": row["mixture"], "observed": row["macro_bpb"], "predicted": float(score)}
                  for row, score in zip(held_out, predictions, strict=True)]
    mae = fmean(abs(row["observed"] - row["predicted"]) for row in validation)
    baseline = next(row for row in rows if row["mixture"] == "p00")
    ranked = sorted((row for row in train if row["mixture"] != "p00"
                     and feasible(row["weights"], caps, LONG)), key=lambda row: row["macro_bpb"])
    if len(ranked) < 3:
        raise ValueError("Fewer than three measured alternatives support 8B fresh tokens")
    proposal = None
    if mae <= 0.02:
        solution = optimize(fit, caps - LONG // BATCH, LONG)
        dense = (0.999 * solution + 0.001 * np.asarray(baseline["weights"])).tolist()
        if feasible(dense, caps, LONG):
            manifest = stream_manifest(root, "opt", dense, audit)
            proposal = {"mixture": "opt", "manifest": manifest, "weights": dense}
    selected = [baseline, *ranked[:2 if proposal else 3]]
    paths = []
    for row in selected:
        mixture, manifest = row["mixture"], row["manifest"]
        paths.append(run_spec(root, f"{mixture}-refine", "refine", mixture, manifest, budget=REFINE,
                              extend_from=pre_decay(RUNS / row["run"], manifest)))
    if proposal:
        paths.append(run_spec(root, "opt-refine", "refine", "opt", proposal["manifest"], budget=REFINE))
    record(root / "swarm-fit.json", {"groups": list(SOURCES), "suites": list(SUITES), "train_runs": len(train),
                                     "holdout_runs": len(held_out), "holdout_macro_mae": mae,
                                     "held_out": validation, "fit": {key: value.tolist() for key, value in fit.items()},
                                     "best_measured": ranked[0]["mixture"], "best_measured_dev_bpb": ranked[0]["macro_bpb"],
                                     "baseline_dev_bpb": baseline["macro_bpb"], "proposed": proposal,
                                     "proxy_median_tokens_per_second": {
                                         row["mixture"]: training_rate(row) for row in rows},
                                     "refinements": paths})
    job = launch(root, "refinement", [*H200, f"--nodes={len(paths)}", f"--ntasks={len(paths)}"], "wave", *paths)
    launch(root, "compare", CPU, "compare", after=[job])


def compare(root):
    rows = endpoints(root, "refine", "a", REFINE)
    if len(rows) != 4:
        raise ValueError(f"Expected four completed refinements, found {len(rows)}")
    champion = min(rows, key=lambda row: row["macro_bpb"])
    record(root / "champion.json", {key: champion[key] for key in ("mixture", "manifest", "weights", "macro_bpb")})
    specs = []
    for label, mix, manifest in (("original", "filled-30b", str(CORPUS)),
                                 ("candidate", champion["mixture"], champion["manifest"])):
        spec = run_spec(root, f"{label}-4b", "pair-4b", mix, manifest, budget=PAIR, size="750m",
                        fold_b=True, save_decay_fork=True, checkpoints=[2_000_000_000 // BATCH])
        specs.append(launch(root, f"{label}-4b", [*GB200, "--time=02:15:00"], "train", spec))
    launch(root, "decision-4b", CPU, "decision", 4, after=specs)


def paired_comparison(a, b):
    deltas = [pair[1]["macro_bpb"] - pair[0]["macro_bpb"] for pair in (a, b)]
    if [(doc["suite"], doc["domain"], doc["id"], doc["bytes"]) for doc in b[0]["documents"]] != [
            (doc["suite"], doc["domain"], doc["id"], doc["bytes"]) for doc in b[1]["documents"]]:
        raise ValueError("Fold B comparisons must use the same documents and byte counts")
    rng = np.random.default_rng(42)
    simulated = []
    for _ in range(BOOTSTRAP_SAMPLES):
        original, candidate = resampled_scores(b, rng)
        simulated.append(fmean(candidate["suites"].values()) - fmean(original["suites"].values()))
    lower, upper = (float(value) for value in np.quantile(simulated, [0.1, 0.9]))
    verdict = "inconclusive"
    if deltas[0] < 0 and deltas[1] <= -0.01 and upper < 0:
        verdict = "candidate"
    elif deltas[0] > 0 and deltas[1] >= 0.01 and lower > 0:
        verdict = "original"
    return {"verdict": verdict, "delta_a": deltas[0], "delta_b": deltas[1],
            "delta_b_quantile_10": lower, "delta_b_quantile_90": upper,
            "bootstrap_samples": BOOTSTRAP_SAMPLES}


def decision(root, billions):
    role = f"pair-{billions}b"
    budget = PAIR if billions == 4 else LONG
    a, b = (sorted(endpoints(root, role, fold, budget),
                   key=lambda row: row["manifest"] != str(CORPUS)) for fold in ("a", "b"))
    if len(a) != 2 or len(b) != 2 or a[0]["manifest"] != str(CORPUS) or b[0]["manifest"] != str(CORPUS):
        raise ValueError("Expected a completed original/candidate pair on each fold")
    result = paired_comparison(a, b)
    report = {"tokens": budget, **result, "target_bpb": 1.0,
              "champion": read(root / "champion.json"),
              "fold_a": {row["mixture"]: row["macro_bpb"] for row in a},
              "fold_b": {row["mixture"]: row["macro_bpb"] for row in b},
              "median_tokens_per_second": {row["mixture"]: training_rate(row) for row in b}}
    record(root / f"comparison-{billions}b.json", report)
    if billions == 8 or result["verdict"] != "inconclusive":
        record(root / "study-done.json", report)
        return
    jobs = []
    for label, row in zip(("original", "candidate"), b, strict=True):
        options = {"extend_from": pre_decay(RUNS / row["run"], row["manifest"])}
        spec = run_spec(root, f"{label}-8b", "pair-8b", row["mixture"], row["manifest"],
                        budget=LONG, size="750m", fold_b=True, **options)
        jobs.append(launch(root, f"{label}-8b", [*GB200, "--time=03:00:00"], "train", spec))
    launch(root, "decision-8b", CPU, "decision", 8, after=jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "refine", "compare", "decision"))
    parser.add_argument("billions", type=int, choices=(4, 8), nargs="?")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.stage == "decision":
        if args.billions is None:
            parser.error("decision requires a budget in billions of tokens")
        decision(args.root, args.billions)
    else:
        {"prepare": prepare, "refine": refine, "compare": compare}[args.stage](args.root)


if __name__ == "__main__":
    main()
