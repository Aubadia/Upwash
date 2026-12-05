"""Write reproducible Slurm inputs for the next Paloma experiment stage."""

import argparse
import math
from pathlib import Path

from scripts.flock_checkpoints import digest, read, write
from scripts.paloma_mixture import BATCH, CORPUS, ROOT, allocations, build_mixture, full_batches
from scripts.paloma_mixture_fit import CALIBRATION_BUDGET, RUNS, collect

TAG = "20261130"
REFINE_BUDGET = full_batches(1_500_000_000)
LONG_BUDGET = full_batches(4_000_000_000)


def record(path, data):
    if path.exists() and read(path) != data:
        raise ValueError(f"Existing experiment configuration differs: {path}")
    if not path.exists():
        write(path, data)
    return str(path)


def recipe(root, mixture, key, budget):
    spec = {"id": mixture["id"], "weights": mixture["weights"], "tokens": budget}
    allocations(read(CORPUS), spec["weights"], budget)
    path = record(root / "recipes" / f"{key}-mixture.json", spec)
    dataset = root / "datasets" / key
    return {"recipe": path, "dataset": str(dataset), "manifest": str(dataset / "manifest.json")}


def spec(root, role, mixture, size, budget, manifest, *, seed=42, **options):
    label = f"{mixture}-{size}-{role}"
    if role == "small":
        label += f"-s{seed}"
    run = {"role": role, "run_id": f"paloma-mix-{label}-{TAG}", "model_size": size,
           "budget": budget, "manifest": str(manifest), "seed": seed, "folds": ["a", "b"], **options}
    return record(root / "recipes" / f"{label}-run.json", run)


def pre_decay(run, manifest):
    config = read(run / "config.json")
    if digest(Path(manifest)) != config["recipe_manifest_sha256"]:
        raise ValueError(f"Fork manifest changed: {run}")
    steps = config["planned_steps"]
    last_stable = max(steps - int(steps * config["schedule"]["decay_ratio"]), 0)
    fork = run / "forks" / f"step-{last_stable:09d}.pt"
    if not fork.is_file():
        raise ValueError(f"Missing pre-decay checkpoint: {fork}")
    return str(fork)


def calibration(root, mixture):
    # Materialize enough for the 4B extension so that both stages restore the same data order.
    packed = recipe(root, mixture, f"cal-{mixture['id']}", LONG_BUDGET)
    run = spec(root, "calibration", mixture["id"], "750m", CALIBRATION_BUDGET,
               packed["manifest"], save_decay_fork=True, checkpoints=[1_000_000_000 // BATCH])
    return {**packed, "run": run}


def prepare(root, stage):
    swarm = {row["id"]: row for row in read(root / "swarm.json")}
    baseline = swarm["p00"]
    if stage == "baseline":
        return calibration(root, baseline)
    if stage == "bridge":
        return {"run": spec(root, "bridge", "p00", "150m", full_batches(600_000_000),
                            root / "datasets/p00/manifest.json", checkpoints=[1144, 2288])}
    if stage == "refine":
        fit = read(root / "swarm-fit.json")
        opt = {"id": "opt", "weights": fit["proposed_weights"]}
        packed = recipe(root, opt, "cal-opt", LONG_BUDGET)
        runs = {}
        for name in ("p00", fit["best_measured"]):
            manifest = root / "datasets" / name / "manifest.json"
            anchor = RUNS / f"paloma-mix-{name}-150m-{TAG}"
            runs[name] = spec(root, "refine", name, "150m", REFINE_BUDGET, manifest,
                              extend_from=pre_decay(anchor, manifest))
        runs["opt"] = spec(root, "refine", "opt", "150m", REFINE_BUDGET, packed["manifest"])
        return {"proposed": packed, "runs": runs}
    rows = collect(root)
    if stage == "compare":
        refinements = [row for row in rows if row["role"] == "refine" and row["fold"] == "b"
                       and row["at_endpoint"] and row["mixture"] != "p00"]
        if not refinements:
            raise ValueError("No completed optimized refinement")
        for row in sorted(refinements, key=lambda row: row["macro_bpb"]):
            try:
                allocations(read(CORPUS), row["nominal_weights"], LONG_BUDGET)
            except ValueError:
                continue
            winner = row
            break
        else:
            raise ValueError("No refined candidate can reach the 4B calibration budget")
        candidate = calibration(root, {"id": winner["mixture"], "weights": winner["nominal_weights"]})
        small = [
            spec(root, "small", name, "60m", full_batches(600_000_000), manifest, seed=seed)
            for name, manifest in (("p00", root / "datasets/p00/manifest.json"),
                                   (winner["mixture"], candidate["manifest"]))
            for seed in (42, 43)
        ]
        return {"candidate": candidate, "small": small}
    paired = [row for row in rows if row["role"] == "calibration" and row["fold"] == "b"
              and row["at_endpoint"]]
    if len(paired) != 2 or {row["mixture"] for row in paired} == {"p00"} or all(
            row["mixture"] != "p00" for row in paired):
        raise ValueError("The paired 750M calibration is incomplete")
    winner = min(paired, key=lambda row: row["macro_bpb"])
    anchor = RUNS / winner["run"]
    return {"winner": winner["mixture"], "run": spec(
        root, "calibration_extension", winner["mixture"], "750m", LONG_BUDGET, winner["manifest"],
        extend_from=pre_decay(anchor, winner["manifest"]))}


def materialize_final(root, throughput, decision_path, out):
    decision = read(decision_path)
    budget, selected = decision["budget"], decision["selected"]
    baseline = selected == "p00" and budget == full_batches(read(CORPUS)["target_tokens"])
    if baseline:
        manifest_path = CORPUS
        manifest = read(manifest_path)
        quotas = {slot: {"native": row["original_tokens"], "proxy": row["substitute_tokens"]}
                  for slot, row in manifest["source_totals"].items()}
    else:
        label = f"final-{selected}-{budget}"
        data_path = root / "datasets" / label
        mixture = {"id": selected, "weights": decision["weights"], "tokens": budget}
        record(root / "recipes" / f"{label}-mixture.json", mixture)
        manifest = build_mixture(mixture, data_path)
        manifest_path = data_path / "manifest.json"
        quotas = manifest["source_quotas"]
    estimated_seconds = math.ceil(budget / throughput)
    hours, minutes = divmod(math.ceil(estimated_seconds / 60) + 20, 60)
    days, hours = divmod(hours, 24)
    walltime = f"{days}-{hours:02d}:{minutes:02d}:00" if days else f"{hours:02d}:{minutes:02d}:00"
    config = {
        "run_id": f"paloma-mixture-1b-{selected}-{budget}-{TAG}",
        "model_size": "1b", "manifest": str(manifest_path), "manifest_sha256": digest(manifest_path),
        "source_quotas": quotas, "tokens": budget, "muon_lr": 0.003, "warmup_steps": 76,
        "checkpoint_every": 5000, "partition": decision["partition"], "walltime": walltime,
        "estimated_train_seconds": estimated_seconds, "conservative_tokens_per_second": throughput,
        "decision": str(decision_path), "decision_sha256": digest(decision_path),
    }
    if "target_bpb" in decision:
        config["target_bpb"] = decision["target_bpb"]
    write(out, config)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "bridge", "refine", "compare", "extend", "materialize"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--throughput", type=int)
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "materialize":
        if not args.throughput or args.throughput < 0:
            parser.error("materialize requires a positive --throughput")
        print(materialize_final(args.root, args.throughput, args.decision or args.root / "decision.json",
                                args.output or args.root / "final-1b.json"), flush=True)
        return
    path = args.root / f"{args.stage}-launch.json"
    data = prepare(args.root, args.stage)
    record(path, data)
    print(path, flush=True)


if __name__ == "__main__":
    main()
