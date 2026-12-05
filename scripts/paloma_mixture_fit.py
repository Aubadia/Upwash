"""Fit Olmix and size/token scaling laws from validation-only observations."""

import argparse
from collections import defaultdict
import csv
import hashlib
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts.flock_checkpoints import DEV_POLICY, digest, read, write
from scripts.paloma_mixture import BATCH, CORPUS, GROUPS, ROOT, allocations, capacities, full_batches
from scripts.paloma_mixture_dev import SUITES, aggregate

RUNS = Path("/work/asciibase64/upwash/dclm-150m/runs")
PARAMETERS = {"60m": 58_692_480, "150m": 149_825_280, "750m": 745_749_760, "1b": 995_432_704}
PROXY_BUDGET = full_batches(600_000_000)
CALIBRATION_BUDGET = full_batches(2_000_000_000)
KL = 0.05
BOOTSTRAP_SAMPLES = 256


def collect(root, runs=RUNS, *, groups=GROUPS):
    if not (root / "dev.json").is_file():
        return []
    dev_sha = digest(root / "dev.json")
    rows = []
    for spec_path in sorted((root / "recipes").glob("*-run.json")):
        spec = read(spec_path)
        run = runs / spec["run_id"]
        if not (run / "config.json").is_file():
            continue
        config = read(run / "config.json")
        if config.get("eval_policy") != DEV_POLICY:
            raise ValueError(f"Expected a validation-only run: {run}")
        manifest = Path(spec["manifest"])
        if digest(manifest) != config["recipe_manifest_sha256"]:
            raise ValueError(f"Manifest changed: {manifest}")
        mixture = read(manifest)
        for snapshot in sorted((run / "dev-eval").glob("step-*")):
            for score_file in sorted(snapshot.glob("dev-?.json")):
                score = read(score_file)
                if (score["dev_sha256"] != dev_sha or score["fold"] != score_file.stem[-1]
                        or score["checkpoint_sha256"] != read(snapshot / "checkpoint.json")["sha256"]):
                    raise ValueError(f"Unexpected score provenance: {score_file}")
                nominal = mixture.get("weights", [None] * len(groups))
                counts = mixture.get("prefix_group_tokens", {}).get(str(score["tokens"]))
                quotas = config.get("stream_batch_quotas")
                if quotas is not None:
                    weights = [quota / BATCH for quota in quotas]
                elif counts:
                    weights = [counts[group] / score["tokens"] for group in groups]
                else:
                    weights = nominal
                rows.append({
                    "run": spec["run_id"], "mixture": mixture.get("mixture_id", spec.get("mixture")),
                    "manifest": str(manifest), "weights": weights, "nominal_weights": nominal,
                    "size": spec["model_size"], "parameters": PARAMETERS[spec["model_size"]],
                    "seed": config["seed"], "attention": config["attention"],
                    "role": spec["role"], "held_out": spec.get("held_out", False),
                    "at_endpoint": score["tokens"] == config["planned_tokens"], **score,
                })
    return rows


def export(root, rows, *, groups=GROUPS):
    columns = ("run", "mixture", "size", "parameters", "tokens", "step", "role", "seed", "attention",
               "fold", "held_out", "at_endpoint", "macro_bpb")
    with (root / "observations.csv").open("w") as output:
        writer = csv.writer(output)
        writer.writerow((*columns, *groups, *SUITES))
        for row in rows:
            writer.writerow([*[row[key] for key in columns], *row["weights"],
                             *[row["suites"][suite] for suite in SUITES]])

    proxies = [row for row in rows if row["role"] == "swarm" and row["fold"] == "a" and row["at_endpoint"]]
    for name, labels, values in (
        ("ratios.csv", groups, lambda row: row["weights"]),
        ("metrics.csv", SUITES, lambda row: [row["suites"][suite] for suite in SUITES]),
    ):
        with (root / name).open("w") as output:
            writer = csv.writer(output)
            writer.writerow(("run", "name", "index", *labels))
            for index, row in enumerate(proxies):
                writer.writerow([row["run"], row["mixture"], index, *values(row)])


def scores(rows):
    return np.asarray([[row["suites"][suite] for suite in SUITES] for row in rows])


def design(weights, prior):
    p = np.atleast_2d(weights)
    return np.column_stack((np.ones(len(p)), p[:, :-1] - prior[:-1]))


def fit_mixture(rows, prior):
    x = design([row["weights"] for row in rows], prior)
    y = scores(rows)
    floors, coefficients = [], []
    regularizer = np.diag([1e-9] + [0.003] * (x.shape[1] - 1))
    solve = np.linalg.solve(x.T @ x + regularizer, x.T)
    for suite_scores in y.T:
        span = max(float(np.ptp(suite_scores)), 0.03)
        lowest = float(suite_scores.min())
        candidates = np.unique(np.clip(lowest - np.geomspace(0.1 * span, 20 * span, 28), 0, lowest - 1e-6))
        best = None
        for floor in candidates:
            coefficient = solve @ np.log(suite_scores - floor)
            predicted = floor + np.exp(np.clip(x @ coefficient, -30, 20))
            loss = np.mean((predicted - suite_scores) ** 2) + 1e-6 * np.sum(coefficient[1:] ** 2)
            if best is None or loss < best[0]:
                best = (loss, floor, coefficient)
        _, floor, coefficient = best
        floors.append(floor)
        coefficients.append(coefficient)
    return {"floor": np.asarray(floors), "coef": np.asarray(coefficients), "prior": prior}


def predict_mixture(fit, weights):
    return fit["floor"] + np.exp(np.clip(design(weights, fit["prior"]) @ fit["coef"].T, -30, 20))


def project(values, upper):
    if upper.sum() < 1 - 1e-10:
        raise ValueError("Budget exceeds available source caps")
    lo, hi = float(np.min(values - upper)), float(np.max(values))
    for _ in range(45):
        mid = (lo + hi) / 2
        if np.clip(values - mid, 0, upper).sum() > 1:
            lo = mid
        else:
            hi = mid
    return np.clip(values - (lo + hi) / 2, 0, upper)


def optimize(fit, caps, budget):
    prior = fit["prior"]
    upper = np.minimum(1, caps / budget)
    p = project(prior, upper)
    rate = 1.0

    def objective(weights):
        return (predict_mixture(fit, weights).mean()
                + KL * np.sum(weights * np.log(np.maximum(weights, 1e-12) / prior)))

    loss = objective(p)
    for _ in range(300):
        exponent = np.exp(np.clip((design(p, prior) @ fit["coef"].T)[0], -30, 20))
        grad = np.r_[np.mean(exponent[:, None] * fit["coef"][:, 1:], axis=0), 0]
        grad += KL * (np.log(np.maximum(p, 1e-12) / prior) + 1)
        candidate = project(p - rate * grad, upper)
        value = objective(candidate)
        if value > loss + 1e-12:
            rate /= 2
            continue
        if np.max(np.abs(candidate - p)) < 1e-8:
            break
        p, loss = candidate, value
        rate = min(rate * 1.1, 1.0)
    return p


def fit_scale(rows, mixture):
    n = np.asarray([r["parameters"] / PARAMETERS["150m"] for r in rows])
    d = np.asarray([r["tokens"] / PROXY_BUDGET for r in rows])
    if len(set(n)) < 2 or len(set(d)) < 2:
        raise ValueError("Scaling fit requires multiple model sizes and token horizons")
    prior_y = predict_mixture(mixture, mixture["prior"])[0]
    offsets = predict_mixture(mixture, [r["weights"] for r in rows]) - prior_y
    y = scores(rows) - offsets
    exponents = np.geomspace(0.05, 0.8, 12)
    best = None
    for a, b in ((a, b) for a in exponents for b in exponents):
        x = np.column_stack((np.ones(len(rows)), n ** -a, d ** -b))
        coeff = np.zeros((3, y.shape[1]))
        losses = np.mean(y ** 2, axis=0)
        # Three nonnegative coefficients allow an exact active-set fit for each suite.
        for active in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
            subset = list(active)
            xx = x[:, subset]
            fit = np.linalg.lstsq(xx, y, rcond=None)[0]
            mse = np.mean((xx @ fit - y) ** 2, axis=0)
            improve = (fit >= 0).all(axis=0) & (mse < losses)
            selected = np.flatnonzero(improve)
            coeff[:, selected] = 0
            coeff[np.ix_(subset, selected)] = fit[:, selected]
            losses[improve] = mse[improve]
        loss = float(np.mean(losses))
        if best is None or loss < best[0]:
            best = (loss, a, b, coeff)
    _, a, b, coeff = best
    return {"alpha": a, "beta": b, "coef": coeff}


def predict_scale(fit, mixture, weights, n, budgets):
    budgets = np.atleast_1d(budgets)
    design_scale = np.column_stack((np.ones(len(budgets)),
                                    np.full(len(budgets), (n / PARAMETERS["150m"]) ** -fit["alpha"]),
                                    (budgets / PROXY_BUDGET) ** -fit["beta"]))
    return (design_scale @ fit["coef"] + predict_mixture(mixture, weights)
            - predict_mixture(mixture, mixture["prior"]))


def resampled_scores(rows, rng):
    # Positive Bayesian bootstrap weights preserve domain coverage.
    doc_weights, domain_weights = {}, {}
    resampled = []
    for row in rows:
        docs = []
        domains = {}
        for doc in row["documents"]:
            domain = (doc["suite"], doc["domain"])
            domain_key = (row["fold"], *domain)
            key = (*domain_key, doc["id"])
            if domain_key not in domain_weights:
                domain_weights[domain_key] = rng.exponential()
            if key not in doc_weights:
                doc_weights[key] = rng.exponential()
            domains[domain] = domain_weights[domain_key]
            weight = doc_weights[key]
            docs.append({**doc, "bits": doc["bits"] * weight, "bytes": doc["bytes"] * weight})
        resampled.append({**row, "suites": aggregate(docs, domains)})
    return resampled


def resample_runs(rows, rng):
    # Endpoint observations are clustered by run and compared within size/horizon strata.
    by_size = defaultdict(list)
    for row in rows:
        by_size[row["size"], row["tokens"]].append(row)
    return [group[i] for group in by_size.values()
            for i in rng.integers(len(group), size=len(group))]


def save_proxy_result(root, rows, prior, caps):
    train = [r for r in rows if r["role"] == "swarm" and r["at_endpoint"] and r["fold"] == "a" and not r["held_out"]]
    validation = [r for r in rows if r["role"] == "swarm" and r["at_endpoint"] and r["fold"] == "a" and r["held_out"]]
    if len(train) < 9:
        raise ValueError(f"Too few complete 150M fits ({len(train)})")
    baseline = next(r for r in train if r["mixture"] == "p00")
    best = min((r for r in train if r["mixture"] != "p00"), key=lambda r: r["macro_bpb"])
    fitted = fit_mixture(train, prior)
    target = optimize(fitted, caps, full_batches(4_000_000_000))
    holdout_error = [float(predict_mixture(fitted, r["weights"]).mean() - r["macro_bpb"]) for r in validation]
    by_checkpoint = {}
    for tokens in sorted({row["tokens"] for row in rows if row["role"] == "swarm"}):
        at_budget = [r for r in rows if r["role"] == "swarm" and r["fold"] == "a" and r["tokens"] == tokens]
        trained = [r for r in at_budget if not r["held_out"]]
        if len(trained) < 9:
            continue
        curve = fitted if tokens == PROXY_BUDGET else fit_mixture(trained, prior)
        errors = [float(predict_mixture(curve, r["weights"]).mean() - r["macro_bpb"])
                  for r in at_budget if r["held_out"]]
        by_checkpoint[str(tokens)] = {
            "train_runs": len(trained), "holdout_runs": len(errors),
            "holdout_mae": float(np.mean(np.abs(errors))) if errors else None,
            "mixture_fit": {key: value.tolist() for key, value in curve.items()},
        }
    result = {"train_runs": len(train), "holdout_runs": len(validation), "baseline": baseline["mixture"],
              "best_measured": best["mixture"], "baseline_dev_bpb": baseline["macro_bpb"],
              "best_measured_dev_bpb": best["macro_bpb"], "proposed_weights": target.tolist(),
              "holdout_errors": holdout_error,
              "holdout_macro_mae": float(np.mean(np.abs(holdout_error))) if holdout_error else None,
              "checkpoints": by_checkpoint}
    write(root / "swarm-fit.json", result)
    return result


def choose(output, rows, prior, caps, maximum, partition, *, target_bpb=1.25, fallback="empirical"):
    endpoints = [r for r in rows if r["at_endpoint"]]
    proxy = [r for r in endpoints if r["role"] == "swarm" and not r["held_out"] and r["fold"] == "a"]
    held = [r for r in endpoints if r["role"] == "swarm" and r["held_out"] and r["fold"] == "a"]
    fit_rows = [r for r in endpoints if r["fold"] == "a" and not r["held_out"] and r["role"] != "bridge"]
    small = [r for r in fit_rows if r["size"] != "750m"]
    calibration_a = {r["run"]: r for r in fit_rows if r["role"] == "calibration"
                     and r["tokens"] == CALIBRATION_BUDGET}
    calibrations = [r for r in endpoints if r["role"] == "calibration" and r["fold"] == "b"
                    and r["run"] in calibration_a]
    extensions = [r for r in fit_rows if r["role"] == "calibration_extension"]
    fold_a = {r["run"]: r["macro_bpb"] for r in fit_rows}
    fold_shift = max((r["macro_bpb"] - fold_a[r["run"]] for r in endpoints
                      if r["fold"] == "b" and r["run"] in fold_a), default=0.0)

    fit = mixture = None
    reliability = {"fit_runs": len(proxy), "held_out_runs": len(held),
                   "calibration_runs": len(calibrations), "extension_runs": len(extensions),
                   "max_dev_fold_shift": fold_shift}
    bridge = next((r for r in endpoints if r["role"] == "bridge" and r["fold"] == "a"), None)
    primary = next((r for r in proxy if r["mixture"] == "p00"), None)
    if bridge is not None and primary is not None:
        reliability["bridge_delta"] = bridge["macro_bpb"] - primary["macro_bpb"]
    errors = []
    if len(proxy) >= 9 and len({r["size"] for r in small}) >= 2 and len({r["tokens"] for r in small}) >= 2:
        mixture = fit_mixture(proxy, prior)
        provisional = fit_scale(small, mixture)
        held_errors = [float(predict_mixture(mixture, row["weights"]).mean() - row["macro_bpb"]) for row in held]
        predictions = [float(predict_scale(provisional, mixture, row["weights"],
                                           row["parameters"], row["tokens"]).mean()) for row in calibrations]
        measured = [calibration_a[row["run"]]["macro_bpb"] for row in calibrations]
        calib_errors = [p - y for p, y in zip(predictions, measured, strict=True)]
        confirmation = [row["macro_bpb"] for row in calibrations]
        order_ok = len(calibrations) == 2 and np.argmin(predictions) == np.argmin(confirmation)
        reliability.update(
            held_out_mae=float(np.mean(np.abs(held_errors))) if held_errors else None,
            calibration_mae=float(np.mean(np.abs(calib_errors))) if calib_errors else None,
            calibration_order_correct=bool(order_ok),
            held_out_errors={r["mixture"]: error for r, error in zip(held, held_errors, strict=True)},
            calibration_predictions=[
                {"mixture": row["mixture"], "predicted_fold_a": p, "measured_fold_a": y,
                 "measured_fold_b": row["macro_bpb"]}
                for row, p, y in zip(calibrations, predictions, measured, strict=True)
            ],
        )
        errors = held_errors + calib_errors
        if extensions:
            before_extension = fit_scale([r for r in fit_rows if r["role"] != "calibration_extension"], mixture)
            extension = extensions[0]
            extrapolated = float(predict_scale(before_extension, mixture, extension["weights"],
                                               extension["parameters"], extension["tokens"]).mean())
            error = extrapolated - extension["macro_bpb"]
            reliability["extension_prediction"] = {"mixture": extension["mixture"], "predicted_fold_a": extrapolated,
                                                  "measured_fold_a": extension["macro_bpb"], "error": error}
            errors.append(error)
        fit = fit_scale(fit_rows, mixture)
    extension_error = reliability.get("extension_prediction", {}).get("error", 0.0)
    reliable = (fit is not None and len(proxy) >= 27 and len(held) == 4
                and len(calibrations) == 2 and len(extensions) == 1
                and reliability["held_out_mae"] <= 0.02 and reliability["calibration_mae"] <= 0.02
                and reliability["calibration_order_correct"] and abs(extension_error) <= 0.02
                and abs(reliability.get("bridge_delta", 0)) <= 0.02)

    paired = len(calibrations) == 2 and any(r["mixture"] == "p00" for r in calibrations)
    variants = calibrations if paired else [r for r in endpoints if r["role"] == "refine" and r["fold"] == "b"]
    candidates = {"p00": prior}
    for row in variants:
        candidates[row["mixture"]] = np.asarray(row["nominal_weights"])
    chosen = "p00"
    comparative = None
    if variants:
        baseline = next((r for r in variants if r["mixture"] == "p00"), None)
        best = min((r for r in variants if r["mixture"] != "p00"),
                   key=lambda r: r["macro_bpb"], default=None)
        if baseline is not None and best is not None:
            rng = np.random.default_rng(20261201)
            deltas = []
            for _ in range(BOOTSTRAP_SAMPLES):
                left, right = resampled_scores((best, baseline), rng)
                deltas.append(fmean(left["suites"].values()) - fmean(right["suites"].values()))
            lower_delta, upper_delta = [float(x) for x in np.quantile(deltas, [0.1, 0.9])]
            point_delta = best["macro_bpb"] - baseline["macro_bpb"]
            comparative = {"mixture": best["mixture"], "tokens": best["tokens"], "role": best["role"],
                           "delta": point_delta, "lower": lower_delta, "upper": upper_delta}
            if fallback == "empirical" and point_delta < 0 and upper_delta < 0:
                chosen = best["mixture"]

    corpus = read(CORPUS)

    def eligible_cap(weights):
        cap = full_batches(min(int(maximum), 30_000_000_000,
                               int(np.min(caps[weights > 0] / weights[weights > 0]))))
        while cap >= BATCH:
            try:
                allocations(corpus, weights, cap)
                return cap
            except ValueError:
                cap -= BATCH
        return 0

    budget = eligible_cap(candidates[chosen])
    if budget < BATCH:
        raise ValueError("No complete global batch fits")
    prediction = None
    met_target = False
    predictions = {}
    if fit is not None:
        rng = np.random.default_rng(42)
        models = []
        for _ in range(BOOTSTRAP_SAMPLES):
            draws = resampled_scores(resample_runs(fit_rows, rng), rng)
            mix_draw = [r for r in draws if r["role"] == "swarm"]
            if len(mix_draw) >= 9:
                mix_fit = fit_mixture(mix_draw, prior)
                models.append((fit_scale(draws, mix_fit), mix_fit))
        guard = max(0.0, *[-error for error in errors]) + max(0.0, fold_shift)
        options = []
        for name, p in candidates.items():
            cap = eligible_cap(p)
            if cap < PROXY_BUDGET:
                continue
            grid = np.unique([PROXY_BUDGET, *range(600_000_000, cap, 100_000_000), cap])
            grid = np.asarray([full_batches(int(value)) for value in grid])
            draws = np.asarray([predict_scale(s, m, p, PARAMETERS["1b"], grid).mean(axis=1)
                                for s, m in models])
            point = predict_scale(fit, mixture, p, PARAMETERS["1b"], grid).mean(axis=1)
            lower = np.quantile(draws, 0.1, axis=0)
            upper = np.quantile(draws, 0.9, axis=0) + guard
            predictions[name] = {"tokens": int(grid[-1]), "point": float(point[-1]),
                                 "lower": float(lower[-1]), "upper": float(upper[-1])}
            passing = np.flatnonzero(upper <= target_bpb)
            if len(passing):
                i = passing[0]
                minimum = {"tokens": int(grid[i]), "point": float(point[i]),
                           "lower": float(lower[i]), "upper": float(upper[i])}
                predictions[name]["first_passing_budget"] = minimum
                options.append((int(grid[i]), float(upper[i]), name, minimum))
        if reliable and options:
            budget, _, chosen, prediction = min(options, key=lambda option: option[:2])
            met_target = True
        else:
            prediction = predictions.get(chosen)
    weights = candidates[chosen]
    quotas = allocations(corpus, weights, budget)
    answer = {"selected": chosen, "budget": budget, "target_bpb": target_bpb, "fallback": fallback,
              "reliable": reliable, "validation": reliability,
              "partition": partition, "weights": weights.tolist(), "groups": list(GROUPS),
              "prediction": prediction, "target_met_in_prediction": met_target,
              "empirical_comparison": comparative, "candidate_predictions": predictions,
              "bootstrap_samples": BOOTSTRAP_SAMPLES,
              "source_quotas": {
                  slot: {mode: quotas.get((slot, mode), 0) for mode in ("native", "proxy")}
                  for members in GROUPS.values() for slot in members
              }}
    if fit is not None:
        answer["scaling_law"] = {"alpha": float(fit["alpha"]), "beta": float(fit["beta"]),
                                 "coefficients": fit["coef"].tolist(), "mixture_fit": {
                                     key: value.tolist() for key, value in mixture.items()}}
    write(output, answer)
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("swarm", "final"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--maximum", type=int, default=30_000_000_000)
    parser.add_argument("--partition", default="gb200_72gpu", choices=("gb200_72gpu", "h200_256gpu"))
    parser.add_argument("--target-bpb", type=float, default=1.25)
    parser.add_argument("--fallback", choices=("empirical", "baseline"), default="empirical")
    parser.add_argument("--output", type=Path, help="Override the decision JSON path")
    args = parser.parse_args()
    if not math.isfinite(args.target_bpb) or args.target_bpb <= 0:
        parser.error("--target-bpb must be finite and positive")
    rows = collect(args.root)
    export(args.root, rows)
    caps = capacities(read(CORPUS))
    prior = caps / caps.sum()
    if args.action == "swarm":
        result = save_proxy_result(args.root, rows, prior, caps)
    else:
        output = args.output or args.root / "decision.json"
        result = choose(output, rows, prior, caps, args.maximum, args.partition,
                        target_bpb=args.target_bpb, fallback=args.fallback)
    print({key: value for key, value in result.items()
           if key not in {"scaling_law", "source_quotas", "checkpoints"}}, flush=True)


if __name__ == "__main__":
    main()
