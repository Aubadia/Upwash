"""Fixed MobileMoE-S architecture ablations and the final comparison."""
from dataclasses import dataclass, replace
import json
import math
from statistics import fmean

from scripts.lab8_recipe import ROOT, SUITES, Recipe, suite_scores


STEM_LAYERS = {
    "stem-third": tuple(range(1, 20, 3)),
    "stem-half": tuple(range(1, 20, 2)),
    "stem-all": tuple(range(20)),
}
SOURCES = {
    "gated_attention": "f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2",
    "gemma4": "19e2a13999ba10b818ee128dfe33a8d50afa1684",
    "transformers": "5.22.2",
    "stem": "690a31de4bbf9b32014fc45d9dc6826d92cfe4dd",
}


def baseline():
    return Recipe(.003, 128, 1.4, .4)


@dataclass(frozen=True)
class ArchitectureRecipe(Recipe):
    gate: str = "none"
    embedding: str = "none"

    def __post_init__(self):
        if (self.lr, self.batch, self.multiplier, self.decay) != (.003, 128, 1.4, .4):
            raise ValueError("Expected the frozen Lab 8 architecture recipe")
        if self.gate not in ("none", "headwise", "elementwise") or self.embedding not in ("none", "ple", *STEM_LAYERS):
            raise ValueError("Unknown architecture")
        if self.gate == self.embedding == "none":
            raise ValueError("Use the original baseline run")

    @property
    def name(self):
        return "s-arch-" + "-".join(s for s in (self.gate, self.embedding) if s != "none")

    @property
    def architecture(self):
        return {"gate": self.gate, "ple_dim": 256 if self.embedding == "ple" else 0,
                "stem_layers": list(STEM_LAYERS.get(self.embedding, ()))}

    @property
    def metadata(self):
        base = baseline().metadata
        gate_width = {"none": 0, "headwise": 12, "elementwise": 768}[self.gate]
        arch = self.architecture
        active = base["active_parameters"] + 20 * 768 * (gate_width + 3 * arch["ple_dim"])
        active -= len(arch["stem_layers"]) * 768 * 1536
        return {**base, "architecture": arch, "sources": SOURCES, "active_parameters": active}


def singles():
    hp = vars(baseline())
    return [ArchitectureRecipe(**hp, gate=g) for g in ("headwise", "elementwise")] + [
        ArchitectureRecipe(**hp, embedding=e) for e in ("ple", *STEM_LAYERS)
    ]


def choose_combination(scores, control):
    grid = singles()
    if set(scores) != set(grid) or not all(math.isfinite(v) for v in (*scores.values(), control)):
        raise ValueError("All six finite final results and the baseline are required")
    gate = max(grid[:2], key=scores.__getitem__)
    embedding = max(grid[2:], key=scores.__getitem__)
    if min(scores[gate], scores[embedding]) > control:
        return replace(gate, embedding=embedding.embedding)
    return None


def read_scores(recipe, directory):
    saved = json.loads((directory / "score.json").read_text())
    if saved["config"] != recipe.metadata or set(saved["scores"]) != set(SUITES):
        raise ValueError(f"Unexpected final score for {recipe.name}")
    return suite_scores({"suites": [{"suite": k, "score": v} for k, v in saved["scores"].items()]})


def control_directory():
    return ROOT / "s-5b-v1" / "runs" / baseline().name


def combination():
    scores = {r: fmean(read_scores(r, r.directory).values()) for r in singles()}
    return choose_combination(scores, fmean(read_scores(baseline(), control_directory()).values()))


def report(recipes, history):
    control = baseline()
    base_scores = read_scores(control, control_directory())
    base_mean = fmean(base_scores.values())
    rows = []
    for r in recipes:
        scores = read_scores(r, r.directory)
        avg = fmean(scores.values())
        trained = json.loads((r.directory / "trained.json").read_text())
        row = {"name": r.name, "run_id": r.run_id, "scores": scores, "mean": avg,
               "delta_baseline_pp": 100 * (avg-base_mean),
               "total_parameters": trained["total_parameters"],
               "active_parameters": r.metadata["active_parameters"],
               "h200_hours": sum(seconds * (8 if action == "train" else 1) / 3600
                                 for action, _, _, seconds in history[r.name])}
        if r.embedding != "none" and r.gate != "none":
            parents = (replace(r, gate="none"), replace(r, embedding="none"))
            row["delta_parent_pp"] = {p.name: 100*(avg-fmean(read_scores(p, p.directory).values())) for p in parents}
        rows.append(row)
    return {"baseline_run": control.run_id, "baseline_scores": base_scores, "baseline_mean": base_mean,
            "combination_ran": len(rows) == 7, "runs": rows}


def markdown_report(result):
    def link(name, run_id):
        return f"[{name}](https://flock.cerulean.works/cerulean-labs/lab8/runs/{run_id})"

    def suite_columns(scores):
        return " | ".join(f"{100*scores[s]:.4f}%" for s in SUITES)

    baseline_link = link("Baseline", result["baseline_run"])
    lines = ["# MobileMoE-S architecture results", "",
             "| Run | base_easy:qa_rc | basic_skills | mmlu | Mean | Δ baseline (pp) | Total parameters | Active/token | H200-hours |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
             f"| {baseline_link} | {suite_columns(result['baseline_scores'])} | "
             f"{100*result['baseline_mean']:.4f}% | 0 | — | 272,437,248 | — |"]
    for row in result["runs"]:
        lines.append(f"| {link(row['name'], row['run_id'])} | {suite_columns(row['scores'])} | "
                     f"{100*row['mean']:.4f}% | {row['delta_baseline_pp']:+.4f} | "
                     f"{row['total_parameters']:,} | {row['active_parameters']:,} | {row['h200_hours']:.2f} |")
    if result["combination_ran"]:
        lines.extend(["", "### Combination versus its single modifications", ""])
        for parent, delta in result["runs"][-1]["delta_parent_pp"].items():
            lines.append(f"- {parent}: {delta:+.4f} pp")
    else:
        lines.extend(["", "The final scores did not meet the combination criterion."])
    return "\n".join(lines) + "\n"
