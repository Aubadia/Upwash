"""The immutable recipe and successive selection rules for this campaign."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean

TOKENS = 5_000_000_000
SEQ = 2048
WORLD = 8
SUITES = ("base_easy:qa_rc", "basic_skills", "mmlu")
ROOT = Path(os.environ.get("LAB8_ROOT", f"/work/{os.environ['USER']}/upwash/lab8"))
REVISION = "d652af6d8df8391bb9e98c77bbd496d3a5efd478"
ASSETS = ROOT / "assets" / REVISION
ARCHITECTURE_CAMPAIGN = os.environ.get("LAB8_EXPERIMENT") == "architecture"
CAMPAIGN = ROOT / ("s-arch-5b-v1" if ARCHITECTURE_CAMPAIGN else "s-5b-v1")


def prepare_assets():
    required = ("configuration_mobilemoe.py","modeling_mobilemoe.py","config.json",
                "tokenizer.json","tokenizer_config.json","special_tokens_map.json")
    if not all((ASSETS / name).is_file() for name in required):
        from huggingface_hub import snapshot_download
        snapshot_download("facebook/MobileMoE-S-Base", revision=REVISION, local_dir=ASSETS,
                          allow_patterns=list(required))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class Recipe:
    lr: float
    batch: int
    multiplier: float = 1.5
    decay: float = 0.4

    @property
    def name(self):
        return f"s-5b-lr{self.lr:g}-b{self.batch}-adam{self.multiplier:g}-d{round(self.decay*100)}"

    @property
    def directory(self):
        return CAMPAIGN / "runs" / self.name

    @property
    def metadata(self):
        return {**asdict(self), "model": "facebook/MobileMoE-S-Base", "revision": REVISION,
                "training_tokens": TOKENS, "seq_len": SEQ, "global_batch": self.batch,
                "seed": 42, "dataset": "s3://flock-datasets/dclm@1", "gpus": WORLD,
                "attention": "upwash_fa3", "precision": "bf16", "optimizer": "original Muon + AdamW",
                "warmup": .0005, "decay_power": 1.25, "muon_momentum": .9,
                "adam_betas": [.9,.99], "weight_decay": .0175/768, "grad_clip": 1.0,
                "expert_bias_update": .001, "router_z_loss": .0001, "active_parameters": 272437248}

    @property
    def run_id(self):
        return "m8" + hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode()).hexdigest()[:14]


def candidates(stage, winner=None):
    if stage == 1:
        return [Recipe(lr,batch) for lr in (.0015,.0017,.002,.0025,.003) for batch in (32,64,128)]
    if stage == 2:
        return [Recipe(winner.lr,winner.batch,mult) for mult in (1.4,1.5,1.6)]
    if stage == 3:
        return [Recipe(winner.lr,winner.batch,winner.multiplier,decay) for decay in (.2,.3,.4)]
    raise ValueError(f"Unknown stage {stage}")


def suite_scores(results):
    scores = {entry["suite"]: entry["score"] for entry in results["suites"] if entry["suite"] in SUITES}
    if set(scores) != set(SUITES) or any(not isinstance(n, (float,int)) or not math.isfinite(n) for n in scores.values()):
        raise ValueError("All three complete, finite Flock suite scores are required")
    return {name: scores[name] for name in SUITES}


def select(recipes):
    scored = []
    for recipe in recipes:
        data = json.loads((recipe.directory / "score.json").read_text())
        if data["config"] != recipe.metadata or set(data["scores"]) != set(SUITES):
            raise ValueError(f"Invalid result for {recipe.name}")
        score = fmean(data["scores"][key] for key in SUITES)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score for {recipe.name}")
        scored.append(score)
    index = max(range(len(recipes)), key=scored.__getitem__)
    return recipes[index], scored[index]

