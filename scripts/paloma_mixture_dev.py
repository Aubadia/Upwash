"""Prepare and evaluate frozen, disjoint Paloma validation folds."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from statistics import fmean
import time

from scripts.flock_checkpoints import DEV_POLICY, TOKENIZER, digest, read, scheduled_steps, write

PALOMA_URI = "s3://flock-datasets/paloma"
PALOMA_VERSION = 1
SUITES = {
    "c4_en": False, "mc4": False, "wikitext_103": False, "ptb": False,
    "falcon-refinedweb": False, "dolma-v1_5": True, "c4_100_domains": True,
    "dolma_100_subreddits": True, "dolma_100_programing_languages": True,
}


def document_texts(suite, text):
    # Paloma stores the Penn Treebank split as one concatenated document.
    # Keep contiguous lines together and partition the validation-only blocks.
    if suite != "ptb" or len(text) < 32768:
        yield text
        return
    start = 0
    while len(text) - start >= 32768:
        stop = text.find("\n", start + 16384)
        if stop == -1:
            stop = start + 16384
        else:
            stop += 1
        yield text[start:stop]
        start = stop
    if start < len(text):
        yield text[start:]


def validation_folds(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["_hf_split"] != "validation":
            raise ValueError("Dev staging accepts Paloma validation only")
        suite, text = row["_hf_config"], row["text"]
        if suite not in SUITES or not text:
            continue
        domain = json.loads(row["source_json"] or "{}").get("subdomain") if SUITES[suite] else "all"
        if not domain:
            continue
        for part in document_texts(suite, text):
            key = hashlib.sha256(part.encode()).hexdigest()
            fold = "a" if int(key[0], 16) < 8 else "b"
            heap = groups[(suite, domain, fold)]
            cap = 1 if SUITES[suite] else 32
            candidate = (-int(key, 16), key, part)
            if candidate in heap:
                continue
            if len(heap) < cap:
                heapq.heappush(heap, candidate)
            elif candidate > heap[0]:
                heapq.heapreplace(heap, candidate)
    folds = {"a": [], "b": []}
    for (suite, domain, fold), heap in sorted(groups.items()):
        if not groups.get((suite, domain, "b" if fold == "a" else "a")):
            continue
        folds[fold].extend({"suite": suite, "domain": domain, "id": key, "text": text}
                           for _, key, text in sorted(heap, reverse=True))
    if any({row["suite"] for row in rows} != SUITES.keys() for rows in folds.values()):
        coverage = {fold: sorted({row["suite"] for row in rows}) for fold, rows in folds.items()}
        raise ValueError(f"Both validation folds must cover nine suites: {coverage}")
    return folds


def stage(path):
    import lance
    from flock.hub import s3

    s3.get_process(read_only=True)
    pool = lance.dataset(PALOMA_URI, version=PALOMA_VERSION)
    subsets = ", ".join("'" + name + "'" for name in SUITES)
    scanner = pool.scanner(columns=["_hf_split", "_hf_config", "source_json", "text"],
                           filter=f"_hf_split = 'validation' AND _hf_config IN ({subsets})",
                           batch_size=256)
    seen = defaultdict(int)

    def rows():
        for batch in scanner.to_batches():
            for row in batch.to_pylist():
                seen[row["_hf_config"]] += 1
                yield row

    try:
        folds = validation_folds(rows())
    finally:
        print(f"Validation source counts: {dict(seen)}", flush=True)
    write(path, {"uri": PALOMA_URI, "version": PALOMA_VERSION, "split": "validation", "folds": folds})
    print(f"DEV {path} " + " ".join(f"{fold}={len(rows)}" for fold, rows in folds.items()), flush=True)


def aggregate(rows, domain_weights=None):
    domains = defaultdict(lambda: [0.0, 0])
    for row in rows:
        totals = domains[row["suite"], row["domain"]]
        totals[0] += row["bits"]
        totals[1] += row["bytes"]
    suites = defaultdict(list)
    for (suite, domain), (bits, nbytes) in domains.items():
        weight = 1 if domain_weights is None else domain_weights[suite, domain]
        suites[suite].append((bits / nbytes, weight))
    scores = {}
    for suite, items in suites.items():
        values, weights = zip(*items, strict=True)
        scores[suite] = fmean(values, weights)
    if scores.keys() != SUITES.keys() or not all(map(math.isfinite, scores.values())):
        raise ValueError("Expected nine finite validation-suite BPBs")
    return scores


def score_snapshot(snapshot, dev_path, fold, *, out=None):
    started = time.monotonic()
    import torch
    from flock.eval.model import ScoringModel
    from flock.eval.tasks.paloma import PALOMA
    from transformers import AutoTokenizer

    from scripts.train_dclm_150m import build_model
    from upwash.config import ModelConfig

    dev = read(dev_path)
    if dev.get("split") != "validation" or dev.get("uri") != PALOMA_URI or dev.get("version") != PALOMA_VERSION:
        raise ValueError("Expected pinned Paloma validation provenance")

    if snapshot.is_dir():
        meta = read(snapshot / "checkpoint.json")
        if meta.get("eval_policy") != DEV_POLICY:
            raise ValueError("Expected a dev checkpoint directory")
        path = snapshot / "weights.pt"
        model_config = meta["model"]
    else:
        path = snapshot
    sha = digest(path)
    if snapshot.is_dir() and sha != meta["sha256"]:
        raise ValueError("Dev snapshot checksum mismatch")
    target = out or (snapshot / f"dev-{fold}.json")
    identity = {"fold": fold, "dev_sha256": digest(dev_path), "checkpoint_sha256": sha}
    if target.is_file():
        report = read(target)
        if any(report.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Existing score provenance differs: {target}")
        return report

    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not snapshot.is_dir():
        meta = saved
        model_config = saved["config"]["model"]
        saved = saved["model"]
    model = build_model(ModelConfig(**model_config))
    model.load_state_dict(saved, strict=True)
    del saved
    model.to(device="cuda", dtype=torch.float32).eval()
    model.set_attn_implementation("sdpa")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    scorer = ScoringModel(model, tokenizer, name=f"upwash:{sha}", digest=sha, batch_tokens=8192)
    docs = dev["folds"][fold]
    texts = [row["text"] for row in docs]
    window = PALOMA.tasks[0].window
    scored = scorer.rolling_loglikelihood(texts, window, scorer.tokenize(texts))
    rows = [{key: row[key] for key in ("suite", "domain", "id")} |
            {"bits": -logprob / math.log(2), "bytes": len(row["text"].encode())}
            for row, logprob in zip(docs, scored.logprob.tolist(), strict=True)]
    scores = aggregate(rows)
    report = {**identity, "step": meta["step"], "tokens": meta["tokens"], "suites": scores,
              "macro_bpb": fmean(scores.values()), "documents": rows}
    target.parent.mkdir(parents=True, exist_ok=True)
    write(target, report)
    elapsed = time.monotonic() - started
    print(f"DEV fold={fold} step={meta['step']} bpb={report['macro_bpb']:.6f} "
          f"seconds={elapsed:.1f} path={target}", flush=True)
    return report


def score_run(run_dir, dev_path, fold, *, final_only=False):
    config = read(run_dir / "config.json")
    if config.get("eval_policy") != DEV_POLICY:
        raise ValueError("Expected a dev run directory")
    queue = run_dir / "dev-eval"
    done = read(queue / "training-done.json")
    steps = (done["step"],) if final_only else scheduled_steps(done["step"], config)
    snapshots = [queue / f"step-{step:09d}" for step in steps]
    devices = list(filter(None, os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")))
    if config.get("model_size") != "750m" or min(len(devices), len(snapshots)) < 2:
        for snapshot in snapshots:
            score_snapshot(snapshot, dev_path, fold)
        return

    def score_on_device(device, checkpoints):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
        for snapshot in checkpoints:
            subprocess.run([sys.executable, "-m", "scripts.paloma_mixture_dev",
                            "checkpoint", str(dev_path), str(snapshot), "--fold", fold],
                           env=env, check=True)

    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        workers = [executor.submit(score_on_device, device, snapshots[i::len(devices)])
                   for i, device in enumerate(devices) if i < len(snapshots)]
        for worker in workers:
            worker.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "run", "checkpoint"))
    parser.add_argument("dev", type=Path)
    parser.add_argument("target", type=Path, nargs="?")
    parser.add_argument("--fold", choices=("a", "b"), default="a")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.dev)
    elif args.action == "run":
        score_run(args.target, args.dev, args.fold, final_only=args.final_only)
    else:
        score_snapshot(args.target, args.dev, args.fold, out=args.out)


if __name__ == "__main__":
    main()
