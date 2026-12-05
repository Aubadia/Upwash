"""Prepare reproducible, capacity-constrained mixtures from filled-30b spools."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.flock_checkpoints import read, write

ROOT = Path("/work/asciibase64/upwash/paloma-mixture-20261130")
CORPUS = Path("/work/asciibase64/upwash/datasets/paloma-mix-30b-v1/filled-30b/manifest.json")
BATCH = 131072
GROUPS = {
    "general_web": ("c4", "mc4-en", "falcon-refinedweb", "redpajama"),
    "matched_web": ("c4-100-domains",),
    "dolma": ("dolma",),
    "s2orc": ("m2d2-s2orc",),
    "edited": ("m2d2-wikipedia", "wikitext-103", "ptb"),
    "reddit": ("dolma-100-subreddits",),
    "code": ("dolma-100-programming-languages",),
    "social": ("twitteraae", "manosphere", "gab", "4chan"),
}
PREFIX_BUDGETS = (150_000_000, 300_000_000, 600_000_000, 1_000_000_000, 1_500_000_000,
                  2_000_000_000, 4_000_000_000)


def full_batches(tokens):
    return tokens // BATCH * BATCH


def source_caps(corpus):
    return {
        slot: {mode: int(corpus["source_totals"][slot][key])
               for mode, key in (("native", "original_tokens"), ("proxy", "substitute_tokens"))}
        for slots in GROUPS.values() for slot in slots
    }


def capacities(corpus):
    caps = source_caps(corpus)
    return np.asarray([sum(sum(caps[slot].values()) for slot in slots) for slots in GROUPS.values()])


def apportion(total, weights):
    weights = [Fraction(str(value)) for value in weights]
    mass = sum(weights)
    if total < 0 or mass <= 0 or any(value < 0 for value in weights):
        raise ValueError("Allocation requires a nonnegative total and positive weight mass")
    exact = [total * value / mass for value in weights]
    allocation = [int(value) for value in exact]
    order = sorted(range(len(weights)), key=lambda i: exact[i] - allocation[i], reverse=True)
    for i in order[:total - sum(allocation)]:
        allocation[i] += 1
    return allocation


def allocations(corpus, weights, total):
    caps = source_caps(corpus)
    if len(weights) != len(GROUPS) or total < BATCH or total % BATCH:
        raise ValueError("Expected eight group weights and a complete global-batch budget")
    quotas = {}
    for group, group_tokens in zip(GROUPS.values(), apportion(total, weights), strict=True):
        keys = [(slot, mode) for slot in group for mode in caps[slot] if caps[slot][mode]]
        group_caps = [caps[slot][mode] for slot, mode in keys]
        if group_tokens > sum(group_caps):
            raise ValueError(f"Allocation exceeds published group capacity: {group}")
        quotas.update(zip(keys, apportion(group_tokens, group_caps), strict=True))
    return quotas


def ordered_chunks(files, quotas, prefix_steps, by_prefix, digest):
    active = {key: 0 for key, quota in quotas.items() if quota}
    used = 0
    for boundary in (*prefix_steps, sum(quotas.values())):
        while used < boundary:
            key = min((key for key in active if active[key] < quotas[key]),
                      key=lambda key: active[key] / quotas[key])
            stop = min(active[key] + 65536, quotas[key], active[key] + boundary - used)
            chunk = files[key][active[key]:stop]
            active[key] = stop
            used += len(chunk)
            digest.update(chunk.tobytes())
            yield chunk
        by_prefix[str(boundary)] = {
            name: sum(count for (slot, _), count in active.items() if slot in slots)
            for name, slots in GROUPS.items()
        }


def published_mixture(out, identity):
    manifest = read(out / "manifest.json")
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError(f"Existing mixture differs: {out}")
    return manifest


def build_mixture(recipe, out, *, source=CORPUS):
    from scripts.paloma_mix_5b import verify_lance, windows_and_tail
    from upwash.core.lance_windows import write_windows

    corpus_bytes = source.read_bytes()
    corpus = json.loads(corpus_bytes)
    total = full_batches(int(recipe["tokens"]))
    quotas = allocations(corpus, recipe["weights"], total)
    exact = {slot: {mode: quotas.get((slot, mode), 0) for mode in ("native", "proxy")}
             for slot in source_caps(corpus)}
    identity = {"corpus_manifest_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
                "source_quotas": exact, "target_tokens": total,
                "mixture_id": recipe["id"], "weights": recipe["weights"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return published_mixture(out, identity)
    inventory = (source.parent / corpus["source_catalog"]["directory"]).resolve()
    files = {}
    for (slot, mode), quota in quotas.items():
        if quota:
            path = inventory / f"{slot}.{mode}.u32"
            if path.stat().st_size < 4 * source_caps(corpus)[slot][mode]:
                raise ValueError(f"Published spool capacity is unavailable: {path}")
            files[slot, mode] = np.memmap(path, dtype="<u4", shape=(quota,), mode="r")
    prefix_steps = tuple(full_batches(tokens) for tokens in PREFIX_BUDGETS if full_batches(tokens) < total)
    stream_digest = hashlib.sha256()
    by_prefix = {}
    tail = []
    seq_len = corpus["seq_len"]
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temporary:
        staging = Path(temporary) / "mixture"
        staging.mkdir()
        stream = ordered_chunks(files, quotas, prefix_steps, by_prefix, stream_digest)
        windows = windows_and_tail(stream, seq_len, tail, prefix=corpus["tokenizer"]["bos"])
        write_windows(staging / "windows.lance", windows, seq_len=seq_len, max_rows_per_file=16384)
        np.save(staging / "tail.npy", tail[0], allow_pickle=False)
        verify_lance(staging, total, stream_digest.hexdigest(), seq_len)
        manifest = {
            **identity, "dataset": "filled-30b", "mixture_group_order": list(GROUPS),
            "prefix_group_tokens": by_prefix, "tokenizer": corpus["tokenizer"],
            "paloma": corpus["paloma"], "seq_len": seq_len,
            "window_count": total // seq_len, "tail_tokens": total % seq_len,
            "tokens_sha256": stream_digest.hexdigest(),
        }
        write(staging / "manifest.json", manifest)
        try:
            staging.rename(out)
        except OSError:
            if not out.is_dir():
                raise
            return published_mixture(out, identity)
    return manifest


def swarm(corpus, *, seed=42):
    rng = np.random.default_rng(seed)
    caps = capacities(corpus)
    prior = caps / caps.sum()
    materialization = 1_500_000_000
    variants = [{"id": "p00", "weights": prior.tolist(), "held_out": False}]
    for i in range(1, 32):
        while True:
            weights = rng.dirichlet((30 if i % 2 else 8) * prior)
            if np.all(weights * materialization <= caps):
                break
        variants.append({"id": f"p{i:02d}", "weights": weights.tolist(), "held_out": i >= 28})
    return [dict(entry, tokens=materialization) for entry in variants]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("swarm", "pack"))
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "swarm":
        write(args.path, swarm(read(CORPUS)))
    else:
        if args.out is None:
            parser.error("pack requires a recipe JSON and output directory")
        manifest = build_mixture(read(args.path), args.out)
        print(f"PACKED {args.out} tokens={manifest['target_tokens']} sha256={manifest['tokens_sha256']}", flush=True)


if __name__ == "__main__":
    main()
