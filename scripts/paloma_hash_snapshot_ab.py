"""Compare early and late C4 deduplication against the same live inventory view."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import replace
from hashlib import file_digest, sha256
from itertools import islice
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from tokenizers import Tokenizer

from scripts import paloma_hash_snapshot as hashes
from scripts import paloma_mix_5b as mix
from scripts import paloma_mix_sources as sources


def inventory_duplicates(connection, batches):
    fingerprints = list({row.document for batch in batches for row in batch if row.status == "candidate"})
    duplicates = set()
    for start in range(0, len(fingerprints), 500):
        keys = fingerprints[start:start + 500]
        params = ",".join("?" for _ in keys)
        duplicates.update(key for key, in connection.execute(
            f"SELECT hash FROM documents WHERE hash IN ({params})", keys,
        ))
    return duplicates


def write_batches(sink, unit, position, batches, duplicates, digest):
    pending = []
    for batch in batches:
        filtered = []
        for row in batch:
            if row.status == "candidate" and row.document in duplicates:
                row = mix.Encoded("duplicate")
            if row.status == "candidate":
                digest.update(row.document)
                digest.update(row.tokens.tobytes())
            filtered.append(row)
        pending.append((0, unit, position, filtered))
        position += len(batch)
    for start in range(0, len(pending), mix.PARALLEL_COMMIT_BATCHES):
        sink.store_batches("c4", "proxy", pending[start:start + mix.PARALLEL_COMMIT_BATCHES])
    return position


def run(directory, scratch, fragments):
    from flock.hub import s3

    s3.get_process(read_only=True)
    database = directory / "inventory.sqlite"
    snapshot = directory / hashes.CANDIDATE
    encoder = mix.Encoder(Tokenizer.from_file(str(mix.TOKENIZER_FILE)), *mix.holdouts())
    encoders = {"baseline": encoder, "snapshot": replace(encoder, duplicate_hashes=snapshot)}
    totals = {name: Counter() for name in encoders}
    digest = {name: sha256() for name in encoders}
    feed = sources.dolma_mirror("c4-filtered", "host")
    units = sources.units(feed)
    if not 1 <= fragments <= len(units):
        raise ValueError(f"Expected 1 to {len(units)} benchmark fragments")
    selected = [units[i * len(units) // fragments] for i in range(fragments)]
    with ExitStack() as stack:
        connection = stack.enter_context(closing(sqlite3.connect(
            f"{database.as_uri()}?mode=ro", uri=True, timeout=120,
        )))
        if not hashes.matches_inventory(snapshot, database, connection):
            raise ValueError("The benchmark snapshot belongs to a different inventory")
        sinks = {}
        for name in encoders:
            path = scratch / name
            path.mkdir()
            sinks[name] = mix.Inventory(path, {"plan": "C4 hash benchmark"})
            stack.callback(sinks[name].db.close)
        read = 0.0
        scanned = 0
        for part, unit in enumerate(selected):
            pos = 0
            with closing(sources.rows(unit, 0, scratch)) as rows:
                while True:
                    start = perf_counter()
                    block = list(islice(rows, 32 * mix.BATCH_ROWS))
                    read += perf_counter() - start
                    if not block:
                        break
                    batches = [block[i:i + mix.BATCH_ROWS] for i in range(0, len(block), mix.BATCH_ROWS)]
                    order = tuple(encoders) if (part + pos // len(block)) % 2 == 0 else tuple(reversed(encoders))
                    encoded = {}
                    for name in order:
                        start = perf_counter()
                        encoded[name] = [encoders[name]("host", batch) for batch in batches]
                        totals[name]["encode"] += perf_counter() - start
                        totals[name]["lookups"] += sum(row.status == "candidate"
                                                        for batch in encoded[name] for row in batch)
                    duplicates = {}
                    connection.execute("BEGIN")
                    try:
                        for name in order:
                            start = perf_counter()
                            duplicates[name] = inventory_duplicates(connection, encoded[name])
                            totals[name]["lookup"] += perf_counter() - start
                    finally:
                        connection.rollback()
                    for name in order:
                        start = perf_counter()
                        end = write_batches(sinks[name], part, pos, encoded[name], duplicates[name], digest[name])
                        totals[name]["commit"] += perf_counter() - start
                        if sinks[name].progress("c4", "proxy", 0, part) != (end, "open"):
                            raise RuntimeError(f"Incorrect raw cursor for {name}: {part}/{end}")
                    pos += len(block)
            scanned += pos
            print(f"C4_HASH_FRAGMENT fragment={unit['fragment']} rows={pos} scanned={scanned}", flush=True)
        if digest["baseline"].digest() != digest["snapshot"].digest():
            raise RuntimeError("A/B kept different ordered C4 documents or token IDs")
        packed = {}
        for name, timing in totals.items():
            count = sinks[name].count("c4", "proxy")
            with (sinks[name].directory / "c4.proxy.u32").open("rb") as stream:
                packed[name] = file_digest(stream, "sha256").hexdigest()
            seconds = read + timing["encode"] + timing["lookup"] + timing["commit"]
            print(f"C4_HASH_AB {name} rows={scanned} tokens={count} lookups={timing['lookups']} "
                  f"read={read:.3f}s encode={timing['encode']:.3f}s lookup={timing['lookup']:.3f}s "
                  f"commit={timing['commit']:.3f}s total={seconds:.3f}s "
                  f"rows_per_s={scanned/seconds:.1f} tokens_per_s={count/seconds:.1f}", flush=True)
        if packed["baseline"] != packed["snapshot"]:
            raise RuntimeError("A/B wrote different C4 token spools")
        print(f"C4_HASH_MATCH documents={digest['baseline'].hexdigest()} tokens={packed['baseline']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--fragments", type=int, default=4)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.inventory, prefix=".hash-ab.") as temporary:
        run(args.inventory.resolve(), Path(temporary), args.fragments)
