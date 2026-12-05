"""Build the local filled and native-only Paloma-shaped training datasets."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
import fcntl
import hashlib
from http.client import IncompleteRead
from itertools import islice
import json
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path
from queue import Empty
import shutil
import signal
import sqlite3
import subprocess
import tarfile
import time
import traceback
from urllib.error import URLError
from urllib.parse import urlsplit
import zipfile

import numpy as np

from scripts import paloma_hash_snapshot as hash_snapshot
from scripts import paloma_mix_sources as sources

WEIGHTS = dict(zip((
    "c4", "mc4-en", "wikitext-103", "ptb", "redpajama", "falcon-refinedweb", "dolma",
    "m2d2-s2orc", "m2d2-wikipedia", "c4-100-domains", "dolma-100-subreddits",
    "dolma-100-programming-languages", "twitteraae", "manosphere", "gab", "4chan",
), (162, 162, 43, 16, 113, 162, 485, 2698, 791, 1585, 1565, 1617, 117, 162, 162, 162), strict=True))
ORDER = tuple(WEIGHTS)[7:12] + tuple(WEIGHTS)[12:] + tuple(WEIGHTS)[:7]
BUDGET = 5_000_000_000
MAX_BUDGET = 30_000_000_000
SEQ_LEN = 4096
BOS, EOS = 128000, 128001
TOKENIZER_REPO = "meta-llama/Llama-3.2-1B"
TOKENIZER_REV = "4e20de362430cd3b72f300e6b0f18e50e7166e08"
TOKENIZER_FILE = Path("/work/asciibase64/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/"
                      f"snapshots/{TOKENIZER_REV}/tokenizer.json")
PALOMA = "s3://flock-datasets/paloma"
DTYPE = np.dtype("<u4")
BATCH_ROWS = 1024
PARALLEL_COMMIT_BATCHES = 8
RETRYABLE_READ_ERRORS = (TimeoutError, ConnectionError, URLError, IncompleteRead, EOFError, tarfile.ReadError)


def allocate(total, weights):
    """Largest remainder with exact arithmetic and stable mapping order."""
    whole = sum(weights.values())
    if not whole:
        if total:
            raise ValueError("Positive budget requires at least one source")
        return {}
    shares = {key: divmod(total * weight, whole) for key, weight in weights.items()}
    result = {key: pair[0] for key, pair in shares.items()}
    for key in sorted(shares, key=lambda key: -shares[key][1])[:total - sum(result.values())]:
        result[key] += 1
    return result


def maximum_allocation(limit, weights, capacities):
    """Find the largest feasible largest-remainder allocation."""
    if not weights:
        return {}
    whole = sum(weights.values())
    known = {slot: cap for slot, cap in capacities.items() if cap is not None}
    # A source's floor quota must fit. Rounding can make the resulting
    # upper bound infeasible, so check all candidates in descending order.
    ceilings = [((cap + 1) * whole - 1) // weights[slot] for slot, cap in known.items()]
    upper = min([limit, *ceilings])
    for total in range(upper, -1, -1):
        quotas = allocate(total, weights)
        if all(quotas[slot] <= cap for slot, cap in known.items()):
            return quotas
    raise RuntimeError("No feasible token allocation")


def native_targets(limit, weights, capacities):
    """A None capacity means the source can still contribute more tokens."""
    active = {key: weight for key, weight in weights.items() if capacities[key] != 0}
    whole = sum(active.values())
    ceilings = [capacities[key] * whole // weight for key, weight in active.items()
                if capacities[key] is not None]
    return allocate(min([limit, *ceilings]), active) if active else {}


def windows_and_tail(chunks, seq_len, tail, prefix=BOS):
    buffer = np.asarray([prefix], dtype=DTYPE)
    for chunk in chunks:
        buffer = np.concatenate((buffer, chunk))
        used = 0
        while used + seq_len < len(buffer):
            yield buffer[used:used + seq_len + 1]
            used += seq_len
        buffer = buffer[used:]
    tail.append(buffer)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def text_hash(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=hash_snapshot.HASH_BYTES).digest()


@dataclass(frozen=True)
class Encoded:
    status: str
    document: bytes | None = None
    domain: str = ""
    tokens: object = None


@dataclass
class Encoder:
    tokenizer: object
    index: object
    heldout_docs: set
    domains: dict
    duplicate_hashes: Path | None = None

    def __call__(self, selector, batch):
        output, clean = [], []
        snapshot = (hash_snapshot.open_snapshot(self.duplicate_hashes)
                    if self.duplicate_hashes is not None else None)
        for i, row in enumerate(batch):
            item = sources.candidate(row, selector, self.domains)
            if item is None:
                output.append(Encoded("filtered"))
            else:
                text, domain = item
                fingerprint = text_hash(text)
                if fingerprint in self.heldout_docs or self.index.is_contaminated(text):
                    output.append(Encoded("contaminated"))
                elif snapshot is not None and fingerprint in snapshot:
                    output.append(Encoded("duplicate"))
                else:
                    output.append(Encoded("candidate", fingerprint, domain))
                    clean.append((i, text))
        if clean:
            encodings = self.tokenizer.encode_batch([text for _, text in clean], add_special_tokens=False)
            for (i, _), tokens in zip(clean, encodings, strict=True):
                item = output[i]
                output[i] = Encoded(item.status, item.document, item.domain,
                                    np.asarray([BOS, *tokens.ids, EOS], dtype=DTYPE))
        return output


def holdouts(table=None):
    from upwash.prep.decontam import ContaminationIndex

    docs = set()
    seen = set()
    domain_sets = {key: set() for key in ("host", "subreddit", "language")}
    if table is None:
        table = sources.dataset(PALOMA)

    def texts():
        for batch in table.to_batches(columns=["_hf_split", "_hf_config", "source_json", "text"],
                                      batch_size=1024):
            for row in batch.to_pylist():
                if row["_hf_split"] not in ("validation", "test") or not row["text"]:
                    continue
                name = row["_hf_config"]
                label = json.loads(row["source_json"]).get("subdomain")
                seen.add((name, row["_hf_split"]))
                if isinstance(label, str):
                    if "100_domains" in name:
                        host = label.split("_", 1)[-1].lower()
                        if "." in host:
                            domain_sets["host"].add(host)
                    elif "100_subreddits" in name:
                        domain_sets["subreddit"].add(label.split("_", 1)[-1].lower().removeprefix("r/"))
                    elif "100_program" in name:
                        domain_sets["language"].add(sources.normalized(label.split("_", 1)[-1]))
                docs.add(text_hash(row["text"]))
                yield row["text"]

    index = ContaminationIndex.from_texts(texts())
    if (any(sum(row_split == split for _, row_split in seen) != 16 for split in ("validation", "test"))
            or not all(domain_sets.values())):
        raise RuntimeError(f"Incomplete Paloma v1 split or domain catalog: {sorted(seen)}")
    print(f"INDEX paloma_docs={len(docs)} paragraphs={len(index)} "
          f"domains={ {key: len(value) for key, value in domain_sets.items()} }", flush=True)
    return index, docs, domain_sets


class Inventory:
    """Disjoint document ownership and recoverable, append-only token spools."""

    def __init__(self, directory, identity=None, *, allow_source_extension=True):
        self.directory = directory
        database = directory / "inventory.sqlite"
        if identity is None:
            self.db = sqlite3.connect(f"{database.as_uri()}?mode=rw", uri=True, timeout=120)
            return
        self.db = sqlite3.connect(database, timeout=120)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS identity(value TEXT);
            CREATE TABLE IF NOT EXISTS spool(slot TEXT, mode TEXT, count INTEGER,
                PRIMARY KEY(slot, mode));
            CREATE TABLE IF NOT EXISTS progress(slot TEXT, mode TEXT, feed INTEGER, unit INTEGER,
                pos INTEGER, status TEXT, error TEXT, PRIMARY KEY(slot, mode, feed, unit));
            CREATE TABLE IF NOT EXISTS documents(
                hash BLOB UNIQUE, slot TEXT, mode TEXT, end INTEGER, length INTEGER, feed INTEGER,
                domain TEXT, PRIMARY KEY(slot, mode, end));
            CREATE TABLE IF NOT EXISTS stats(slot TEXT, mode TEXT, feed INTEGER, status TEXT,
                count INTEGER, PRIMARY KEY(slot, mode, feed, status));
        """)
        current = self.db.execute("SELECT value FROM identity").fetchone()
        value = json.dumps(identity, sort_keys=True)
        if current and current[0] != value:
            with self.db:
                if (not allow_source_extension
                        or not self.can_extend_sources(json.loads(current[0]), json.loads(value))):
                    raise ValueError("The staging inventory belongs to a different build definition")
                self.db.execute("UPDATE identity SET value=?", (value,))
        if not current:
            with self.db:
                self.db.execute("INSERT INTO identity VALUES (?)", (value,))
        for file in directory.glob("*.u32"):
            slot, mode = file.stem.rsplit(".", 1)
            size = self.count(slot, mode) * DTYPE.itemsize
            if file.stat().st_size < size:
                raise RuntimeError(f"Committed token spool is truncated: {file}")
            if file.stat().st_size > size:
                with file.open("r+b") as stream:
                    stream.truncate(size)

    def can_extend_sources(self, previous, updated):
        old_plan = previous.pop("plan")
        new_plan = updated.pop("plan")
        if previous != updated or not isinstance(old_plan, dict) or not isinstance(new_plan, dict):
            return False
        if old_plan.keys() != new_plan.keys():
            return False
        for slot, (native, proxies) in old_plan.items():
            new_native, new_proxies = new_plan[slot]
            if native == new_native and proxies == new_proxies:
                continue
            if proxies != new_proxies or new_native[:len(native)] != native:
                return False
            if self.db.execute("SELECT 1 FROM progress WHERE slot=? LIMIT 1", (slot,)).fetchone():
                return False
        return True

    def count(self, slot, mode):
        row = self.db.execute("SELECT count FROM spool WHERE slot=? AND mode=?", (slot, mode)).fetchone()
        return row[0] if row else 0

    def progress(self, slot, mode, feed, unit):
        row = self.db.execute("SELECT pos,status FROM progress WHERE slot=? AND mode=? AND feed=? AND unit=?",
                              (slot, mode, feed, unit)).fetchone()
        return row or (0, "open")

    def capacity(self, slot, mode, feeds):
        if all(self.progress(slot, mode, feed, -1)[1] in {"done", "unavailable"}
               for feed in range(len(feeds))):
            return self.count(slot, mode)
        return None

    def mark(self, slot, mode, feed, unit, pos, status, error=""):
        self.db.execute("INSERT OR REPLACE INTO progress VALUES (?,?,?,?,?,?,?)",
                        (slot, mode, feed, unit, pos, status, error))

    def store(self, slot, mode, feed, unit, pos, encoded):
        return self.store_batches(slot, mode, [(feed, unit, pos, encoded)])

    def store_batches(self, slot, mode, batches, *, target=None):
        start = count = self.count(slot, mode)
        by_feed = {}
        with self.db, (self.directory / f"{slot}.{mode}.u32").open("ab") as stream:
            if stream.tell() != start * DTYPE.itemsize:
                raise RuntimeError("Uncommitted token spool data must be recovered first")
            for feed, unit, pos, encoded in batches:
                stats = by_feed.setdefault(feed, Counter())
                for row in encoded:
                    if row.status != "candidate":
                        stats[row.status] += 1
                        continue
                    size = len(row.tokens)
                    inserted = self.db.execute("INSERT OR IGNORE INTO documents VALUES (?,?,?,?,?,?,?)",
                        (row.document, slot, mode, count + size, size, feed, row.domain)).rowcount
                    if inserted:
                        stream.write(row.tokens.tobytes())
                        count += size
                        stats["kept"] += 1
                    else:
                        stats["duplicate"] += 1
                self.mark(slot, mode, feed, unit, pos + len(encoded), "open")
                if target is not None and count >= target:
                    break
            if count != start:
                stream.flush()
                os.fsync(stream.fileno())
                self.db.execute("INSERT OR REPLACE INTO spool VALUES (?,?,?)", (slot, mode, count))
            for feed, stats in by_feed.items():
                self.db.executemany("""
                    INSERT INTO stats VALUES (?,?,?,?,?)
                    ON CONFLICT(slot,mode,feed,status) DO UPDATE SET count=count+excluded.count
                """, ((slot, mode, feed, status, n) for status, n in stats.items()))
        return count

    def issues(self):
        return [
            dict(slot=s, mode=m, feed=f, unit=u, status=state, detail=detail)
            for s, m, f, u, state, detail in self.db.execute(
                "SELECT slot,mode,feed,unit,status,error FROM progress WHERE error != '' ORDER BY slot,mode,feed,unit")
        ]

    def blocks(self, reader, slot, mode, limit, by_feed, domains):
        if limit == 0:
            return
        stream = np.memmap(self.directory / f"{slot}.{mode}.u32", dtype=DTYPE, mode="r")
        starts = ends = 0
        for end, length, feed, domain in reader.execute(
            "SELECT end,length,feed,domain FROM documents WHERE slot=? AND mode=? ORDER BY end", (slot, mode)
        ):
            ends = min(end, limit)
            used = ends - (end - length)
            by_feed[mode, feed] += used
            if domain:
                domains[domain] += used
            if ends - starts >= 65536 or ends == limit:
                yield stream[starts:ends]
                starts = ends
            if ends == limit:
                break
        if ends != limit:
            raise ValueError(f"Insufficient tokens in spool for {slot}/{mode}")


def feed_items(feed, catalog_file):
    if catalog_file.exists():
        data = json.loads(catalog_file.read_text())
        if data["source"] != feed:
            raise ValueError("Pinned feed disagrees with requested source")
        return data["units"]
    items = sources.units(feed)
    write_json(catalog_file, {"source": feed, "units": items})
    return items


def streamable_shard(unit):
    if "uri" in unit:
        return True
    return unit.get("fmt") in {"m2d2", "json"} and urlsplit(unit["path"]).path.endswith(".gz")


def prepare_shard(unit, pos, encoder, scratch, output, batch_rows):
    """Read and encode one streamed shard in a separate process."""
    read_unit = unit
    try:
        if unit.get("uri", "").startswith("s3://"):
            from flock.hub import s3

            s3.get_process(read_only=True)
        for attempt in range(3):
            try:
                with closing(sources.rows(read_unit, pos, scratch)) as rows:
                    while batch := list(islice(rows, batch_rows)):
                        output.put(("batch", encoder(unit.get("selector", ""), batch)))
                        pos += len(batch)
                break
            except RETRYABLE_READ_ERRORS as error:
                if attempt == 2:
                    raise
                output.put(("retry", type(error).__name__))
                if (attempt == 1 and unit.get("fmt") == "m2d2"
                        and urlsplit(unit["path"]).scheme in {"https", "http"}):
                    read_unit = {**unit, "range_archive": True}
                time.sleep(2 ** attempt)
    except sources.Unavailable as error:
        output.put(("unavailable", str(error)))
    except Exception:
        output.put(("error", traceback.format_exc()))
    else:
        output.put(("done", None))


def stop_processes(processes):
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()


def stop_shards(readers):
    stop_processes([process for process, _ in readers])
    for _, output in readers:
        output.close()


def collect_parallel_feed(inventory, slot, mode, feed, items, target, encoder, scratch, workers):
    """Retain one writer and commit at increasing raw-row offsets within each shard group."""
    context = multiprocessing.get_context("spawn")
    count = inventory.count(slot, mode)
    last_report = time.monotonic()
    pending = []

    def commit(unit, pos):
        nonlocal count, last_report
        if pending:
            count = inventory.store_batches(slot, mode, pending, target=target)
            pending.clear()
        if time.monotonic() - last_report >= 60:
            print(f"PROGRESS {slot}/{mode}/{feed}/{unit} rows={pos} tokens={count}/{target}",
                  flush=True)
            last_report = time.monotonic()
        if count >= target:
            print(f"POOL {slot}/{mode} tokens={count} target={target}", flush=True)
            return True
        return False
    for start in range(0, len(items), workers):
        waiting = {}
        readers = []
        try:
            for unit in range(start, min(start + workers, len(items))):
                pos, status = inventory.progress(slot, mode, feed, unit)
                if status in ("done", "unavailable"):
                    continue
                output = context.Queue(maxsize=2)
                process = context.Process(
                    target=prepare_shard, args=(items[unit], pos, encoder, scratch, output, BATCH_ROWS),
                )
                process.start()
                readers.append((process, output))
                waiting[unit] = (pos, process, output)
            if waiting:
                print(f"PARALLEL {slot}/{mode}/{feed} shard_cursors="
                      f"{ {unit: item[0] for unit, item in waiting.items()} }", flush=True)
            while waiting:
                unit = min(waiting, key=lambda key: (waiting[key][0], key))
                pos, process, output = waiting[unit]
                try:
                    status, data = output.get(timeout=1)
                except Empty:
                    if commit(unit, pos):
                        return False
                    if process.exitcode is not None:
                        raise RuntimeError(f"Shard worker {slot}/{mode}/{feed}/{unit} exited: {process.exitcode}")
                    continue
                if status == "batch":
                    pending.append((feed, unit, pos, data))
                    pos += len(data)
                    waiting[unit] = (pos, process, output)
                    if len(pending) == PARALLEL_COMMIT_BATCHES and commit(unit, pos):
                        return False
                    continue
                if commit(unit, pos):
                    return False
                if status == "retry":
                    print(f"RETRY {slot}/{mode}/{feed}/{unit} offset={pos} error={data}", flush=True)
                elif status == "error":
                    raise RuntimeError(f"Shard worker {slot}/{mode}/{feed}/{unit} failed:\n{data}")
                else:
                    with inventory.db:
                        inventory.mark(slot, mode, feed, unit, pos, status, data or "")
                    del waiting[unit]
        finally:
            stop_shards(readers)
    return True


def init_archive_encoder(encoder):
    global archive_encoder
    archive_encoder = encoder


def encode_archive_chunk(chunk, selector, batch_rows):
    pos, data, skip = chunk
    rows = sources.chunk_rows(data, skip) if isinstance(data, Path) else iter(data)
    result = []
    while batch := list(islice(rows, batch_rows)):
        result.append((pos, archive_encoder(selector, batch)))
        pos += len(batch)
    return result


def collect_indexed_archive(inventory, slot, mode, feed, index, unit, pos, target, encoder, scratch, workers):
    count = inventory.count(slot, mode)
    selector = unit.get("selector", "")
    print(f"INDEXED_ARCHIVE {slot}/{mode}/{feed}/{index} resume_row={pos} workers={workers}", flush=True)
    started = last_report = time.monotonic()
    context = multiprocessing.get_context("spawn")
    with (closing(sources.indexed_archive_chunks(unit, pos, scratch)) as chunks,
          ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=init_archive_encoder,
                              initargs=(encoder,)) as encoders,
          ThreadPoolExecutor(max_workers=1) as producer):
        prepared = deque()
        incoming = producer.submit(next, chunks, None)
        while incoming is not None or prepared:
            if incoming is not None and len(prepared) < workers and (incoming.done() or not prepared):
                chunk = incoming.result()
                if chunk is None:
                    incoming = None
                else:
                    prepared.append(encoders.submit(encode_archive_chunk, chunk, selector, BATCH_ROWS))
                    incoming = producer.submit(next, chunks, None)
                continue
            batch_group = prepared.popleft().result()
            if not batch_group:
                continue
            count = inventory.store_batches(slot, mode,
                                            ((feed, index, row, batch) for row, batch in batch_group),
                                            target=target)
            now = time.monotonic()
            if now - last_report >= 60 or last_report == started:
                row, _ = inventory.progress(slot, mode, feed, index)
                print(f"PROGRESS {slot}/{mode}/{feed}/{index} rows={row} tokens={count}/{target}",
                      flush=True)
                last_report = now
            if count >= target:
                if incoming is not None:
                    incoming.cancel()
                for future in prepared:
                    future.cancel()
                print(f"POOL {slot}/{mode} tokens={count} target={target}", flush=True)
                break
    return count


def collect(inventory, plan, slot, mode, target, executor, encoder, scratch, *, source_workers=1):
    count = inventory.count(slot, mode)
    if count >= target:
        return False
    feeds = plan[slot][0 if mode == "native" else 1]
    last_report = time.monotonic()
    for feed_id, feed in enumerate(feeds):
        if inventory.progress(slot, mode, feed_id, -1)[1] in ("done", "unavailable"):
            continue
        try:
            catalog = inventory.directory / f"{slot}.{mode}.{feed_id}.json"
            items = feed_items(feed, catalog)
        except sources.Unavailable as error:
            with inventory.db:
                inventory.mark(slot, mode, feed_id, -1, 0, "unavailable", str(error))
            print(f"UNAVAILABLE {slot}/{mode}/{feed_id} {error}", flush=True)
            continue
        feed_encoder = encoder
        snapshot = inventory.directory / hash_snapshot.ACTIVE
        if (slot == "c4-100-domains" and mode == "proxy" and feed.get("selector") == "host"
                and isinstance(encoder, Encoder) and snapshot.is_file()):
            if hash_snapshot.matches_inventory(snapshot, inventory.directory / "inventory.sqlite", inventory.db):
                feed_encoder = replace(encoder, duplicate_hashes=snapshot)
                print(f"HASH_SNAPSHOT {slot}/{mode}/{feed_id} file={snapshot}", flush=True)
            else:
                print(f"HASH_SNAPSHOT_IGNORED {slot}/{mode}/{feed_id} file={snapshot}", flush=True)
        if source_workers > 1 and len(items) > 1 and all(map(streamable_shard, items)):
            workers = min(4, source_workers) if "uri" in items[0] else source_workers
            if not collect_parallel_feed(inventory, slot, mode, feed_id, items,
                                         target, feed_encoder, scratch, workers):
                return False
            count = inventory.count(slot, mode)
            with inventory.db:
                inventory.mark(slot, mode, feed_id, -1, 0, "done")
            continue
        for index, unit in enumerate(items):
            pos, status = inventory.progress(slot, mode, feed_id, index)
            if status in ("done", "unavailable"):
                continue
            try:
                for attempt in range(3):
                    try:
                        if source_workers > 1 and sources.indexable_archive(unit):
                            count = collect_indexed_archive(inventory, slot, mode, feed_id, index, unit,
                                                            pos, target, feed_encoder, scratch,
                                                            min(4, source_workers))
                            pos, _ = inventory.progress(slot, mode, feed_id, index)
                            if count >= target:
                                return False
                            break
                        stream = sources.rows(unit, pos, scratch)
                        with closing(stream):
                            while True:
                                # At most four batches in flight. Apply all prepared batches
                                # in source order, irrespective of worker completion order.
                                batches = [batch for _ in range(4) if (batch := list(islice(stream, BATCH_ROWS)))]
                                if not batches:
                                    break
                                results = executor.map(feed_encoder, [unit.get("selector", "")] * len(batches), batches)
                                for encoded in results:
                                    count = inventory.store(slot, mode, feed_id, index, pos, encoded)
                                    pos += len(encoded)
                                    if time.monotonic() - last_report >= 60:
                                        print(f"PROGRESS {slot}/{mode}/{feed_id}/{index} rows={pos} "
                                              f"tokens={count}/{target}", flush=True)
                                        last_report = time.monotonic()
                                    if count >= target:
                                        print(f"POOL {slot}/{mode} tokens={count} target={target}", flush=True)
                                        return False
                        break
                    except RETRYABLE_READ_ERRORS as error:
                        if attempt == 2:
                            raise
                        pos, _ = inventory.progress(slot, mode, feed_id, index)
                        print(f"RETRY {slot}/{mode}/{feed_id}/{index} offset={pos} "
                              f"attempt={attempt + 2} error={type(error).__name__}", flush=True)
                        time.sleep(2 ** attempt)
            except sources.Unavailable as error:
                with inventory.db:
                    inventory.mark(slot, mode, feed_id, index, pos, "unavailable", str(error))
                if len(items) > 1:
                    # A per-file gate can apply to the entire publication.
                    # Check another shard before classifying the feed.
                    failures = inventory.db.execute(
                        "SELECT count(*) FROM progress WHERE slot=? AND mode=? AND feed=? AND status='unavailable'",
                        (slot, mode, feed_id)).fetchone()[0]
                    if failures >= 3:
                        with inventory.db:
                            inventory.mark(slot, mode, feed_id, -1, 0, "unavailable", str(error))
                        break
                continue
            except (sources.UnsupportedSource, json.JSONDecodeError, UnicodeError,
                    tarfile.TarError, zipfile.BadZipFile) as error:
                raise RuntimeError(f"Unreadable source at {slot}/{mode}/{feed_id}/{index}: {error}") from error
            with inventory.db:
                inventory.mark(slot, mode, feed_id, index, pos, "done")
        if inventory.progress(slot, mode, feed_id, -1)[1] != "unavailable":
            with inventory.db:
                inventory.mark(slot, mode, feed_id, -1, 0, "done")
    print(f"EXHAUSTED {slot}/{mode} tokens={count} target={target}", flush=True)
    return True


def collect_source(directory, plan, slot, mode, target, encoder, scratch, source_workers):
    feeds = plan[slot][0 if mode == "native" else 1]
    if any(feed["kind"] == "lance" for feed in feeds):
        from flock.hub import s3

        s3.get_process(read_only=True)
    inventory = Inventory(directory)
    with closing(inventory.db), ThreadPoolExecutor(max_workers=4) as executor:
        collect(inventory, plan, slot, mode, target, executor, encoder, scratch,
                source_workers=source_workers)


def collect_sources(inventory, plan, mode, targets, encoder, scratch, parallel, source_workers):
    """Run disjoint source spools while SQLite serializes global document claims."""
    context = multiprocessing.get_context("spawn")
    pending = iter(targets.items())
    active = {}
    shard_workers = max(1, source_workers // parallel)
    try:
        while True:
            while len(active) < parallel and (item := next(pending, None)) is not None:
                slot, target = item
                worker = context.Process(target=collect_source, args=(
                    inventory.directory, plan, slot, mode, target, encoder, scratch, shard_workers,
                ))
                worker.start()
                active[worker.sentinel] = (slot, worker)
            if not active:
                return
            for ended in wait(active):
                slot, worker = active.pop(ended)
                worker.join()
                code = worker.exitcode
                worker.close()
                if code:
                    raise RuntimeError(f"Source worker {slot}/{mode} exited: {code}")
    finally:
        stop_processes([worker for _, worker in active.values()])

def pack_stream(inventory, reader, budgets, mixes, report, hashed):
    import itertools

    used = dict.fromkeys(budgets, 0)
    streams = {}
    originals = dict(reader.execute("SELECT slot,count FROM spool WHERE mode='native'"))
    for slot, desired in budgets.items():
        native = min(originals.get(slot, 0), desired)
        replace = desired - native
        if replace and not mixes:
            raise ValueError(f"Original-only pool is short for {slot}")
        by_feed, domains = Counter(), Counter()
        report[slot] = dict(tokens=desired, original_tokens=native, substitute_tokens=replace,
                            by_feed=by_feed, domains=domains)
        streams[slot] = itertools.chain(inventory.blocks(reader, slot, "native", native, by_feed, domains),
                                       inventory.blocks(reader, slot, "proxy", replace, by_feed, domains))
    while active := [slot for slot, n in budgets.items() if used[slot] < n]:
        slot = min(active, key=lambda slot: used[slot] / budgets[slot])
        data = next(streams[slot])
        used[slot] += len(data)
        hashed.update(data.tobytes())
        yield data


def verify_lance(directory, total, expected, seq_len):
    import lance

    from upwash.core.lance_windows import LanceWindowDataset

    full, remainder = divmod(total, seq_len)
    actual = hashlib.sha256()
    last = BOS
    if full:
        path = str(directory / "windows.lance")
        table = lance.dataset(path, version=1)
        windows = LanceWindowDataset(path, version=1)
        if len(windows) != full or windows.seq_len != seq_len:
            raise ValueError("Lance window count or width mismatch")
        rows = 0
        for batch in table.to_batches(columns=["tokens"], batch_size=1024):
            data = batch.column(0).flatten().to_numpy(zero_copy_only=False).reshape(-1, seq_len + 1)
            if data[0, 0] != last or not np.array_equal(data[1:, 0], data[:-1, -1]):
                raise ValueError("Lance window continuity mismatch")
            actual.update(data[:, 1:].astype(DTYPE, copy=False).tobytes())
            last = data[-1, -1]
            rows += len(data)
        if rows != full or windows[0][0].numel() != seq_len or windows[-1][1].numel() != seq_len:
            raise ValueError("Lance loader read-back mismatch")
    tail = np.load(directory / "tail.npy", allow_pickle=False)
    if tail.shape != (remainder + 1,) or tail.dtype != DTYPE or tail[0] != last:
        raise ValueError("Incorrect tail size, dtype or preceding token")
    actual.update(tail[1:].tobytes())
    if actual.hexdigest() != expected:
        raise ValueError("Token stream digest does not match the packed dataset")


def publish(output, name, inventory, plan, budgets, mixes, capacities, *, details=None):
    from upwash.core.lance_windows import write_windows

    dest = output / name
    if dest.exists():
        manifest = json.loads((dest / "manifest.json").read_text())
        if (manifest["quotas"] != budgets or manifest["uses_substitutes"] is not mixes
                or (details and any(manifest.get(key) != details[key] for key in ("baseline", "requested_tokens")))):
            raise ValueError(f"Existing dataset conflicts with requested build: {dest}")
        return manifest
    staging = output / f".{name}.building"
    if staging.exists():
        shutil.rmtree(staging)
    total = sum(budgets.values())
    if details is not None:
        check_expansion_space(output, inventory, 0, total)
    staging.mkdir()
    by_slot, tail, digest = {}, [], hashlib.sha256()
    # Arrow may pull consecutive batches from different threads. The packer
    # reads the committed inventory serially under the build's exclusive lock.
    inventory_uri = (inventory.directory / "inventory.sqlite").as_uri()
    with closing(sqlite3.connect(f"{inventory_uri}?mode=ro", uri=True, check_same_thread=False)) as reader:
        stream = pack_stream(inventory, reader, budgets, mixes, by_slot, digest)
        windows = windows_and_tail(stream, SEQ_LEN, tail)
        if total >= SEQ_LEN:
            write_windows(staging / "windows.lance", windows, seq_len=SEQ_LEN, max_rows_per_file=16384)
        else:
            list(windows)
    np.save(staging / "tail.npy", tail[0], allow_pickle=False)
    verify_lance(staging, total, digest.hexdigest(), SEQ_LEN)
    pinned_sources = {}
    for slot, info in by_slot.items():
        for mode, feed in info["by_feed"]:
            catalog = inventory.directory / f"{slot}.{mode}.{feed}.json"
            pinned_sources[catalog.name] = hashlib.sha256(catalog.read_bytes()).hexdigest()
        info["by_feed"] = [
            {"kind": mode, "source": plan[slot][0 if mode == "native" else 1][feed], "tokens": n}
            for (mode, feed), n in info["by_feed"].items()
        ]
        if sum(item["tokens"] for item in info["by_feed"]) != info["tokens"]:
            raise ValueError(f"Token accounting failed for {slot}")
    stats = [dict(slot=s, mode=m, feed=f, category=c, rows=n)
             for s, m, f, c, n in inventory.db.execute(
                 "SELECT slot,mode,feed,status,count FROM stats ORDER BY slot,mode,feed,status")]
    manifest = {
        "dataset": name, "target_tokens": total, "window_count": total // SEQ_LEN,
        "seq_len": SEQ_LEN, "tail_tokens": total % SEQ_LEN, "tokens_sha256": digest.hexdigest(),
        "tail_file_sha256": hashlib.sha256((staging / "tail.npy").read_bytes()).hexdigest(),
        "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV, "bos": BOS, "eos": EOS},
        "paloma": {"uri": PALOMA, "version": 1, "splits": ["validation", "test"]},
        "seed": sources.SEED, "quotas": budgets, "uses_substitutes": mixes, "source_totals": by_slot,
        "native_inventory": capacities, "issues": inventory.issues(), "processing_counts": stats,
        "source_catalog": {"directory": os.path.relpath(inventory.directory, dest), "sha256": pinned_sources},
        **(details or {}),
    }
    write_json(staging / "manifest.json", manifest)
    staging.rename(dest)
    print(f"PUBLISHED {dest} tokens={total}", flush=True)
    return manifest


def build(args, encoder=None, plan=None, weights=None, order=None):
    out = args.output.resolve()
    from_root = getattr(args, "inventory_from", None)
    root = from_root.resolve() if from_root is not None else out
    if from_root is not None and (out.is_relative_to(root) or root.is_relative_to(out)):
        raise ValueError("Expansion output and baseline must be separate directories")
    out.mkdir(parents=True, exist_ok=True)
    staging = root / ".inventory"
    weights = WEIGHTS if weights is None else weights
    order = ORDER if order is None else order
    plan = sources.source_plan(args.ptb_train) if plan is None else plan
    with ExitStack() as stack:
        for directory in dict.fromkeys((root, out)):
            lock = stack.enter_context((directory / ".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base_budget = args.tokens
        if from_root is not None:
            status = json.loads((root / "status.json").read_text())
            base_budget = max(status.get("datasets", {}).values(), default=0)
            if status["state"] != "complete" or not base_budget:
                raise ValueError("Expansion requires a completed baseline build")
            if args.tokens <= base_budget:
                raise ValueError("Expansion budget must exceed the completed baseline")
            for name, total in status["datasets"].items():
                manifest = json.loads((root / name / "manifest.json").read_text())
                if manifest["target_tokens"] != total:
                    raise ValueError(f"Baseline publication disagrees with status: {name}")
            if not (staging / "inventory.sqlite").is_file():
                raise FileNotFoundError(f"Missing committed inventory in {staging}")
        staging.mkdir(exist_ok=True)
        scratch = staging / "downloads"
        scratch.mkdir(exist_ok=True)
        identity = {"plan": plan, "weights": weights, "budget": base_budget,
                    "tokenizer": TOKENIZER_REV, "paloma_version": 1, "seed": sources.SEED, "schema": 1}
        inventory = Inventory(staging, identity, allow_source_extension=from_root is None)
        stack.callback(inventory.db.close)
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=4))
        request = ({"requested_tokens": args.tokens, "baseline": str(root)}
                   if from_root is not None else {})
        source_workers = getattr(args, "source_workers", 1)
        parallel = min(3, source_workers) if request else 1
        return compile_mix(out, args.tokens, encoder, plan, weights, order, scratch,
                           inventory, executor, request, base_budget, source_workers, parallel)


def record_status(out, inventory, **status):
    write_json(out / "status.json", {**status, "source_issues": inventory.issues()})


def check_expansion_space(output, inventory, pending, output_tokens):
    database = inventory.directory / "inventory.sqlite"
    committed = inventory.db.execute("SELECT coalesce(sum(count), 0) FROM spool").fetchone()[0]
    index_growth = (database.stat().st_size * pending + committed - 1) // committed if committed else 0
    inventory_bytes = pending * DTYPE.itemsize + index_growth
    publication_bytes = (output_tokens + output_tokens // SEQ_LEN + 1) * DTYPE.itemsize if output_tokens else 0
    if output.stat().st_dev == inventory.directory.stat().st_dev:
        checks = [(output, inventory_bytes + publication_bytes)]
    else:
        checks = [(inventory.directory, inventory_bytes), (output, publication_bytes)]
    for path, needed in checks:
        free = shutil.disk_usage(path).free
        if free < needed:
            raise OSError(f"Insufficient space at {path}: need {needed:,} bytes, have {free:,}")


def limiting_sources(total, weights, capacities):
    next_quotas = allocate(total + 1, weights) if weights else {}
    return {slot: cap for slot, cap in capacities.items()
            if slot in next_quotas and cap is not None and next_quotas[slot] > cap}


def compile_mix(out, budget, encoder, plan, weights, order, scratch, inventory, executor, request,
                base_budget, source_workers, parallel):
    original = allocate(budget, weights)
    expanded = bool(request)
    full_name = "filled-5b"
    if expanded:
        billions, remainder = divmod(budget, 1_000_000_000)
        full_name = f"filled-{budget}" if remainder else f"filled-{billions}b"
    if (out / "status.json").is_file():
        recorded = json.loads((out / "status.json").read_text())
        if any(recorded.get(key) != value for key, value in request.items()):
            raise ValueError("Output directory belongs to a different expansion")
        if recorded["state"] == "complete":
            return True
    if expanded:
        # Reclaim only incomplete builds owned by this output directory.
        for name in ("native-max", full_name, "filled-max"):
            stage = out / f".{name}.building"
            if stage.is_dir():
                shutil.rmtree(stage)
    else:
        spooled = sum(inventory.count(slot, mode) for slot in order for mode in ("native", "proxy"))
        if shutil.disk_usage(out).free < max(0, budget * 16 - spooled * 4):
            raise OSError("Insufficient workspace for token spools and both output datasets")
    outputs = {}
    record_status(out, inventory, **request, state="building", datasets=outputs)
    if encoder is None:
        from flock.hub import s3
        from tokenizers import Tokenizer

        s3.get_process(read_only=True)
        tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
        if [tokenizer.token_to_id(name) for name in ("<|begin_of_text|>", "<|end_of_text|>")] != [BOS, EOS]:
            raise ValueError("Unexpected Llama tokenizer special token IDs")
        encoder = Encoder(tokenizer, *holdouts())

    capacities = {slot: inventory.capacity(slot, "native", plan[slot][0]) if expanded else None
                  for slot in weights}

    def supply(slot, mode, target):
        current = inventory.count(slot, mode)
        if expanded and target > current:
            check_expansion_space(out, inventory, target - current, 0)
        record_status(out, inventory, **request, state="building", datasets=outputs, slot=slot, mode=mode,
                      current_tokens=current, target_tokens=target)
        ran_out = collect(inventory, plan, slot, mode, target, executor, encoder, scratch,
                          source_workers=source_workers)
        if mode == "native" and ran_out:
            capacities[slot] = inventory.count(slot, mode)
        return ran_out

    def supply_group(mode, targets):
        workers = min(parallel, len(targets))
        if workers <= 1:
            for slot, target in targets.items():
                supply(slot, mode, target)
            return
        record_status(out, inventory, **request, state="building", datasets=outputs, mode=mode,
                      active_sources=targets)
        print(f"PARALLEL_SOURCES {mode} workers={workers} targets={targets}", flush=True)
        collect_sources(inventory, plan, mode, targets, encoder, scratch, workers, source_workers)
        if mode == "native":
            for slot in targets:
                capacities[slot] = inventory.capacity(slot, mode, plan[slot][0])

    def native_report():
        return {slot: {"tokens_observed": inventory.count(slot, "native"),
                       "exhausted": capacities[slot] is not None} for slot in weights}

    if not expanded:
        for slot in order:
            # Find a positive pool even for a rounding-zero slot in a small smoke.
            supply(slot, "native", max(1, original[slot]))
    while True:
        active = {slot: weight for slot, weight in weights.items() if capacities[slot] != 0}
        native = (maximum_allocation(budget, active, {slot: capacities[slot] for slot in active})
                  if expanded else native_targets(budget, weights, capacities))
        missing = [slot for slot in order if inventory.count(slot, "native") < native.get(slot, 0)]
        if not missing:
            break
        for slot in missing:
            if supply(slot, "native", native[slot]) and expanded:
                break

    native_total = sum(native.values())
    if native_total:
        limits = limiting_sources(native_total, active, capacities) if native_total < budget else {}
        details = {**request, "limiting_sources": limits} if expanded else None
        result = publish(out, "native-max", inventory, plan, native, False, native_report(), details=details)
        outputs["native-max"] = result["target_tokens"]

    def owned(slot):
        return inventory.count(slot, "native") + inventory.count(slot, "proxy")

    if expanded and native != original:
        pending = sum(max(0, original[slot] - owned(slot)) for slot in order)
        if not any((out / name).exists() for name in (full_name, "filled-max")):
            check_expansion_space(out, inventory, pending, budget)
        supply_group("native", {slot: original[slot] for slot in order
                                if capacities[slot] is None and inventory.count(slot, "native") < original[slot]})

    selected = original
    shortages = {}
    filled_limits = {}
    if any(inventory.count(slot, "native") < original[slot] for slot in order):
        targets = {slot: original[slot] - inventory.count(slot, "native") for slot in order}
        supply_group("proxy", {slot: target for slot, target in targets.items()
                               if target > inventory.count(slot, "proxy")})
        shortages = {slot: original[slot] - owned(slot) for slot in order if owned(slot) < original[slot]}
        name = full_name
        if shortages:
            if not expanded:
                record_status(out, inventory, state="shortfall", datasets=outputs, shortages=shortages)
                return False
            name = "filled-max"
            while True:
                limits = {slot: owned(slot) if (capacities[slot] is not None
                          and inventory.capacity(slot, "proxy", plan[slot][1]) is not None) else None
                          for slot in weights}
                selected = maximum_allocation(budget, weights, limits)
                missing = [slot for slot in order if selected[slot] > owned(slot)]
                if not missing:
                    break
                for slot in missing:
                    if capacities[slot] is None:
                        supply(slot, "native", selected[slot])
                    if selected[slot] > owned(slot):
                        supply(slot, "proxy", selected[slot] - inventory.count(slot, "native"))
            filled_limits = limiting_sources(sum(selected.values()), weights, limits)
        if not expanded or sum(selected.values()) > base_budget:
            details = ({**request, "shortages": shortages, "limiting_sources": filled_limits}
                       if expanded else None)
            result = publish(out, name, inventory, plan, selected, True, native_report(), details=details)
            outputs[name] = result["target_tokens"]
    final = ({"target_met": not shortages, "shortages": shortages, "limiting_sources": filled_limits,
              "best_filled_tokens": sum(selected.values())} if expanded else {})
    record_status(out, inventory, **request, **final, state="complete", datasets=outputs,
                  zero_native=[slot for slot in weights if capacities[slot] == 0])
    return True


def preflight(output, ptb_train):
    from flock.hub import s3
    from tokenizers import Tokenizer

    s3.get_process(read_only=True)
    encoder = Encoder(Tokenizer.from_file(str(TOKENIZER_FILE)), *holdouts())
    output.mkdir(parents=True, exist_ok=True)
    scratch = output / "probe"
    scratch.mkdir(exist_ok=True)
    coverage = {}
    for slot, (native, proxy) in sources.source_plan(ptb_train).items():
        coverage[slot] = {"native": [], "proxy": []}
        for mode, feeds in (("native", native), ("proxy", proxy)):
            for feed in feeds:
                try:
                    items = sources.units(feed)
                except sources.Unavailable as error:
                    coverage[slot][mode].append({"feed": feed, "unavailable": str(error)})
                    continue
                coverage[slot][mode].append({"feed": feed, "units": len(items), "first": items[0]})
                if "uri" in items[0]:
                    with closing(sources.rows(items[0], 0, scratch)) as stream:
                        batch = list(islice(stream, 32))
                        if batch:
                            encoder(items[0]["selector"], batch)
        print(f"PREFLIGHT {slot} native={len(native)} proxy={len(proxy)}", flush=True)
    write_json(output / "preflight.json", coverage)


class TimeSliceEnded(Exception):
    """Slurm has signaled that the current allocation will end soon."""


def end_time_slice(signum, frame):
    raise TimeSliceEnded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=BUDGET)
    parser.add_argument("--ptb-train", type=Path)
    parser.add_argument("--inventory-from", type=Path, help="Completed baseline output directory")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--source-workers", type=int, default=1, help="Parallel streamed shards per source")
    args = parser.parse_args()
    if args.source_workers < 1:
        parser.error("--source-workers must be positive")
    if args.source_workers > 1:
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", str(len(os.sched_getaffinity(0)))))
        os.environ["RAYON_NUM_THREADS"] = str(max(1, (cpus - 4) // args.source_workers))
    if not 1 <= args.tokens <= MAX_BUDGET:
        parser.error(f"--tokens must be in [1, {MAX_BUDGET}]")
    if args.tokens > BUDGET and args.inventory_from is None:
        parser.error("--inventory-from is required for budgets over 5B tokens")
    if args.ptb_train and not args.ptb_train.is_file():
        parser.error("--ptb-train must be a readable licensed training text file")
    if args.preflight:
        preflight(args.output, args.ptb_train)
        return 0
    job = os.environ.get("SLURM_JOB_ID")
    if args.inventory_from is not None and job:
        signal.signal(signal.SIGUSR1, end_time_slice)
    try:
        result = build(args)
    except TimeSliceEnded:
        print("TIMESLICE ending; continue from committed corpus inventory", flush=True)
        subprocess.run(["scontrol", "requeue", job], check=True)
        return 0
    except BaseException as error:
        if args.output.is_dir():
            write_json(args.output / "failure.json", {"type": type(error).__name__, "detail": str(error)})
        raise
    (args.output / "failure.json").unlink(missing_ok=True)
    return 0 if result else 2


if __name__ == "__main__":
    raise SystemExit(main())
