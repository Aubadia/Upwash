"""Read a pinned, token-weighted stream of clean training text from Flock."""

import hashlib
import os
import random
import time
from itertools import islice
from pathlib import Path

import numpy as np

from scripts.flock_checkpoints import digest
from scripts.filled_30b_replay import SOURCE_STRIDE
from scripts.paloma_mix_5b import BOS, EOS, TOKENIZER_FILE, holdouts, text_hash
from scripts.paloma_mix_sources import candidate
from scripts.paloma_mixture import apportion
from upwash.prep.decontam import ContaminationIndex

SOURCES = {
    "dclm": ("dclm", 22),
    "fineweb_edu": ("fineweb-edu", 18),
    "c4": ("dolma-v1_7/c4-filtered/train", 15),
    "wiki": ("dolma-v1_7/wiki/train", 8),
    "books": ("dolma-v1_7/books/train", 7),
    "pes2o": ("dolma-v1_7/pes2o/train", 10),
    "reddit": ("dolma-v1_7/reddit/train", 10),
    "starcoder": ("dolma-v1_7/starcoder/train", 10),
}
ORG = "cerulean-labs"
HASH_BYTES = 16


def source_pins():
    return [[f"s3://flock-datasets/{path}", 1] for path, _ in SOURCES.values()]


def open_sources(pins):
    import lance
    from flock.hub import s3

    # Across 16 workers, the cloud default of 64 requests per process can
    # saturate the shared route to Flock before the first batch.
    os.environ.setdefault("LANCE_IO_THREADS", "4")
    options = None
    tables = []
    delays = (3, 10, 25)
    for attempt in range(len(delays) + 1):
        try:
            # One read-only lease serves all source tables for this Slurm run.
            if options is None:
                options = {**s3.credentials(org=ORG, read_only=True).storage_options(), "timeout": "90s"}
            for uri, version in pins[len(tables):]:
                tables.append(lance.dataset(uri, version=version, storage_options=options))
            return tuple(tables)
        except (s3.S3Error, OSError, ValueError) as error:
            status = error.status if isinstance(error, s3.S3Error) else None
            message = str(error)
            transient = status in (429, 500, 502, 503, 504) or message.startswith("Couldn't reach ") or (
                "LanceError(IO)" in message and any(detail in message.lower() for detail in (
                    "timed out", "timeout", "error sending request", "bad gateway", "service unavailable")))
            if not transient or attempt == len(delays):
                raise
            delay = delays[attempt] + random.uniform(0, 3)
            print(f"FLOCK source setup returned {status or 'a connection error'}"
                  f"; retrying in {delay:.1f}s", flush=True)
            time.sleep(delay)


def read_hashes(path, count=None):
    with path.open("rb") as source:
        data = source.read() if count is None else source.read(count * HASH_BYTES)
    if len(data) % HASH_BYTES or (count is not None and len(data) != count * HASH_BYTES):
        raise ValueError(f"Incomplete hash journal: {path}")
    return [data[i:i + HASH_BYTES] for i in range(0, len(data), HASH_BYTES)]


def holdout_files(root, table):
    if not all((root / name).is_file() for name in ("paloma-paragraphs.bin", "paloma-documents.bin")):
        index, documents, _ = holdouts(table)
        for name, values in (("paloma-paragraphs.bin", index.hashes), ("paloma-documents.bin", documents)):
            target = root / name
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as file:
                file.write(b"".join(sorted(values)))
            temporary.replace(target)
    return {name: digest(root / name) for name in ("paloma-paragraphs.bin", "paloma-documents.bin")}


def clean_encoder(root, pins):
    from tokenizers import Tokenizer

    for name, expected in pins.items():
        if digest(root / name) != expected:
            raise ValueError(f"Paloma holdout index changed: {name}")
    index = ContaminationIndex(set(read_hashes(root / "paloma-paragraphs.bin")))
    docs = set(read_hashes(root / "paloma-documents.bin"))
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    def encode(rows):
        kept = []
        for number, row in rows:
            text = candidate(row, "", None)
            if text is not None:
                body, _ = text
                key = text_hash(body)
                if key not in docs and not index.is_contaminated(body):
                    kept.append((number, key, body))
        encoded = tokenizer.encode_batch([item[2] for item in kept], add_special_tokens=False)
        for (number, key, _), item in zip(kept, encoded, strict=True):
            yield number, key, np.asarray([BOS, *item.ids, EOS], dtype=np.int32)

    return encode


def source_documents(table, encode, seed, fragment_index, row):
    fragments = sorted(table.get_fragments(), key=lambda fragment: fragment.fragment_id)
    random.Random(seed).shuffle(fragments)
    columns = [key for key in ("text", "metadata", "_hf_split", "meta") if key in table.schema.names]
    for index in range(fragment_index, len(fragments)):
        start = row if index == fragment_index else 0
        fragment = fragments[index]
        if start >= fragment.count_rows():
            continue
        for batch in fragment.to_batches(columns=columns, offset=start, batch_size=64, batch_readahead=2):
            for number, key, ids in encode(enumerate(batch.to_pylist(), start)):
                yield (index, number), key, ids
            start += batch.num_rows


def valid_cursor(cursor, step, tokens, quotas):
    return (isinstance(cursor, dict) and cursor.get("batch") == step
            and cursor.get("counts") == [step * count for count in quotas]
            and sum(cursor["counts"]) == tokens
            and len(cursor.get("points", ())) == len(quotas)
            and isinstance(cursor.get("seen"), int) and 0 <= cursor["seen"] <= tokens
            and isinstance(cursor.get("context"), int))


class FlockBatches:
    """Track accepted document hashes and the exact next label of each source."""

    def __init__(self, readers, quotas, cursor, journal, parent=None, *, seq_len=4096):
        self.quotas = quotas
        self.seq_len = seq_len
        self.journal = journal
        self.points = [tuple(point) for point in cursor["points"]] if cursor else [(0, 0, 0, "")] * len(quotas)
        self.step = cursor["batch"] if cursor else 0
        self.context = cursor["context"] if cursor else BOS
        self.hashes = read_hashes(parent or journal, cursor["seen"]) if cursor and cursor["seen"] else []
        self.persisted = len(self.hashes) if parent is None else 0
        self.seen = set(self.hashes)
        if len(self.seen) != len(self.hashes):
            raise ValueError("Duplicate records in document journal")
        self.readers = [iter(reader(*point[:2])) for reader, point in zip(readers, self.points, strict=True)]
        self.active = [None] * len(quotas)

    def __iter__(self):
        return self

    def take(self, source, count):
        while count:
            fragment, row, offset, saved_key = self.points[source]
            if self.active[source] is None:
                for (next_fragment, next_row), key, ids in self.readers[source]:
                    if offset:
                        if (next_fragment, next_row, key.hex()) != (fragment, row, saved_key) or key not in self.seen:
                            raise ValueError("Resumed document does not match the stream cursor")
                    elif key in self.seen:
                        continue
                    else:
                        self.seen.add(key)
                        self.hashes.append(key)
                    self.active[source] = ids
                    fragment, row, saved_key = next_fragment, next_row, key.hex()
                    break
                else:
                    raise ValueError(f"Flock source {tuple(SOURCES)[source]} exhausted at global batch {self.step}")
            ids = self.active[source]
            end = min(len(ids), offset + count)
            if end <= offset:
                raise ValueError("Resumed token offset is outside its document")
            yield ids[offset:end]
            count -= end - offset
            if end == len(ids):
                self.active[source] = None
                self.points[source] = (fragment, row + 1, 0, "")
            else:
                self.points[source] = (fragment, row, end, saved_key)

    def __next__(self):
        size = len(self.quotas)
        parts = [np.asarray([self.context], dtype=np.int32)]
        for index in range(size):
            source = (self.step + index) % size
            parts.extend(self.take(source, self.quotas[source]))
        chain = np.concatenate(parts)
        windows = np.lib.stride_tricks.sliding_window_view(chain, self.seq_len + 1)[::self.seq_len]
        self.context = int(chain[-1])
        self.step += 1
        cursor = {"points": list(self.points), "batch": self.step, "context": self.context,
                  "counts": [self.step * count for count in self.quotas], "seen": len(self.hashes)}
        return np.ascontiguousarray(windows), cursor

    def commit(self, cursor):
        """Publish only the accepted document prefix consumed by this checkpoint."""
        limit = cursor["seen"]
        if not self.persisted <= limit <= len(self.hashes):
            raise ValueError("Document journal does not cover the checkpoint cursor")
        mode = "r+b" if self.journal.exists() else "w+b"
        with self.journal.open(mode) as stream:
            stream.seek(self.persisted * HASH_BYTES)
            stream.write(b"".join(self.hashes[self.persisted:limit]))
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
        self.persisted = limit


def captured_replay_batches(config, step):
    start = config.get("stream_replay_start", 0)
    prefix = config.get("stream_replay_prefix", 0)
    return min(config["stream_replay_capture"], prefix + max(0, step - start) // SOURCE_STRIDE)


class ReplayBatches:
    """Capture the shared trunk's replay batches and read them during a T4 tail."""

    def __init__(self, fresh, path, *, step, cursor=None, capture=0, plan=None, capture_start=0, capture_prefix=0):
        self.fresh = fresh
        self.cursor = cursor
        self.step = step
        self.capture = capture
        self.capture_start = capture_start
        self.capture_prefix = capture_prefix
        self.plan = plan
        self.shape = (sum(fresh.quotas) // fresh.seq_len, fresh.seq_len + 1)
        self.nbytes = int(np.prod(self.shape)) * np.dtype(np.int32).itemsize
        self.record = self.nbytes + hashlib.sha256().digest_size
        if capture:
            self.cache = path.open("r+b" if path.exists() else "w+b", buffering=0)
            records = min(capture_prefix + (step - capture_start) // SOURCE_STRIDE, capture)
        else:
            self.cache = path.open("rb", buffering=0)
            records = len(plan.replay_steps)
        if os.fstat(self.cache.fileno()).st_size < records * self.record:
            raise ValueError(f"Replay cache is incomplete at step {step}")

    def __iter__(self):
        return self

    def __next__(self):
        self.step += 1
        if self.plan is not None and self.step > self.plan.tail_start:
            if self.step > self.plan.steps:
                raise StopIteration
            index = self.step - self.plan.tail_start - 1
            record = os.pread(self.cache.fileno(), self.record, index * self.record)
            payload = record[:self.nbytes]
            if len(record) != self.record or hashlib.sha256(payload).digest() != record[self.nbytes:]:
                raise ValueError(f"Corrupted replay batch at step {self.step}")
            return np.frombuffer(payload, dtype=np.int32).reshape(self.shape).copy(), self.cursor
        windows, self.cursor = next(self.fresh)
        index, remainder = divmod(self.step - self.capture_start, SOURCE_STRIDE)
        index += self.capture_prefix
        if self.capture and remainder == 0 and index <= self.capture:
            payload = windows.tobytes()
            record = payload + hashlib.sha256(payload).digest()
            if os.pwrite(self.cache.fileno(), record, (index - 1) * self.record) != self.record:
                raise OSError("Short replay cache write")
        return windows, self.cursor

    def commit(self, cursor):
        self.fresh.commit(cursor)
        if self.capture:
            os.fsync(self.cache.fileno())


def make_stream(manifest, cursor, run_dir, *, parent=None):
    from functools import partial

    from scripts.train_dclm_150m import TOKENS_PER_STEP

    started = time.monotonic()
    print(f"FLOCK opening {len(manifest['sources'])} pinned source snapshots", flush=True)
    tables = open_sources(manifest["sources"])
    encode = clean_encoder(Path(manifest["index_dir"]), manifest["holdout_hashes"])
    readers = [partial(source_documents, table, encode, manifest["data_seed"] + i)
               for i, table in enumerate(tables)]
    quotas = apportion(TOKENS_PER_STEP, manifest["weights"])
    stream = FlockBatches(readers, quotas, cursor, run_dir / "stream-hashes.bin", parent)
    print(f"FLOCK streaming source snapshots startup_seconds={time.monotonic() - started:.1f}", flush=True)
    return stream


def estimate_sources(tables, encode):
    """Estimate token availability from distinct, seeded fragment samples."""
    seen, caps = set(), []
    for i, table in enumerate(tables):
        fragments = sorted(table.get_fragments(), key=lambda item: item.fragment_id)
        random.Random(42 + i).shuffle(fragments)
        columns = [key for key in ("text", "metadata", "_hf_split", "meta") if key in table.schema.names]
        samples = []
        for fragment in fragments[:8]:
            rows = list(islice((row for batch in fragment.to_batches(columns=columns, batch_size=32)
                                for row in batch.to_pylist()), 64))
            kept = 0
            for _, key, tokens in encode(enumerate(rows)):
                if key not in seen:
                    kept += len(tokens)
                    seen.add(key)
            if rows:
                samples.append(kept / len(rows))
        cap = int(0.75 * float(np.quantile(samples, 0.2)) * table.count_rows()) if samples else 0
        if cap <= 0:
            raise ValueError(f"No clean sampled capacity for {tuple(SOURCES)[i]}")
        caps.append(cap)
        print(f"CAP {tuple(SOURCES)[i]} estimated_clean_tokens={cap} samples={samples}", flush=True)
    return caps
