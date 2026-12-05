"""Export and read an exact cache of committed Paloma document hashes."""

import argparse
from bisect import bisect_left
from contextlib import closing
from functools import lru_cache
import hashlib
import mmap
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
import time


HASH_BYTES = 16
HEADER_BYTES = 32
CANDIDATE = "c4-dedup-snapshot.candidate"
ACTIVE = "c4-dedup-snapshot.bin"


def binding(database, connection):
    identity, = connection.execute("SELECT value FROM identity").fetchone()
    return hashlib.sha256(f"paloma-document-hashes-v1\n{database.stat().st_ino}\n{identity}".encode()).digest()


def export_snapshot(database, output, *, page_rows=131072):
    """Use bounded read transactions against the append-only committed index."""
    if page_rows < 1:
        raise ValueError("A hash snapshot page must contain at least one row")
    count = 0
    cursor = b""
    started = last_report = time.monotonic()
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, timeout=120)) as db:
        header = binding(database, db)
        with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(header)
                while page := db.execute("SELECT hash FROM documents WHERE hash > ? ORDER BY hash LIMIT ?",
                                         (cursor, page_rows)).fetchall():
                    stream.write(b"".join(value for value, in page))
                    cursor, = page[-1]
                    count += len(page)
                    now = time.monotonic()
                    if now - last_report >= 30:
                        print(f"HASH_EXPORT rows={count} seconds={now-started:.1f}", flush=True)
                        last_report = now
                if header != binding(database, db):
                    raise ValueError("The Paloma inventory changed during hash export")
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
    print(f"HASH_EXPORTED rows={count} seconds={time.monotonic()-started:.1f} output={output}", flush=True)
    return count


def matches_inventory(path, database, connection):
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        return (size >= HEADER_BYTES and (size - HEADER_BYTES) % HASH_BYTES == 0
                and stream.read(HEADER_BYTES) == binding(database, connection))


class Snapshot:
    def __init__(self, path):
        with path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self):
        return (len(self.data) - HEADER_BYTES) // HASH_BYTES

    def __getitem__(self, index):
        offset = HEADER_BYTES + index * HASH_BYTES
        return self.data[offset:offset + HASH_BYTES]

    def __contains__(self, fingerprint):
        index = bisect_left(self, fingerprint)
        return index < len(self) and self[index] == fingerprint

    def close(self):
        self.data.close()


@lru_cache(maxsize=1)
def open_snapshot(path):
    return Snapshot(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    directory = parser.parse_args().inventory.resolve()
    export_snapshot(directory / "inventory.sqlite", directory / CANDIDATE)
