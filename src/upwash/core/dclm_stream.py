"""A resumable, sequential Flock DCLM text stream shared by all ranks."""
import random
import time

import numpy as np


def documents(table, tokenizer, point, *, bos, eos, seed=42):
    fragments = sorted(table.get_fragments(), key=lambda frag: frag.fragment_id)
    random.Random(seed).shuffle(fragments)
    initial_fragment, initial_row, initial_offset = point
    for index in range(initial_fragment, len(fragments)):
        row = initial_row if index == initial_fragment else 0
        for batch in fragments[index].scanner(columns=["text"], offset=row, batch_size=256).to_batches():
            texts = batch.column(0).to_pylist()
            ids = tokenizer.encode_batch([text or "" for text in texts], add_special_tokens=False)
            for encoded in ids:
                tokens = np.asarray([bos, *encoded.ids, eos], dtype=np.int32)
                offset = initial_offset if (index, row) == (initial_fragment, initial_row) else 0
                if offset < len(tokens):
                    yield index, row, tokens, offset
                row += 1


def batches(source, *, batch, seq, budget, seen=0, context=None):
    """Cursor points after the last target. Carry it as context for the next window."""
    fragment, row, ids, offset = next(source)
    if context is None:
        context = int(ids[offset])
        offset += 1
    capacity = batch * seq
    while seen < budget:
        valid = min(budget - seen, capacity)
        chain = np.zeros(capacity + 1, dtype=np.int32)
        chain[0] = context
        written = 0
        while written != valid:
            if offset == len(ids):
                fragment, row, ids, offset = next(source)
            take = min(valid - written, len(ids) - offset)
            chain[1 + written:1 + written + take] = ids[offset:offset + take]
            written += take
            offset += take
        context = int(chain[valid])
        cursor = {"point": [fragment, row, offset], "context": context}
        seen += valid
        yield chain, valid, cursor


def resumable_documents(open_table, tokenizer, point, *, bos, eos):
    """Reconnect a failed S3 scan at the next document, keeping the batch buffer alive."""
    failures = 0
    while True:
        try:
            for document in documents(open_table(), tokenizer, point, bos=bos, eos=eos):
                fragment, row, _, _ = document
                point = (fragment, row + 1, 0)
                failures = 0
                yield document
            return
        except (OSError, ValueError) as error:
            detail = str(error).lower()
            transient = isinstance(error, (ConnectionError, TimeoutError)) or any(
                phrase in detail for phrase in (
                    "error sending request", "connection reset", "connection refused",
                    "operation timed out", "request timeout", "service unavailable",
                    "503 slow down", "502 bad gateway", "504 gateway timeout",
                )
            )
            if not transient or failures == 3:
                raise
            failures += 1
            print(f"Retrying DCLM S3 scan at {point} ({failures}/3)", flush=True)
            time.sleep(2 ** failures)


def flock_batches(assets, *, batch, seq, budget, seen, cursor):
    import lance
    from flock.hub import s3
    from tokenizers import Tokenizer

    s3.get_process(org="cerulean-labs", read_only=True)
    tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))

    def open_table():
        return lance.dataset("s3://flock-datasets/dclm", version=1)

    source = resumable_documents(open_table, tokenizer, cursor["point"], bos=128000, eos=128001)
    yield from batches(source, batch=batch, seq=seq, budget=budget, seen=seen, context=cursor["context"])

