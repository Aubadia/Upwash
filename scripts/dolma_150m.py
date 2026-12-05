"""Pin and stream the raw Dolma v1.7 release for the 150M recipe."""

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate, islice
from pathlib import Path
import random
from urllib.parse import urlsplit
from urllib.request import urlopen

from scripts.datadecide_paloma import atomic_json
from scripts.train_dclm_150m import BOS, EOS, SEED

RECIPE = "dolma-v1_7"
RELEASE_REVISION = "7f48140530a023e9ea4c5cfb141160922727d4d3"
RELEASE_LIST = f"https://huggingface.co/datasets/allenai/dolma/resolve/{RELEASE_REVISION}/urls/v1_7.txt"
BLOCK_ROWS = 1024


def prepare(path):
    with urlopen(RELEASE_LIST, timeout=30) as stream:
        urls = stream.read().decode().splitlines()
    sources = sorted({urlsplit(url).path.split("/")[2] for url in urls if url.strip()})
    if len(sources) != 19:
        raise ValueError(f"Expected 19 Dolma v1.7 sources, got {sources}")
    pins = [(f"s3://flock-datasets/{RECIPE}/{source}/train", 1) for source in sources]
    from flock.hub import s3
    import lance

    s3.get_process(read_only=True)

    def inspect(pin):
        dataset = lance.dataset(pin[0], version=pin[1])
        if "text" not in dataset.schema.names:
            raise ValueError(f"Missing text column in {pin}")
        count = dataset.count_rows()
        if not count:
            raise ValueError(f"Empty source {pin}")
        print(pin[0], count, flush=True)
        return count

    with ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(inspect, pins))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, {
        "format": "dolma_raw", "dataset": pins, "release_revision": RELEASE_REVISION,
        "recipes": {RECIPE: sources}, "groups": dict(zip(sources, counts, strict=True)),
        "block_rows": BLOCK_ROWS,
    })


def source_texts(dataset, count, start, source_number):
    fragments = sorted(dataset.get_fragments(), key=lambda fragment: fragment.fragment_id)
    random.Random(SEED + source_number).shuffle(fragments)
    ends = list(accumulate(fragment.count_rows() for fragment in fragments))
    if not ends or ends[-1] != count:
        raise ValueError(f"Source {source_number} row count differs from the pinned release")
    first = bisect_right(ends, start)
    for index in range(first, len(fragments)):
        base = ends[index - 1] if index else 0
        offset = start - base if index == first else 0
        for batch in fragments[index].to_batches(columns=["text"], offset=offset, batch_size=BLOCK_ROWS):
            yield from batch.column(0).to_pylist()


def source_blocks(open_at, totals, positions, block_rows):
    positions = list(positions)
    if len(positions) != len(totals) or any(not 0 <= offset <= total
                                           for offset, total in zip(positions, totals, strict=True)):
        raise ValueError("Invalid Dolma source cursor")
    streams = [iter(open_at(i, offset)) for i, offset in enumerate(positions)]
    while available := [i for i, total in enumerate(totals) if positions[i] < total]:
        source = min(available, key=lambda index: positions[index] / totals[index])
        expected = min(block_rows, totals[source] - positions[source])
        block = list(islice(streams[source], expected))
        if len(block) != expected:
            raise ValueError(f"Dolma source {source} ended prematurely")
        yield tuple(positions), block
        positions[source] += len(block)


def encoded_dolma(datasets, totals, tokenizer, index, cursor, block_rows):
    def open_at(source, offset):
        return source_texts(datasets[source], totals[source], offset, source)

    positions, resume_row, _ = cursor
    start = positions or (0,) * len(totals)
    for state, texts in source_blocks(open_at, totals, start, block_rows):
        start_row = resume_row if state == positions else 0
        accepted = [(row, text) for row, text in enumerate(texts) if row >= start_row
                    and text and not index.is_contaminated(text)]
        encoded = tokenizer.encode_batch([text for _, text in accepted], add_special_tokens=False)
        for (row, _), ids in zip(accepted, encoded, strict=True):
            yield state, row, [BOS, *ids.ids, EOS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    prepare(parser.parse_args().manifest)
