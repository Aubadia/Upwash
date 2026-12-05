"""Record the pinned raw Pile Uncopyrighted training snapshot."""

import argparse
from pathlib import Path

from scripts.datadecide_paloma import atomic_json
from scripts.train_dclm_150m import open_datasets

RECIPE = "pile-uncopyrighted"
DATASET = ("s3://flock-datasets/pile-uncopyrighted/train", 1)
ORG = "cerulean-labs"
ROWS = 177_009_652


def prepare(path):
    (dataset,) = open_datasets(DATASET, org=ORG)
    if "text" not in dataset.schema.names or dataset.count_rows() != ROWS:
        raise ValueError(f"Unexpected schema or row count for {DATASET}")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, {
        "format": "raw_text", "dataset": DATASET, "org": ORG,
        "recipes": {RECIPE: [RECIPE]}, "groups": {RECIPE: ROWS},
    })
    print(f"READY uri={DATASET[0]} version={DATASET[1]} rows={ROWS}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    prepare(parser.parse_args().manifest)
