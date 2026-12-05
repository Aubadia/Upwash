#!/usr/bin/env bash
#SBATCH --job-name=paloma-c4-io-probe
#SBATCH --account=ACD115198
#SBATCH --partition=gb200_72gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Upwash repository root}"
source scripts/gb200_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true
"$UPWASH_PYTHON" - <<'PY'
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from flock.hub import s3
from tokenizers import Tokenizer
from scripts import paloma_mix_sources as sources
from scripts.paloma_mix_5b import PALOMA, TOKENIZER_FILE, holdouts, text_hash

s3.get_process(read_only=True)
hosts = set()
for batch in sources.dataset(PALOMA).to_batches(columns=["_hf_split", "_hf_config", "source_json"]):
    for row in batch.to_pylist():
        if "100_domains" in row["_hf_config"] and row["_hf_split"] in ("validation", "test"):
            label = json.loads(row["source_json"]).get("subdomain")
            if isinstance(label, str) and "." in (host := label.split("_", 1)[-1].lower()):
                hosts.add(host)
assert len(hosts) == 99, len(hosts)
domains = {"host": hosts}
pin = sources.dolma_mirror("c4-filtered", "host")
table = sources.dataset(pin["uri"], pin["version"])
columns = [name for name in ("text", "metadata", "_hf_split", "meta") if name in table.schema.names]
metadata = [name for name in columns if name != "text"]
limit = 32768
placeholder = "word " * 200


def collect_full(fragment):
    start = perf_counter()
    selected = []
    read = classify = 0.0
    pos = 0
    for batch in fragment.to_batches(columns=columns, limit=limit, batch_size=1024, batch_readahead=2):
        ready = perf_counter()
        read += ready - start
        for row in batch.to_pylist():
            if item := sources.candidate(row, "host", domains):
                selected.append((pos, item))
            pos += 1
        start = perf_counter()
        classify += start - ready
    return pos, selected, read, classify


def collect_sparse(fragment):
    started = perf_counter()
    positions = []
    pos = 0
    for batch in fragment.to_batches(columns=metadata, limit=limit, batch_size=1024, batch_readahead=2):
        for row in batch.to_pylist():
            if sources.candidate({**row, "text": placeholder}, "host", domains):
                positions.append(pos)
            pos += 1
    filter_time = perf_counter() - started
    started = perf_counter()
    selected = []
    if positions:
        for row_id, row in zip(positions, fragment.take(positions, columns=columns).to_pylist(), strict=True):
            if item := sources.candidate(row, "host", domains):
                selected.append((row_id, item))
    return pos, selected, len(positions), filter_time, perf_counter() - started


fragments = list(table.get_fragments())
print(f"C4_SCHEMA {table.schema.names} rows={table.count_rows()} fragments={len(fragments)}", flush=True)
sample = []
for part in range(4):
    fragment = fragments[part * len(fragments) // 4]
    if part % 2:
        sparse = collect_sparse(fragment)
        full = collect_full(fragment)
    else:
        full = collect_full(fragment)
        sparse = collect_sparse(fragment)
    assert full[:2] == sparse[:2], (fragment.fragment_id, len(full[1]), len(sparse[1]))
    sample.extend(text for _, (text, _) in full[1])
    print(f"C4_IO fragment={fragment.fragment_id} rows={full[0]} host_matches={sparse[2]} "
          f"long_enough={len(full[1])} full_read={full[2]:.3f}s full_filter={full[3]:.3f}s "
          f"meta_filter={sparse[3]:.3f}s sparse_read_filter={sparse[4]:.3f}s identical=true", flush=True)

index, heldout, _ = holdouts()
start = perf_counter()
hashes = [text_hash(text) for text in sample]
hashed = perf_counter()
clean = [(key, text) for key, text in zip(hashes, sample, strict=True)
         if key not in heldout and not index.is_contaminated(text)]
screened = perf_counter()
tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))
path = Path("/work/asciibase64/upwash/datasets/paloma-mix-5b-v1/.inventory/inventory.sqlite")
duplicates = set()
started = perf_counter()
with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=60) as db:
    hashes = [key for key, _ in clean]
    for i in range(0, len(hashes), 500):
        keys = hashes[i:i + 500]
        params = ",".join("?" for _ in keys)
        duplicates.update(key for key, in db.execute(f"SELECT hash FROM documents WHERE hash IN ({params})", keys))
checked = perf_counter()
novel = [text for key, text in clean if key not in duplicates]
encoded = tokenizer.encode_batch([text for _, text in clean], add_special_tokens=False)
all_encoded = perf_counter()
encoded_novel = tokenizer.encode_batch(novel, add_special_tokens=False)
finished = perf_counter()
all_tokens = sum(len(item.ids) + 2 for item in encoded)
novel_tokens = sum(len(item.ids) + 2 for item in encoded_novel)
print(f"C4_STAGES selected={len(sample)} clean={len(clean)} novel={len(novel)} "
      f"all_tokens={all_tokens} novel_tokens={novel_tokens} hash={hashed-start:.3f}s "
      f"decontam={screened-hashed:.3f}s db_lookup={checked-started:.3f}s "
      f"tokenize_all={all_encoded-checked:.3f}s tokenize_novel={finished-all_encoded:.3f}s", flush=True)
PY
