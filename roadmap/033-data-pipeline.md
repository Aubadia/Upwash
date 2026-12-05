# 033 — Data Pipeline: Decontamination, Packing and Lance Token Datasets

## Behavior

Prepare training data for the data-curation lab: Paloma 9-source macro BPB ≤ 1.25,
scored by token count, all seeds 42. Each source goes through the pipeline once:

```
raw text (a Flock Lance dataset, or an HF parquet file downloaded one at a time)
  -> Paloma decontamination -> tokenize -> pack into seq_len + 1 windows
  -> a token Lance dataset in Flock S3 (versioned)
```

Training then mixes sources by weight from the token datasets, so changing a mixture
never re-tokenizes. Nothing is kept on `/work` beyond the file being processed.
Preprocessing may run on F1 (CPU cluster) and training on nano4; Flock S3 connects
them.

Branch `feat/data-pipeline`, from `main` at `e2efe61` (PR #16 merged), created with
`--no-track`.

## Measurements behind the design (2026-11-20, scratch scripts outside git)

Slurm job 816203 on nano4 compute node 25a-hgpn007 read Flock datasets through
`flock.hub.s3.get_process(read_only=True)`:

| | fineweb-edu v1 | dclm v1 |
|---|---|---|
| sequential scan | 152,776 docs/s, 757 MB/s | 159,000 docs/s, 881 MB/s |
| random `take` x256, serial | 179 docs/s (1.5 s/call) | 160 docs/s |
| random `take` x256, 8 parallel | 260 docs/s | 288 docs/s |
| Llama 3.2 tokenize, all threads | 7.25M tok/s | 5.51M tok/s |
| Llama 3.2 tokenize, one thread | 658k tok/s | 651k tok/s |
| bytes per token / tokens per doc | 5.05 / 977 | 4.41 / 1,208 |

A 1B run needs about 0.4–0.5M tok/s, about 2 MB/s of text. Sequential reads and
tokenization have orders of magnitude of headroom. Random per-document reads do not, so
training must not shuffle raw documents one by one; it reads packed token windows.

Flock facts:
- Datasets are raw-text Lance tables in `s3://flock-datasets/` (e.g. `fineweb-edu`,
  `dclm`, `dolma-v1_7/{reddit,starcoder,wiki,books,pes2o,...}`, `paloma`).
- `paloma` v1 has 154,440 test and 154,943 validation rows over 16 configs. Flock's
  Paloma suite scores 9 of them on the test split (`docs/source/evals/tasks.md` in the
  Flock repo).
- Temporary S3 keys expire after 8 hours. Long jobs use `s3.get_process()` with
  `FLOCK_TOKEN`.

## Token windows on Flock S3 (measured 2026-11-21, scratch script outside git)

Slurm 820790 on nano4 node 25a-hgpn002 (the first try, 820787, wrote fine but failed on a
read-back bug in the scratch script, so cleanup was added to its start and end):

- Path `s3://flock-datasets/lab7/dxnn1u-asciibase64/bench/`. Write, read back and delete
  all work; 12 objects deleted, 0 remaining.
- 40,000 fineweb-edu docs went through the user's `encode_document` and `pack_windows`:
  39,022,040 tokens became 9,526 windows, with 3,543 dropped, at 563k tok/s on one thread.
- Writing to S3 ran at 156 MB in 12.1 s = 12.9 MB/s per process (10 files). That is
  about 3.2M tok/s, above one-thread tokenization. Round trip OK.

| read pattern | windows/s | MB/s |
|---|---|---|
| random, 1 row per `take` | 47 | 0.8 |
| random, 32 rows per `take` | 96 | 1.6 |
| random, 32 rows per `take`, 8 threads | 445 | 7.3 |
| contiguous 64 rows | 2,299 | 37.7 |
| sequential scan | 24,286 | 398 |

A 1B run on 8 GPUs needs about 100 windows/s (12.5 per rank). Fully random sampling (as
`Permute` does today) works with batched `take` and background prefetch threads: about
4.5× headroom on one reader. Block shuffling (contiguous blocks, 23× headroom on one
thread) is the fallback. Decision for step 4: fully random with batched prefetch.

## Paloma decontamination (Appendix C.1, read 2026-11-20)

Rules from the paper (arXiv 2312.10523v2, Section 3 and Appendix C.1):

- Match at the paragraph level, "newline separated spans of text", by exact match.
- Ignore evaluation paragraphs smaller than 13 Unicode-segmented tokens, and
  paragraphs composed only of punctuation, spaces and emoji.
- Remove whole training documents that contain any contaminated paragraph.
- The paper uses a Bloom filter (Dolma's) without giving its parameters.
- It forgoes decontamination of code (Dolma-100-programming-languages and The Stack).
- Reported removal rates are at most 2.753% (The Pile); C4 is 0.010%. Removal rates
  should be checked on new datasets.

Not specified by the paper, decided 2026-11-20:

| Open point | Decision |
|---|---|
| Token segmentation | UAX #29 word boundaries via the `regex` package (WORD mode). A token is any non-whitespace segment, so punctuation counts. `regex` must be declared in `pyproject.toml`; it is currently installed only transitively |
| "Only punctuation, spaces and emoji" | No letter (`L*`) or number (`N*`) character in the paragraph |
| Normalization | None: exact string match of the newline-split paragraph |
| Data structure | A set of 128-bit paragraph hashes instead of a Bloom filter: same matches, no false positives, tens of MB for millions of paragraphs |
| Splits | Both validation and test: the paper does not say, and both would inflate evaluation |
| Code sources | Not decontaminated, as in the paper; a per-source flag in its configuration. Confirm with the TA |
| Module location | `src/upwash/prep/` (preprocessing, separate from training-time `core`) |

## Plan

| step | behavior | where | status |
|---|---|---|---|
| 1 | Decontamination: paragraphs, Unicode token count, eligibility, `ContaminationIndex` | `prep/decontam.py` | Green (2026-11-21) |
| 2 | Encode documents and pack them into `seq_len + 1` windows | `prep/pack.py` | Green (2026-11-21) |
| 3 | Lance token windows: `write_windows`, `LanceWindows` (schema check, `len`, `read(indices)`) | `core/lance_windows.py` | Green (2026-11-22) |
| 4 | Per-fragment processing job (decontaminate, encode, pack, write fragments) and one commit job; option B | `experiments/` or `scripts/` (vibe-coded on agreement) plus a fragment writer in `core/lance_windows.py` | to design |
| 5 | Training reads Lance: `LanceWindowDataset`, `Permute`, `DataConfig(format="lance", version, shuffle_seed)` | `core/`, `config.py`, `builder.py` | Green (2026-11-22) |
| 6 | `MixtureDataset` and config for several sources (deferred until a second source) | `core/data.py`, `config.py` | deferred |

Prerequisites before step 3:
- A write test to our `lab7/<pair>/` path in `flock-datasets`, then delete it.
- Adding `lance` (and `flock` for credentials) to the Upwash environment. This is a
  dependency change and must be agreed first.

## Agreed Interface — Step 1 (2026-11-20)

```python
from upwash.prep.decontam import (ContaminationIndex, is_eligible_eval_paragraph,
                                  split_paragraphs, unicode_token_count)

split_paragraphs(text) -> list[str]          # split on "\n", drop empty spans
unicode_token_count(text) -> int             # non-whitespace UAX #29 segments
is_eligible_eval_paragraph(paragraph) -> bool  # >= 13 tokens and has a letter or number
index = ContaminationIndex.from_texts(eval_texts)  # one pass over an iterable of texts
len(index)                                   # distinct eligible evaluation paragraphs
index.is_contaminated(document) -> bool      # any paragraph matches exactly
```

## Agreed Interface — Step 2 (2026-11-21)

```python
from upwash.prep.pack import encode_document, pack_windows

encode_document(text, tokenize, *, bos_id, eos_id) -> list[int]
# [bos_id] + tokenize(text) + [eos_id]. `tokenize` is str -> list[int] and adds no special
# tokens (the write_token_shard convention).

pack_windows(documents, *, seq_len) -> Iterator[np.ndarray]
# documents: iterable of token lists. A lazy generator; yields uint32 arrays of seq_len + 1.
```

- Format `[BOS, text, EOS]` (user's choice 2026-11-21). It matches lab6's 205B pool and
  Flock's scoring, which prefixes each document with a start token. `main`'s existing
  `write_token_shard` writes `tokenize(text) + [EOS]` only.
- Window k of one call's stream is `stream[k*S : k*S + S + 1]`, the `PackedTokenDataset`
  slicing. Consecutive windows share one token, so each token after the first is a
  target exactly once.
- Option A, chosen over B (rows of S tokens joined at read time): one window is one Lance
  row. A sample is a single-row read, and rows written by different parallel jobs are
  independent. The cost is one duplicated token per window, about 0.024%.
- The leftover between documents is carried inside the generator. The final partial
  window is dropped, and callers count it as `N - (W*S + 1)`. This matches the existing
  local pool, which drops each `.bin` file's tail.

## Agreed Interface — Step 3 (2026-11-21)

```python
from upwash.core.lance_windows import LanceWindows, write_windows

rows = write_windows(uri, windows, *, seq_len, max_rows_per_file=..., storage_options=None)
table = LanceWindows(uri, *, version=None, storage_options=None)
len(table); table.seq_len; table.version
table.read(indices) -> np.ndarray  # uint32, shape (len(indices), seq_len + 1)
```

- Schema: `tokens: fixed_size_list<uint32, seq_len + 1>`, one window per row.
  Provenance (source, revision, tokenizer, decontamination counts) goes in the dataset
  card, not per row.
- `write_windows` consumes a lazy iterable in bounded batches, with `mode="create"` only:
  an existing dataset raises `OSError` and is never overwritten.
  - A window of the wrong length raises `ValueError` (`seq_len`).
  - No windows raises `ValueError`: an empty job output is treated as a pipeline bug.
  - It returns the number of rows written.
- `LanceWindows` checks that the `tokens` fixed-size-list column exists (`ValueError`
  otherwise), derives `seq_len` from the schema, and reports the opened version.
- `read` keeps the requested order and repeats, which Lance `take` does. It checks bounds
  itself (`IndexError`), because Lance raises unclear `OSError` and `OverflowError`
  there. An empty request gives shape `(0, seq_len + 1)`.
- Module: `core/lance_windows.py`. Training reads it, and the writer sits beside the
  reader so the schema is defined once; `prep/` jobs import it.
- Deferred to the parallel-job step: writing per-job fragments and committing them once.
- Dependency: the user added `pylance>=14.0.3` (Lance 14.0.3 in `.venv`).

## Decisions — 2026-11-22

- Baseline source: DCLM on Flock (`dclm` v1: 2,949,254,346 docs; about 1,208 tokens/doc and
  3.5T tokens in total). Paloma decontamination applies, since it is web text, not code.
- Code sources (e.g. starcoder) are not decontaminated, per Paloma C.1. Open risk: Paloma's
  `dolma_100_programing_languages` documents may overlap The Stack, so that source's BPB
  could read optimistic. Ask the TA.
- Step 4 output layout, option B: each job writes fragments only, and one commit job
  creates a single dataset version. This avoids opening thousands of per-job datasets at
  training start (about 0.7 s each on S3). The Lance APIs (`lance.fragment.write_fragments`,
  `LanceDataset.commit`) still need a scratch check on Lance 14.0.3.
- Step 4 may be vibe-coded as experiment tooling if the host agrees. It only calls the
  hand-written steps 1–3, outside `src/`, with tests for token accounting, applied
  decontamination and seeded fragment selection. Step 5 is hand-written (training path).
- Step 5 reuses `DataLoader`, `RankShard`, `Truncate`, `ConcatDataset` and PR #17's
  `CUDAPrefetchLoader`, whose worker thread already reads the next batch in the background.
  S3 credentials come from `flock s3 configure` plus `AWS_PROFILE`, so there is no `flock`
  dependency in Upwash. Batched reads (one `take` per batch) are deferred until an 8-GPU
  measurement. The estimate: per-sample reads (about 21 ms each) fit a 1B step (about
  330 ms) but not a 150M step (about 48 ms).

## Agreed Interface — Step 5 (2026-11-22)

```python
from upwash.core.data import Permute
from upwash.core.lance_windows import LanceWindowDataset

Permute(dataset, seed)                 # one fixed permutation of the whole pool, the same on every rank
LanceWindowDataset(uri, *, version=None)
len(dataset); dataset.seq_len
dataset[i] -> (inputs, targets)        # int64 tensors: row[:-1], row[1:]; negative indices allowed

DataConfig(root, pattern, format, seq_len, num_tokens, shuffle_seed=None, version=None)
# format "lance": root is the dataset URI; pattern is unused (""). version only for "lance".
# build_dataset: pool -> Permute(shuffle_seed) if set -> Truncate(num_tokens // seq_len)
```

- Shuffle before truncation, so a shorter budget reads a prefix of the same permutation,
  as on `experiment`. With `shuffle_seed=None`, storage order is unchanged, so existing
  configs keep their behavior.
- `build_dataset` rejects a Lance dataset whose `seq_len` differs from the config.
- A `version` with `npy`/`bin` raises `ValueError`, because local files have no versions.
- `to_dict()` now includes `shuffle_seed` and `version`. Its existing test was updated
  for the changed interface.

## Tests

`tests/unit/prep/test_decontam.py` (CPU, pure Python):

- Paragraph splitting: on newlines, with empty spans dropped.
- Unicode token counts under UAX #29:
  - `Hello, world.` is 4, so punctuation counts.
  - `don't stop` is 2, and `pi is 3.14 here` is 4.
  - The 7 Han characters of `我們今天去學校` are 7 tokens, without any spaces.
- Eligibility:
  - A 13-token paragraph is eligible; a 12-token one is not.
  - Long paragraphs of only punctuation, spaces or emoji (13–39 segments) are not.
  - One number makes a long symbol paragraph eligible.
- Matching:
  - A document is contaminated when any paragraph matches exactly.
  - Matches do not count inside a longer paragraph, after lowercasing, with changed
    whitespace, or for a strict prefix.
  - Short and symbol-only evaluation paragraphs never contaminate (`len(index) == 0`).
  - Distinct paragraphs are counted across texts. An empty index contaminates nothing.
  - A one-pass iterator is accepted, since Paloma is streamed.
- The expected counts were checked against `regex` WORD mode before writing the tests.

`tests/unit/prep/test_pack.py` (CPU, fake `tokenize`; S = 4 or 8):

- `encode_document`:
  - Gives `[BOS] + tokens + [EOS]`; an empty text gives `[BOS, EOS]`.
  - Calls `tokenize` once on the exact text.
- Windows:
  - Tokens 0..12 give `[0..4], [4..8], [8..12]`, and windows run across document
    boundaries.
  - A window needs S + 1 tokens, and the final partial window is dropped.
- Outputs are `uint32` arrays of shape `(S + 1,)` that keep id 128001.
- For random document lengths: W = (N - 1) // S. The windows, joined without their
  shared tokens, equal the stream prefix, and the dropped count is in `[0, S]`.
- Lazy: the first window comes from an infinite generator of documents.
- `seq_len` 0 and −4 raise `ValueError`.
- The tests were checked against a scratch reference implementation outside the repo:
  `14 passed`.

`tests/unit/core/test_lance_windows.py` (CPU, local Lance directories under `tmp_path`):

- A round trip of 10 windows: `uint32`, shape `(10, S + 1)`, with `len` and `seq_len`.
- Order and repeats are kept (`[7, 2, 7, 0]`). Indices 10 and −1 raise `IndexError`. An
  empty read has shape `(0, S + 1)`.
- 25 windows across files of 4 rows still read as one table.
- Writing streams straight from `pack_windows` over a one-pass generator and keeps id
  128001.
- A wrong-length window and an empty input raise `ValueError`.
- A second create raises `OSError` and keeps the first dataset.
- A table without `tokens` is rejected, and a pinned `version=1` is reported.
- The tests were checked against a scratch reference implementation outside the repo:
  `12 passed`.

Step 5 tests (CPU, local Lance directories):

- `tests/unit/core/test_permute.py`:
  - A seeded permutation of every sample.
  - The same seed gives the same order, and another seed gives a different one.
  - The length is kept, and an index past the end raises `IndexError`.
- `tests/unit/core/test_lance_window_dataset.py`:
  - A sample is the window shifted by one token, as `int64`, with negative and
    out-of-range indices handled.
  - `DataLoader` batches `(2,S),(2,S),(1,S)`.
  - `build_dataset(format="lance")`:
    - applies the token budget and rejects a budget larger than the data;
    - rejects a `seq_len` mismatch;
    - pins `version=1` after an append;
    - gives a shuffled prefix property and is deterministic.
  - Two `RankShard`s partition it.
- `tests/unit/test_data_config.py`:
  - `"lance"` is accepted, and both new fields default to `None`.
  - A Lance config may pin a version and a seed. A version on `npy`/`bin` is rejected.
  - `to_dict` includes the new fields.
- `tests/unit/test_build_dataset.py`:
  - A shuffled `npy` budget is a prefix of the same permutation; another seed differs.
  - No seed keeps storage order.
- The tests were checked against a scratch reference copy of `src/` outside the repo:
  `47 passed in 8.61s`.

## Progress

- 2026-11-20:
  - Flock datasets explored and the streaming benchmark run (above).
  - Paloma C.1 read; the open points were decided with the user.
- 2026-11-20, step 1, Red: `./test.sh tests/unit/prep/test_decontam.py` fails at collection
  with `ModuleNotFoundError: No module named 'upwash.prep'`, the intended Red.
- 2026-11-21, step 1, Green:
  - The user added `regex` to `pyproject.toml` and `uv.lock` and implemented
    `prep/decontam.py`.
  - Review of the drafts found:
    - `regex.split`'s list treated as one string.
    - `unicodedata.category` not called on the character.
    - An inverted letter-or-number check ("every" instead of "at least one").
    - `from_texts` missing `cls`.
    - `from_texts` hashing whole texts, because the `split_paragraphs` result was
      discarded.
  - All are fixed. `./test.sh tests/unit/prep/test_decontam.py` gives `18 passed`.
  - Full suite through `sbatch scripts/test.sbatch` (new CPU test launcher, as AGENTS.md
    requires): Slurm 820744 on 25a-hgpn008 gave `414 passed in 34.35s`.
- 2026-11-21, step 2, Red:
  - Interface agreed (option A, `[BOS, text, EOS]`).
  - `./test.sh tests/unit/prep/test_pack.py` fails at collection with
    `ModuleNotFoundError: No module named 'upwash.prep.pack'`, the intended Red.
- 2026-11-21, step 2, Green:
  - The user implemented `prep/pack.py`.
  - Review of the draft: the `while` loop sat outside the `for` loop. Packing then waited
    for all input, and the lazy test with an infinite document stream hung until the
    120 s timeout.
  - After indenting it, `./test.sh tests/unit/prep/test_pack.py` gives
    `14 passed in 0.29s`.
  - Full suite via `sbatch scripts/test.sbatch`: Slurm 820764 on 25a-hgpn004 gave
    `428 passed in 33.48s`.
- 2026-11-21, step 3:
  - The write path is `lab7/dxnn1u-asciibase64/`, and the S3 measurements are above.
  - The user added `pylance`.
  - Red: `./test.sh tests/unit/core/test_lance_windows.py` fails at collection with
    `ModuleNotFoundError: No module named 'upwash.core.lance_windows'`, the intended Red.
- 2026-11-22: merged `main` at `6142f34` (PR #17) and renumbered this task 028 → 033.
- 2026-11-22, step 3, Green:
  - The user implemented `core/lance_windows.py`.
  - Review fixes:
    - The first batch is now validated before Lance starts writing, because Lance wraps
      generator exceptions as `OSError`.
    - The row count comes from the returned dataset.
    - Fixed: an off-by-one bounds check, a column-name typo, and a loop that never
      fetched the next batch.
  - `./test.sh tests/unit/core/test_lance_windows.py` gives `12 passed`.
  - Full suite via `sbatch scripts/test.sbatch`: Slurm 839332 gave `458 passed in 66.73s`.
  - Limit: a wrong-length window in a later batch surfaces as Lance's `OSError`, not
    `ValueError`. Lance commits nothing in that case.
- 2026-11-22, step 5, Red:
  - `test_permute.py` fails at collection: `cannot import name 'Permute'`.
  - `test_lance_window_dataset.py` fails at collection: `cannot import name
    'LanceWindowDataset'`.
  - `test_data_config.py` gives `6 failed, 19 passed`: no `shuffle_seed`, `version` or
    `"lance"` yet.
  - `test_build_dataset.py` gives `1 failed, 9 passed`: no shuffling yet.
- 2026-11-22, step 5, Green:
  - The user implemented `Permute` (`core/data.py`), `LanceWindowDataset`
    (`core/lance_windows.py`), the `DataConfig` fields and checks, and the lance branch of
    `build_dataset`.
  - Review fixes: `Permute` stored no `dataset` and returned the index instead of the
    sample; an attribute-name mismatch in `LanceWindowDataset`; a `config.format` typo.
  - The four step 5 test files give `47 passed`.
  - Full suite via `sbatch scripts/test.sbatch -q`: Slurm 839703 gives 477 passed, with no
    failures, errors or skips. The doubled `-q` suppresses pytest's summary line, so the
    count is from the progress dots.
- Agreed split (2026-11-22): steps 1–3 and 5 (hand-written) go to one PR. Step 4
  (vibe-coded if the host agrees) goes to a separate branch from `feat/data-pipeline`.
- Next:
  - Open the PR for steps 1–3 and 5.
  - Step 4 is designed after the host confirms whether it may be vibe-coded. First check
    Lance 14.0.3 `lance.fragment.write_fragments` and `LanceDataset.commit` in a scratch
    script.
  - After step 4: an 8-GPU 150M smoke reading Lance from Flock S3, to decide whether
    batched reads are needed.
- Later refactor, after the new pipeline runs end to end:
  - Move the prep-time functions out of `core/data.py` into `prep/`: `load_dataset`,
    `load_dev_ids`, `prepare_token_shards`, `write_token_shard`.
  - Delete the unused `read_parquet_rows` and the obsolete `scripts/prepare_fineweb.py`.
  - Make `write_token_shard` use `encode_document`.


## DCLM 150M raw streaming baseline — 2026-11-23

- The experiment branch adds `scripts/train_dclm_150m.py` and
  `scripts/dclm_150m.sbatch`. It reads raw DCLM v1 with Flock's renewable
  credential process, excludes Paloma validation/test paragraph matches, and
  streams deterministic packed batches to eight ranks. This experiment uses
  branch-output residual scaling of `1/6` for both attention and MLP.
- The horizon is 228,881 updates and 29,999,890,432 non-padding tokens.
  Checkpoints include the completed step and next data cursor. All run
  artifacts are under `/work/asciibase64/upwash/dclm-150m/`.
- `sbatch --gpus-per-node=1 --cpus-per-task=4 --time=00:10:00 scripts/dclm_150m.sbatch --test`
  (845340) passed the initial four tests. The same resource overrides with
  `--preflight` (845341) read a text batch and tokenized one row from each
  pinned Lance snapshot. The Paloma split column is `_hf_split`.
- `sbatch --gpus-per-node=1 --cpus-per-task=8 --time=00:15:00 scripts/dclm_150m.sbatch --test tests/unit/prep tests/unit/components/schedulers tests/unit/test_adaptor.py tests/integration/test_ddp_training.py`
  (845350) passed 58 tests.
- The first eight-GPU smoke (845345) was cancelled after one failed rank
  blocked in NCCL communicator teardown and hid the original exception.
  Exception handling now logs the worker error before torchrun cleans up.
  Its dependent resume (845346) was also cancelled.
- `sbatch --time=00:20:00 scripts/dclm_150m.sbatch --run-id smoke-2 --stop-after 200`
  (845364) completed 200 updates and 26,214,400 tokens. The final 100 updates
  ran at 1.440M tokens/s, with training loss 8.5868 and Paloma validation
  subset BPB 3.6417. At that rate the training updates alone project to
  about 5 hours 47 minutes.
- `sbatch --dependency=afterok:845364 --kill-on-invalid-dep=yes --time=00:15:00 scripts/dclm_150m.sbatch --run-id smoke-2 --resume --stop-after 201`
  (845365) matched the checkpoint's next-batch hash and three peak LRs, then
  completed step 201 with 26,345,472 cumulative tokens and validation subset
  BPB 3.6410. The smoke checkpoint is `runs/smoke-2/latest.pt` under the
  experiment's work directory.
- The full run is on hold. The user asked to reuse the existing public
  `upwash.train.train` entry point. The experiment script already uses
  `Trainer.train` for the update loop, but duplicates the setup and
  run lifecycle in the public entry point. Next, align the extension points
  for streaming batches, the optimizer recipe, and checkpoint/resume.


### Public training entry point integration

- The DCLM script now supplies a per-rank stream, recipe factories, and
  checkpoint and evaluation hooks to `upwash.train.train`. The public entry
  point builds the runtime, model, DDP, optimizer and scheduler and calls
  `Trainer.train` once. WSD checkpoints save the next update index.
- `sbatch --gpus-per-node=1 --cpus-per-task=4 --time=00:10:00 scripts/dclm_150m.sbatch --test tests/unit/test_train.py -k public_train_uses_stream`
  (845381) produced the expected Red because `TrainingProgress` did not exist.
- `sbatch --gpus-per-node=1 --cpus-per-task=8 --time=00:15:00 scripts/dclm_150m.sbatch --test tests/unit/test_train.py tests/unit/test_train_ddp.py tests/unit/components/schedulers tests/integration/test_training_logging.py tests/integration/test_scheduled_evaluation.py tests/unit/prep`
  (845388) passed 103 tests.
- `sbatch --gpus-per-node=1 --cpus-per-task=12 --time=00:20:00 scripts/dclm_150m.sbatch --test tests/`
  (845394) passed 484 tests.
- `sbatch --time=00:20:00 scripts/dclm_150m.sbatch --run-id upwash-entry-smoke --stop-after 500`
  (845391) completed 65,536,000 tokens. With bounded 16-batch prefetch,
  the post-warmup intervals ran at 1.846–2.000M tokens/s. Rank 0 waited
  0.202 seconds for prefetched data across the entire smoke. The slowest
  steady interval projects to about 4 hours 31 minutes of updates.
- `sbatch --dependency=afterok:845391 --kill-on-invalid-dep=yes --time=00:15:00 scripts/dclm_150m.sbatch --run-id upwash-entry-smoke --resume --stop-after 501`
  (845393) matched the saved next-batch hash, restored all three LRs, and
  completed the next update for a total of 65,667,072 tokens.
- `sbatch scripts/dclm_150m.sbatch --run-id dclm-v1-150m-seed42` submitted the
  eight-H200, five-hour full run as 845412. Output directory is
  `/work/asciibase64/upwash/dclm-150m/runs/dclm-v1-150m-seed42/`.
- Slurm 845412 is running. Its first periodic checkpoint was written at
  step 5,000 to `latest.pt` (1,592,739,591 bytes). At that update it had
  processed 655,360,000 tokens, with training loss 4.1372 and 1.945M
  tokens/s over the preceding logging interval. The prescribed endpoint
  and `final.pt` remain pending.

### Flock logging and Lab 7 OJ fields

- The submitted training job writes `metrics.jsonl`. A separate lightweight
  `scripts/sync_dclm_flock.py` process backfilled it into
  [Flock run d845412](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d845412)
  and follows new records under the same run ID. It runs in the
  `upwash-flock-845412` tmux session without interrupting training.
- The Flock HTTP API read-back verified 137 training-loss points from
  step 100 through 13,700 and the corresponding 1,795,686,400 cumulative
  tokens in the run summary. Synchronizer output is in
  `/work/asciibase64/upwash/dclm-150m/logs/flock-845412.out`.
- The Lab 7 OJ reads `oj_total_tokens`, `total_tokens`, and `paloma_ppl`
  from the Flock run summary. The synchronizer sets `total_tokens` after
  Slurm reports completion and the final checkpoint and metric step exist.
  `eval/bpb` is the 128-document validation subset used for training
  diagnostics. It is separate from the final qualifying Paloma score.
- The first Paloma smoke (845487) restored the checkpoint but could not fetch
  the gated Hugging Face dataset. The retry (845491) staged Flock's copy of
  `allenai/paloma@65cd6fc59dba021b21db414fa5e8d7765ffbe5e6` and passed
  one pinned test document per task, covering 309 tasks and nine sources.
- `sbatch --dependency=afterok:845412 --kill-on-invalid-dep=yes scripts/eval_dclm_paloma.sbatch <run-dir>/final.pt --out <run-dir>/paloma-final --flock-run-id d845412`
  queued the full evaluator as 845506. It uses the saved model with Upwash's
  residual and logits scaling and writes Flock task and source results under
  the run directory. It publishes the mean of the nine source BPB scores as
  `paloma_ppl` per the Lab 7 macro BPB convention. For this single-pass
  DCLM stream, both token fields use the verified count in the final
  checkpoint. It reads the three summary values back from Flock after upload.
  The full evaluation and summary read-back remain pending.


### Spectral Muon and width-scaled decay

- New DCLM runs pass one Muon group at base LR `0.0017` with
  `adjust_lr_fn="spectral_unclamped"` and momentum `0.9`. AdamW retains
  `0.00272` and betas `(0.9, 0.99)`. Log the group LRs before Muon's
  internal shape adjustment.
- Following [Qiu et al., §3.4](https://proceedings.nips.cc/paper_files/paper/2025/file/bdcd9f6327db5877dee502cdec183159-Paper-Conference.pdf)
  and the [reference scheduler implementation](https://github.com/charliezchen/scaling-matrix-preconditioning/blob/main/train.py),
  apply independent decay `s(t) * c / d_model` before the parameter update,
  with the same WSD factor `s(t)` for the gradient update. At width 768,
  `c=0.0175` gives Muon peak decay `2.278645833e-5`. Treating the AdamW
  surface value `2.63e-5` as its own `c` gives peak decay `3.424479167e-8`.
- The in-flight baseline (845412) retains its recorded optimizer recipe.
  Resuming a checkpoint with its original group layout uses that recipe.
  Fresh runs now use spectral Muon.
- `sbatch --gpus-per-node=1 --cpus-per-task=4 --time=00:10:00 scripts/dclm_150m.sbatch --test -k optimizer_partitions`
  (845590) reproduced the intended Red because the old groups used
  `original` instead of `spectral_unclamped`. The first regression run
  (845593) had 39 passes and one reference comparison failure caused by
  PyTorch's default `weight_decay=0.1` in the test oracle. After setting the
  oracle's built-in decay to zero, the regression rerun (845596) passed all
  40 tests.
- The first eight-H200 smoke (845594) encountered a Flock S3 manifest read
  error before training. The retry (845601) on a different node completed
  200 steps and 26,214,400 tokens. The final metrics logged Muon peak LR
  `0.0017`, AdamW peak LR `0.00272`, and finite training loss `8.5488`.
  Command: `sbatch --exclude=25a-hgpn173 --time=00:15:00 scripts/dclm_150m.sbatch --run-id spectral-unclamped-smoke-retry --stop-after 200`.
  Next, use this recipe for fresh model runs and retain the original recipe
  for resuming 845412.


### Fresh spectral baseline with validation at each checkpoint

- Cancelled the original training (845412) and its dependent evaluation
  (845506) at the user's request. The original run logged through step
  52,000, and its most recent saved checkpoint is from step 50,000. Flock
  closed `d845412` and retained its history.
- A single callback saves and evaluates at steps 5,000, 10,000, and all
  subsequent checkpoint intervals, plus the terminal step. It evaluates
  the fixed 128-document Paloma validation subset and logs the result on
  the checkpoint's training step. The endpoint alone runs the full
  309-task Paloma test suite in a separate Slurm job.
- `sbatch --gpus-per-node=1 --cpus-per-task=4 --time=00:10:00 scripts/dclm_150m.sbatch --test -k validation_runs_once_per_saved_checkpoint`
  (845615) reproduced the intended Red. Step 5,000 saved a checkpoint
  without evaluating it. The checkpoint, trainer, and WSD regression
  `sbatch --gpus-per-node=1 --cpus-per-task=6 --time=00:10:00 scripts/dclm_150m.sbatch --test tests/unit/components/schedulers tests/unit/test_train.py`
  (845621) passed all 41 tests.
- `sbatch --dependency=afterok:845621 --kill-on-invalid-dep=yes --exclude=25a-hgpn173 scripts/dclm_150m.sbatch --run-id dclm-v1-150m-spectral-seed42`
  started fresh training as 845622. Its dependent endpoint evaluation is
  845623. Flock synchronization is running in `upwash-flock-845622`, using
  run ID `d845622`. The new output directory is
  `/work/asciibase64/upwash/dclm-150m/runs/dclm-v1-150m-spectral-seed42/`.
- The first fresh checkpoint (step 5,000) was saved after 655,360,000
  tokens and evaluated once. The Flock history API returned one point at
  that step for validation loss `3.405684790` and BPB `1.465683402`.
  Training is still running, and the full endpoint evaluation is pending.


### Standalone checkpoint validation — 2026-11-24

- The spectral baseline (845622) finished all 228,881 steps and
  29,999,890,432 tokens. The separate official Paloma job (845623) completed
  with nine-source macro BPB `1.123023455` and verified the OJ summary in
  [Flock run d845622](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d845622).
- `sbatch --gpus-per-node=1 --cpus-per-task=4 --time=00:10:00 scripts/dclm_150m.sbatch --eval-checkpoint <checkpoint.pt>`
  loads checkpoint weights, reconstructs residual and logits scaling, and
  reuses the in-training Paloma validation scorer. Flock supplies the pinned
  validation data; the checkpoint replay invokes no Flock evaluator.
- One-H200 replay of the spectral baseline's `final.pt` (850393) matched
  all of its in-training validation fields exactly. Loss `2.801663344`,
  BPB `1.205734445`, 218,850 tokens and 733,644 bytes.


### DataDecide 1B recipe replay — 2026-11-24

- Selected workbook 1B MacroRank 1–10 and the three released seeds at
  step 69,369. The manifest records the model commit for each of the
  30 checkpoints and the ordered Paloma v1 validation snapshot.
  It contains the same 128 documents and 733,644 bytes as the baseline.
- The scorer reuses Upwash validation with Ai2's native OLMo loader,
  EOS prefix, 2,048-token context and BF16 autocast. The isolated workspace
  environment uses Python 3.11.18, PyTorch 2.6.0+cu124, Transformers 4.50.3,
  ai2-olmo 0.6.0, NumPy 1.26.4, datasets 3.5.0, PyArrow 19.0.1 and pandas
  2.2.3. The loader imports datasets at runtime. Its NumPy pin requires
  compatible Arrow and pandas revisions.
- `bash scripts/submit_datadecide_paloma.sh <workbook> datadecide-1b-top10-20261124`
  submitted ten eval jobs (850550–850558 and 850567) and dependent ranking
  job 850569. The partition accepts nine active submissions and runs four
  at a time. The launcher resumed the partial submission after the
  first jobs freed slots, keeping the existing IDs.
- Outputs are in
  `/work/asciibase64/upwash/datadecide-paloma/runs/datadecide-1b-top10-20261124/`.
  All ten evaluation jobs completed and produced 30 seed results.
  Slurm 850569 passed both numerical and ranking tests, then wrote
  `ranking.csv` and `ranking.md`. Independent read-back checked model
  revisions, the common snapshot hash, all means and sample deviations.
  Falcon+CC (QC Orig 10%) ranked first with mean BPB 1.030950662. The
  report is a ranking of the selected recipes on this validation subset.


### DataDecide 150M training with confirmed Paloma early stopping

- Reuse the 150M spectral baseline through Upwash's training entry point.
  The recipes are Paloma replay ranks 1, 2, 3, 5 and 6. Rank 4 is the
  already-trained DCLM baseline.
- `sbatch scripts/dclm_150m.sbatch --prepare-datadecide <manifest>` indexes
  the exact files in the pinned Ai2 registry against the Flock DataDecide
  v1 Lance table. The initial resource request was rejected because it
  requested more than 12 CPUs per GPU. The corrected one-GPU, 12-CPU job
  850792 passed and wrote the manifest under
  `/work/asciibase64/upwash/dclm-150m/datadecide-top5/`.
- Reconstruct OLMo documents across Lance row boundaries, apply the existing
  Paloma decontamination, and encode with the baseline Llama 3.2 tokenizer.
  Each run shuffles its files with a fixed seed, scans the selected source
  positions once, and can restore the mixture from its checkpoint.
- Every 5,000 steps, save the checkpoint and run the fixed Upwash Paloma
  validation. At local BPB at or below 1.25, pause all ranks and run the
  full official nine-source Flock scorer on the saved checkpoint. End
  training at that step if official macro BPB is also at or below 1.25.
  Confirm the full suite at the token cap as well. The final checkpoint
  has a second filesystem name for the same bytes, and the Flock logger
  validates the terminal step, token count and matching scores before
  publishing the OJ fields.
- The Red job 850782 failed during collection because the recipe module
  did not yet exist. The Green job 850797 passed 31 targeted tests. Job
  850805 passed 14 tests, including rejection of mismatched Flock
  summaries and the check that the early stop consumes no further
  training batch. Both used the `--test` mode of
  `scripts/dclm_150m.sbatch`.

- Eight-H200 job 850802 completed 50 real updates, saved the checkpoint
  and evaluated the same 128 validation documents. Job 850811 restored
  the data cursor and scheduler, reproduced next-batch SHA-256
  `da409a818a31789223949f31dcb1513a23de217f5b7c34d3a77d356a8891611d`,
  and completed step 51.
- `bash scripts/submit_datadecide_training.sh datadecide-gate-20261124`
  submitted the five production recipes with eight H200s and a six-hour
  allocation each. The job IDs in rank order are 850822, 850823, 850824,
  850825 and 850830. The original rank-6 submission 850826 passed
  `sbatch --test-only` but could not dispatch because `32gpus` requires
  at least 17 GPUs. The account is restricted from other eligible
  eight-GPU queues. The replacement retains eight GPUs and queues in
  `8gpus`, which permits four concurrent jobs per user. All five
  production jobs are independent.
- The batch ledger is
  `/work/asciibase64/upwash/dclm-150m/datadecide-top5/datadecide-gate-20261124.tsv`.
  Flock synchronization runs in one tmux session per Slurm job. API
  read-back confirmed the first four training runs and the first three
  step-5,000 validation BPBs at 1.518925795, 1.543089046 and 1.515096853.
  Each has its corresponding checkpoint. The rank-6 job is queued.
- Full-score confirmation smoke 850817 completed the nine-source
  evaluator on the existing 150M baseline, verified the existing
  1.123023455 macro BPB and its qualification, and reused the result
  only after validating the checkpoint digest and progress. Production
  Paloma results and the final OJ summaries remain pending.


### Full-horizon DataDecide training

- Train each recipe to 228,881 steps (29,999,890,432 tokens) by default.
  The fixed validation subset runs at each 5,000-step checkpoint.
  The full nine-source Flock Paloma suite scores the final checkpoint.
  The previous BPB-gated behavior is available through `--early-stop`.
- The Paloma execution policy stays outside the checkpoint configuration.
  Resume restores the original schedule, optimizer, RNG and data cursor.
  The Flock sidecar can attach a replacement Slurm ID to the original
  Flock run and waits for recovery to reconcile the metric file before
  uploading new steps.
- Slurm test command
  `sbatch --gpus-per-node=1 --cpus-per-task=4 --time=00:10:00 scripts/dclm_150m.sbatch --test tests/unit/test_train_datadecide_recipes.py`.
  Job 851338 passed all 18 tests. The queued rank-6 job 850830 started
  with the new default through the existing entry point.
- The four earlier runs handed off at a recorded checkpoint. Ranks 1, 2
  and 3 resume from step 100,000 under jobs 851389, 851350 and 851357.
  Rank 5 resumes from step 95,000 under 851341. Each replacement retains
  the original Flock ID. The 8gpus concurrency limit queued 851389.
- The checkpoint cutover and endpoint monitor record replacement job IDs
  and verify each full checkpoint against the matching official result
  and Flock OJ metrics under
  `/work/asciibase64/upwash/dclm-150m/datadecide-top5/full-horizon-20261124/`.
- Flock read-back confirmed continued training after the three active
  checkpoint resumes and confirmed metrics for rank 6. The first
  post-cutover read-back saw d850823 at 100,700, d850824 at 100,300, d850825 at 95,900, d850830 at 4,400.
  Final Paloma and OJ results are pending.


### Dolma v1.7 150M baseline

- Read the pinned upstream source list and use the Flock Lance v1 training
  split under `dolma-v1_7/<source>/train` for all 19 sources. [Ai2 release manifest](https://huggingface.co/datasets/allenai/dolma/blob/7f48140530a023e9ea4c5cfb141160922727d4d3/urls/v1_7.txt)
- Interleave raw documents in proportion to source row counts, shuffle
  fragments deterministically within each source, and stream single-pass
  blocks. The resumable cursor records source row offsets and the
  document and token offsets inside the active block. The runner uses
  the existing Llama 3.2 tokenizer, Paloma decontamination, optimizer,
  model, batch, token cap and eval schedule.
- The first metadata probe used the source parent paths and was
  cancelled after finding the Lance tables under `/train`. The
  replacement preflight is 854623. Slurm 854615 passed 20 tests via
  `--test tests/unit/test_train_datadecide_recipes.py`.

- Preflight 854623 verified 19 pinned tables with 3,403,336,408 rows.
  Eight-H200 smoke 854624 completed 400 training updates and the
  checkpoint validation, with 2.67–2.74M tokens/s after the first 100
  updates. The smoke config differs from the previous 150M recipe only
  in dataset, recipe name and manifest digest.
- Production job 854652 is submitted for six hours on eight H200s and
  depends on checkpoint resume job 854625. The online Flock sync and
  endpoint verifier are launched. The run and validation status are
  recorded under `/work/asciibase64/upwash/dclm-150m/`.
- Resume 854625 restored step 400, reproduced next-batch SHA-256
  `d038e5b68567f41838ec99dd66f016aa589518d580c49f7156e7c3a575b6efc2`,
  and completed step 401. Production 854652 started with the identical
  verified config. Its Flock read-back confirmed step 100 and 13,107,200 tokens.
  The endpoint score is pending. [Flock run d854652](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d854652)


### Pile Uncopyrighted 150M on GB200 with FlashAttention-4

- Pinned the `cerulean-labs` Lance v1 training table at
  `s3://flock-datasets/pile-uncopyrighted/train` (177,009,652 text rows).
  The run uses the Dolma spectral recipe and its original 228,881 updates,
  29,999,890,432 tokens and Paloma schedule. The smoke config comparison
  found differences only in the dataset, recipe identifier, manifest digest
  and attention backend/version metadata.
- Slurm 858134 installed and imported native FlashAttention-4 4.0.0b41
  on GB200 SM100 with ARM64 Python 3.14, PyTorch 2.15.0+cu132 and
  Transformers 5.22.2. Slurm 858163 verified the Pile manifest.
- Slurm 858164 passed 22 targeted 150M/recipe/Paloma tests. Slurm 858170
  passed 12 recipe tests including the new Pile raw-stream resume case.
  Slurm 858167 checked FA4 BF16 outputs and Q/K/V gradients against FP32
  SDPA and profiled the compiled 150M objective. SM100 FA4 forward and
  backward kernels executed at batch 4, sequence 4,096. Single-GPU
  throughput was 262,630 tokens/s after warmup in that benchmark.
- Two-node, eight-GPU smoke 858165 completed 400 steps (52,428,800 tokens),
  with finite loss, a parameter update and local Paloma 3.307780788 BPB.
  Slurm 858176 exercised the official scorer at one document per task;
  the 2.530927052 macro BPB is a smoke result.
- First resume 858175 restored the step-400 metadata, but an inner shell
  quoting error in the new launch diagnostic caused `srun` to exit cleanly
  before starting torchrun. Corrected the quote and resubmitted as 858184.
  The corrected job completed step 401 on two GB200 nodes. The restored and
  consumed batch both hashed to
  `068bc0fa791e4785748546828e732c24c33e2b1b8efe359df03a98a1dec796ee`.
  Muon/AdamW learning rates matched the checkpoint at 0.0017/0.00272.
- `sbatch scripts/test.sbatch` (858182) passed all 501 tests. The separate
  OLMo environment initially failed because of undeclared Datasets and an
  incompatible PyArrow/NumPy pair. Slurm 858185 then passed the GPU and
  OLMo import check with the existing Datasets 3.5.0, PyArrow 19.0.1 and
  NumPy 1.26.4 pins.
- Full-horizon training was submitted as Slurm 858186 on `gb200_72gpu`
  for 12 hours, with run ID `pile-uncopyrighted-150m-fa4-seed42-20261125`,
  through `scripts/dclm_150m.sbatch --train-recipe`. The production config
  matches the validated smoke, and the production run reached step 1,200
  with loss 5.186025391 and 157,286,400 tokens. Official Paloma is scheduled in
  the training runner at the endpoint.
- After explicit authorization, submitted Flock synchronization and endpoint
  read-back as Slurm 858358. The Flock API confirmed the FA4 configuration
  and read back train loss 2.848101197 at step 18,800 and local Paloma
  1.426880830 BPB at step 15,000. Both Slurm jobs are running. Next action
  is endpoint checkpoint and official Paloma verification.
  [Flock run d858186](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d858186)


### Lab 7 BPB comparison — 2026-11-26

- Read the authenticated Flock project run table and selected histories.
  Joined BPB and token counts by step, using the logged tokens per step
  for sparse checkpoint logging. No training or evaluation job was
  submitted for this comparison.
- Our Dolma 150M run finished at 228,881 steps and 29,999,890,432 tokens.
  Its 128-document validation BPB was 1.230688; the official nine-source
  test macro was 1.073864. The comparable Dolma 150M run, with the same
  parameter count and approximately 30B tokens, scored 1.048768 on the
  official test, a 0.025095 difference. [Our run](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d854652) · [Peer run](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/dolma-v1_7-150m-30b)
- The short 150M Dolma runs have verified official endpoints at 2.001B
  and 2.999B tokens with BPBs 1.215644 and 1.164901. They used a
  4,194,304-token global batch, 100 warmup steps and a final 20% linear
  decay. The long comparison used 1,000 warmup steps. Upwash used
  131,072 tokens/step, 114 warmup steps and a final 40% power decay.
  Initialization and optimizer settings also differ, so the
  individual contributions are unresolved. [2B run](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/dolma-v1_7-150m-2b-warmup100) · [3B run](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/dolma-v1_7-150m-3b-warmup100)
- The shared Dolma recipe uses OLMo v1.7 token quotas and uniformly
  samples Paloma-clean documents within each source. The PreSelect
  recipe uses the same quotas with quality-based selection. Our stream
  weights sources by raw document counts and uses seeded fragment
  order with online decontamination. The configs do not isolate recipe
  composition from optimizer and parameterization.
- The closely matched 150M Dolma3-mix runs differ in dataset and
  shuffling. The Flesch warmup run first logged a nine-source BPB of
  at most 1.25 at 1.573B tokens; the baseline did so at 6.029B.
  At 2.883B tokens the scores were 1.209805 and 1.280827. Median logged
  training throughput for the Flesch run and our Dolma run was
  approximately 1.93M and 1.98M tokens/s. [Flesch run](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/vrpz47am) · [Dolma3-mix baseline](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/ujx3h127)


### Flock-only evaluation for new Lab 7 runs

- Submit new 150M DCLM and recipe runs with
  `bash scripts/submit_lab7_training.sh RUN_ID [training arguments]`.
  The launcher submits training, an independent one-GB200 evaluation
  worker and a Flock sync job. The five-recipe launcher uses the same
  submission path. Checkpoints default to a 5,000-step interval.
- Each snapshot has a step, token count and SHA-256 for its weights
  under `flock-eval/step-<step>/`. The worker exports a temporary HF
  model, runs the full official Flock Paloma test suite in FP32,
  records the nine-source score and releases the scored snapshot
  weights. Historical checkpoints keep their original resume policy.
- The original training run logs `eval/paloma_test_macro_bpb` and
  source BPBs against `eval/total_tokens`. The OJ summary requires the
  full-horizon checkpoint. A 228,881-step run has 46 expected reports.
- To restart a failed evaluation worker, submit
  `sbatch scripts/flock_checkpoints.sbatch RUN_DIR TRAIN_JOB`.
  Submit `scripts/sync_flock.sbatch RUN_DIR TRAIN_JOB --eval-job-id NEW_EVAL_JOB`
  after the previous sync job exits. The snapshot reports and Flock
  history supply the evaluation and publication cursors.
- Initial Dolma export verification 863342 and 863350 exceeded the
  original FP32 per-logit tolerance on ARM CPU and GB200 respectively.
  Verification 863357 compares the algebraic export in float64 while
  retaining the end-to-end FP32 BPB tolerance of 0.00001. The measured
  float64 maximum logit delta was 0.000017793.
- The first targeted Slurm test 863358 reported two failures. The old
  validation test used fresh-run arguments, and the Pile data fixture
  omitted the optional early-stop flag. The corrected targeted test
  863366 passed 24 cases via
  `sbatch --nodes=1 --gpus-per-node=1 --cpus-per-task=8 scripts/dclm_150m.sbatch --test tests/unit/test_flock_checkpoints.py tests/unit/test_train_datadecide_recipes.py`.
  Full regression job 863383 and the end-to-end smoke jobs verify the
  queue, exported model, and publication path.
- The first completed CLI score in 863357 exposed a task-inventory
  validator comparing dictionary keys against a dictionary. The
  corrected validator checks 309 names, dataset pins and the absence
  of document limits. Full suite 863401 passed 507 tests, and final
  targeted job 863409 passed 27.
- Dolma verification 863394 reproduced the original official score
  (1.0738636646327098) as 1.0738636659023415. DCLM smoke 863353
  saved steps 2 and 4. Worker 863354 and sync 863355 verified both
  scores. Restart jobs 863395 and 863396 verified the same two
  reports without scoring them again or duplicating Flock points.
  The short run published no OJ summary. [DCLM smoke run](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d863353)
- Pile smoke 863369 saved steps 600 and 1,200. Its first worker
  loaded the step-600 model before the training endpoint, then was
  interrupted. Replacement worker 863397 and sync 863398 used the
  saved snapshots and completed successfully. Flock API read-back
  verified the two scores at 78,643,200 and 157,286,400 tokens. [Pile smoke run](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d863369)


### Five-billion-token Paloma-shaped mixtures

- `scripts/paloma_mix_5b.sbatch` runs a single-node, 32-CPU build on
  `gb200_72gpu` using four ordered preparation workers. It uses the
  pinned Llama 3.2 tokenizer and excludes Paloma v1 validation and test
  documents and eligible matching paragraphs across all 16 sources.
- The corpus inventory commits token spools, duplicate ownership and
  per-unit cursors in source order. It grows the original pools to prove
  the renormalized native-only maximum among nonempty original sources.
  The 5B product follows the 16 original quotas, with the documented
  substitute sequence for shortages. Identical products share one
  publication. Lance windows, an unpadded tail, and a manifest are
  published under `/work/asciibase64/upwash/datasets/paloma-mix-5b-v1/`.
- Red 863560 failed collection because the module did not yet exist.
  Green jobs 863571 and 863603 passed four and eight tests respectively
  using `sbatch scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
  The tests include read-back of two small datasets, strict source
  quotas, repeatable output, restart recovery and retried transfers.
- Preflight 863575 completed after opening all 16 source plans and
  verifying 306,619 distinct held-out texts and 1,654,310 paragraph
  hashes. The publisher's RedPajama sample returned HTTP 401.
  Verification 863622 confirmed exact text and metadata parity for
  930,514 rows across all 11 shards of two public Hugging Face
  backups. The source catalog pins the ll922 backup for RedPajama.
  The same job matched all three splits of the pinned Hugging Face
  PTB mirror to the Nunes release cited by Paloma after discarding
  its explicit end-of-sentence markers. The build reads the 42,068
  training sentences only. [RedPajama backup](https://huggingface.co/datasets/ll922/RedPajama-Data-1T-Sample-Backup)
  [Penn Treebank mirror](https://huggingface.co/datasets/FALcon6/ptb_text_only)
  [Nunes reference](https://zenodo.org/records/3910021)
- The archive probes exposed non-seekable tar members, TwitterAAE's
  text column position, the Gab post wrapper, and broken 32-bit
  header offsets in the original Manosphere ZIP. The reader now
  uses bounded HTTP ranges for these published archives and verifies
  a matching local ZIP header before using a corrected offset.
  Targeted job 863633 had a test-interface failure when it expected
  a raw read to span blocks. The test now uses the buffered interface
  used in production. Job 863681 passed all 11 cases with
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
  Live verification 863679 read 250 training rows from each
  of the TwitterAAE, Manosphere, Gab, and 4chan archives.
- Smoke job 863655 decontaminated, tokenized, and verified a 1M-token
  Lance dataset built directly from the two Hugging Face mirrors.
  The output contained 750,000 RedPajama tokens and 250,000 PTB
  tokens, with both sources marked original in the manifest.
  Job 863747 exercised a real shortfall. It exhausted the PTB
  mirror at 1,135,578 tokens in that smoke run, verified a
  2,271,156-token original-only product, and filled a 4M-token
  product using the configured Dolma news substitute.
- Production job 863588 was requeued to load the pinned Hugging Face
  sources and updated archive parsers. Appending native feeds for
  untouched sources preserves the committed inventory and does not
  alter previously recorded feed indices. The job restored
  736,737,482 S2ORC tokens. It validates the full Lance stream
  before publishing either dataset. The final token counts are pending.


### Thirty-billion-token Paloma-shaped mixture

- The expansion leaves the published 5B datasets and status untouched.
  It reuses the original corpus inventory under the same exclusive lock
  and writes new artifacts to
  `/work/asciibase64/upwash/datasets/paloma-mix-30b-v1/`.
  The mixed output is repacked from the inventory using the enlarged
  quotas. The original and substitute document ownership stays fixed.
- The expanded native build finds the largest feasible integer allocation
  under largest-remainder rounding. It uses the same pinned sources
  and removes only original categories with proven zero supply.
  The filled build keeps the 16 original weights, preferring original
  data and applying the existing substitutes to remaining deficits.
  Proven substitute exhaustion can publish a larger `filled-max`
  product with its limiting capacities. A fully native 30B build
  publishes one product.
- Red job 864485 found the missing exact-allocation helper and reproduced
  the absence of shared-inventory expansion and partial-fill publication.
  Green job 864497 passed 34 cases with
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py tests/unit/core/test_lance_windows.py tests/unit/core/test_lance_window_dataset.py`.
  The checks cover exact 30B accounting, maximum fill, committed source
  offsets, immutable baseline manifests, and Lance read-back.
- Slurm job 864501 is queued on `gb200_72gpu` with one node and 32 CPUs.
  Its dependency is `afterok:863588`. The batch job receives
  `USR1` before each 12-hour limit and requeues from the committed
  corpus cursors. GB200 smoke job 864498 received the same signal,
  requeued once, and completed with a 3-token native product and
  a verified 14-token filled product. The full outputs are pending
  the dependency and the subsequent production build.

### Production publication recovery

- Baseline 863588 collected all 16 original pools. It failed during
  Lance publication when Arrow resumed the stream on a different thread.
  Dependent expansion 864501 was cancelled. The committed inventory
  retained 4,998,219,790 original tokens, including 1,135,500 PTB tokens.
- Red job 864692 reproduced the SQLite thread error by consuming
  successive parts of a publication stream on two threads. Publication
  now reads through a dedicated read-only connection while holding
  the exclusive inventory lock. Green job 864693 passed 35 tests with
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py tests/unit/core/test_lance_windows.py tests/unit/core/test_lance_window_dataset.py`.
- Baseline recovery 864695 completed with exit 0. The full Lance
  read-back verified 709,829,437 tokens in `native-max` and
  5,000,000,000 in `filled-5b`. The filled build contains
  1,220,703 windows and 512 tail tokens. PTB contributes 1,135,500
  original tokens and 6,862,900 substitute tokens. Expansion
  864696 started after the recovered build succeeded.

### Filled Paloma 5B 150M training

- The 150M runner reads the published `filled-5b` Lance v1 windows in
  packed order. The manifest pins the tokenizer and dataset digest.
  The checkpoint cursor records the next Lance window row. Batches
  use the existing eight-rank scatter, model, optimizer, and Trainer.
- The run uses one pass of complete global batches. The WSD schedule
  and Flock endpoint both use 38,146 updates and 4,999,872,512 tokens.
  The unchanged schedule ratios produce 19 warmup steps and 15,258
  decay steps. Official Flock Paloma runs at steps 5,000 through
  35,000 and at 38,146.
- Red 864826 found the missing Lance adapter and run horizon.
  Green 864836 passed 29 via
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_dclm_150m.py tests/unit/test_train_datadecide_recipes.py tests/unit/test_flock_checkpoints.py`.
  Preflight 864837 read real first and last complete 32-by-4,097 batches
  and verified the final window cursor 1,220,672.
- Submitted training 864843, official evaluation 864845, and tracking
  864846 via `scripts/submit_lab7_training.sh`. Training uses four
  GB200s per node across two nodes. The recorded model, optimizer,
  WSD ratios, precision, attention, seed, and global batch match the
  Pile FA4 run. Tracking confirmed online Flock run d864843.
  Training reached step 600 with finite loss.
  The final model and eight Flock reports are pending.
  [Flock run d864843](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d864843)

### Parallel source ingestion for the 30B build

- Slurm accounting showed about 2.5 CPU cores in use on the original
  32-CPU allocation. The mixer opened one compressed shard at a time.
- The opt-in `--source-workers` setting runs independent compressed
  shards in separate processes. Each process reads, decontaminates
  and tokenizes its shard with a bounded output queue. The main
  process commits batches in raw-row order within each shard group.
  The same inventory preserves global deduplication, source quotas,
  and committed shard cursors. Parallel collection can change the
  order of newly selected documents.
- Red 865142 reproduced the missing multi-shard option. Green 865147
  passed 15 cases via
  `sbatch --gres=none --cpus-per-task=10 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
  The new test verifies identical output with and without a restart
  and deduplication across shards.
- Replaced 864696 with 865152 on the same inventory after validating
  a 96-CPU allocation. The new single-node job reserves 128 GiB,
  uses up to 12 shard processes, and requests no GPUs. It retains
  Slurm time-limit requeue and the published native-only artifact.
- The first 96-CPU attempt started seven active S2ORC readers. Short
  samples ran at about 19M committed tokens per minute before an
  unexpected end of the eess tar stream. The mixer now batches up to
  eight prepared chunks per durable transaction and retries truncated
  tar input from its last prepared row. The final retry can read M2D2
  through verified HTTP ranges.
- Red 865219 reproduced the missing truncated-tar retry. Green
  865224 passed 16 mixer tests. Slurm 865152 was requeued on the same
  allocation after the fix, with 3,554,535,062 S2ORC tokens committed.
  Range probe 865232 read the same pinned eess archive through EOF,
  covering all 987,152 training rows. The resumed 96-CPU job passed
  its earlier failure offset and reached 3,576,076,104 S2ORC tokens.
  The first 75-second sample after the restart was 13.3M committed
  tokens per minute. End-to-end speedup is unverified.

### Paired 150M and 300M 30B runs

- The packed runner supports the 150M and 300M presets from the model
  specification. It uses base Muon LR 0.002 and Torch
  `spectral_unclamped`. The 150M reference for AdamW is 1.6 times the
  adjusted square Q/O projection LR. Both widths use 0.0032 for their
  tied embedding and RMSNorm AdamW group under μP. These parameters
  have one growing axis. The tied readout retains its inverse-width
  logit multiplier, and both independent decay coefficients use `c/d`.
- Red 866484 found the missing presets and spectral reference helper.
  Slurm 866494 passed 88 tests with
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_dclm_150m.py tests/unit/test_model_config.py tests/unit/test_train_datadecide_recipes.py tests/unit/test_flock_checkpoints.py`.
  These exercise both presets, the actual optimizer groups, the width
  transfer and the full-data training and Flock horizon.
- CPU preflight 866497 depends on successful completion of 865152
  and verifies the published `filled-30b` Lance input. Training
  866500 (150M) and 866505 (300M) depend on the preflight. Each requests
  two nodes with four GB200s per node and one pass of 228,881 steps.
  Flock evaluation and tracking jobs are 866501 and 866502 for 150M,
  and 866506 and 866507 for 300M. All jobs are pending the dataset.

### Gab range-read recovery for the 30B build

- Slurm 865152 stopped on a short Zenodo HTTP range after exhausting
  archive-level retries. The shared inventory retained 24,116,194,468
  tokens, and the previously published native-only artifact remained
  readable. The original paired training dependency was cancelled.
- Red 873450 reproduced a partial HTTP body. The archive reader now
  keeps the bytes already received and requests the remainder of the
  same verified range. Green 873489 passed 17 cases with
  `sbatch --gres=none --cpus-per-task=10 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
- Replacement builder 873498 retains 96 CPUs, 128 GiB, and 12 shard
  workers on the original inventory. CPU preflight 873499 waits for
  successful publication of the full `filled-30b` artifact.
  Replacement training jobs 873502 and 873507 depend on that preflight.
  Their official Flock evaluation and tracking jobs are 873503 and
  873504 for 150M, and 873508 and 873509 for 300M.

### Parallel archives and Flock substitute fragments

- The 30B builder prefetches four verified HTTP blocks ahead for the
  Gab and 4chan tar streams. It caches a bounded compressed prefix
  under the existing shared inventory. It also materializes fixed,
  row-indexed chunks atomically. Four processes can read and tokenize
  those chunks while the single inventory writer preserves committed
  order and cursor recovery. Cached chunks are seekable by raw row.
  Extending past the prepared prefix can require a local decoder replay.
- The compressed and row caches each cap persistent data at 2 GiB
  per archive and retain the existing scratch reserve. Warm-up 873805
  cached 512 MiB of Gab and 256 MiB of 4chan. Its identical 32 MiB
  Gab sample took 52.37 seconds with one reader and 20.23 seconds
  with four, with matching SHA-256.
- Flock fragment ingestion uses the existing process workers and
  limits concurrency to four for Lance feeds. Read-only benchmark
  873835 sampled 32,768 rows per source against the shared dedup index.
  Wikipedia took 34.606 seconds with one worker and 15.371 with
  four, with 21,636,189 accepted tokens. The C4 domain-filtered
  substitute took 22.890 and 14.389 seconds with the same 80,862
  accepted tokens. The C4 yield remains a material timing uncertainty.
- Initial test 873828 had a reversed fixture feed assignment. With
  the fixture corrected, 873839 passed 19 cases via
  `sbatch --gres=none --cpus-per-task=10 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
  The new cases cover cached archive replay, exact cursor accounting,
  and duplicate exclusion across Lance fragments.
- Requeued the production builder under the same Slurm job 873498.
  The full-dataset preflight 873499 and both training dependencies
  remained pending. The full output is still in progress.

### Concurrent sources in the 30B expansion

- The filled expansion can collect up to three sources concurrently on
  the existing Slurm allocation. Within each active source, the current
  12-worker allocation provides up to four shard workers. Native sources
  finish before substitute sources can claim documents from the common
  deduplication index. The native-only capacity calculation retains its
  original ordering.
- Each source owns its token spool and checkpoints its own row cursors.
  SQLite serializes document claims across sources, so duplicates in the
  same phase belong to the first committed source. Token quotas still
  use the configured proportions. URL-specific download locks isolate
  concurrent local staging.
- Slurm 874079 passed all 20 tests with
  `sbatch --gres=none --cpus-per-task=10 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
  A process barrier verifies concurrent encoding for two sources, and the
  shared inventory accepts their overlapping document once.
- Builder 873498 restarted from 24,148,378,532 committed tokens and
  dispatched Gab, 4chan, and C4. The production log confirmed all three
  started at their separate committed row positions with four workers
  per source. Preflight 873499 and both training jobs retained
  the original dependencies. The next checks are sustained throughput,
  substitute-phase progress, and the full 30B readback.

### C4 domain substitute stage profile

- Slurm 874135 and 874147 ran a read-only probe via
  `sbatch scripts/paloma_c4_io_probe.sbatch`. It checked 131,072 rows
  across four fragments of the pinned 249,866,663-row C4 mirror.
  Full-row reading and filtering took 1.64 seconds in the final run.
  Metadata projection followed by sparse text reads took 3.71 seconds
  and returned the exact same selected rows. The earlier run measured
  1.75 and 3.53 seconds, respectively.
- The final probe selected 1,581 documents. Paloma decontamination left
  1,564, and the shared inventory already contained 1,371 of those.
  Document hashing and decontamination took 0.014 and 0.037 seconds.
  The batch membership lookup took 2.695 seconds against the live
  inventory. Tokenization took 0.529 seconds for all clean documents
  and 0.246 seconds for the 193 absent from the inventory.
- These probe timings exclude production worker startup, writes, and
  cursor commits. The next optimization to benchmark is early lookup
  against a local exact hash snapshot, with the live inventory retaining
  final document ownership. The production substitute phase still needs
  a sustained end-to-end throughput measurement.

### Exact hash snapshot for the C4 domain substitute

- Export job 874176 uses bounded, indexed SQLite reads against the live
  inventory and atomically publishes the candidate snapshot. Each page
  contains committed document hashes. The export can miss concurrent
  inserts behind its scan position, which remain subject to the live
  uniqueness check. The file is bound to the inventory identity and inode.
- The domain-restricted C4 substitute worker can map a verified active
  snapshot and skip tokenization for documents it already contains. Raw
  offsets and duplicate counters include those skipped documents. The
  normal inventory transaction still claims and writes novel documents.
- Slurm 874200 passed 22 tests with
  `sbatch --gres=none --cpus-per-task=10 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
  The added checks cover a foreign inventory, duplicates committed after
  the snapshot, exact restart positions, matching token bytes, and
  limiting early deduplication to the host-selected feed.
- Export 874176 finished with 170,214,324 hashes and a 2.72 GB file in
  955.7 seconds. A/B 874192 ran
  `sbatch --dependency=afterok:874176 scripts/paloma_hash_snapshot_ab.sbatch /work/asciibase64/upwash/datasets/paloma-mix-5b-v1/.inventory`.
  It processed 3,509,827 rows across four full pinned fragments. Both
  versions wrote 13,119,236 tokens and matched on ordered document hash,
  token bytes, and raw cursor positions. Reading plus processing took
  117.506 seconds without the snapshot and 103.310 with it. The A/B used
  the live inventory for membership checks and isolated output writers.
- Extrapolating from these fragments to the full domain scan gives
  1,010.6 seconds of gross savings, against 955.7 seconds to export.
  Export ran concurrently with native collection. Promoted the validated
  file to the active name while builder 873498 was still collecting native
  sources. The upcoming substitute workers spawn from the current script
  on disk. The next check is `HASH_SNAPSHOT c4-100-domains/proxy/0` and
  sustained production throughput. The production commit batch remains 8.

### Recovery from the C4 Lance S3 timeout

- Builder 873498 loaded the active hash snapshot during the actual C4
  substitute phase. Native collection and every other substitute quota
  finished. A Flock S3 GET then exhausted Lance's retries at C4 feed 0,
  catalog unit 117. Lance wrapped the transport error in ArrowInvalid,
  which bypassed the existing resumable retry handler. The inventory
  retained 29,043,025,495 tokens, including 315,127,262 C4 substitute
  tokens from 87,147,386 scanned rows. The full manifest was absent.
- Red 875091 reproduced an unrecoverable error after the first good row.
  The source adapter now maps that narrow Lance S3 request failure to
  ConnectionError, so the existing retry starts at the next prepared
  row. Green 875093 passed 23 with
  `sbatch --gres=none --cpus-per-task=10 scripts/test.sbatch tests/unit/test_paloma_mix_5b.py`.
- Replacement builder 875099 uses the same inventory, active snapshot,
  and allocation. Preflight 875100 waits for its successful publication.
  The replacement 150M and 300M training jobs are 875103 and 875108.
  The corresponding official Flock evaluators and trackers are
  875104/875105 and 875109/875110. The old chain was cancelled before
  training began.
- Builder 875099 loaded the active snapshot, completed the blocked C4
  shard group, and resumed adding tokens. At 20:12 on 2026-11-27
  (Asia/Taipei), the inventory held 29,224,424,846 tokens. The C4 domain
  substitute had committed 496,526,613 tokens across 139,607,267 scanned
  rows. The full artifact and dependent preflight were still pending.

### 30B publication and paired training startup

- Builder 875099 scanned all 249,866,663 rows of the domain-restricted
  C4 substitute, then used the configured unrestricted C4 feed for the
  remaining quota. It published and verified `filled-30b` with exactly
  30,000,000,000 tokens at 20:48 on 2026-11-27 (Asia/Taipei).
- Preflight 875100 passed in 12 seconds. It loaded the first and last
  complete global batches, each shaped `(32, 4097)`, with a horizon of
  228,881 updates and 29,999,890,432 training tokens.
- 150M training 875103 and its Flock evaluator and tracker 875104/875105
  started successfully. Training reached step 3,800 by 20:53, and the
  tracker connected as Flock run `d875103`.
- 300M job 875108 failed on its first Inductor forward compilation.
  On node `25a-ggpn04`, the static Triton launcher reported CUDA driver
  error 301 while loading a cubin. Its evaluator and tracker stopped
  after the training failure. Re-submitted the same model, dataset,
  hyperparameters, and eight GPUs as job 875543. This invocation uses
  `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` and
  `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`. It was allocated nodes
  `25a-ggpn[06-07]` and logged step 100 at 20:53. Its replacement Flock
  evaluator and tracker are 875544 and 875545.

### 500M and 750M filled-30B runs

- The user approved the same filled-30B recipe at 500M and 750M on
  2026-11-28 (Asia/Taipei). The packed runner now exposes both Spec
  presets, with 498,731,520 and 745,749,760 parameters. Both use the
  published filled-30B Lance v1 manifest, 228,881 updates, 29,999,890,432
  training tokens, base Muon LR 0.002, and peak AdamW LR 0.0032.
- Red 879000 ran
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_dclm_150m.py -k 'packed_model_sizes or packed_30b_transfers'`.
  Both cases failed with `KeyError: '500m'` before the presets were added.
- The regression job is 879001, submitted with
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_dclm_150m.py tests/unit/test_model_config.py tests/unit/test_train_datadecide_recipes.py tests/unit/test_flock_checkpoints.py`.
  The two 200-update GB200 smokes are 879002 and 879003, gated on the
  regression job. They use the dynamic Triton launcher and disable
  Inductor caches, as in the completed 300M run.
- The 500M training, official Paloma evaluator, and Flock tracker were
  submitted as 879006/879007/879008. The 750M jobs are
  879011/879012/879013. Each training job waits for its own smoke and
  requests eight GB200s (two nodes), with 20-hour and 28-hour limits,
  respectively. Sidecars have 24 and 32 hours, respectively. The next
  check is successful smoke completion and finite full-run loss with
  the expected group LRs. The shared filesystem had about 61 GiB
  available before submission. The evaluator removes each snapshot
  after scoring, so track free space and queue depth during training.
- Regression 879001 passed all 88 cases. The 500M smoke 879002
  and the 750M smoke 879003 completed all 200 updates and wrote their
  checkpoints. Step-200 losses were 8.59446 and 8.60262, with
  938,586 and 827,939 tokens/s over the last 100 updates. Both reported
  Muon and AdamW LRs of 0.002 and 0.0032, respectively.
- Both original full runs started, and Flock trackers are running.
  Their two GPU evaluators are waiting on Slurm's
  `MaxGRESPerAccount` while both full runs occupy the account's
  available training GPUs. Shared free space after the smokes was
  about 45 GiB. Serializing the training runs would make GPUs
  available to drain the Paloma snapshot queue as training proceeds.
  Schedule changes are waiting for approval.
- The user approved stopping both original training jobs and
  resuming under one allocation per model. Jobs 879006/879011 and
  their pending evaluators were cancelled after confirming each
  atomic checkpoint at update 5,000 (655,360,000 tokens). The original
  trackers exited when their jobs stopped. The saved checkpoints,
  snapshot queues, and Flock runs were retained.
- `scripts/filled_30b_resume.sbatch` requests three four-GPU GB200 nodes.
  Two nodes run the existing eight-rank trainer. The third runs a
  single-task Paloma worker with one GPU bound. The parent waits for
  both steps and stops the sibling on failure. The worker can use
  the training completion marker while the parent allocation is
  still active. The CPU tracker follows the same Slurm job for
  training and evaluation and reopens the original Flock run.
- Regression 879049 passed 89 cases via
  `sbatch --gres=none --cpus-per-task=4 scripts/test.sbatch tests/unit/test_dclm_150m.py tests/unit/test_flock_checkpoints.py tests/unit/test_train_datadecide_recipes.py tests/unit/test_model_config.py`.
  Both three-node shapes passed `sbatch --test-only`.
- Combined 500M job 879052 restored 5,000 updates with Muon/AdamW
  LRs 0.002/0.0032. Slurm placed its training step on nodes
  25a-ggpn01/02 and the Paloma step on 25a-ggpn03. Tracker 879053
  confirmed resume of `d879006`. Combined 750M job 879054 depends
  on successful completion of 879052. Tracker 879055 will resume
  `d879011`. Next verify Paloma score publication and snapshot
  removal on the resumed 500M run.
- On the resumed 500M run, the first Paloma score was published
  for update 5,000 and read back from Flock with 655,360,000 tokens
  and macro BPB 1.347858327088238. The worker removed its 1,994,965,685
  byte evaluation weight file. Training reached update 9,900, with
  loss 3.24839 and about 822,490 tokens/s in that logging interval.
  The full 500M endpoint and 750M startup remain pending.
- While 750M resume 879054 waits for 500M, its existing step-5,000
  snapshot was submitted for official Paloma evaluation as job 879080,
  using one GPU from the remaining account quota. The resumed 750M
  worker reuses a completed score, and tracker 879055 will sync it to
  the original Flock run when 879054 starts.

### H200 and FA3 migration for the filled-30B runs

- The user requested that both trainings move to `h200_256gpu` and
  switch from FA4 to Upwash's FA3 wrapper. Each H200 training uses
  eight GPUs on a single node; each Paloma evaluator uses a separate
  one-GPU H200 job. The configuration gate allows only the explicit
  FA4-to-FA3 migration and the associated Torch version change. It
  still checks the same dataset, model, optimizer, batch, schedule,
  seed, and planned horizon before restoring state.
- H200 preflight 879093 ran
  `sbatch --job-name=filled-30b-fa3-preflight --gpus-per-node=1 --cpus-per-task=8 --time=00:25:00 scripts/filled_30b_h200.sbatch --preflight`.
  It passed 21 unit cases and compiled and ran FA3 forward/backward
  with 4,096 tokens for both head configurations. The x86 runtime
  uses Torch 2.14.1+cu130. GB200 used Torch 2.15.0+cu132.
- H200 750M training/evaluation/tracking are 879097/879098/879099.
  The trainer restored update 5,000 and the tracker resumed
  `d879011`. The H200 evaluator waits for standalone GB200 eval
  879080 to finish so both workers cannot evaluate the same snapshot.
- H200 500M training/evaluation/tracking are 879100/879101/879102.
  Training waits for the GB200 allocation 879052 to exit. The next
  action is to confirm a complete step-20,000 checkpoint before
  stopping that allocation, then verify both H200 loss streams.
- GB200 879052 was stopped after its atomic update-20,000
  checkpoint. H200 879100 restored all state from update 20,000
  (2,621,440,000 tokens), resumed `d879006`, and reached update
  20,500 with loss 3.06229 and 808,984 tokens/s in that interval.
  H200 879097 reached update 7,300 with loss 3.28995 and 535,700
  tokens/s. Both logged base Muon/peak AdamW LRs 0.002/0.0032.
- Both training allocations (eight H200s each) and both one-GPU
  evaluators are running concurrently on `h200_256gpu`. The old
  dependent GB200 resume was cancelled by Slurm. Standalone 750M
  Paloma job 879080 completed, and Flock read-back verified the
  update-5,000 macro BPB of 1.32868617963877. The latest verified
  500M Paloma score is 1.209287237658861 at update 15,000. The
  next check is the first Paloma result produced by a H200 worker
  and continued checkpoint queue capacity.
- On 2026-11-28, Slurm marked both H200 trainers and both
  evaluator/tracker pairs failed within 20 seconds, at
  17:10:50–17:11:10 Asia/Taipei. The 500M trainer 879100 logged
  CUDA `cudaErrorContained` in the NCCL watchdog at 17:11:03
  on 25a-hgpn100 after logging update 130,500. The driver reports
  invalid peer-GPU memory access over NVLink or a hardware error.
  Node driver logs are needed to distinguish the actual trigger.
  The 500M tracker reported evaluator 879101 failing earlier.
  The 750M trainer and both evaluator logs terminate without a
  Python traceback, so the 750M root cause and any common
  infrastructure cause are unconfirmed.
- ZIP checkpoint metadata remains readable at updates 130,000
  (17,039,360,000 tokens) and 80,000 (10,485,760,000 tokens).
  The 750M 80,000 training checkpoint exists without its
  evaluation snapshot. Last scored Paloma checkpoints were
  105,000 and 65,000. There were seven queued weight files and
  about 18 GiB free on the shared filesystem at diagnosis.
  No jobs were submitted for this diagnosis.

### H200 recovery after the 17:11 interruption

- On the user's request to continue, both training resumes were
  submitted on `h200_256gpu` using the same FA3, eight GPUs per
  model, base Muon LR 0.002, peak AdamW LR 0.0032, and full
  228,881-update horizon. Each excludes the previous training and
  evaluator nodes. They reuse the original run directories and
  resume Flock IDs `d879006` and `d879011`.
- With 18 GiB shared space and seven queued weight files at
  submission, five independent Paloma evaluations were queued
  first. For 500M, 880233/880234/880235 score 110,000/115,000/120,000.
  For 750M, 880239/880240 score 70,000/75,000. The evaluator
  removes its weight file after a valid score. Flock will
  import completed scores in order when its tracking job restarts.
- The 500M training/evaluation/tracking chain is
  880236/880237/880238, resuming from 130,000. The 750M chain is
  880241/880242/880243, resuming from 80,000. Each trainer requires
  successful completion of its own pre-resume evaluations. The
  resumed 750M trainer is expected to enqueue the missing
  update-80,000 evaluation snapshot. Verify load, resumed
  optimizer updates, and Flock read-back.
- All five pre-resume evaluations completed. The 500M trainer
  880236 restored step 130,000 and reached 135,100 with finite
  loss 2.57838. Its evaluator and tracker are 880237/880238.
- The first 750M resume 880241 loaded the dataset on 25a-hgpn162,
  then stalled before the resume marker or any optimizer updates.
  The checkpoint remained untouched. Replaced the attempt with
  880309/880310/880311, excluding that node and enabling NCCL
  initialization diagnostics. NCCL initialized on 25a-hgpn044,
  restored step 80,000, published its missing Paloma snapshot,
  and reached step 80,200 with finite loss 2.66920.
- Both original Flock runs resumed. Read-back verified the
  five recovered Paloma observations, through step 120,000
  (500M macro BPB 1.03464551887) and step 75,000
  (750M macro BPB 1.02882302415). Both full-horizon jobs and
  their current evaluators are running. Shared free space was
  about 16 GiB at the last check. Next verify the endpoints and
  keep the remaining snapshot queues within the shared capacity.

### Filled-30B 20B convergence checks and scheduler fork

- Two fresh 500M runs test convergence at Muon base LRs 0.0025
  and 0.0030 (AdamW peaks 0.0040 and 0.0048). Each retains peak LR
  after 76 warmup updates. A fresh 150M run uses Muon 0.0020
  and AdamW peak 0.0032 and stops after update 91,553 at
  12,000,034,816 tokens. Both child runs restore that checkpoint,
  optimizer, scheduler step, per-rank RNG and exact next batch.
  Normal LR decay starts at update 91,554 and reaches zero at
  152,587. The other child holds the peak LR to the endpoint.
- Every endpoint uses the published packed order, 152,587 updates,
  and 19,999,883,264 tokens. All jobs use H200/FA3, eight ranks,
  context 4,096, global batch 32, BF16 and seed 42. Weight-decay
  multipliers follow the original 20B WSD curve in every run.
  Paloma scores the shared segment once, including the fork
  checkpoint, and each child starts its score history after the fork.
- H200 preflight 881828 ran
  `sbatch --job-name=filled-20b-fa3-preflight --gpus-per-node=1 --cpus-per-task=8 --time=00:25:00 scripts/filled_30b_h200.sbatch --preflight`.
  It passed 23 regression cases and compiled FA3 forward and backward
  for the model head configurations. The eight-rank fork smoke is
  881832 and gates the production 150M prefix.
- Slurm training/evaluation/tracking IDs are 881833/881834/881835
  for 500M LR 0.0025 and 881836/881837/881838 for 500M LR 0.0030.
  The 150M shared prefix is 881839/881840/881841, normal-decay
  child 881842/881843/881844, and fixed-LR child 881845/881846/881847.
  The 500M runs are sequential behind Paloma completion. The 150M
  family sequences its shared stage and two children the same way.
  The two model families can run concurrently.
- Eight-H200 smoke 881832 passed via
  `sbatch --job-name=filled-20b-fork-smoke scripts/filled_30b_h200.sbatch --fork-smoke`.
  The prefix stopped at update 8. Both children restored the same
  checkpoint and verified the same next-batch hash. The normal
  child finished at update 12 with Muon LR 0 and finite loss
  11.580793. The fixed child finished with Muon LR 0.002 and
  finite loss 11.562038. The short-run losses are functional checks.
- Production 881833 confirmed the 152,587-update horizon and
  ran through update 700 with finite loss 5.60049 and Muon/AdamW
  LRs 0.0025/0.0040. Production 881839 confirmed the same
  scheduler horizon and logged step 100 at 0.0020/0.0032.
  Remaining jobs are queued behind their upstream Paloma runs.
  Next verify checkpoint scoring, branch starts and full endpoints.
- After the user freed shared disk capacity and requested
  concurrency, available space was 3.5 TiB. Slurm rejected two
  in-place dependency updates on the still-pending 0.0030 run.
  It was replaced by 882007/882008/882009 with the same run
  directory, configuration and 20B horizon. Old jobs
  881836/881837/881838 were cancelled before they started.
  The new training, evaluator and tracker started on
  `h200_256gpu` alongside the existing 0.0025 run.
  Job 882007 reached update 100 with finite loss 10.66173,
  Muon LR 0.003 and AdamW LR 0.0048, and tracker 882009
  connected to Flock `d882007`. Job 881833 remained active
  and had reached update 21,200. Both use eight H200s.

### Filled-30B 150M replay treatments

- The user deferred 1B and requested 150M T0–T4 with 40% WSD
  power decay. The 5B horizon is 38,146 updates and 4,999,872,512
  physical tokens. Muon base LR is 0.003 and AdamW peak LR is
  0.0048. Warmup has 19 updates, decay begins at update 22,889,
  and T4 begins replay at update 34,333.
- Recalculated replay placement for 40% decay. T1–T4 each use
  3,814 replay updates (499,908,608 tokens) and the same fresh
  token count of 4,499,963,904. The proposed common replay source
  is each run's 5j-th fresh batch for replay batch j. Verified
  that those batches precede their replay positions across all
  four schedules. The earlier stride of seven would fail causality
  in T2 with this shorter stable phase.
- Existing runner starts T0 under the full 5B schedule but stops
  first at update 22,888 to preserve the T3 source state. T0
  training/evaluation/tracking are 886939/886940/886941. No replay
  or 1B jobs were submitted. Auto-review required explicit approval
  to edit the production replay runner, checkpoint logic and Flock
  token accounting. Next retain the T3 checkpoint, continue T0
  through the T4 source step, and implement the replay path if
  authorized.
- The user explicitly authorized the 150M replay, checkpoint and
  Flock changes after selecting 40% decay. The runner now has
  deterministic replay over Lance windows, saves T0 fork checkpoints
  at 22,888 and 34,332, and records separate fresh/replayed counters.
  The Flock summary validates the counters and publishes discounted
  `oj_total_tokens` and `paloma_bpb`.
- H200 preflight 886951 passed 26 cases via
  `sbatch --job-name=filled-5b-replay-preflight --gpus-per-node=1 --cpus-per-task=8 --time=00:25:00 scripts/filled_30b_h200.sbatch --preflight`.
  It checks replay availability and common source order, Lance resume
  order, and the Lab 7 summary. Full eight-GPU replay smoke 886959
  verifies the staged fresh continuation and both branch restores.
- T0 fresh continuation/evaluation/tracking are 886960/886961/886962,
  waiting for the prefix tracker and smoke. The tracker will reopen
  `d886939`. T1 is 886963/886964/886965 and T2 is
  886966/886967/886968. T3 is 886969/886970/886971 and T4 is
  886972/886973/886974. Both forks wait for the T0 continuation
  to finish preserving its checkpoints. No 1B jobs were submitted.
- Eight-GPU smoke 886959 passed via
  `sbatch --dependency=afterok:886951 --job-name=filled-5b-150m-replay-smoke --time=01:00:00 scripts/filled_30b_h200.sbatch --replay-smoke`.
  All five treatments completed 40 updates. T0 counted zero replay;
  T1–T4 each counted 524,288 of 5,242,880 tokens as replay.
  The smoke restored the staged T0 checkpoint, then restored both
  replay forks from real immutable milestones.
- On the user's request to overlap T1–T4, replaced the old pending
  T0/T3/T4 chains. CPU gate 886985 waits for prefix 886939 and the
  smoke, retains step 22,888, and retires the prefix tracker before
  T0 reopens the original Flock run. The prefix Paloma evaluator
  886940 keeps working. T0 continuation is 886986/886988/886989.
  T3 886990/886992/886993 starts after gate 886985. T4
  886995/886997/886998 starts after CPU gate 886994 sees the
  atomic step-34,332 checkpoint from 886986, without waiting
  for T0 completion. T1 and T2 keep their original allocations
  886963 and 886966. The next check is production fork overlap.
- Production overlap was confirmed on 2026-11-30. T0 and
  T3 both restored update 22,888, and the T0 tracker resumed
  `d886939`. Gate 886994 retained no GPUs and released T4 when
  update 34,332 was preserved. T4 restored that checkpoint
  under job 886995 at 15:54 Asia/Taipei while T1 886963,
  T2 886966 and T3 886990 were all running. Each used eight
  H200s on a separate node. Both fork snapshots are retained.
  Next verify the final Paloma and discounted token summaries.

### Paloma mixture and token budget

- Added capacity-constrained deterministic repacking, validation
  scoring, checkpoint-preserving longer runs, and Olmix-style
  mixture and size/token fits for the existing filled-30B corpus.
  The [experiment guide](../experiments/paloma-mixture/README.md)
  records the training recipe, data and validation provenance,
  decision rules, and the manual 1B launch command.
- Slurm probes 887339 and 887340 each completed 800 750M updates.
  Eight H200s sustained about 535k tokens/s and eight GB200s
  sustained about 745k tokens/s. The latter is the final planning
  partition. Slurm resource dry runs accepted the 1B fallback.
  No 1B training or benchmark job was launched.
- Validation stage 887372 could not reach the Lance mirror from
  its H200 node. GB200 retry 887405 reached the mirror and found
  that Penn Treebank validation was a single concatenated document.
  Splitting its contiguous lines into disjoint blocks allowed GB200
  stage 887412 to freeze folds of 438 and 436 records across nine
  suites. Cancelled dependent jobs for those failed stages had
  performed no training.
- Slurm regression 887446 passed 33 cases via
  `sbatch --job-name=paloma-mixture-fit-checks scripts/paloma_mixture_cpu.sbatch check`.
  Swarm jobs 887413 and 887414 use four distinct eight-GPU nodes
  each. The first eight runs scored all three scheduled updates;
  p00 scored 1.470556 on fold A at 599,916,544 tokens. Baseline
  calibration pack 887423 completed and 750M calibration 887424
  advanced with finite loss. The cross-partition p00 control is
  887476. Fit job 887426 gates refinement dispatch 887503.
  Next verify held-out errors, checkpoint extensions, and the
  matched 750M comparison before writing the selected 1B recipe.
- Both swarm allocations completed in 24m18s or less. Fit 887426
  used 28 mixtures and held out four. The 600M held-out macro
  BPB MAE was 0.01002. p18 scored 1.458320 versus p00 at
  1.470556. Refinements 887546 and 887547 verified their
  step-2,747 batch hashes and resumed at Muon LR 0.003.
  Proposed-mixture refinement 887548 started from scratch.
- Full regression 887557 passed 548 tests via
  `sbatch --job-name=paloma-mixture-regression scripts/test.sbatch`.
  Flock backfill/live tracker 887567 opened the
  `paloma-mixture-dev-20261130` group in `lab7-data-curation`.
  It verified all 32 proxy summaries, the bridge, both
  throughput probes, and all three 1.5B refinements. The active
  750M baseline training history is visible in Flock. Report
  887570 posted the held-out diagnostics to `pm-search-20261130`.
- At 1.5B, fold B macro BPB was 1.386936 for p00,
  1.384635 for p18 and 1.340355 for the model-proposed
  `opt` mixture. The matched 750M comparison is 887424
  versus 887597. The two 60M seeds per mixture use 887598,
  887599, 887601, and 887603. Gate 887605 waits for the
  completed calibration pair and 60M anchors before extending
  the better 750M mixture to 4B.
- Optimized calibration 887597 inherited an x86 Python path from
  its H200 dispatcher and failed during ARM PyTorch import. The
  experiment launcher now constructs each platform's Python path
  from a clean environment. Replacement 887615 started normal
  FA4 training with finite losses. Anchors 887599 and 887601
  stopped before their first metric after shared Triton cache
  errors. Their startup configs were preserved. Replacements
  887616 and 887617 used node-local caches and completed. Gate
  887618 replaced invalid dependency 887605.
- Baseline 887424 completed in 47m22s, including 43m47s of
  training. The exact horizon was 1,999,896,576 tokens.
  Flock read-back confirmed final dev macro BPB 1.206472 on fold A
  and 1.247221 on fold B. All four 60M anchor summaries also
  passed Flock read-back.
- Optimized 750M calibration 887615 reached 1.173412 on fold A
  and 1.203390 on fold B in 47m39s. Paired fit 887809 reported
  0.02277 calibration MAE, above the preselected 0.02 threshold.
  The matched fold B gain of 0.04383 BPB supports the
  empirically selected, source-limited 5,121,114,112-token
  mixture. CPU jobs 887856 and 887882 verified its packed
  manifest and [manual handoff](../experiments/paloma-mixture/optimized-1b.json).
  The user has the launch command. Slurm dry run 887878 verified
  the requested GB200 resources. No 1B job was submitted.
- Initial 4B extension 887855 inherited the dispatcher's 32 GiB
  step memory despite a larger job allocation. Slurm reported a
  host-memory OOM before the first update. Replacement 887875
  cleared inherited step overrides, allocated 128 GiB per node,
  verified the next-batch hash, restored update 9,155 and
  emitted finite training losses. Final report jobs 887876 and
  887877 wait for the extension. A redundant materialization
  raced with the first verified publish and exited at atomic
  rename; the published dataset was valid. The packer now
  verifies and reuses matching data in that case.
- Extension 887875 completed in 1h05m23s and reached fold A/B
  BPB 1.109024/1.133620 at 3,999,924,224 tokens. Its pre-extension
  fold A prediction was 0.02473 BPB low. Final fit 887876
  retained the packed 5.121B handoff. The unqualified diagnostic
  crossing was 2.5B tokens. The final observation export has
  139 scored checkpoints/folds. Tracker 887567 verified all
  45 research runs and report 887877 posted the 4B extrapolation
  error and final budget. The rerun of the targeted regression
  suite passed 33 tests as 887889.
- The user revised the official Paloma target to BPB ≤ 1.0.
  CPU fit 888333 reused the 139 validation observations with
  `--target-bpb 1.0 --fallback baseline`. Neither candidate
  crossed the new guarded threshold, and calibration failed
  its reliability gate. The conservative handoff uses
  29,999,890,432 tokens from the original filled-30B manifest.
  Handoff 888334 published the configuration, report 888335
  logged the new decision under a separate Flock run, and
  regression 888336 passed 33 tests. The historical 750M LR
  0.002 run first reached 0.99930 at 17.69B and ended at
  0.93649 at 30B. Its official scores were checked for context.
  Training remains with the user via
  [the BPB ≤ 1.0 configuration](../experiments/paloma-mixture/bpb-1p0-1b.json).

### Direct Flock stream mixture comparison

- The [experiment guide](../experiments/paloma-mixture/README.md#direct-flock-stream-comparison-for-bpb--10)
  records the pinned input, deterministic no-repetition stream,
  32-mixture design, and matched 750M decision rule.
- Regression job 888577 ran
  `sbatch --partition=gb200_72gpu --job-name=paloma-flock-check scripts/paloma_flock_study.sbatch check`
  and passed 36 tests. Stream coverage includes exact batch quotas,
  source exhaustion, resume with prefetch, and checkpoint branching.
- Source audit 888563 gates H200 checkpoint smoke 888564 and Flock
  tracker 888582. H200 allocations 888579/888580 each request 16
  eight-GPU nodes and wait for the smoke and regression checks.
  Dispatcher 888581 waits for both allocations. The next verification
  is a real resumed batch hash before live proxy training.
- Slurm 888589 passed 37 cases, including the signed paired
  comparison rule. Source audit 888563 indexed 306,619 Paloma
  documents and 1,654,310 eligible paragraphs and estimated all
  eight capacities. It exited during the dense draw because the
  concentration-8 natural prior produced fewer than eight feasible
  draws in 20,000 attempts. Recipe job 888603 reused the saved
  audit, increased the rejection-sampling limit, and generated all
  32 manifests with four held-out mixtures. Replacement H200
  smoke is 888604, proxy allocations are 888606/888607, refinement
  dispatcher is 888608, and the online tracker is 888609.
- Smoke 888604 verified the next batch at step 150 and trained
  through step 195. The separate step-180 branch failed when the
  Flock API returned HTTP 502 during source setup. The streaming
  source opener now retries transient gateway and transport
  failures. The branch-only retry 888635 restored step 180 at
  Muon LR 0.003, matched the saved next-batch hash, and reached
  step 195 with the same final data-batch hash as the parent.
  Regression 888634 passed 39 cases, including HTTP 502 retry
  and HTTP 403 propagation.
- The released proxy jobs are 888636/888637 and dispatcher is
  888638. The first started at 21:14 Asia/Taipei with 16 H200
  nodes and 128 GPUs. The second reported `MaxGRESPerAccount`.
  Next verify both waves' endpoint scores and Flock read-back.
- The initial 888636 allocation encountered repeated Lance
  range-read timeouts before the first update. It was requeued
  after reducing per-worker Lance I/O concurrency and staggering
  source initialization. Allocation 888637 started at 21:26.
  Several workers reached updates at about 1.8–2.1M tokens/s.
  Other workers hit Flock credential-process timeouts, so
  subsequent retries share one read-only lease across the pinned
  tables in each process.
- Flock tracker 888609 was requeued with startup-config
  publication enabled. API read-back verified p00's mixture
  weights and batch quotas, and p16's live loss, token count and
  throughput through step 2,700. The research group is
  `paloma-flock-bpb1-20261130`.
- Dispatcher 888679 was accidentally submitted before its
  dependencies were attached. Its child jobs 888680/888681
  were cancelled before allocating compute. Gated dispatcher
  888682 waits for both waves and shared-lease regression
  888678. It submits only runs missing terminal fold-A scores.
- Regression 888678 passed 39 tests. Live GB200 CPU probe
  888691 read 131,072 tokens through the shared lease and
  matched the first H200 smoke batch SHA-256 exactly.
- Allocation 888637 produced 14 complete 1.5B proxy scores
  with Flock read-back of the dev results and all eight source
  counts. p22 and p30 failed during Flock setup. The wrapper
  also misreported the successful workers' Slurm status because
  its on-disk script was edited while Bash was executing it.
  Wave workers now receive the submitted launcher snapshot.
  The replacement 888636 started at 21:46 and the dispatcher
  preserves the 14 verified endpoints.
- The two proxy retries completed in job 888901 and all 32
  endpoints passed Flock read-back. Four refinements completed in
  job 888973. p22 had the lowest 3B fold-A macro BPB, 1.22356.
  The 750M 4B pair completed in jobs 889110 and 889111. Original
  filled-30B scored 1.13653 on fold A and 1.18388 on fold B.
  p22 scored 1.08480 and 1.12466. Decision job 889112 recorded a
  0.05922 fold-B gain and ended the comparison at 4B.
- The user requested a full Flock Paloma test evaluation for
  the terminal p22 750M snapshot at step 30,517 and
  3,999,924,224 tokens. Job 899457 was submitted on one GB200
  through `scripts/eval_paloma_flock_snapshot.sbatch`. It
  checks the snapshot digest and uses the pinned Paloma CLI
  suite with FP32 inference. The Flock evaluation run is
  `paloma-flock-p22-750m-4b-test-20261201`. The launcher
  passed `bash -n scripts/eval_paloma_flock_snapshot.sbatch`.
- Job 899457 completed in 19m03s with exit code 0. The official
  Paloma test macro BPB was 1.0386683058260016 across nine scored
  suites and all 309 tasks. Flock API read-back confirmed the
  macro, all nine suite scores, and the source checkpoint step
  and token count. The local result is at
  `/work/asciibase64/upwash/paloma-flock-bpb1-20261130/official/p22-750m-4b/score.json`.

### p22 1B tail replay sweep

- The user authorized the parallel 1B sweep on 24 GB200A GPUs.
  The shared p22 stream has seed 42, 76 warmup updates, Muon
  LR 0.003, and 40% WSD decay. The five physical budgets are
  5.0B, 5.2B, 5.4B, 5.5B, and 5.6B. Each branch replays
  the final 10% of its steps using previously consumed fifth
  batches from the shared stable trunk.
- `scripts/p22_1b_replay.sbatch` assigns one two-node group per
  branch and gives the stable trunk's group back to the sweep
  once all fork checkpoints are published. The controller uses
  frozen development folds and thresholds of 1.036 on A and
  1.076 on B. These thresholds use the measured 750M dev-to-test
  offsets and a 0.01 BPB allowance. The shortest passing branch
  takes priority. The best average dev score is the fallback
  if every scored branch misses the guard.
- Regression 900594 ran
  `sbatch --job-name=p22-1b-replay-check scripts/p22_1b_replay.sbatch check`
  and passed 40 cases. Eight-GB200 smoke 900560 verified the
  shorter branch's first batch against its retained trunk
  checkpoint, then restored step 95 through the replay tail.
  It completed update 100 with 11,796,480 fresh and 1,310,720
  replayed tokens. Production sweep 900638 started at 14:41
  Asia/Taipei on six GB200A nodes. The trunk used eight GPUs and
  reached step 300. Flock tracker 900640 published the live
  trunk loss and token series, with API read-back at step 200,
  in group `paloma-p22-1b-replay-20261201`.
- The controller stops training by Dec 1 21:59 Asia/Taipei and
  submits one official Paloma test evaluation for the selected
  checkpoint. Its summary validates and publishes physical
  tokens, replay tokens, and fresh-only OJ tokens.
- Sweep 900638 completed all five branches in 4h10m57s. The
  5.6B branch encountered a Flock S3 range-read error, then
  restored update 35,000 on its retry and verified the next
  batch hash. It produced the best development scores, 1.04800
  on fold A and 1.08435 on fold B. Every branch completed
  evaluation and Flock read-back.
- Official job 904782 completed in 24m28s at 19:16 Asia/Taipei.
  The selected checkpoint scored 1.0025608721928754 test macro
  BPB across the 309 tasks and nine suites, above the 1.0 target.
  Flock read-back verified `paloma_bpb`, `total_tokens` of
  5,599,920,128 and `oj_total_tokens` of 5,039,980,544.
  Replay accounted for 559,939,584 tokens.
- The user requested 5.8B, 6.0B, and 6.2B continuations from a
  checkpoint. Sweep 906721 started at 20:12 Asia/Taipei on 24
  GB200A GPUs. It restores the prior stable trunk at update
  25,635 (3.36B) and advances it to the new pre-decay forks.
  The new capture cache preserves the original 4,272 replay
  batches and appends already-consumed fifth batches from the
  continued trunk. The same pinned p22 stream and 10% tail
  replay apply to each branch.
- Regression 906720 passed 40 cases through
  `sbatch --job-name=p22-1b-extended-check scripts/p22_1b_replay.sbatch check`,
  including the replay cache prefix and appended batch checks.
  Tracker 906722 opened the
  `paloma-p22-1b-replay-20261201-extended` group. The decision
  will use completed dev endpoints and score one selected
  checkpoint on the full test suite.
- The continued trunk restored step 25,635 at Muon LR 0.003
  and verified the original next-batch hash. It completed
  step 28,382 and published all three new stable checkpoints.
  The 5.8B, 6.0B, and 6.2B branches restored updates 26,550,
  27,466, and 28,382 with matching hashes. At 20:29, Flock API
  read-back confirmed live token metrics for all three branches.
