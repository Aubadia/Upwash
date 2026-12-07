# 039 — MobileMoE-S architecture ablations

Use [campaign 034](034-lab8-mobilemoe.md)'s winning configuration and its [verified baseline](https://flock.cerulean.works/cerulean-labs/lab8/runs/m86fb802ba7985ae). The baseline scored 42.723163% on `base_easy:qa_rc`, 46.947001% on `basic_skills` and 29.022594% on `mmlu`. Selection reads the unrounded stored scores.

## Design

All candidates use Meta's pinned MobileMoE-S architecture and tokenizer, seed 42, the same DCLM v1 prefix and exactly 5,000,000,000 effective next-token targets. Each run trains from scratch on eight H200s at length 2,048, global batch 128, BF16 and FA3. Peak original Muon LR is 0.003, AdamW LR is 0.0042 and WSD decay is 40%. New lookup tables use AdamW. Training metrics go to Flock throughout. Only the final export at update 19,074 is evaluated with the complete three Flock suites.

| Single modification | Placement | Active matrix weights per token |
|---|---|---:|
| G1 headwise | One sigmoid gate per query head at each attention output, before the output projection | 272,621,568 |
| G1 elementwise | One gate per query-head dimension at the same position | 284,233,728 |
| Gemma 4 PLE | 256-D token input, model projection, GELU gate and residual at all 20 layers | 284,233,728 |
| STEM third | Replace shared-expert up-projection at layers 2, 5, 8, 11, 14, 17, 20 (one-based) | 264,179,712 |
| STEM half | Even-numbered layers (one-based) | 260,640,768 |
| STEM all | All 20 shared experts | 248,844,288 |

The six single modifications run in parallel. After the controller has all six verified final results, it picks the highest-scoring gate and the highest-scoring embedding variant across PLE and all three STEM densities. If both exceed the baseline, it trains exactly one fresh combination. A tie with the baseline does not advance. Ties among candidates follow the table order. `result.md` and `result.json` report suite scores, parameter counts, H200-hours and percentage-point differences from the baseline and each parent of the combination.

## Model sources and interfaces

- [G1 attention](https://github.com/qiuzh20/gated_attention/blob/f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2/modeling_qwen3.py) supplies the packed Q/gate layout and sigmoid placement. The tests use the authors' eager forward as the numerical reference.
- [Gemma 4](https://github.com/google-deepmind/gemma/tree/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/nn/gemma4) supplies the PLE design. The adapter calls Transformers 5.22.2's Gemma 4 token lookup and model-projection methods, and compares residual outputs and gradients with its real decoder layer.
- [STEM](https://github.com/Infini-AI-Lab/STEM/tree/690a31de4bbf9b32014fc45d9dc6826d92cfe4dd) supplies the shared FFN and column-sharded table implementation. Its eight-rank backward averages the shard gradient. The ordinary model uses DDP. Checkpoint sidecars contain rank-local embeddings and AdamW moments, and the final HF export concatenates the table columns for ordinary single-GPU scoring.
- `config.upwash_architecture` records the gate, PLE width and zero-based STEM layer indices. The recipe hash includes this configuration and upstream revisions. Full-size tests count unique matrix weights on actual model modules, including the tied output projection and top-four experts.

## Operations

From the repository root, `sbatch scripts/lab8.sbatch submit-architecture` starts or reconciles this campaign. The controller inherits the architecture campaign setting for worker and watch jobs. To inspect its status, run:

```bash
LAB8_EXPERIMENT=architecture .venv/bin/python -m scripts.lab8_campaign status
```

The ledger and reports live under `$LAB8_ROOT/s-arch-5b-v1/`, separate from the original HP sweep. The controller enforces the 768 H200-hour limit across training, scoring and retries for each candidate.

## Verification on 2026-12-07

- Red: `sbatch ... scripts/lab8.sbatch check-cpu tests/unit/test_lab8_architecture_campaign.py`, job 984304, failed at collection on the missing architecture campaign module. After implementation, CPU job 984319 passed 509 tests. Job 984348 passed 20 targeted controller tests, including restart, incomplete scores and both advancement paths.
- `sbatch scripts/lab8_verify.sbatch tests/integration/slurm_lab8_architecture_oracles.py tests/integration/slurm_lab8_mobilemoe.py`, job 984350, passed 14 cases covering both G1 references, PLE, all six parameter budgets, real FA3 backward, exports and Flock loading. Earlier job 984321 exposed BF16 top-k expert changes between attention backends. The comparison verifies all unaffected tokens and repeats at fixed routing to compare all tokens at the original tolerance.
- `sbatch scripts/lab8_arch_verify.sbatch`: job 984324 reached the reload check and detected different routing paths in the test. After matching the native inference path on both sides, job 984331 failed during CUDA device startup on 25a-hgpn144. Job 984343 passed the eight-rank shard gradient/update, checkpoint/moment recovery and export/reload checks. At full global batch and sequence length, elementwise G1 plus STEM-all reached 347,724 targets/s on its second update with a 49.83 GiB peak. G1 plus PLE reached 334,390 targets/s with a 56.97 GiB peak. These are two-update synthetic checks.
- Final CPU regression: `sbatch ... scripts/lab8.sbatch check-cpu`, job 984353, passed all 511 tests. Job 984365 passed three real Flock CLI ARC-Easy smoke cases on the baseline and both types of combination export.

## Launch

On 2026-12-07, the initial Slurm submission 984360 completed after the final
CPU regression, started controller 984368 and submitted training array
984369 (indices 0–5 in the table order). Each task started on its own eight-H200
node. The campaign excludes 25a-hgpn144 and the earlier faulty 25a-hgpn016.
The controller evaluates each final export as it becomes available. Selection
and the comparison report are pending those full-suite results.

| Variant | Flock training run |
|---|---|
| G1 headwise | [m83c6d599335fe15](https://flock.cerulean.works/cerulean-labs/lab8/runs/m83c6d599335fe15) |
| G1 elementwise | [m8b2acfd72e3b59d](https://flock.cerulean.works/cerulean-labs/lab8/runs/m8b2acfd72e3b59d) |
| Gemma 4 PLE | [m8ea0b8518496e54](https://flock.cerulean.works/cerulean-labs/lab8/runs/m8ea0b8518496e54) |
| STEM third | [m804ff7d946be655](https://flock.cerulean.works/cerulean-labs/lab8/runs/m804ff7d946be655) |
| STEM half | [m84dfe485c9a98e7](https://flock.cerulean.works/cerulean-labs/lab8/runs/m84dfe485c9a98e7) |
| STEM all | [m8bff20cb8a1bc5b](https://flock.cerulean.works/cerulean-labs/lab8/runs/m8bff20cb8a1bc5b) |

Training source is recorded on the local experiment branch at `60bc990`.
Task `984369_4` exhausted its S3 manifest retries on 25a-hgpn171 before the
first update. Job 984420 excluded that node from subsequent allocations. The
controller charged the 0.889 H200-hours and resubmitted only STEM-half as
984444 on 25a-hgpn151. It reused the same Flock run. All six training runs
subsequently returned nonzero target counts and finite losses from the Flock
API, including 2,621,440 targets for the replacement STEM-half run.
