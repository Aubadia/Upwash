# Paloma mixture search

Artifacts are stored in `/work/asciibase64/upwash/paloma-mixture-20261130`.

## Current 1B handoff for BPB ≤ 1.0

The revised handoff uses the original, verified filled-30B mixture for
29,999,890,432 training tokens in one pass. The dev-only scaling fit
found no qualifying budget among the evaluated mixtures at the new
target. With the minimum unverified, the handoff uses the full feasible
corpus and preserves the training recipe. The earlier optimized mixture
has a 5.121B source cap and a 1B development point estimate of 1.08083.

```sh
bash scripts/submit_paloma_mixture_final.sh experiments/paloma-mixture/bpb-1p0-1b.json
```

At 474k tokens/s on eight GB200s, training takes about 17h35m.
Allowing two hours for evaluation and submission and two hours for
queue/startup and handoff puts the handoff cutoff at Dec 1 02:24
Asia/Taipei. The original packed corpus needs no new preprocessing.
The development rerun is recorded in `decision-bpb-1p0.json`.

Historical 750M run `d879011` first reached 0.99930 official BPB
at 17.69B, returned to 1.00005 at 18.35B, and ended at 0.93649 at
30B. It used LR 0.002. The historical 500M LR 0.003 run ended at
1.00717 at 20B. These figures provide scale context. The
official 1B result will come from the terminal Paloma test evaluation.
[750M filled-30B history](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/d879011)
[BPB ≤ 1.0 decision](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/pm-search-bpb-1-0-20261130)

## Direct Flock stream comparison for BPB ≤ 1.0

The second study reads eight pinned version-1 Flock Lance tables in
seeded fragment order and tokenizes on the training node. Upwash
applies the Paloma validation/test document and paragraph exclusions
before each batch and deduplicates exact documents across sources.
Each checkpoint binds the source cursors, accepted-document journal
prefix, and next-batch hash. Training token windows are held in RAM.
The source audit and run manifests live in
`/work/asciibase64/upwash/paloma-flock-bpb1-20261130`.

The 150M proxy stage trains for about 1.5B tokens per mixture, with
one eight-H200 node per mixture across two 16-node allocations.
It uses the fixed reference below and 31 Dirichlet draws around the
estimated-capacity and reference priors at concentrations 8 and 30.
Four draws are held out of fitting. Checkpoints are scored on the
frozen Paloma validation fold A. Four refinements train to 3B on
H200, with measured recipes restoring their stable-LR checkpoint.

| Flock source | Reference weight |
| --- | ---: |
| DCLM | 22% |
| FineWeb-Edu | 18% |
| Dolma C4-filtered | 15% |
| Dolma Wikipedia | 8% |
| Dolma Books | 7% |
| Dolma peS2o | 10% |
| Dolma Reddit | 10% |
| Dolma StarCoder | 10% |

The best 3B fold-A refinement then runs against the original
filled-30B prefix at 750M on eight GB200s per run. Both use LR
0.003, seed 42, 76 warmup steps and 40% WSD decay at the same 4B
horizon. The comparison requires agreement in the direction of
the gain across folds, a fold-B gain of at least 0.01 macro BPB,
and a supporting one-sided 90% paired bootstrap bound. An
inconclusive pair extends both recipes to 8B from their 4B
stable-LR checkpoints. The comparison reports the measured
winner and uncertainty at a common budget. A qualifying 1B
budget requires separate evidence.

Training metrics, source-token totals, and validation results
are tracked under the Flock group `paloma-flock-bpb1-20261130`.
The manual 30B 1B handoff above remains available while this
study runs. Its deadline estimate uses the prior conservative
throughput and is independent of the 750M comparison.
[Flock project](https://flock.cerulean.works/cerulean-labs/lab7-data-curation)
[Olmix](https://arxiv.org/abs/2602.12237)

| Stage | Compute estimate, before Slurm queue time |
| --- | --- |
| 16-run H200 proxy allocation | The first completed wave took 19m56s and used about 42.5 H200-hours. It produced 14 scored runs. |
| Four H200 refinements | Approximately 20–30 minutes of training per run at the measured proxy rate. Add startup and validation. A 30-minute allocation uses 16 H200-hours. |
| Paired 750M to 4B | Approximately 90 minutes of training at the prior 745k tokens/s GB200 rate. Two eight-GPU runs use approximately 24 GB200-hours. |
| Optional paired continuation to 8B | Approximately 2h05m of additional training from the 2.4B checkpoints at the same GB200 rate, or 33 GB200-hours total for the two runs. |

## Historical handoff for BPB ≤ 1.25

The original study selected a source-limited 5.121B configuration for
the earlier 1.25 goal.

```sh
bash scripts/submit_paloma_mixture_final.sh experiments/paloma-mixture/optimized-1b.json
```

The handoff contains 5,121,114,112 tokens (39,071 updates), with manifest
checksum `41e19da0d86697cf1b6bcf78e53753adca3a7a6e56159d67e5795b114950b8`.
It requests eight GB200s in `gb200_72gpu` across two nodes and 128 GiB per
node. The selected 1B preset has 995,432,704 parameters, 15 layers,
width 1,792, FFN width 8,000, and 28 query and 7 key/value heads.
The estimated training time is 3h00m, or approximately 24 GB200-hours.
Slurm accepted the training request with `--test-only` and its 3h21m walltime.

The available fallback uses the original filled-30B manifest.

```sh
bash scripts/submit_paloma_mixture_final.sh experiments/paloma-mixture/baseline-1b.json
```

This submits one training job, its terminal nine-suite Flock Paloma evaluation,
and the Lab 7 tracker. The final summary uses the physical tokens for both
`total_tokens` and `oj_total_tokens`. The experiment dispatch scripts accept
only 60M, 150M, and 750M configurations. The final launch command belongs to the
user.

The research tracker logs train curves, throughput, and both sampled Paloma
validation folds to the `paloma-mixture-dev-20261130` group in
`lab7-data-curation`. Development metrics use the `dev/a/` and `dev/b/`
prefixes. Final OJ summary fields are published by the 1B evaluation tracker.
[Flock project](https://flock.cerulean.works/cerulean-labs/lab7-data-curation)
[Research report](https://flock.cerulean.works/cerulean-labs/lab7-data-curation/runs/pm-search-20261130)

## Reproducible inputs

- The source is the existing Paloma-aligned, decontaminated filled-30B v1
  corpus. The packer records each source's native and proxy quotas, the original
  corpus manifest digest, and the materialized token stream digest. Source
  quotas are capped at the published source counts. Each run visits its
  materialized stream once.
- Experiments use Upwash with 4,096-token sequences, global batch size 32,
  BF16 training, Muon base LR 0.003, and AdamW peak LR 0.0048. WSD uses 76
  warmup updates and 40% power decay with exponent 1.25. Default seed is 42.
  The 60M repeats use seeds 42 and 43. The H200 partition uses FA3, and the
  GB200 partition uses FA4.
- The dev set is pinned to the validation split of Paloma Lance v1. Its two
  folds use disjoint text hashes and contain 438 and 436 records across nine
  suites. Penn Treebank validation is distributed as one document and is
  split into contiguous line blocks before assigning folds. Scores aggregate
  bits and bytes inside a domain, take equal domain weights inside a suite,
  and take equal weights across the nine suites. Flock test and historical
  scores are excluded from fitting and selection.
- The 150M swarm uses 32 deterministic mixtures, with p28–p31 held out.
  The reference mixture p00 allocates by published source capacities.
  Each swarm run is packed to 1.5B so that a promoted run can resume from the
  stable-LR checkpoint with the same data order. Scoring is at complete
  updates nearest below 150M, 300M, and 600M tokens.
- The 750M calibration pair has identical schedules and resources to 2B.
  The winner can use its pre-decay checkpoint to train under the 4B schedule.

The existing Flock test baselines provide historical context. Their schedules
and training sizes differ from the matched calibration pair. The read-only
Flock records were retrieved on Nov 30.

| Flock run | Recipe | 1.966B tokens | 3.932B tokens | Final tokens | Final macro BPB |
| --- | --- | ---: | ---: | ---: | ---: |
| `d879011` | 750M, LR 0.002, WSD | 1.18785 | 1.11145 | 29,999,890,432 | 0.93649 |
| `d882007` | 500M, LR 0.003, constant | 1.19321 | 1.12106 | 19,999,883,264 | 1.00717 |
| `d886939` | 150M T0, LR 0.003, WSD | 1.26901 | 1.19120 | 4,999,872,512 | 1.16781 |

## Modeling and decision

Olmix-style swarm fitting uses a per-suite exponential response
`f_s(p) = c_s + exp(b_s + w_s · (p - p0))` and a KL-regularized, source-capped
simplex search. This implementation uses NumPy and the existing Upwash runner.
The size/token law is an additive adaptation with low parameter count:

```text
L_s(N, D, p) = E_s + A_s (N/N0)^(-alpha) + B_s (D/D0)^(-beta) + f_s(p) - f_s(p0)
N0 = 149,825,280
D0 = 599,916,544
```

The two exponents are shared across suites. Macro BPB averages their predicted
losses. A 0.02 macro-BPB held-out mixture MAE, 0.02 750M calibration MAE, and
correct ranking of the matched 750M pair are required before a minimum-budget
claim. The MAE compares predictions and measurements on fold A. The pair
ranking uses the independent fold B, and the largest observed upward fold
shift enters the prediction guard. The 4B extension and the cross-partition
150M control each have a 0.02 BPB sanity check. The budget search requires
the guarded one-sided 90% upper prediction to be at most 1.25. The fallback uses the matched
development comparison and the largest deadline- and source-feasible budget
for the selected mixture.
[Olmix](https://arxiv.org/abs/2602.12237)
[Data Mixing Laws](https://arxiv.org/abs/2403.16952)
[Scaling Laws for Optimal Data Mixtures](https://arxiv.org/abs/2507.09404)

`observations.csv` records checkpoint-level and per-suite results.
`swarm-fit.json` records the mixture fits and holdout errors at each horizon.
`decision.json` records the calibration error, matched-pair uncertainty,
scaling coefficients, source quotas, and selected budget. After final packing,
`final-1b.json` in the artifact directory pins the selected manifest and exact
budget for the user to launch.

## Measured development results

| Treatment | Tokens per run | Fold A macro BPB | Fold B macro BPB |
| --- | ---: | ---: | ---: |
| 150M p00 proxy | 599,916,544 | 1.47056 | |
| 150M p18 proxy | 599,916,544 | 1.45832 | |
| 150M p00 refinement | 1,499,987,968 | 1.34553 | 1.38694 |
| 150M p18 refinement | 1,499,987,968 | 1.34409 | 1.38463 |
| 150M optimized refinement | 1,499,987,968 | 1.30660 | 1.34035 |
| 750M baseline calibration | 1,999,896,576 | 1.20647 | 1.24722 |
| 750M optimized calibration | 1,999,896,576 | 1.17341 | 1.20339 |
| 750M optimized continuation | 3,999,924,224 | 1.10902 | 1.13362 |

The 600M held-out mixture MAE was 0.01002 across p28–p31.
At 2B, the optimized mixture improved fold B by 0.04383 BPB. The paired
10th–90th bootstrap percentiles for the optimized-minus-baseline difference
were `[-0.04898, -0.03973]`. The cross-partition 150M pair differed by
0.000071 BPB on fold A. The 750M extrapolation ranked the pair correctly
and had an MAE of 0.02277, above the 0.02 acceptance threshold.
Before fitting on the 4B continuation, the law predicted 1.08430
at 4B on fold A, 0.02473 below the measured value.
The final fit used 256 bootstrap draws, `alpha = 0.22686`, and
`beta = 0.62176`. Its first projected crossing was approximately 2.5B
with a point estimate of 1.11925 and guarded upper BPB of 1.24839.
At the selected 5.121B budget, the 1B point estimate was 1.08083
with a 10th percentile of 1.05491 and guarded 90th percentile of
1.20009. These are diagnostic estimates. The handoff uses the
experimentally preferred mixture at its source limit.

| Group | Weight | Exact packed tokens |
| --- | ---: | ---: |
| General web | 35.083% | 1,796,615,225 |
| Paloma-matched web | 24.468% | 1,253,059,511 |
| Dolma | 5.501% | 281,708,324 |
| S2ORC | 5.514% | 282,369,246 |
| Edited text | 15.197% | 778,267,342 |
| Reddit | 8.310% | 425,539,438 |
| Code | 4.610% | 236,058,398 |
| Social | 1.318% | 67,496,628 |

The 5.121B cap is imposed by general-web availability at the chosen weights.
Individual native and proxy source quotas are pinned in the training
configuration.

## Timing evidence

All times are Asia/Taipei. The 750M probes each ran for 800 updates on eight
GPUs. Slurm 887340 sustained approximately 745k tokens/s on GB200 with FA4.
Slurm 887339 sustained 535k tokens/s on H200 with FA3. Their first batches and
last batches had matching hashes. The first 150M swarm training segments ran
in approximately 4m10s end to end at 2.4M tokens/s per eight-H200 node.
The first baseline 4B pack took 60 seconds.

| Stage | Wall time | Compute |
| --- | ---: | ---: |
| Validation staging | 11s on the working partition | CPU |
| 32-run swarm, eight nodes | 24m18s | 25.9 H200-hours |
| Three 150M refinements | 12m48s including the proposed-mix pack | 4.1 H200-hours |
| Four 60M anchors | 7m49s including retries | 2.4 H200-hours |
| Matched 750M pair to 2B each | 47m22s and 47m39s per allocation | 12.7 GB200-hours |
| 750M winner extension, 1.2B to 4B | 1h05m23s | 8.7 GB200-hours |
| Final fit, packing, and manifest reuse | 1m34s for first publication, 22s for the 4B refit | CPU |
| 1B selected recipe, 5,121,114,112 tokens | 3h00m estimated | 24 GB200-hours estimated |
| 1B baseline, 29,999,890,432 tokens | 17h35m estimated | 141 GB200-hours |
| Official evaluation and submission | At least 2 hours reserved | One GPU for scoring |

The 1B estimate scales the measured 750M throughput by the parameter-count
ratio and applies a 15% discount. The planning rate is 474k tokens/s on
GB200 and 339k on H200. With the training checkpoint due by Dec 1 21:59
and two additional hours reserved for handoff and queue/startup, the
full-budget decision cutoff is Dec 1 02:24 on GB200 or Nov 30 19:26 on
H200, before any new packing time. For the selected 5.121B dataset, the
corresponding GB200 handoff cutoff is Dec 1 16:59. Both 1B recipes
are already packed. The historical 750M full official evaluation
in Slurm job 879080 completed in 19m12s, including model export.
