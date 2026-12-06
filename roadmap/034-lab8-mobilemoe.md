# 034 — Lab 8 MobileMoE-S

## Training and selection

Use the official `facebook/MobileMoE-S-Base` architecture at `d652af6d8df8391bb9e98c77bbd496d3a5efd478`, initialized from its config. Its attention, router, dense/shared experts, four selected experts and tied output projection use 272,437,248 unique matrix weights per token. All trials use seed 42, BF16 FA3, the first 5,000,000,000 next-token targets of the same seeded Flock DCLM v1 stream, length 2,048 and eight H200s. Global batch is measured in sequences per optimizer update.

| Stage | Search | Fixed setting | Fresh runs |
| --- | --- | --- | ---: |
| 1 | Peak Muon LR 0.0015, 0.0017, 0.002, 0.0025, 0.003 and global batch 32, 64, 128 | AdamW multiplier 1.5, decay 40% | 15 |
| 2 | AdamW multiplier 1.4, 1.5, 1.6 | Winning LR and batch, decay 40% | 2 |
| 3 | Decay ratio 20%, 30%, 40% | Winning LR, batch and multiplier | 2 |

Original Muon uses momentum 0.9 and updates each routed expert independently in output-by-input orientation. AdamW uses betas (0.9, 0.99) on tied embeddings and norms. The width-scaled weight decay is 0.0175 / 768. Global gradient clipping uses 1.0. WSD has 0.05% warmup and power 1.25. The objective includes router z-loss with coefficient 0.0001. Per-layer expert biases move by 0.001 times the sign of the global mean load minus each expert's load after an update. Final padding contributes zero targets and zero routing statistics.

The official Flock eval CLI scores the full `base_easy:qa_rc`, `basic_skills` and `mmlu` suites with BF16 and the same 8,192 evaluation batch-token limit. The controller ranks by the equal-weight arithmetic mean of all three verified training-run summary values under `eval/suites/`. Ties follow the listed grid order. Reused runs keep their original Flock identities.

## Operations

From the repository root, with Flock CLI credentials, the Flock wandb API key and Meta's gated Hugging Face access available:

```bash
source scripts/lab8_env.sh
.venv/bin/python -m scripts.lab8_campaign preview
.venv/bin/python -m scripts.lab8_campaign submit
.venv/bin/python -m scripts.lab8_campaign status
```

The initial submission already exists. Repeating `submit` reconciles the persisted campaign. An initial `--max-jobs K` groups candidates into at most K allocations per wave, one dedicated eight-GPU node per training candidate. The controller also reduces the wave's job count on an explicit submission-quota rejection. Queued candidates have individual Slurm array task IDs. Evaluation uses one GPU per checkpoint. The controller runs on a CPU and registers its next check before submitting work.

Each run keeps an atomic recovery checkpoint with the model, optimizer states, schedule step, consumed token count and next DCLM document position. Interruptions resume that run. On transient S3 errors, the version-pinned scan retries from its next document and preserves the partially assembled batch. Each training step checks CUDA visibility before launching ranks. The allocation uses the worker's Slurm output and a monotonic clock for its heartbeat. The controller sums the allocated H200 time across its training and evaluation attempts. Two ordinary failures of the same action stop advancement and record the job IDs for diagnosis. No partial score selects a winner.

After repairing an infrastructure block, resume the existing campaign through Slurm from the repository root:

```bash
sbatch --cpus-per-task=1 --mem=512M --time=00:08:00 scripts/lab8.sbatch recover --exclude-node 25a-hgpn016
```

The recovery records the previous block, starts a new failure-count window, and carries forward all prior attempts for H200-hour accounting. Node exclusions are scoped to this campaign's worker allocations. The existing controller advances through all three stages from the saved results.

When all three stages finish, `$LAB8_ROOT/s-5b-v1/result.json` holds the selected recipe, final Flock run ID, stage winners and completion time.

The live ledger at `$LAB8_ROOT/s-5b-v1/ledger.json` records submissions and each stage's winning recipe and score. `eta.json` and the status command report Taipei completion estimates from node throughput. The queue-adjusted estimate uses Slurm's predicted starts where available. Predictions for future queue waits and evaluation duration are initially unavailable. Remote results appear in [cerulean-labs/lab8](https://flock.cerulean.works/cerulean-labs/lab8).

## Verification and launch on 2026-12-05

- `sbatch scripts/lab8_verify.sbatch` with the two tiny HF tests initially found RoPE serialization and meta-device reload errors in jobs 972662 and 972666. Both fixes passed in 972690.
- Job 972700 ran `tests/integration/slurm_lab8_mobilemoe.py`, `tests/unit/test_lab8_campaign.py`, and the existing optimizer and scheduler tests. All 22 passed, including native H200 FA3, grouped expert forward/backward, Flock reload, live DCLM resume, tail accounting and simulated three-stage orchestration.
- Job 972738 staged all 20 pinned evaluation datasets. Job 972751 scored one real ARC-Easy example using the Flock CLI and ran the four campaign tests. All five passed. Its smoke score stays outside the leaderboard.
- `sbatch ... scripts/lab8.sbatch check-cpu`, job 972748, ran the complete CPU regression suite. All 481 passed in 83.48 s. Duplicate pending GPU test 972720 was cancelled.
- Job 972798 ran the CPU suite after adding the three actual WSD horizons and shared-allocation timeout recovery. All 485 tests passed in 58.46 s.
- At 12:16 Taipei time, the measured node rates were approximately 227k, 314k and 393k effective targets/s for global batches 32, 64 and 128. A 5B run takes about 6.1, 4.4 or 3.5 training hours at those rates. Slurm's estimated queue starts changed during observation. Consult the live ETA for the current projection. Full-suite scoring duration is pending the first completed evaluation.
- Candidate `972712_4` started eight rank processes but made no update and had local socket connections stuck in SYN-SENT. Ended that one attempt after 9m31s. Single-node groups now bootstrap sockets over loopback. New allocation workers stop just the affected step after 20 minutes without a training heartbeat. Successful siblings retain their checkpoints. The first two healthy candidates wrote 9.8 GiB recovery checkpoints.
- Controller 972831 automatically submitted only the interrupted candidate as job 972835. Its ledger includes the 1.27 H200-hours spent on the original attempt. New allocations use controller-managed retries. If the site requeues an existing reservation, the worker records its prior walltime conservatively before handing recovery back to the controller. The nine controller tests passed in job 972833.
- Submitted stage 1 as array `972712` and the first recurring controller as `972711`. Independently observed live Flock token metrics for the first candidates. At 12:07 Taipei time, all three global batch sizes were running. The ongoing controller will evaluate exports and record subsequent jobs and winners.

## Recovery on 2026-12-05

- Seven training attempts on `25a-hgpn016` failed at CUDA startup. Slurm allocated eight GPUs, while the CUDA driver exposed indices 0 through 6. Flock DCLM manifest reads also failed with S3 transport errors on other nodes. The watchdog terminated four jobs while their training logs and progress files were still advancing.
- `sbatch scripts/lab8.sbatch check-cpu tests/unit/test_lab8_campaign.py -k dclm_network_retry` failed with the injected S3 `ValueError` before the repair in job `974766`. After the repair, the focused campaign suite passed all 12 cases in job `974788`, and `sbatch scripts/lab8.sbatch check-cpu` passed all 489 CPU tests in job `974776`. `sbatch scripts/lab8_verify.sbatch tests/integration/slurm_lab8_mobilemoe.py` passed all four native H200, live DCLM and Flock checks in job `974777`.
- Recovery `974791` retained the two verified Flock scores, the five other completed exports and the four partial checkpoints. It submitted training array `974794` for eight unfinished candidates, evaluation array `974793` for five exports and the next controller `974792`. Training and evaluation requests exclude `25a-hgpn016` from this campaign. The controller will finish scoring Stage 1 before choosing and scheduling the Stage 2 candidates.
- At 21:20 Taipei time, seven training tasks passed the eight-H200 preflight and advanced, including all four checkpoint restarts. The original Flock run IDs recorded the new Slurm attempts, and newly started runs uploaded token metrics. All five evaluations were running. Task `974794_7` was queued for a full H200 node.
- Controller `974792` reconciled the active jobs and scheduled `974811` without resubmitting any candidate. The ledger's block is cleared.

## Results on 2026-12-06

The campaign finished at 17:50:58 Taipei time. All 19 distinct runs trained on exactly 5,000,000,000 targets. Their three suite scores were verified against Flock.

| Stage | Selected configuration | Three-suite average |
| --- | --- | ---: |
| 1 | Muon LR 0.003, global batch 128, AdamW multiplier 1.5, decay 40% | 39.136% |
| 2 | Muon LR 0.003, global batch 128, AdamW multiplier 1.4, decay 40% | 39.564% |
| 3 | Muon LR 0.003, global batch 128, AdamW multiplier 1.4, decay 40% | 39.564% |

Stage 2 scored 39.128% at multiplier 1.6. Stage 3 scored 39.018% at 20% decay and 38.737% at 30% decay. The 40% control reused the Stage 2 result. Stage 3 training array `977572` and evaluation array `978254` both completed successfully.

The [winning Flock run](https://flock.cerulean.works/cerulean-labs/lab8/runs/m86fb802ba7985ae) scored 42.723% on `base_easy:qa_rc`, 46.947% on `basic_skills`, and 29.023% on `mmlu`. The model export is at `$LAB8_ROOT/s-5b-v1/runs/s-5b-lr0.003-b128-adam1.4-d40/export`. The controller wrote `result.json` and closed the campaign.

