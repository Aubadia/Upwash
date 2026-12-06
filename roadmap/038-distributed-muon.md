# 038 — Distributed Muon

Lab 8 framework work on the local branch `feat/distributed-muon`, from `origin/main` at
`5065cec`. The production code goes to `main` by PR after the user reviews it (`main` holds
hand-written or user-reviewed code only). Vibe-coded Lab 8 work lives on `experiments/lab8`,
which merges this branch when it needs it. Task numbers 034–037 are taken by Lab 7 records on
the experiment branches.

## Goal

Under DDP every rank runs Newton-Schulz (NS) for every Muon matrix. Split NS across ranks with
the same math as `torch.optim.Muon`. In the hackathon proxy, the optimizer took about 26% of a
step (redundant NS on each rank). Megatron and Moonlight report 1–5% of model FLOPs at scale.

## Agreed design (2026-12-06)

- `DistributedMuon` in `src/upwash/components/optimizers/distributed_muon.py`, a
  `torch.optim.Optimizer` with exactly `torch.optim.Muon`'s signature and defaults
  (`lr=1e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_coefficients, eps, ns_steps,
  adjust_lr_fn=None`). It uses the default process group when one is initialized with
  world size > 1; otherwise it behaves as torch Muon. 2-D parameters only; others raise
  `ValueError` at construction.
- Precondition: gradients are identical on all ranks at `step()` (after DDP all-reduce).
- Every rank keeps momentum for all parameters (state_dict matches torch Muon, so checkpoints
  and resume are unchanged). Only NS is split.
- Ownership: within each param group, parameter i is owned by rank `i % world_size`.
- Phase 1: each rank runs torch's per-matrix NS (`torch.optim._muon._zeropower_via_newtonschulz`)
  for the parameters it owns. Phase 2: for every parameter in order, the owner broadcasts the
  bf16 update (`dist.broadcast`); every rank then applies weight decay (unadjusted lr) and the
  update scaled by the parameter's own shape. All owned NS must be issued before the first
  broadcast: interleaving NS and broadcast makes each rank wait for the previous owner, so NS
  runs serially across ranks. The tests cannot observe this; the benchmark can.
- Revised 2026-12-06 from shape buckets with batched NS and one `all_gather_into_tensor` per
  bucket: once NS reuses torch's per-matrix function, buckets only save collectives, which has
  not been measured to matter.
- Opt-in through `OptimizerConfig.distributed_muon=False` (factory wiring is a later step).
- Deferred until profiling asks for them: shape buckets with batched NS and one all-gather per
  bucket (if per-parameter broadcast latency shows up), reduce-scatter instead of the DDP
  all-reduce, asynchronous overlap, size-aware load balancing, 3-D expert weights and EP-local
  parameters.

Survey behind the design: Dion's DDP path (shape buckets, padding, contiguous chunks),
modded-nanogpt (reduce-scatter and gather on stacked banks), Moonlight (ZeRO-1), Megatron
layer-wise, DMuon (arXiv 2606.27153), Motif 3 (arXiv 2608.09119, per-expert NS under EP).
Neither Flock's `MuonWithCompanion` nor torch 2.15 distributes Muon.

## Step 1 tests — Red (2026-12-06)

`tests/unit/components/optimizers/test_distributed_muon.py`, reference `torch.optim.Muon`
(torch 2.15.0+cu132):

1. `defaults` equal torch Muon's.
2. Without a process group, three steps match torch Muon (`match_rms_adamw` and `original`).
3. Two gloo ranks with identical gradients match torch Muon and stay bit-identical; five
   parameters give uneven ownership (rank 0 owns 0, 2, 4; rank 1 owns 1, 3), and rank 1 owns
   the tall (12, 8) matrix, so a non-owner receives a transposed update.
4. A 1-D parameter raises `ValueError`.

Comparison: `param_groups` and momentum exactly; parameter updates within 10% relative L2 per
parameter. Measured with scratch probes (Slurm 977719, 977720): momentum is exact; batched NS
written with `torch.baddbmm` matches per-matrix torch bitwise on CPU; the polynomial written as
`b*G + c*G@G` moves the update by 2.7%; real bugs move it 32–60%. gloo supports bf16
`all_gather_into_tensor` and (shown by the Green run) bf16 `broadcast`.

Test validation against a scratch implementation outside `src/` (worst-case NS rounding):
6 passed. Mutations: dropping Nesterov, weight decay, or the gather fails the tests; scaling lr
by the transposed shape failed only after the `original` case was added (Slurm 977729–977757).

Red: `sbatch scripts/test.sbatch tests/unit/components/optimizers/test_distributed_muon.py`
(first on a `b235501` worktree, Slurm 977755: six `ModuleNotFoundError`). Re-run on
`feat/distributed-muon` at `5065cec` (Slurm 978070), with the user's empty
`distributed_muon.py` in place: all six fail with `ImportError: cannot import name
'DistributedMuon'`. Full suite (Slurm 978071): 6 failed (the new cases), 477 passed.

## Implementation — Green (2026-12-06)

The user wrote TODO 1–3 (rank and world size, lr, momentum and Nesterov) and then asked the
agent to finish the implementation for the user to review; the agent fixed the lr line, replaced
the shape buckets with the owner + broadcast phases, and added docstrings. The user decided
(2026-12-06) that agent-written code may go to `main` once the user has reviewed it, so this
branch can still go to `main` by PR after review.

Green on `feat/distributed-muon` (uncommitted, on top of `82a3ea3`):
`sbatch scripts/test.sbatch tests/unit/components/optimizers/test_distributed_muon.py`
(Slurm 979611): 6 passed. Full suite (Slurm 979612): 483 passed.

Known gap: the tests check the math and replica agreement, not that NS is actually split (each
rank running full torch Muon also passes). The 8-GPU benchmark is the check for that.

Next: user review; wire `OptimizerConfig.distributed_muon` into `build_muon_adamw` (EP expert
weights must stay out, since their gradients differ across ranks); measure the optimizer share
of a 150M 8-GPU step before and after.
