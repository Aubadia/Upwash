# 038 — Distributed Muon

Lab 8 framework work. The user-reviewed `DistributedMuon` was written on `feat/distributed-muon`,
from `origin/main` at `5065cec`, and can go to `main` by PR (`main` holds hand-written or
user-reviewed code only). Everything else for Lab 8 lives on `experiments/lab8-parallel`, which
contains the teammate's `experiments/Hoops-and-Loops` and merges `feat/distributed-muon`. Task
numbers 034–037 are taken by Lab 7 records on the experiment branches.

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

## Lab 8 MobileMoE-S benchmark (2026-12-06)

Teammate's campaign (`origin/experiments/Hoops-and-Loops`, `b7293a7`, roadmap 034 there) trains
the official MobileMoE-S from scratch with DDP on eight H200s: dense 2-D matrices on
`torch.optim.Muon` (`adjust_lr_fn="original"`, momentum 0.9), the 3-D expert weights on its
`ExpertMuon` (vmapped torch NS), the rest on AdamW. No rank splits any NS.

`sbatch scripts/bench_lab8_optimizer.sbatch <export of b7293a7 + distributed_muon.py> <assets>`
(Slurm 979701, uncommitted scripts): random tokens, the worker's micro-batches of 4 with
`no_sync`, 3 warmup and 10 timed steps, each phase bracketed by `cuda.synchronize`, maximum over
ranks. Throughput matches the campaign's measured rates (404k vs 393k targets/s at batch 128,
223k vs 227k at 32). Parameters: dense Muon 160 matrices / 103.2M, ExpertMuon 2400 matrices in
40 tensors / 1061.7M, AdamW 98.5M. Peak memory 42 GiB per GPU.

| Batch | Dense optimizer | Step | Dense Muon | ExpertMuon | Optimizer share |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | torch Muon | 649.5 ms | 45.8 ms | 93.7 ms | 21.6% |
| 128 | DistributedMuon | 621.7 ms | 17.4 ms | 94.1 ms | 18.1% |
| 32 | torch Muon | 293.9 ms | 46.7 ms | 93.7 ms | 48.1% |
| 32 | DistributedMuon | 262.5 ms | 17.8 ms | 94.0 ms | 42.9% |

DistributedMuon cuts dense Muon 2.6x (not 8x: about 20 sequential small NS calls per rank plus
160 broadcasts) and raises throughput 4.5% at batch 128 and 12% at 32. ExpertMuon is now the
largest optimizer cost and is still computed redundantly on every rank.

Survey for distributing expert Muon (2026-12-06, from search summaries; full texts not yet
read): DMuon-2 (arXiv 2611.07084; one author page lists 2611.14969) uses each expert matrix as
the ownership unit under pure data parallelism and shows that load balancing matters (busiest
owner / mean 3.757 vs 1.078 on 256 GPUs). Motif 3 (arXiv 2608.09119, code in
Motif-Technologies/optimizer) gives each parameter one owner and keeps experts local under EP.
Tri Dao's Gram Newton-Schulz blog reports Kimi K2 keeps experts local under EP, splits shared and
dense weights by orthogonalization time, and spends about 2% of training on NS; Gram NS itself is
1.3-2x faster on rectangular matrices but not bitwise equal to torch NS. Megatron's layer-wise
distributed optimizer assigns layers round-robin. Model-quality side, for the architecture
work: arXiv 2610.37914 (Muon makes the first MoE layer harder to balance) and ExpertMuon-Compass
(arXiv 2610.04140, per-expert step sizes).

Kimi K3 (arXiv 2607.24653v2, read from the HTML; the P2P paragraph only through a summary)
keeps Muon (Per-Head Muon for attention Q/K/V) under PP + EP + ZeRO-1 and adds "P2P-based Muon
orthogonalization": each rank fetches only the shards of the parameters it owns instead of
all-gathering the parameter buffer. That solves sharded parameters, which DDP does not have.
Neither the K2 nor the K3 report says how NS work is assigned or how routed experts are
orthogonalized; the K2 details above come from Tri Dao's blog, not the report.

Ownership finding: MobileMoE-S has exactly eight dense Muon matrices per layer (q, k, v, o,
router, shared gate, up, down), so `i % 8` on eight ranks gives each rank one matrix type in
every layer. By NS cost (about m^2 n with m <= n) the busiest rank (shared-expert 768x1536) does
about 1.9x the mean, which partly explains the 2.6x (not 8x) dense speedup. Cost-sorted greedy
ownership (largest first, to the least-loaded rank) would balance both the dense matrices and the
40 expert tensors (about 3 gate_up vs 2 gate_up + 5 down per rank).

### Split-variant smoke benchmark (2026-12-06)

`sbatch scripts/bench_lab8_ns_variants.sbatch <export> <assets>` (prototypes in the benchmark,
not in `src/`; uncommitted). Optimizer step only, MobileMoE-S shapes, seeded identical weights
and gradients on all eight ranks, max over ranks, 10 timed steps. Slurm 979779 and 979791 had
benchmark bugs (unseeded weights; a reference mutated by its own timing loop); 979880 is the
valid run. Every variant matches the single-rank reference bitwise after one step, and replicas
stay identical.

| Family | Variant | Step | Owned NS only | Communication only |
| --- | --- | ---: | ---: | ---: |
| dense | reference (torch Muon everywhere) | 45.8 ms | | |
| dense | owner `i % 8` + broadcast (current) | 16.3 ms | | |
| dense | owner cost-greedy + broadcast | 16.7 ms | 7.4 ms | 6.1 ms |
| experts | reference (ExpertMuon everywhere) | 95.8 ms | | |
| experts | A: split each tensor by expert + all_gather | 41.2 ms | 30.1 ms | 7.1 ms |
| experts | B: whole-tensor cost-greedy owner + broadcast | 38.2 ms | 17.7 ms | 11.0 ms |

Reading: cost-greedy ownership does not help dense (small matrices are launch-bound, so the
FLOP cost model does not predict time). A's small vmap batches (8 experts) make its NS 1.7x
slower than B's (60 experts), while its all_gather is cheaper than B's broadcasts and overlaps
the next tensor's NS. Momentum and the parameter update over all 1.06B expert weights stay on
every rank (about 9 ms). A combination — group each rank's slices by shape into large batched NS
calls, then all_gather per group — would take B's NS efficiency and A's communication; it is the
originally deferred shape-bucket design and is not measured yet.

Follow-up run with shape buckets and grouped expert slices (Slurm 980984, same setup):

| Family | Variant | Step | Bitwise vs reference |
| --- | --- | ---: | --- |
| dense | reference | 44.8 ms | |
| dense | owner `i % 8` + broadcast (current) | 16.4 ms | yes |
| dense | wide-orientation shape buckets, batched NS, async all_gather | 8.5 ms | no (max 3.3e-5) |
| dense | floor: momentum + update only | 3.8 ms | |
| experts | reference | 94.0 ms | |
| experts | A | 39.7 ms | yes |
| experts | B | 38.2 ms | yes |
| experts | C-2: each rank's slices of same-shape tensors in one batched NS, async all_gather | 29.9 ms | yes |
| experts | C-10: five groups per shape | 31.8 ms | yes |
| experts | C-40: one tensor per group (A with async all_gather) | 41.7 ms | yes |
| experts | floor: momentum + update only | 11.3 ms | |

Decision rule agreed before the run: adopt buckets if dense buckets + C beat current dense + B by
at least 10 ms per step. Result: 38.4 ms vs 54.6 ms (16.2 ms saved), so buckets win. Overlap did
not help (C-10 and C-40 are slower than C-2); larger NS batches did. Against the reference
(138.8 ms) the optimizer is 3.6x faster and 23 ms above the 15 ms floor. Projected, not measured
end to end: batch 128 step about 548 ms (+18% throughput), batch 32 about 192 ms (+53%). The
dense bucket mismatch is not about orientation: the 2026-12-07 CPU probe below shows that
torch.vmap over torch's Newton-Schulz already differs from per-matrix calls by 3-4% relative L2.

## Bucketed expert Muon on `experiments/lab8-parallel` (2026-12-07)

Branch: local `experiments/lab8-parallel` from `origin/experiments/Hoops-and-Loops` (`b7293a7`),
merging `feat/distributed-muon` (merge `7d29944`, no conflicts, upstream unset). All Lab 8 work
stays on this line; work after the merge is vibe-coded.

Decision (option B): dense matrices keep the reviewed `DistributedMuon` (owner + broadcast, 16.4
ms); only the experts get the bucket design, in a new module so the reviewed
`distributed_muon.py` and the teammate's `expert_muon.py` stay untouched. Dense buckets would
save about 8 ms more; if wanted, that change goes through review on `feat/distributed-muon`.

Interface (`src/upwash/components/optimizers/bucketed_muon.py`):
- `bucketed_newton_schulz(matrices, ns_coefficients, ns_steps, eps)`: identical 2-D or stacked
  3-D inputs on every rank; groups matrices by exact shape in input order, zero-pads each group
  to a multiple of the world size, runs vmapped torch NS on the rank's contiguous chunk and
  shares bf16 results with one synchronous `all_gather_into_tensor` per group.
- `BucketedExpertMuon(ExpertMuon)`: same constructor, state and math as ExpertMuon
  (transposed directions, Nesterov, "original" lr scale on the transposed shape); rejects
  non-3-D weights. Inheriting keeps ExpertMuon's strided momentum buffers, so its checkpoints
  load unchanged.
- Dropped from the plan: computing directions only for owned slices (about 3 ms) would need a
  two-phase API.

Tolerance probe (scratch implementation, CPU, Slurm 981088): vmapped NS vs per-matrix NS
3.3-4.3% relative L2; BucketedExpertMuon vs ExpertMuon after three steps at most 1.4%; momentum
exact with matching strides. Tests use 10% relative L2 per tensor.

Tests `tests/unit/components/optimizers/test_bucketed_muon.py`: helper vs per-matrix NS without
a process group and on two gloo ranks (pad-only ranks, tall/wide/square, 3-D, counts not a
multiple of the world size; ranks bit-identical); BucketedExpertMuon vs ExpertMuon without a
process group and on two ranks (3 experts, replicas bit-identical); resume from an ExpertMuon
checkpoint; ValueError for 2-D weights.

- Red: `sbatch scripts/test.sbatch tests/unit/components/optimizers/test_bucketed_muon.py`
  (Slurm 981097): six `ModuleNotFoundError`.
- Test validation on the scratch implementation (981098): 6 passed. Mutations (981107), all
  caught: no gather, result offset not advanced, chunk without padding, lr scaled by the
  untransposed shape, no Nesterov, no weight decay, momentum not updated, no ndim check.
- Green (981138): 6 passed. Full suite (981139): 501 passed.

End-to-end benchmark with real forward/backward (`sbatch scripts/bench_lab8_optimizer.sbatch
/work/u7725908/Upwash <assets>`, Slurm 981167, random tokens, 10 timed steps, max over ranks):

| Batch | Optimizers | Step | Dense Muon | Expert Muon | Optimizer share | Throughput |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | campaign (torch Muon + ExpertMuon) | 664.9 ms | 47.3 ms | 93.5 ms | 21.3% | 394k targets/s |
| 128 | DistributedMuon + BucketedExpertMuon | 569.1 ms | 17.6 ms | 31.1 ms | 8.7% | 461k targets/s |
| 32 | campaign | 302.2 ms | 47.2 ms | 93.8 ms | 47.0% | 217k targets/s |
| 32 | DistributedMuon + BucketedExpertMuon | 201.4 ms | 17.7 ms | 31.3 ms | 24.8% | 325k targets/s |

Throughput rises 17% at batch 128 (a 5B-token run drops from about 3.5 to 3.0 hours) and 50% at
batch 32; peak memory is unchanged (42.0 and 37.3 GiB).

## Wiring and smoke run (2026-12-07)

`optimizer_for(model, lr, multiplier, *, distributed=False)` in `src/upwash/mobilemoe.py`
(teammate's file, edited locally): `distributed=True` swaps in `DistributedMuon` and
`BucketedExpertMuon`; the default keeps the campaign's optimizers.
`tests/unit/test_mobilemoe_optimizer_for.py` uses a stand-in module with MobileMoE's parameter
names and checks that the switch changes only the classes, not the parameter partition or any
hyperparameter. Red (Slurm 981234): `TypeError` for the unknown keyword, default case passing.
Green (981243): 2 passed. Full suite (981244): 503 passed.

Smoke run `sbatch scripts/smoke_lab8_distributed.sbatch <assets> /work/u7725908/lab8-smoke`
(Slurm 981262; the worker's step on eight H200s, batch 32, 400 steps, synthetic learnable
bigram data that depend only on step and rank, no Flock or wandb):

| Run | Steps | Max abs CE difference vs campaign run | Mean CE, last 50 steps |
| --- | --- | ---: | ---: |
| campaign optimizers | 1-400 | | 1.4028 |
| campaign optimizers, repeated | 1-400 | 1.66e-2 | 1.4029 |
| DistributedMuon + BucketedExpertMuon | 1-400 | 1.33e-2 | 1.4028 |
| distributed optimizers resumed from the campaign run's step-200 checkpoint | 201-400 | 1.06e-3 | 1.4029 |

Cross entropy falls from 11.919 to 1.396 (the data's floor is ln 4 = 1.386). GPU training here is
not bitwise reproducible (the repeated campaign run differs), and the distributed optimizers stay
inside that run-to-run spread. A campaign-format checkpoint resumes under the distributed
optimizers.

Expert parallelism is not needed for MobileMoE-S: DDP fits in 42 GiB of 141 GiB. Revisit it for
MobileMoE-M or L, or if an architecture change makes the total parameter count much larger.

Jobs before 2026-12-07 01:40 ran on account ACD114087; the Lab 8 scripts now use ACD115198.

Next: the MoE-related parallel work is done. Push `experiments/lab8-parallel` to a new branch
when the user asks, and tell the teammate about `optimizer_for(..., distributed=True)`.
