"""Time each phase of one Lab 8 MobileMoE-S training step on eight GPUs (run under torchrun).

Mirrors scripts/lab8_worker.py on experiments/Hoops-and-Loops (b7293a7): DDP over
RoutingObjective, BF16 autocast, micro-batches of 4 sequences with no_sync, global gradient
clipping, CombinedOptimizer(dense Muon, ExpertMuon, AdamW) and the expert-load all-reduce.
Random tokens replace the DCLM stream, and nothing is logged to Flock.

--dense distributed swaps the dense torch.optim.Muon for DistributedMuon, and --experts bucketed
swaps ExpertMuon for BucketedExpertMuon, both with the same settings.
Each phase is bracketed by cuda.synchronize; the reported time is the maximum over ranks.
"""
import argparse
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

SEQ = 2048
MICRO = 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--dense", choices=["torch", "distributed"], default="torch")
    parser.add_argument("--experts", choices=["expert", "bucketed"], default="expert")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    from upwash.components.optimizers.bucketed_muon import BucketedExpertMuon
    from upwash.components.optimizers.combined import CombinedOptimizer
    from upwash.components.optimizers.distributed_muon import DistributedMuon
    from upwash.core.runtime import setup_runtime, teardown_runtime
    from upwash.mobilemoe import RoutingObjective, build_model, optimizer_for

    runtime = setup_runtime("cuda")
    rank, world = runtime.rank, runtime.world_size
    torch.manual_seed(42)
    model = build_model(args.assets).to(runtime.device)
    objective = RoutingObjective(model)
    ddp = torch.nn.parallel.DistributedDataParallel(
        objective, device_ids=[torch.cuda.current_device()], gradient_as_bucket_view=True
    )
    optimizer = optimizer_for(model, 0.003, 1.4)
    dense, experts, adamw = optimizer.optimizers
    if args.dense == "distributed":
        dense = DistributedMuon(dense.param_groups[0]["params"], **dense.defaults)
    if args.experts == "bucketed":
        experts = BucketedExpertMuon(experts.param_groups[0]["params"], **experts.defaults)
    optimizer = CombinedOptimizer([dense, experts, adamw])

    def count(opt):
        return sum(p.numel() for group in opt.param_groups for p in group["params"])

    def matrices(opt):
        total = 0
        for group in opt.param_groups:
            for p in group["params"]:
                total += p.shape[0] if p.ndim == 3 else 1
        return total

    if rank == 0:
        print(f"dense Muon: {matrices(dense)} matrices, {count(dense) / 1e6:.1f}M params "
              f"({type(dense).__name__})")
        print(f"ExpertMuon: {matrices(experts)} matrices, {count(experts) / 1e6:.1f}M params "
              f"({type(experts).__name__})")
        print(f"AdamW: {count(adamw) / 1e6:.1f}M params")

    local_batch = args.batch // world
    generator = torch.Generator(device=runtime.device).manual_seed(rank)
    vocab = model.config.vocab_size
    valid = args.batch * SEQ
    phases = ["forward_backward", "clip", "dense_muon", "expert_muon", "adamw", "balance"]
    totals = dict.fromkeys(phases, 0.0)

    def mark(name, start):
        torch.cuda.synchronize()
        now = time.perf_counter()
        totals[name] += now - start
        return now

    for step in range(args.warmup + args.steps):
        if step == args.warmup:
            totals = dict.fromkeys(phases, 0.0)
        inputs = torch.randint(0, vocab, (local_batch, SEQ), device=runtime.device, generator=generator)
        labels = torch.randint(0, vocab, (local_batch, SEQ), device=runtime.device, generator=generator)
        optimizer.zero_grad()
        torch.cuda.synchronize()
        start = time.perf_counter()
        counts = None
        for first in range(0, local_batch, MICRO):
            stop = min(first + MICRO, local_batch)
            with ddp.no_sync() if stop < local_batch else nullcontext():
                with torch.autocast("cuda", torch.bfloat16):
                    ce, z, load = ddp(inputs[first:stop], labels[first:stop])
                    loss = (ce + 0.0001 * z) * (world / valid)
                loss.backward()
            counts = load if counts is None else counts + load
        start = mark("forward_backward", start)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        start = mark("clip", start)
        dense.step()
        start = mark("dense_muon", start)
        experts.step()
        start = mark("expert_muon", start)
        adamw.step()
        start = mark("adamw", start)
        dist.all_reduce(counts)
        objective.balance(counts)
        mark("balance", start)

    seconds = torch.tensor([totals[name] / args.steps for name in phases], dtype=torch.float64,
                           device=runtime.device)
    dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
    if rank == 0:
        step_time = seconds.sum().item()
        print(f"batch={args.batch} dense={args.dense} experts={args.experts} world={world} steps={args.steps} "
              f"GPU={torch.cuda.get_device_name()}")
        for name, value in zip(phases, seconds.tolist()):
            print(f"  {name:17s} {value * 1e3:9.1f} ms  {value / step_time:6.1%}")
        print(f"  {'step (sum)':17s} {step_time * 1e3:9.1f} ms")
        optimizer_time = seconds[2:5].sum().item()
        print(f"  optimizer share {optimizer_time / step_time:.1%}; "
              f"throughput {valid / step_time / 1e3:.0f}k targets/s")
        print(f"  peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB on rank 0")
    teardown_runtime(runtime)


if __name__ == "__main__":
    main()
