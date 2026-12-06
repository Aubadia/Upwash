"""Short Lab 8 training smoke run comparing the campaign optimizers with the distributed ones.

Run under torchrun on eight GPUs. Mirrors scripts/lab8_worker.py's step: MobileMoE-S from scratch
(seed 42), RoutingObjective under DDP, BF16 autocast, micro-batches of 4 with no_sync, router
z-loss 1e-4, global clipping, CombinedOptimizer from optimizer_for (LR 0.003, AdamW multiplier
1.4), WSD (0.05% warmup, 40% decay, power 1.25) and the expert-bias balance. Data are synthetic
and learnable: each token is followed by one of four fixed successors, chosen at random, so the
cross entropy can fall from about ln(vocab) toward ln(4). Batches depend only on the step and
rank, so every run sees the same data. Nothing is logged to Flock or wandb; rank 0 writes the
per-step global cross entropy to --log.
"""
import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

SEQ = 2048
MICRO = 4
SYMBOLS = 2048
SUCCESSORS = np.random.default_rng(0).integers(0, SYMBOLS, size=(SYMBOLS, 4))


def synthetic_batch(step, rank, rows):
    rng = np.random.default_rng([step, rank])
    tokens = np.empty((rows, SEQ + 1), dtype=np.int64)
    tokens[:, 0] = rng.integers(0, SYMBOLS, rows)
    choices = rng.integers(0, 4, (rows, SEQ))
    for position in range(SEQ):
        tokens[:, position + 1] = SUCCESSORS[tokens[:, position], choices[:, position]]
    return torch.from_numpy(tokens)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--save-at", type=int, help="write a campaign-format checkpoint after this step")
    parser.add_argument("--resume", type=Path, help="continue from a checkpoint written by --save-at")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    from upwash.components.schedulers.wsd import WSDScheduler
    from upwash.config import ScheduleConfig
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
    optimizer = optimizer_for(model, 0.003, 1.4, distributed=args.distributed)
    scheduler = WSDScheduler(optimizer, config=ScheduleConfig(0.0005, 0.4, "power", 1.25), total_steps=args.steps)

    step = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(saved["model"])
        for opt, state in zip(optimizer.optimizers, saved["optimizers"], strict=True):
            opt.load_state_dict(state)
        step = saved["step"]
        scheduler.update = step + 1
        scheduler._apply_lr()
        del saved

    if rank == 0:
        names = [type(o).__name__ for o in optimizer.optimizers]
        print(f"optimizers={names} batch={args.batch} steps={step}->{args.steps} world={world}", flush=True)

    local = args.batch // world
    valid = args.batch * SEQ
    losses = {}
    while step < args.steps:
        tokens = synthetic_batch(step, rank, local).to(runtime.device)
        inputs, labels = tokens[:, :-1], tokens[:, 1:]
        optimizer.zero_grad()
        counts, ce_total = None, torch.zeros((), dtype=torch.float64, device=runtime.device)
        for first in range(0, local, MICRO):
            stop = min(first + MICRO, local)
            with ddp.no_sync() if stop < local else nullcontext():
                with torch.autocast("cuda", torch.bfloat16):
                    ce, z, load = ddp(inputs[first:stop], labels[first:stop])
                    loss = (ce + 0.0001 * z) * (world / valid)
                loss.backward()
            ce_total += ce.detach()
            counts = load if counts is None else counts + load
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        dist.all_reduce(counts)
        objective.balance(counts)
        dist.all_reduce(ce_total)
        step += 1
        losses[step] = ce_total.item() / valid
        if rank == 0 and (step % 50 == 0 or step == args.steps):
            print(f"step {step} cross_entropy {losses[step]:.4f}", flush=True)
        if args.save_at == step and rank == 0:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "optimizers": [o.state_dict() for o in optimizer.optimizers],
                        "step": step}, args.checkpoint)
            print(f"saved checkpoint at step {step}", flush=True)
        if args.save_at == step:
            dist.barrier()

    if rank == 0:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps(losses))
        assert all(math.isfinite(v) for v in losses.values())
    teardown_runtime(runtime)


if __name__ == "__main__":
    main()
