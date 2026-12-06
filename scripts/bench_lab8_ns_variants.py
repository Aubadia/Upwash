"""Smoke-benchmark ways to split Lab 8 Muon Newton-Schulz across eight ranks (run under torchrun).

Prototypes only (not production code). Uses MobileMoE-S parameter shapes from
experiments/Hoops-and-Loops (b7293a7) and identical random gradients on every rank (the DDP
precondition). Times one optimizer step per variant (max over ranks) and compares one step from
the same state against the single-rank reference: torch.optim.Muon for dense, ExpertMuon's math
for the 3-D expert tensors.

Dense:   reference (every rank, torch Muon) | owner i % W + broadcast | cost-greedy owner + broadcast
         | shape buckets: batched NS on each rank's slice + async all_gather per bucket
Experts: reference (every rank, ExpertMuon) | A: split experts, all_gather per tensor
         | B: whole-tensor cost-greedy owner + broadcast
         | C-k: each rank's expert slices of same-shape tensors in k groups per shape, one batched
           NS and one async all_gather per group
Floor:   momentum and parameter update only (no NS, no communication)
"""
import argparse
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

NS = ((3.4445, -4.775, 2.0315), 5, 1e-7)


def ns_cost(shape):
    """Newton-Schulz FLOPs per iteration (up to a constant) for a 2-D or stacked 3-D shape."""
    count = shape[0] if len(shape) == 3 else 1
    m, n = sorted(shape[-2:])
    return count * (4 * m * m * n + 2 * m ** 3)


def greedy_owners(costs, world):
    """Largest cost first, each to the currently least-loaded rank."""
    loads = [0.0] * world
    owners = [0] * len(costs)
    for index in sorted(range(len(costs)), key=lambda i: -costs[i]):
        rank = min(range(world), key=loads.__getitem__)
        owners[index] = rank
        loads[rank] += costs[index]
    return owners, loads


# ---- dense (torch Muon math, settings of optimizer_for) ----

def dense_updates(grads, bufs, momentum):
    updates = []
    for grad, buf in zip(grads, bufs):
        buf.lerp_(grad, 1 - momentum)
        updates.append(grad.lerp(buf, momentum))
    return updates


def dense_apply(params, update, index, lr, wd):
    params[index].mul_(1 - lr * wd)
    params[index].add_(update, alpha=-_adjust_lr(lr, "original", params[index].shape))


def dense_reference(params, grads, bufs, lr, wd, momentum, **_):
    for index, update in enumerate(dense_updates(grads, bufs, momentum)):
        dense_apply(params, _zeropower_via_newtonschulz(update, *NS), index, lr, wd)


def dense_owned(params, grads, bufs, lr, wd, momentum, owners, rank, **_):
    updates = dense_updates(grads, bufs, momentum)
    mine = {i: _zeropower_via_newtonschulz(u, *NS).contiguous()
            for i, u in enumerate(updates) if owners[i] == rank}
    for index, param in enumerate(params):
        update = mine.get(index)
        if update is None:
            update = torch.empty(param.shape, dtype=torch.bfloat16, device=param.device)
        dist.broadcast(update, src=owners[index])
        dense_apply(params, update, index, lr, wd)


# ---- experts (ExpertMuon math: [E, in, out] weights, NS on grad.transpose(1, 2)) ----

def expert_directions(grads, bufs, momentum):
    directions = []
    for grad, buf in zip(grads, bufs):
        g = grad.transpose(1, 2)
        buf.lerp_(g, 1 - momentum)
        directions.append(g.lerp(buf, momentum))
    return directions


def expert_ns(direction):
    return torch.vmap(lambda matrix: _zeropower_via_newtonschulz(matrix, *NS))(direction)


def expert_apply(params, update, index, lr, wd):
    weight = params[index]
    weight.mul_(1 - lr * wd)
    weight.add_(update.transpose(1, 2), alpha=-_adjust_lr(lr, "original", update.shape[1:]))


def expert_reference(params, grads, bufs, lr, wd, momentum, **_):
    for index, direction in enumerate(expert_directions(grads, bufs, momentum)):
        expert_apply(params, expert_ns(direction), index, lr, wd)


def expert_split(params, grads, bufs, lr, wd, momentum, rank, world, **_):
    """A: rank r orthogonalizes experts [r*chunk, (r+1)*chunk) of every tensor, then all_gather."""
    directions = expert_directions(grads, bufs, momentum)
    gathered = []
    for direction in directions:
        experts = direction.shape[0]
        chunk = -(-experts // world)
        first, stop = rank * chunk, min((rank + 1) * chunk, experts)
        local = direction.new_zeros((chunk, *direction.shape[1:]), dtype=torch.bfloat16)
        if first < stop:
            local[: stop - first] = expert_ns(direction[first:stop])
        out = local.new_empty((chunk * world, *direction.shape[1:]))
        dist.all_gather_into_tensor(out, local)
        gathered.append(out[:experts])
    for index, update in enumerate(gathered):
        expert_apply(params, update, index, lr, wd)


def expert_owned(params, grads, bufs, lr, wd, momentum, owners, rank, **_):
    """B: each whole expert tensor is orthogonalized by one owner, then broadcast."""
    directions = expert_directions(grads, bufs, momentum)
    mine = {i: expert_ns(d).contiguous() for i, d in enumerate(directions) if owners[i] == rank}
    for index, direction in enumerate(directions):
        update = mine.get(index)
        if update is None:
            update = torch.empty(direction.shape, dtype=torch.bfloat16, device=direction.device)
        dist.broadcast(update, src=owners[index])
        expert_apply(params, update, index, lr, wd)


def dense_ns_only(params, grads, bufs, lr, wd, momentum, owners, rank, **_):
    updates = dense_updates(grads, bufs, momentum)
    for index, update in enumerate(updates):
        if owners[index] == rank:
            _zeropower_via_newtonschulz(update, *NS).contiguous()


def dense_comm_only(params, grads, bufs, lr, wd, momentum, owners, rank, **_):
    for index, param in enumerate(params):
        dist.broadcast(torch.empty(param.shape, dtype=torch.bfloat16, device=param.device), src=owners[index])


def expert_split_ns_only(params, grads, bufs, lr, wd, momentum, rank, world, **_):
    for direction in expert_directions(grads, bufs, momentum):
        chunk = -(-direction.shape[0] // world)
        first, stop = rank * chunk, min((rank + 1) * chunk, direction.shape[0])
        if first < stop:
            expert_ns(direction[first:stop])


def expert_split_comm_only(params, grads, bufs, lr, wd, momentum, rank, world, **_):
    for grad in grads:
        chunk = -(-grad.shape[0] // world)
        local = torch.zeros((chunk, grad.shape[2], grad.shape[1]), dtype=torch.bfloat16, device=grad.device)
        dist.all_gather_into_tensor(local.new_empty((chunk * world, *local.shape[1:])), local)


def expert_owned_ns_only(params, grads, bufs, lr, wd, momentum, owners, rank, **_):
    for index, direction in enumerate(expert_directions(grads, bufs, momentum)):
        if owners[index] == rank:
            expert_ns(direction).contiguous()


def expert_owned_comm_only(params, grads, bufs, lr, wd, momentum, owners, rank, **_):
    for index, grad in enumerate(grads):
        update = torch.empty((grad.shape[0], grad.shape[2], grad.shape[1]), dtype=torch.bfloat16, device=grad.device)
        dist.broadcast(update, src=owners[index])


# ---- shape buckets (dense) and grouped expert slices (C) ----

def dense_buckets(params, grads, bufs, lr, wd, momentum, rank, world, **_):
    """Wide-oriented shape buckets; rank r runs batched NS on a contiguous chunk, async all_gather."""
    updates = dense_updates(grads, bufs, momentum)
    buckets = {}
    for index, update in enumerate(updates):
        buckets.setdefault((min(update.shape), max(update.shape)), []).append(index)
    pending = []
    for (rows, cols), indices in buckets.items():
        chunk = -(-len(indices) // world)
        mine = indices[rank * chunk:(rank + 1) * chunk]
        local = updates[0].new_zeros((chunk, rows, cols), dtype=torch.bfloat16)
        if mine:
            wide = torch.stack([updates[i].mT if updates[i].shape[0] > updates[i].shape[1] else updates[i]
                                for i in mine])
            local[:len(mine)] = expert_ns(wide)
        out = local.new_empty((chunk * world, rows, cols))
        pending.append((indices, out, dist.all_gather_into_tensor(out, local, async_op=True)))
    for indices, out, work in pending:
        work.wait()
        for slot, index in enumerate(indices):
            update = out[slot]
            if params[index].shape[0] > params[index].shape[1]:
                update = update.mT
            dense_apply(params, update, index, lr, wd)


def expert_grouped(params, grads, bufs, lr, wd, momentum, rank, world, groups_per_shape, **_):
    """C: rank r takes experts [r*chunk, (r+1)*chunk) of every tensor; same-shape tensors are
    split into groups_per_shape groups, each one batched NS call and one async all_gather."""
    directions = expert_directions(grads, bufs, momentum)
    by_shape = {}
    for index, direction in enumerate(directions):
        by_shape.setdefault(tuple(direction.shape), []).append(index)
    pending = []
    for (experts, rows, cols), indices in by_shape.items():
        chunk = -(-experts // world)
        first, stop = rank * chunk, min((rank + 1) * chunk, experts)
        size = -(-len(indices) // groups_per_shape)
        for start in range(0, len(indices), size):
            group = indices[start:start + size]
            local = directions[0].new_zeros((len(group), chunk, rows, cols), dtype=torch.bfloat16)
            if first < stop:
                batch = torch.cat([directions[i][first:stop] for i in group])
                local[:, :stop - first] = expert_ns(batch).reshape(len(group), stop - first, rows, cols)
            out = local.new_empty((world, len(group), chunk, rows, cols))
            work = dist.all_gather_into_tensor(out.view(-1, rows, cols), local.view(-1, rows, cols),
                                               async_op=True)
            pending.append((group, out, work))
    for group, out, work in pending:
        work.wait()
        for position, index in enumerate(group):
            update = out[:, position].reshape(-1, *out.shape[-2:])[:directions[index].shape[0]]
            expert_apply(params, update, index, lr, wd)


def dense_floor(params, grads, bufs, lr, wd, momentum, **_):
    for index, update in enumerate(dense_updates(grads, bufs, momentum)):
        dense_apply(params, update, index, lr, wd)


def expert_floor(params, grads, bufs, lr, wd, momentum, **_):
    for index, direction in enumerate(expert_directions(grads, bufs, momentum)):
        expert_apply(params, direction, index, lr, wd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    from upwash.core.runtime import setup_runtime, teardown_runtime
    from upwash.mobilemoe import build_model, optimizer_for

    runtime = setup_runtime("cuda")
    rank, world, device = runtime.rank, runtime.world_size, runtime.device
    torch.manual_seed(42)  # same initial weights on every rank, as DDP guarantees in training
    model = build_model(args.assets)
    dense_opt, expert_opt, _ = optimizer_for(model, 0.003, 1.4).optimizers
    settings = {"lr": 0.003, "wd": 0.0175 / model.config.hidden_size, "momentum": 0.9,
                "rank": rank, "world": world}

    def tensors(opt):
        return [p.detach().to(device) for group in opt.param_groups for p in group["params"]]

    families = {"dense": tensors(dense_opt), "experts": tensors(expert_opt)}
    del model
    generator = torch.Generator(device=device).manual_seed(0)  # same gradients on every rank
    grads = {name: [torch.randn(p.shape, device=device, generator=generator) for p in values]
             for name, values in families.items()}

    for name in families:
        for label, values in (("params", families[name]), ("grads", grads[name])):
            local = torch.stack([v.double().sum() for v in values]).sum().reshape(1)
            every = [torch.zeros_like(local) for _ in range(world)]
            dist.all_gather(every, local)
            if rank == 0:
                same = all(torch.equal(e, every[0]) for e in every)
                print(f"{name} {label} identical across ranks: {same}")

    dense_costs = [ns_cost(p.shape) for p in families["dense"]]
    expert_costs = [ns_cost(p.shape) for p in families["experts"]]
    round_robin = [i % world for i in range(len(dense_costs))]
    dense_greedy, dense_loads = greedy_owners(dense_costs, world)
    expert_greedy, expert_loads = greedy_owners(expert_costs, world)

    def imbalance(owners, costs):
        loads = [0.0] * world
        for owner, cost in zip(owners, costs):
            loads[owner] += cost
        return max(loads) / (sum(loads) / world)

    if rank == 0:
        print(f"dense {len(dense_costs)} matrices; busiest/mean NS cost: "
              f"i%W {imbalance(round_robin, dense_costs):.2f}, greedy {imbalance(dense_greedy, dense_costs):.2f}")
        print(f"experts {len(expert_costs)} tensors {sorted({tuple(p.shape) for p in families['experts']})}; "
              f"busiest/mean: i%W {imbalance([i % world for i in range(len(expert_costs))], expert_costs):.2f}, "
              f"greedy {imbalance(expert_greedy, expert_costs):.2f}, split A 1.00 (+pad)")

    variants = [
        ("dense", "reference (torch Muon on every rank)", dense_reference, {}),
        ("dense", "owner i%W + broadcast (current DistributedMuon)", dense_owned, {"owners": round_robin}),
        ("dense", "owner cost-greedy + broadcast", dense_owned, {"owners": dense_greedy}),
        ("experts", "reference (ExpertMuon on every rank)", expert_reference, {}),
        ("experts", "A: split experts + all_gather", expert_split, {}),
        ("experts", "B: tensor owner cost-greedy + broadcast", expert_owned, {"owners": expert_greedy}),
        ("dense", "shape buckets + async all_gather", dense_buckets, {}),
        ("experts", "C-2: 1 group per shape + async all_gather", expert_grouped, {"groups_per_shape": 1}),
        ("experts", "C-10: 5 groups per shape + async all_gather", expert_grouped, {"groups_per_shape": 5}),
        ("experts", "C-40: 1 tensor per group (A, async)", expert_grouped, {"groups_per_shape": 20}),
        ("dense", "  floor: momentum + update only", dense_floor, {"part": True}),
        ("experts", "  floor: momentum + update only", expert_floor, {"part": True}),
        ("dense", "  part: greedy owned NS only", dense_ns_only, {"owners": dense_greedy, "part": True}),
        ("dense", "  part: broadcasts only", dense_comm_only, {"owners": dense_greedy, "part": True}),
        ("experts", "  part: A local NS only", expert_split_ns_only, {"part": True}),
        ("experts", "  part: A all_gathers only", expert_split_comm_only, {"part": True}),
        ("experts", "  part: B owned NS only", expert_owned_ns_only, {"owners": expert_greedy, "part": True}),
        ("experts", "  part: B broadcasts only", expert_owned_comm_only, {"owners": expert_greedy, "part": True}),
    ]

    references = {}
    for family, label, function, extra in variants:
        # One step from the shared initial state for the agreement check.
        params = [p.clone() for p in families[family]]
        bufs = [torch.zeros_like(g.transpose(1, 2) if family == "experts" else g) for g in grads[family]]
        function(params, grads[family], bufs, **settings, **extra)
        torch.cuda.synchronize()
        if extra.get("part"):
            agreement = "timing part only"
        elif "reference" in label:
            references[family] = [p.clone() for p in params]
            agreement = "reference"
        else:
            diffs = [(a - b).abs().max().item() for a, b in zip(params, references[family])]
            exact = all(torch.equal(a, b) for a, b in zip(params, references[family]))
            agreement = f"max|diff| {max(diffs):.2e}, bitwise {'yes' if exact else 'no'}"
        checksum = torch.stack([p.double().sum() for p in params]).sum().reshape(1)
        sums = [torch.zeros_like(checksum) for _ in range(world)]
        dist.all_gather(sums, checksum)
        replicas = "replicas equal" if all(torch.equal(s, sums[0]) for s in sums) else "REPLICAS DIFFER"

        for step in range(args.warmup + args.steps):
            if step == args.warmup:
                torch.cuda.synchronize()
                dist.barrier()
                start = time.perf_counter()
            function(params, grads[family], bufs, **settings, **extra)
        torch.cuda.synchronize()
        elapsed = torch.tensor([(time.perf_counter() - start) / args.steps], device=device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(f"{family:7s} {label:48s} {elapsed.item() * 1e3:7.1f} ms  {agreement}; {replicas}")
        del params, bufs
        torch.cuda.empty_cache()
    teardown_runtime(runtime)


if __name__ == "__main__":
    main()
