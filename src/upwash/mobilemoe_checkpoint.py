"""DDP checkpointing and clipping with column-sharded STEM token tables."""
import torch
import torch.distributed as dist

from upwash.mobilemoe_architecture import ShardedTable


def table_parameters(model):
    return {f"{name}.weight": module.weight for name, module in model.named_modules()
            if isinstance(module, ShardedTable)}


def clip_gradients(model, tables):
    if not tables:
        return torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    shard_ids = {id(p) for p in tables.values()}
    shared_grads = [p.grad for p in model.parameters() if p.grad is not None and id(p) not in shard_ids]
    local_grads = [p.grad for p in tables.values()]
    squared = torch.stack(torch._foreach_norm(local_grads)).square().sum()
    dist.all_reduce(squared)
    norm = (squared + torch.stack(torch._foreach_norm(shared_grads)).square().sum()).sqrt()
    if not norm.isfinite():
        raise FloatingPointError("Nonfinite global gradient norm")
    torch._foreach_mul_(shared_grads + local_grads, (1 / (norm + 1e-6)).clamp(max=1))
    return norm


def _sidecar(checkpoint, step, rank):
    return checkpoint.parent / f"tables-step{step}-rank{rank}.pt"


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def save_training(checkpoint, model, optimizer, tables, progress):
    rank = dist.get_rank()
    adam = optimizer.optimizers[-1]
    if tables and rank:
        state = {name: (parameter, adam.state[parameter]) for name, parameter in tables.items()}
        atomic_save(state, _sidecar(checkpoint, progress["step"], rank))
    if tables:
        dist.barrier()
    if rank == 0:
        atomic_save({**progress, "model": model.state_dict(),
                     "optimizers": [opt.state_dict() for opt in optimizer.optimizers]}, checkpoint)
    dist.barrier()
    if tables and rank:
        current = _sidecar(checkpoint, progress["step"], rank)
        for old in checkpoint.parent.glob(f"tables-step*-rank{rank}.pt"):
            if old != current:
                old.unlink()


def load_training(checkpoint, model, optimizer, tables, metadata):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if saved["config"] != metadata:
        raise ValueError("Checkpoint recipe mismatch")
    rank = dist.get_rank()
    if tables and rank:
        state = torch.load(_sidecar(checkpoint, saved["step"], rank), map_location="cpu",
                           weights_only=True, mmap=True)
        # Optimizer state_dict indexes follow the flattened parameter groups.
        adam = optimizer.optimizers[-1]
        packed = saved["optimizers"][-1]
        index = {id(p): key for group, saved_group in zip(adam.param_groups, packed["param_groups"], strict=True)
                 for p, key in zip(group["params"], saved_group["params"], strict=True)}
        for name, parameter in tables.items():
            weight, moments = state[name]
            saved["model"][name] = weight
            packed["state"][index[id(parameter)]] = moments
    model.load_state_dict(saved["model"])
    for opt, state in zip(optimizer.optimizers, saved["optimizers"], strict=True):
        opt.load_state_dict(state)
    return saved["seen"], saved["step"], saved["cursor"]


@torch.no_grad()
def export_model(model, tables, folder):
    # Every rank joins each gather. Only the exporter materializes full tables,
    # one at a time on the GPU, then keeps them on the CPU for HF serialization.
    rank = dist.get_rank()
    state = model.state_dict() if rank == 0 else {}
    for name, parameter in tables.items():
        shards = [torch.empty_like(parameter) for _ in range(dist.get_world_size())] if rank == 0 else None
        dist.gather(parameter.detach(), shards, dst=0)
        if rank == 0:
            state[name] = torch.cat([shard.cpu() for shard in shards], dim=1)
    if rank == 0:
        model.set_attn_implementation("sdpa")
        model.save_pretrained(folder, state_dict=state)
