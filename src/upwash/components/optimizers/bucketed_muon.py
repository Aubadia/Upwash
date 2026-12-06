"""Muon Newton-Schulz in shape buckets split across data-parallel ranks (Lab 8 experiment, task 038).

Vibe-coded on experiments/lab8-parallel. The reviewed DistributedMuon in distributed_muon.py and
the teammate's ExpertMuon in expert_muon.py are left unchanged.
"""
import torch
import torch.distributed as dist
from torch.optim._muon import DEFAULT_A, DEFAULT_B, DEFAULT_C, DEFAULT_NS_STEPS, EPS
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from upwash.components.optimizers.expert_muon import ExpertMuon


def bucketed_newton_schulz(matrices, ns_coefficients, ns_steps, eps):
    """Orthogonalize 2-D matrices and stacked 3-D tensors (one matrix per leading index).

    Every rank must pass the same tensors. Matrices are grouped by shape in input order; each
    group is split into equal contiguous chunks (zero-padded to a multiple of the world size), each
    rank runs torch's Newton-Schulz on its chunk with vmap, and one all_gather_into_tensor per
    group shares the bf16 results. Without an initialized process group everything runs locally.
    Returns bf16 tensors with the input shapes, identical on every rank.
    """
    if dist.is_available() and dist.is_initialized():
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank, world_size = 0, 1

    buckets = {}
    for index, tensor in enumerate(matrices):
        buckets.setdefault(tuple(tensor.shape[-2:]), []).append(index)

    results = [None] * len(matrices)
    for (rows, cols), indices in buckets.items():
        units = [matrices[index].reshape(-1, rows, cols) for index in indices]
        total = sum(unit.shape[0] for unit in units)
        chunk = -(-total // world_size)
        first, stop = rank * chunk, min((rank + 1) * chunk, total)

        owned, offset = [], 0
        for unit in units:
            low, high = max(first, offset), min(stop, offset + unit.shape[0])
            if low < high:
                owned.append(unit[low - offset:high - offset])
            offset += unit.shape[0]

        # Padding slots stay zero; a rank may hold only padding but still joins the gather.
        local = units[0].new_zeros((chunk, rows, cols), dtype=torch.bfloat16)
        if owned:
            local[:stop - first] = torch.vmap(
                lambda matrix: _zeropower_via_newtonschulz(matrix, ns_coefficients, ns_steps, eps)
            )(torch.cat(owned))

        if world_size > 1:
            gathered = local.new_empty((chunk * world_size, rows, cols))
            dist.all_gather_into_tensor(gathered, local)
        else:
            gathered = local

        offset = 0
        for index, unit in zip(indices, units):
            results[index] = gathered[offset:offset + unit.shape[0]].reshape(matrices[index].shape)
            offset += unit.shape[0]
    return results


class BucketedExpertMuon(ExpertMuon):
    """ExpertMuon whose per-expert Newton-Schulz is shared across ranks with bucketed_newton_schulz.

    Same math, settings and state as ExpertMuon, so its checkpoints load unchanged. Requires
    identical gradients on every rank when ``step()`` runs (DDP without expert parallelism). Every
    rank keeps the full momentum.
    """

    def __init__(self, params, *, lr, momentum, weight_decay):
        super().__init__(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        for group in self.param_groups:
            for weight in group["params"]:
                if weight.ndim != 3:
                    raise ValueError(f"expected stacked [expert, in, out] weights, got shape {tuple(weight.shape)}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta = group["momentum"]
            weights, directions = [], []
            for weight in group["params"]:
                if weight.grad is None:
                    continue
                grad = weight.grad.transpose(1, 2)
                state = self.state[weight]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1 - beta)
                weights.append(weight)
                directions.append(grad.lerp(buf, beta))

            updates = bucketed_newton_schulz(directions, (DEFAULT_A, DEFAULT_B, DEFAULT_C), DEFAULT_NS_STEPS, EPS)
            lr = group["lr"]
            for weight, update in zip(weights, updates):
                weight.mul_(1 - lr * group["weight_decay"])
                weight.add_(update.transpose(1, 2), alpha=-_adjust_lr(lr, "original", update.shape[1:]))
        return loss
