"""Muon with Newton-Schulz split across data-parallel ranks (roadmap task 038)."""

import torch
import torch.distributed as dist
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


class DistributedMuon(torch.optim.Muon):
    """torch.optim.Muon whose Newton-Schulz work is shared across ranks.

    Requires identical gradients on every rank when ``step()`` runs (after the DDP all-reduce).
    Every rank keeps the full momentum, so the state matches torch.optim.Muon. Parameter ``i`` of a
    param group is orthogonalized on rank ``i % world_size`` and broadcast to the other ranks.
    Without an initialized process group it behaves as torch.optim.Muon.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if dist.is_available() and dist.is_initialized():
            rank, world_size = dist.get_rank(), dist.get_world_size()
        else:
            rank, world_size = 0, 1

        for group in self.param_groups:
            lr = float(group["lr"])
            params, grads, bufs = [], [], []
            self._init_group(group, params, grads, bufs)

            momentum = group["momentum"]
            updates = []
            for grad, buf in zip(grads, bufs):
                buf.lerp_(grad, 1-momentum)
                if group["nesterov"]:
                    updates.append(grad.lerp(buf, momentum))
                else:
                    updates.append(buf)

            owners = [index % world_size for index in range(len(params))]

            # Run all owned Newton-Schulz before the first broadcast. Interleaving them makes each
            # rank wait for the previous owner, which serializes the work across ranks.
            orthogonalized = {}
            for index, update in enumerate(updates):
                if owners[index] == rank:
                    ortho = _zeropower_via_newtonschulz(
                        update, group["ns_coefficients"], group["ns_steps"], group["eps"]
                    )
                    # Tall matrices come back as a transposed view; broadcast needs contiguous memory.
                    orthogonalized[index] = ortho.contiguous()

            for index, param in enumerate(params):
                if index in orthogonalized:
                    update = orthogonalized[index]
                else:
                    update = torch.empty(param.shape, dtype=torch.bfloat16, device=param.device)
                if world_size > 1:
                    dist.broadcast(update, src=owners[index])
                param.mul_(1 - lr * group["weight_decay"])
                param.add_(update, alpha=-_adjust_lr(lr, group["adjust_lr_fn"], param.shape))
        return loss
