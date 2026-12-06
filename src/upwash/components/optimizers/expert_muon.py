"""Original PyTorch Muon for HF's stacked [expert, in, out] projections."""
import torch
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


class ExpertMuon(torch.optim.Optimizer):
    def __init__(self, params, *, lr, momentum, weight_decay):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for weight in group["params"]:
                if weight.grad is None:
                    continue
                grad = weight.grad.transpose(1, 2)
                state = self.state[weight]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                beta = group["momentum"]
                buf.lerp_(grad, 1 - beta)
                direction = grad.lerp(buf, beta)
                update = torch.vmap(
                    lambda matrix: _zeropower_via_newtonschulz(
                        matrix, (3.4445, -4.775, 2.0315), 5, 1e-7
                    )
                )(direction)
                lr = group["lr"]
                weight.mul_(1 - lr * group["weight_decay"])
                weight.add_(update.transpose(1, 2), alpha=-_adjust_lr(lr, "original", grad.shape[1:]))

