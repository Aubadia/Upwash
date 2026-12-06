"""optimizer_for's distributed switch (Lab 8, roadmap 038).

With distributed=True the dense Muon and the expert Muon are replaced by DistributedMuon and
BucketedExpertMuon. Both keep their reference's math and state (their own tests compare them with
torch.optim.Muon and ExpertMuon), so the switch must not change which parameters each optimizer
gets or any hyperparameter. The default stays the campaign's optimizers.
"""
from types import SimpleNamespace

import torch


class TinyMoE(torch.nn.Module):
    """Parameter names and shapes in MobileMoE's layout: embeddings, attention, norm, router,
    shared expert and stacked [expert, in, out] weights under ``.experts.``."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(16, 8)
        layer = torch.nn.Module()
        layer.q_proj = torch.nn.Linear(8, 8, bias=False)
        layer.norm = torch.nn.RMSNorm(8)
        layer.feed_forward = torch.nn.Module()
        layer.feed_forward.router = torch.nn.Linear(8, 3, bias=False)
        layer.feed_forward.shared_expert = torch.nn.Linear(8, 12, bias=False)
        layer.feed_forward.experts = torch.nn.Module()
        layer.feed_forward.experts.gate_up_proj = torch.nn.Parameter(torch.zeros(3, 8, 12))
        layer.feed_forward.experts.down_proj = torch.nn.Parameter(torch.zeros(3, 6, 8))
        self.model.layers = torch.nn.ModuleList([layer])
        self.lm_head = torch.nn.Linear(8, 16, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight


def settings(optimizer):
    return [{key: value for key, value in group.items() if key != "params"} for group in optimizer.param_groups]


def parameters(optimizer):
    return [id(p) for group in optimizer.param_groups for p in group["params"]]


def test_default_keeps_the_campaign_optimizers():
    from upwash.components.optimizers.expert_muon import ExpertMuon
    from upwash.mobilemoe import optimizer_for

    optimizer = optimizer_for(TinyMoE(), 0.003, 1.4)
    assert [type(o) for o in optimizer.optimizers] == [torch.optim.Muon, ExpertMuon, torch.optim.AdamW]


def test_distributed_swaps_in_distributed_optimizers_with_the_same_parameters_and_settings():
    from upwash.components.optimizers.bucketed_muon import BucketedExpertMuon
    from upwash.components.optimizers.distributed_muon import DistributedMuon
    from upwash.mobilemoe import optimizer_for

    model = TinyMoE()
    campaign = optimizer_for(model, 0.003, 1.4)
    distributed = optimizer_for(model, 0.003, 1.4, distributed=True)

    assert [type(o) for o in distributed.optimizers] == [DistributedMuon, BucketedExpertMuon, torch.optim.AdamW]
    for expected, actual in zip(campaign.optimizers, distributed.optimizers, strict=True):
        assert parameters(actual) == parameters(expected)
        assert settings(actual) == settings(expected)
