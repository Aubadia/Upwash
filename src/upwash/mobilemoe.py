"""Adapt Meta's pinned HF MobileMoE implementation for Upwash and Flock."""
import hashlib
import importlib
from functools import lru_cache
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask

from upwash.components.kernels.fa3 import register_upwash_fa3_wrapper
from upwash.components.optimizers.bucketed_muon import BucketedExpertMuon
from upwash.components.optimizers.combined import CombinedOptimizer
from upwash.components.optimizers.distributed_muon import DistributedMuon
from upwash.components.optimizers.expert_muon import ExpertMuon

REVISION = "d652af6d8df8391bb9e98c77bbd496d3a5efd478"
REPO = "facebook/MobileMoE-S-Base"


@lru_cache
def register(assets: Path):
    if assets.name != REVISION:
        raise ValueError(f"Expected the pinned {REPO} revision {REVISION}")
    for name, expected in {
        "modeling_mobilemoe.py": "75bca32dd1929ac3d0db3df5153236179fe31584f2ff7e03d8c61858116b429f",
        "configuration_mobilemoe.py": "00d11a52e3fcfdb674bc623341cb6eaefbb70b77cb5e337dabf40bc354bf29f5",
    }.items():
        if hashlib.sha256((assets / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected MobileMoE source: {name}")
    sys.path.insert(0, str(assets.parent))
    try:
        module = importlib.import_module(f"{REVISION}.modeling_mobilemoe")
    finally:
        sys.path.pop(0)

    # Meta's Transformers 4.57 mask call and tied-weight metadata have new names in v5.
    def mask(config, input_embeds, attention_mask, cache_position, past_key_values, position_ids):
        return create_causal_mask(config, input_embeds, attention_mask, past_key_values, position_ids)

    original_init = module.MobileMoEConfig.__init__

    def init_config(self, *args, **kwargs):
        # v5 serializes RoPE as one dictionary. Meta initializes the legacy fields.
        rope = kwargs.pop("rope_parameters", None)
        if rope:
            kwargs.setdefault("rope_theta", rope.get("rope_theta", 500000.0))
            kwargs.setdefault("rope_scaling", rope if rope.get("rope_type") != "default" else None)
        original_init(self, *args, **kwargs)

    original_rotary_init = module.MobileMoERotaryEmbedding.__init__

    def init_rotary(self, config, device=None):
        # Meta computes frequencies with Python scalar comparisons. HF v5 reloads
        # on meta and allocates uninitialized nonpersistent buffers afterwards.
        with torch.device("cpu"):
            original_rotary_init(self, config, device="cpu")
        self._non_persistent_buffers_set.discard("inv_freq")

    module.MobileMoERotaryEmbedding.__init__ = init_rotary
    module.MobileMoEConfig.__init__ = init_config
    module.MobileMoEPreTrainedModel._can_set_attn_implementation = classmethod(lambda cls: True)
    module.create_causal_mask = mask
    module.MobileMoEForCausalLM._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    from upwash.mobilemoe_architecture import install
    install(module)
    AutoConfig.register("mobilemoe", module.MobileMoEConfig, exist_ok=True)
    AutoModelForCausalLM.register(module.MobileMoEConfig, module.MobileMoEForCausalLM, exist_ok=True)
    register_upwash_fa3_wrapper()
    return module


def build_model(assets, *, tiny=False, backend="upwash_fa3", architecture=None, sharded=False):
    register(assets)
    config = AutoConfig.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
    if tiny:
        config.hidden_size, config.intermediate_size, config.intermediate_size_mlp = 64, 32, 64
        config.num_hidden_layers, config.num_local_experts, config.num_experts_per_tok = 1, 4, 2
        config.num_attention_heads, config.num_key_value_heads, config.head_dim = 2, 1, 32
        config.vocab_size, config.moe_layers = 128, [0]
        config.no_rope_layers, config.layer_types = [1], ["full_attention"]
        config.bos_token_id, config.eos_token_id = 1, 2
    config.use_cache = False
    if architecture is not None:
        config.upwash_architecture = architecture
    from upwash.mobilemoe_architecture import ShardedTable, shard_tables
    if sharded:
        from upwash.components.stem.parallel import initialize_stem_process_group
        initialize_stem_process_group(torch.distributed.get_world_size())
    scope = shard_tables.set(sharded)
    try:
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation=backend)
    finally:
        shard_tables.reset(scope)
    if sharded:
        for index, table in enumerate(m for m in model.modules() if isinstance(m, ShardedTable)):
            seed = 42000 + index * torch.distributed.get_world_size() + torch.distributed.get_rank()
            rng = torch.Generator(device=table.weight.device).manual_seed(seed)
            torch.nn.init.normal_(table.weight, std=config.initializer_range, generator=rng)
    return model


def grouped_route(layer, hidden_states):
    from types import SimpleNamespace
    from transformers.integrations.moe import grouped_mm_experts_forward

    hidden = hidden_states.reshape(-1, layer.hidden_dim)
    with torch.autocast(hidden.device.type, enabled=False):
        logits = F.linear(hidden.float(), layer.router.weight.float())
        scores = logits.sigmoid()
        indices = (scores + layer.expert_bias).topk(layer.top_k).indices
        weights = scores.gather(1, indices)
        if layer.norm_topk_prob:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * layer.routed_scaling_factor
    dtype = torch.get_autocast_dtype(hidden.device.type) if torch.is_autocast_enabled(hidden.device.type) else hidden.dtype
    experts = layer.experts
    def swiglu(proj):
        gate, up = proj.chunk(2, dim=-1)
        return experts.act_fn(gate) * up
    # HF's grouped implementation accepts Meta's transposed fused layout.
    group = SimpleNamespace(num_experts=layer.num_experts, _is_expert_parallel=False,
                            has_gate=True, has_bias=False, has_post_expert_norm=False,
                            is_transposed=True, _apply_gate=swiglu,
                            gate_up_proj=experts.gate_up_proj.to(dtype),
                            down_proj=experts.down_proj.to(dtype))
    routed = grouped_mm_experts_forward(group, hidden.to(dtype), indices, weights)
    return routed + layer.shared_expert(hidden), logits


class RoutingObjective(torch.nn.Module):
    """Keep the HF forward, collecting the router outputs normally discarded by its decoder."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.layers = [layer.feed_forward for layer in model.model.layers if layer.is_moe_layer]
        from types import MethodType
        for layer in self.layers:
            layer.forward = MethodType(grouped_route, layer)
        self.z_terms = []
        self.loads = []
        self.valid = None
        self.hooks = [layer.register_forward_hook(self._observe) for layer in self.layers]

    def _observe(self, layer, inputs, output):
        logits = output[1].float()
        selected = (logits.detach().sigmoid() + layer.expert_bias).topk(layer.top_k).indices
        self.z_terms.append((logits.logsumexp(-1).square() * self.valid).sum())
        counts = logits.new_zeros(layer.num_experts)
        counts.scatter_add_(0, selected.flatten(), self.valid[:, None].expand_as(selected).flatten())
        self.loads.append(counts)

    def forward(self, inputs, targets):
        self.z_terms.clear()
        self.loads.clear()
        self.valid = (targets.reshape(-1) != -100).float()
        logits = self.model(inputs).logits
        ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
        z = torch.stack(self.z_terms).mean()
        return ce, z, torch.stack(self.loads).detach()

    @torch.no_grad()
    def balance(self, global_counts):
        for counts, layer in zip(global_counts, self.layers, strict=True):
            layer.expert_bias.add_((counts.mean() - counts).sign(), alpha=0.001)


def optimizer_for(model, lr, multiplier, *, distributed=False):
    """distributed=True splits Newton-Schulz across DDP ranks with the same math and state."""
    if distributed:
        dense_muon, expert_muon = DistributedMuon, BucketedExpertMuon
    else:
        dense_muon, expert_muon = torch.optim.Muon, ExpertMuon
    experts, matrices, companion = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 3 and ".experts." in name:
            experts.append(parameter)
        elif parameter.ndim == 2 and not name.endswith(("embed_tokens.weight", "lm_head.weight",
                                                        "embed_tokens_per_layer.weight", "token_table.weight")):
            matrices.append(parameter)
        else:
            companion.append(parameter)
    decay = 0.0175 / model.config.hidden_size
    return CombinedOptimizer([
        dense_muon(matrices, lr=lr, momentum=0.9, weight_decay=decay, adjust_lr_fn="original"),
        expert_muon(experts, lr=lr, momentum=0.9, weight_decay=decay),
        torch.optim.AdamW(companion, lr=lr * multiplier, betas=(0.9, 0.99),
                          weight_decay=decay, fused=companion[0].is_cuda),
    ])

