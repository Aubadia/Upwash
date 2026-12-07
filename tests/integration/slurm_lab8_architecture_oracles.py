"""Pinned architecture-component comparisons with common float32 inputs."""
from copy import deepcopy
from pathlib import Path
import os

import pytest
import torch
from torch import nn
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

import gated_attention_reference
from upwash.mobilemoe import build_model, register
from upwash.mobilemoe_architecture import active_matrix_weights
from scripts.lab8_architecture import singles


def test_all_full_size_recipes_count_actual_weights():
    assets = Path(os.environ["LAB8_ASSETS"])
    for recipe in singles():
        with torch.device("meta"):
            model = build_model(assets, backend="sdpa", architecture=recipe.architecture)
        assert active_matrix_weights(model) == recipe.metadata["active_parameters"]


@pytest.mark.parametrize("kind", ["headwise", "elementwise"])
def test_g1_matches_authors_eager_forward_and_backward(kind):
    assets = Path(os.environ["LAB8_ASSETS"])
    config = build_model(assets, tiny=True, backend="eager").config
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = 4, 2, 16
    config.use_qk_norm = False
    config.no_rope_layers = [0]
    config.upwash_architecture = {"gate":kind, "ple_dim":0, "stem_layers":[]}
    target = register(assets).MobileMoEDecoderLayer(config, 0).self_attn
    source = deepcopy(target)
    source.headwise_attn_output_gate = kind == "headwise"
    source.elementwise_attn_output_gate = kind == "elementwise"
    source.num_heads = config.num_attention_heads
    source.inv_sqrt_head_dim = config.head_dim**-.5
    source.use_qk_norm = False
    x = torch.randn(2, 7, 64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    cos = torch.ones(2, 7, config.head_dim)
    mask = torch.full((2, 1, 7, 7), float("-inf")).triu(1)
    expected = gated_attention_reference.forward(source, y, attention_mask=mask,
                                                  position_embeddings=(cos, torch.zeros_like(cos)))[0]
    expected.square().sum().backward()
    actual = target(x, None, attention_mask=mask)[0]
    actual.square().sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, y.grad)
    for p, ref in zip(target.parameters(), source.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref.grad)


class ZeroAttention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return torch.zeros_like(hidden_states), None


class ZeroMlp(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class ZeroExperts(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x), None


def test_ple_residual_matches_transformers_gemma4_decoder():
    model = build_model(Path(os.environ["LAB8_ASSETS"]), tiny=True, backend="eager",
                        architecture={"gate":"none", "ple_dim":16, "stem_layers":[]})
    layer = model.model.layers[0]
    layer.self_attn, layer.feed_forward = ZeroAttention(), ZeroExperts()
    oracle = nn.Module()
    oracle.input_layernorm = oracle.post_attention_layernorm = nn.Identity()
    oracle.pre_feedforward_layernorm = oracle.post_feedforward_layernorm = nn.Identity()
    oracle.self_attn, oracle.mlp = ZeroAttention(), ZeroMlp()
    oracle.enable_moe_block = False
    oracle.layer_scalar = 1.
    oracle.act_fn = nn.GELU(approximate="tanh")
    oracle.hidden_size_per_layer_input = 16
    for name in ("per_layer_input_gate", "per_layer_projection", "post_per_layer_input_norm"):
        setattr(oracle, name, deepcopy(getattr(layer, name)))
    x = torch.randn(2, 7, 64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    tokens = torch.randn(2, 7, 1, 16, requires_grad=True)
    copy = tokens.detach().clone().requires_grad_()
    expected = Gemma4TextDecoderLayer.forward(oracle, y, copy[:,:,0])
    expected.square().sum().backward()
    actual = layer(x, ple_inputs=tokens)
    actual.square().sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, y.grad)
    torch.testing.assert_close(tokens.grad, copy.grad)
    for name in ("per_layer_input_gate", "per_layer_projection", "post_per_layer_input_norm"):
        torch.testing.assert_close(getattr(layer,name).weight.grad, getattr(oracle,name).weight.grad)
