"""MobileMoE-S adapters for G1 attention, Gemma 4 PLE and shared-expert STEM."""
# G1 logic adapted from qiuzh20/gated_attention, Apache-2.0.
# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
from contextvars import ContextVar
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from upwash.components.stem import StemFeedForward
from upwash.components.stem.parallel import ParallelEmbedding

# Meta calls the shared expert with only flattened hidden states. Scope its
# token IDs to the invoking forward, including exceptions and nested calls.
_stem_ids = ContextVar("mobilemoe_stem_input_ids")
shard_tables = ContextVar("mobilemoe_shard_tables", default=False)


def active_matrix_weights(model):
    """Count unique dense matmul weights and the selected experts per token."""
    weights = {id(m.weight): m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear)}
    for layer in model.model.layers:
        if layer.is_moe_layer:
            moe = layer.feed_forward
            for weight in (moe.experts.gate_up_proj, moe.experts.down_proj):
                weights[id(weight)] = moe.top_k * weight[0].numel()
    return sum(weights.values())


class ShardedTable(ParallelEmbedding):
    """Use the authors' lookup and averaged all-to-all backward on one node."""
    def reset_parameters(self):
        # build_model seeds each local column shard after HF initialization.
        pass


class SharedStem(StemFeedForward):
    def __init__(self, config):
        width = config.intermediate_size_mlp
        super().__init__(config.hidden_size, 3 * width // 2, 1, None)
        table_type = ShardedTable if shard_tables.get() else nn.Embedding
        self.token_table = table_type(config.vocab_size, width)

    def forward(self, hidden):
        values = self.token_table(_stem_ids.get()).reshape(-1, self.hidden_dim)
        return super().forward(hidden, values.to(hidden.dtype))


def install(module):
    """Install config-driven subclasses before HF constructs or reloads a model."""
    class VariantDecoder(module.MobileMoEDecoderLayer):
        def __init__(self, config, layer_idx):
            super().__init__(config, layer_idx)
            arch = getattr(config, "upwash_architecture", {})
            gate = arch.get("gate", "none")
            if gate != "none":
                attn = self.self_attn
                attn.gate_width = 1 if gate == "headwise" else attn.head_dim
                attn.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads *
                                        (attn.head_dim + attn.gate_width), bias=config.attention_bias)
                attn.forward = MethodType(gated_attention, attn)
            if layer_idx in arch.get("stem_layers", ()):
                self.feed_forward.shared_expert = SharedStem(config)
            self.ple_dim = arch.get("ple_dim", 0)
            if self.ple_dim:
                from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
                self.per_layer_input_gate = nn.Linear(config.hidden_size, self.ple_dim, bias=False)
                self.per_layer_projection = nn.Linear(self.ple_dim, config.hidden_size, bias=False)
                self.post_per_layer_input_norm = Gemma4RMSNorm(config.hidden_size, eps=1e-6)

        def forward(self, hidden_states, *args, ple_inputs=None, **kwargs):
            hidden = super().forward(hidden_states, *args, **kwargs)
            if self.ple_dim:
                gate = F.gelu(self.per_layer_input_gate(hidden), approximate="tanh")
                update = self.per_layer_projection(gate * ple_inputs[:, :, self.layer_idx])
                hidden = hidden + self.post_per_layer_input_norm(update)
            return hidden

    class VariantTextModel(module.MobileMoETextModel):
        def __init__(self, config):
            super().__init__(config)
            arch = getattr(config, "upwash_architecture", {})
            self.has_stem = bool(arch.get("stem_layers"))
            self.hidden_size_per_layer_input = width = arch.get("ple_dim", 0)
            if width:
                from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextScaledWordEmbedding
                packed_width = config.num_hidden_layers * width
                self.embed_tokens_per_layer = Gemma4TextScaledWordEmbedding(
                    config.vocab_size, packed_width, self.padding_idx, embed_scale=width**.5)
                # Preserve the scale across HF's empty/meta-device checkpoint reload.
                self.embed_tokens_per_layer._non_persistent_buffers_set.discard("embed_scale")
                self.per_layer_model_projection = nn.Linear(config.hidden_size, packed_width, bias=False)
                self.per_layer_projection_norm = Gemma4RMSNorm(width, eps=1e-6)
                self.per_layer_model_projection_scale = config.hidden_size ** -.5
                self.per_layer_input_scale = 2 ** -.5

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                    inputs_embeds=None, **kwargs):
            if (self.has_stem or self.hidden_size_per_layer_input) and input_ids is None:
                raise ValueError("The token-indexed architecture requires input_ids")
            if self.hidden_size_per_layer_input:
                from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
                if inputs_embeds is None:
                    inputs_embeds = self.embed_tokens(input_ids)
                local = Gemma4TextModel.get_per_layer_inputs(self, input_ids)
                kwargs["ple_inputs"] = Gemma4TextModel.project_per_layer_inputs(self, inputs_embeds, local)
            scope = _stem_ids.set(input_ids) if self.has_stem else None
            try:
                return super().forward(input_ids, attention_mask, position_ids, past_key_values,
                                       inputs_embeds, **kwargs)
            finally:
                if scope is not None:
                    _stem_ids.reset(scope)

    def gated_attention(self, hidden_states, position_embeddings, attention_mask=None,
                        past_key_values=None, cache_position=None, **kwargs):
        # Qiu et al., qiuzh20/gated_attention@f4c2a5f, Qwen3Attention.forward:
        # each KV group stores its queries followed by that group's gate scores.
        batch, length, _ = hidden_states.shape
        grouped = self.q_proj(hidden_states).view(batch, length, self.num_key_value_heads, -1)
        queries, gate = grouped.split([self.head_dim*self.num_key_value_groups,
                                       self.gate_width*self.num_key_value_groups], dim=-1)
        query = queries.reshape(batch, length, -1, self.head_dim)
        gate = gate.reshape(batch, length, -1, self.gate_width)
        key = self.k_proj(hidden_states).view(batch, length, -1, self.head_dim)
        value = self.v_proj(hidden_states).view_as(key).transpose(1, 2)
        if self.use_rope:
            query, key = module._apply_rotary_emb(query, key, position_embeddings.to(query.device))
        if hasattr(self, "qk_norm"):
            query, key = self.qk_norm(query), self.qk_norm(key)
        if self.attn_temperature_tuning and not self.use_rope:
            scales = torch.log1p(torch.floor((cache_position.float()+1) / self.floor_scale)) * self.attn_scale + 1
            query = query * scales.reshape(1, length, 1, 1).to(query.dtype)
        query, key = query.transpose(1, 2), key.transpose(1, 2)
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, self.layer_idx)
        backend = self.config._attn_implementation
        attention = module.ALL_ATTENTION_FUNCTIONS[backend] if backend != "eager" else module._eager_attention_forward
        output, weights = attention(self, query, key, value, attention_mask,
                                    dropout=self.attention_dropout if self.training else 0.,
                                    scaling=self.scaling, **kwargs)
        output = (output * gate.sigmoid()).reshape(batch, length, -1)
        return self.o_proj(output), weights

    module.MobileMoEDecoderLayer = VariantDecoder
    module.MobileMoETextModel = VariantTextModel
