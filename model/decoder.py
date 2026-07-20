import torch
import torch.nn as nn
from typing import Optional, Tuple

from .attention import DeepseekAttention
from .mlp import DeepseekMLP
from .moe import DeepseekMoE
from .layers import DeepseekRMSNorm

class DeepseekDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx

        self.self_attn = DeepseekAttention(config)

        first_k_dense = getattr(config, "first_k_dense_replace", 0)
        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        
        if (
            getattr(config, "n_routed_experts", None) is not None
            and layer_idx >= first_k_dense
            and layer_idx % moe_layer_freq == 0
        ):
            self.mlp = DeepseekMoE(config)
        else:
            self.mlp = DeepseekMLP(
                config.hidden_size, 
                getattr(config, "intermediate_size", 6848), 
                getattr(config, "hidden_act", "silu")
            )
            
        self.input_layernorm = DeepseekRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))
        self.post_attention_layernorm = DeepseekRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value = None,
        **kwargs,
    ):
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, _, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present_key_value

class DeepseekV2Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.padding_idx = config.get("pad_token_id", None) if isinstance(config, dict) else getattr(config, "pad_token_id", None)
        self.vocab_size = config.vocab_size if not isinstance(config, dict) else config.get("vocab_size")

        self.embed_tokens = nn.Embedding(
            self.vocab_size, config.hidden_size if not isinstance(config, dict) else config.get("hidden_size"), self.padding_idx
        )
        
        self.layers = nn.ModuleList(
            [
                DeepseekDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        
        self.norm = DeepseekRMSNorm(config.hidden_size, eps=getattr(config, "rms_norm_eps", 1e-6))

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds
        next_decoder_cache = () if use_cache else None

        for idx, decoder_layer in enumerate(self.layers):
            past_key_value = past_key_values[idx] if past_key_values is not None else None
            
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
            )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        return {"last_hidden_state": hidden_states, "past_key_values": next_decoder_cache}
