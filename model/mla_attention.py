"""
attention.py
============

Educational implementation skeleton of DeepSeek MLA attention.

NOTE:
This file follows the official DeepSeek implementation structure while
being organized into logical blocks for learning.

Sections
--------
1. Query Projection
2. KV Compression
3. Rotary Embedding
4. Cache Update
5. Weight Decomposition
6. Attention Score
7. Attention Output
8. Merge Heads
9. Output Projection

This template is intended to be completed alongside the remaining project
modules (layers.py, configuration, cache classes, etc.).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers import (
    DeepseekRotaryEmbedding,
    apply_rotary_pos_emb,
)

class DeepseekAttention(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.softmax_scale = self.q_head_dim ** -0.5

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                self.hidden_size,
                self.num_heads * self.q_head_dim,
                bias=False,
            )
        else:
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
            self.q_a_layernorm = nn.LayerNorm(self.q_lora_rank)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank,
                self.num_heads * self.q_head_dim,
                bias=False,
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
        )

        self.kv_a_layernorm = nn.LayerNorm(self.kv_lora_rank)

        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
        )

        self.rotary_emb = DeepseekRotaryEmbedding(config)
        self.attention_dropout = nn.Dropout(0.0)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
    ):
        B, S, _ = hidden_states.shape

        # -------------------------------------------------
        # 1. Query Projection
        # -------------------------------------------------
        if self.q_lora_rank is None:
            query = self.q_proj(hidden_states)
        else:
            query = self.q_a_proj(hidden_states)
            query = self.q_a_layernorm(query)
            query = self.q_b_proj(query)

        query = query.view(B, S, self.num_heads, self.q_head_dim).transpose(1, 2)

        q_nope = query[..., :self.qk_nope_head_dim]
        q_pe = query[..., self.qk_nope_head_dim:]

        # -------------------------------------------------
        # 2. KV Compression
        # -------------------------------------------------
        kv = self.kv_a_proj_with_mqa(hidden_states)

        compressed_kv = kv[..., :self.kv_lora_rank]
        k_pe = kv[..., self.kv_lora_rank:]

        compressed_kv = self.kv_a_layernorm(compressed_kv)

        # -------------------------------------------------
        # 3. Rotary Embedding
        # -------------------------------------------------
        kv_seq_len = compressed_kv.size(1)

        k_pe = k_pe.view(B, S, 1, self.qk_rope_head_dim).transpose(1,2)

        cos, sin = self.rotary_emb(k_pe, seq_len=kv_seq_len)
        q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, cos, sin)

        # -------------------------------------------------
        # 4. Cache Update
        # -------------------------------------------------
        if past_key_value is not None:
            compressed_kv, k_pe = past_key_value.update(
                compressed_kv,
                k_pe,
            )

        # -------------------------------------------------
        # 5. Weight Decomposition
        # -------------------------------------------------
        weight = self.kv_b_proj.weight.view(
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )

        q_absorb = weight[:, :self.qk_nope_head_dim, :]
        out_absorb = weight[:, self.qk_nope_head_dim:, :]

        latent_query = torch.matmul(q_nope, q_absorb)

        # -------------------------------------------------
        # 6. Attention Score
        # -------------------------------------------------
        position_score = torch.matmul(
            q_pe,
            k_pe.transpose(-2,-1),
        )

        latent_memory = compressed_kv.unsqueeze(1)

        content_score = torch.matmul(
            latent_query,
            latent_memory.transpose(-2,-1),
        )

        attn_weights = (position_score + content_score) * self.softmax_scale

        if attention_mask is not None:
            attn_weights += attention_mask

        attn_weights = F.softmax(
            attn_weights,
            dim=-1,
            dtype=torch.float32,
        ).to(query.dtype)

        # -------------------------------------------------
        # 7. Attention Output
        # -------------------------------------------------
        latent_output = torch.einsum(
            "bhql,blc->bhqc",
            attn_weights,
            compressed_kv,
        )

        attn_output = torch.matmul(
            latent_output,
            out_absorb.transpose(-2,-1),
        )

        # -------------------------------------------------
        # 8. Merge Heads
        # -------------------------------------------------
        attn_output = attn_output.transpose(1,2).reshape(
            B,
            S,
            self.num_heads * self.v_head_dim,
        )

        # -------------------------------------------------
        # 9. Output Projection
        # -------------------------------------------------
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights, past_key_value
