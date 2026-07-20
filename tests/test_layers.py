# tests/test_layers.py

import torch

from model.layers import DeepseekRMSNorm

x = torch.randn(2, 5, 16)

layer = DeepseekRMSNorm(16)

y = layer(x)

print(x.shape)
print(y.shape)

import torch

from model.layers import DeepseekRotaryEmbedding
from model.layers import apply_rotary_pos_emb

batch = 2
heads = 8
seq_len = 16
head_dim = 64

q = torch.randn(batch, heads, seq_len, head_dim)
k = torch.randn(batch, heads, seq_len, head_dim)

position_ids = torch.arange(seq_len)

rope = DeepseekRotaryEmbedding(head_dim)

cos, sin = rope(q, position_ids)

q, k = apply_rotary_pos_emb(q, k, cos, sin)

print(q.shape)
print(k.shape)

import torch

from model.layers import KVCache

cache = KVCache()

k1 = torch.randn(2, 8, 4, 64)
v1 = torch.randn(2, 8, 4, 64)

k, v = cache.update(k1, v1)

print(k.shape)

k2 = torch.randn(2, 8, 1, 64)
v2 = torch.randn(2, 8, 1, 64)

k, v = cache.update(k2, v2)

print(k.shape)