import torch
import torch.nn as nn


class DeepseekRMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization

    Reference:
    https://arxiv.org/abs/1910.07467
    """

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()

        self.eps = eps

        # Learnable scaling parameter
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states):

        # Compute RMS
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)

        rms = torch.rsqrt(variance + self.eps)

        # Normalize
        hidden_states = hidden_states * rms

        # Scale
        output = hidden_states * self.weight

        return output

def rotate_half(x):
    """
    Split the last dimension into two halves and rotate.

    [x1 x2] -> [-x2 x1]
    """

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]

    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    """
    Apply Rotary Position Embedding to Query and Key.
    """

    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)

    return q, k

class DeepseekRotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_dim,
        max_position_embeddings=2048,
        base=10000,
    ):
        super().__init__()

        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, head_dim, 2).float()
                / head_dim
            )
        )

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids):

        device = x.device

        inv_freq = self.inv_freq.to(device)

        freqs = torch.outer(position_ids.float(), inv_freq)

        emb = torch.cat((freqs, freqs), dim=-1)

        cos = emb.cos()
        sin = emb.sin()

        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        return cos, sin
    
def repeat_kv(hidden_states, num_groups):
    """
    Repeat Key/Value heads.

    Example:
        8 KV Heads
        32 Q Heads

        num_groups = 4

        (B, 8, S, D)
              ↓
        (B, 32, S, D)
    """

    batch_size, kv_heads, seq_len, head_dim = hidden_states.shape

    if num_groups == 1:
        return hidden_states

    hidden_states = hidden_states[:, :, None, :, :]

    hidden_states = hidden_states.expand(
        batch_size,
        kv_heads,
        num_groups,
        seq_len,
        head_dim,
    )

    hidden_states = hidden_states.reshape(
        batch_size,
        kv_heads * num_groups,
        seq_len,
        head_dim,
    )

    return hidden_states
class KVCache:
    """
    Simple Key-Value Cache used during inference.

    Stores previously computed Keys and Values.
    """

    def __init__(self):
        self.key_cache = None
        self.value_cache = None

    def clear(self):
        self.key_cache = None
        self.value_cache = None

    def update(self, key_states, value_states):

        if self.key_cache is None:

            self.key_cache = key_states
            self.value_cache = value_states

        else:

            self.key_cache = torch.cat(
                [self.key_cache, key_states],
                dim=2,
            )

            self.value_cache = torch.cat(
                [self.value_cache, value_states],
                dim=2,
            )

        return self.key_cache, self.value_cache