import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepseekMLP(nn.Module):
    """
    DeepSeek Feed Forward Network (Gated MLP)

    
    """

    def __init__(
        self,
        hidden_size,
        intermediate_size,
        hidden_act="silu",
        bias=False,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )

        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=bias,
        )

    def forward(self, hidden_states):

        gate = self.gate_proj(hidden_states)

        up = self.up_proj(hidden_states)

        if self.hidden_act == "silu":
            gate = F.silu(gate)
        else:
            raise ValueError(f"Unsupported activation: {self.hidden_act}")

        hidden_states = gate * up

        hidden_states = self.down_proj(hidden_states)

        return hidden_states