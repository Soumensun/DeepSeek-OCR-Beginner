import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from .mlp import DeepseekMLP

class MoEGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = getattr(config, "num_experts_per_tok", 6)
        self.n_routed_experts = getattr(config, "n_routed_experts", 64)
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.scoring_func = getattr(config, "scoring_func", "softmax")
        self.alpha = getattr(config, "aux_loss_alpha", 0.001)
        self.seq_aux = getattr(config, "seq_aux", True)
        self.topk_method = getattr(config, "topk_method", "greedy")
        self.n_group = getattr(config, "n_group", 1)
        self.topk_group = getattr(config, "topk_group", 1)
        self.norm_topk_prob = getattr(config, "norm_topk_prob", False)
        self.gating_dim = config.hidden_size
        
        self.weight = nn.Parameter(
            torch.empty((self.n_routed_experts, self.gating_dim))
        )
        if self.topk_method == "noaux_tc":
            self.e_score_correction_bias = nn.Parameter(
                torch.empty((self.n_routed_experts))
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        import torch.nn.init as init
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(
            hidden_states.type(torch.float32), self.weight.type(torch.float32), None
        )
        if self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1, dtype=torch.float32)
        elif self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )

        if self.topk_method == "greedy":
            topk_weight, topk_idx = torch.topk(
                scores, k=self.top_k, dim=-1, sorted=False
            )
        elif self.topk_method == "group_limited_greedy":
            group_scores = (
                scores.view(bsz * seq_len, self.n_group, -1).max(dim=-1).values
            )
            group_idx = torch.topk(
                group_scores, k=self.topk_group, dim=-1, sorted=False
            )[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(
                    bsz * seq_len, self.n_group, self.n_routed_experts // self.n_group
                )
                .reshape(bsz * seq_len, -1)
            )
            tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)
            topk_weight, topk_idx = torch.topk(
                tmp_scores, k=self.top_k, dim=-1, sorted=False
            )
        else:
            topk_weight, topk_idx = torch.topk(
                scores, k=self.top_k, dim=-1, sorted=False
            )

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator * self.routed_scaling_factor
        else:
            topk_weight = topk_weight * self.routed_scaling_factor

        aux_loss = None
        return topk_idx, topk_weight, aux_loss

class DeepseekMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts_per_tok = getattr(config, "num_experts_per_tok", 6)
        self.n_routed_experts = getattr(config, "n_routed_experts", 64)
        
        self.experts = nn.ModuleList(
            [
                DeepseekMLP(
                    config.hidden_size, 
                    getattr(config, "moe_intermediate_size", 896), 
                    getattr(config, "hidden_act", "silu")
                )
                for i in range(self.n_routed_experts)
            ]
        )
        
        self.gate = MoEGate(config)
        
        self.n_shared_experts = getattr(config, "n_shared_experts", None)
        if self.n_shared_experts is not None:
            intermediate_size = getattr(config, "moe_intermediate_size", 896) * self.n_shared_experts
            self.shared_experts = DeepseekMLP(
                config.hidden_size, 
                intermediate_size, 
                getattr(config, "hidden_act", "silu")
            )

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        flat_topk_idx = topk_idx.view(-1)
        
        if self.training:
            hidden_states = hidden_states.repeat_interleave(
                self.num_experts_per_tok, dim=0
            )
            y = torch.empty_like(hidden_states)
            for i, expert in enumerate(self.experts):
                mask = flat_topk_idx == i
                if mask.any():
                    y[mask] = expert(hidden_states[mask])
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.to(hidden_states.dtype).view(*orig_shape)
        else:
            # Simple naive expert inference for evaluation
            # Instead of complex distributed scatter-gather, we use simple loop for local execution
            y = torch.zeros(
                (hidden_states.shape[0], hidden_states.shape[1]), 
                dtype=hidden_states.dtype, 
                device=hidden_states.device
            )
            for i, expert in enumerate(self.experts):
                # topk_idx shape: (bsz*seq_len, top_k)
                mask = (topk_idx == i)
                if mask.any():
                    # indices where this expert is selected
                    batch_idx, k_idx = torch.where(mask)
                    expert_input = hidden_states[batch_idx]
                    expert_out = expert(expert_input)
                    # weight the output
                    expert_weight = topk_weight[batch_idx, k_idx].unsqueeze(-1)
                    y[batch_idx] += (expert_out * expert_weight).to(y.dtype)
            y = y.view(*orig_shape)

        if self.n_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y
