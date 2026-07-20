import torch

from model.mlp import DeepseekMLP


batch_size = 2
seq_len = 16
hidden_size = 512
intermediate_size = 2048

x = torch.randn(
    batch_size,
    seq_len,
    hidden_size,
)

mlp = DeepseekMLP(
    hidden_size=hidden_size,
    intermediate_size=intermediate_size,
)

y = mlp(x)

print("Input :", x.shape)
print("Output:", y.shape)