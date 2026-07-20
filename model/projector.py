import torch
import torch.nn as nn

class MlpProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        
        # Check if config is a dict or an object
        if isinstance(config, dict):
            projector_type = config.get('projector_type', 'linear')
            input_dim = config.get('input_dim', 2048)
            n_embed = config.get('n_embed', 1280)
        else:
            projector_type = getattr(config, 'projector_type', 'linear')
            input_dim = getattr(config, 'input_dim', 2048)
            n_embed = getattr(config, 'n_embed', 1280)
            
        if projector_type == 'linear':
            self.model = nn.Linear(input_dim, n_embed)
        else:
            self.model = nn.Sequential(
                nn.Linear(input_dim, n_embed),
                nn.GELU(),
                nn.Linear(n_embed, n_embed)
            )

    def forward(self, x):
        return self.model(x)