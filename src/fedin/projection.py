import torch
from torch import nn
from utils.method.model import GraphCL, make_mlp, init_linear


class ResidualHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = make_mlp(dim, dim)

    def forward(self, h):
        return h + self.mlp(h)


def build_model(num_features, hidden_dim, num_layers, *, head='original'):
    model = GraphCL(num_features, hidden_dim, num_layers)
    d = model.encoder.output_dim
    if head == 'original':
        return model
    with torch.random.fork_rng(devices=[]):
        if head == 'identity':
            model.head = nn.Identity()
        elif head == 'linear':
            model.head = nn.Linear(d, d)
            model.head.apply(init_linear)
        elif head == 'bottleneck':
            model.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 32))
            model.head.apply(init_linear)
        elif head == 'residual':
            residual = ResidualHead(d)
            residual.mlp = model.head 
            model.head = residual
        else:
            raise ValueError(head)
    return model
