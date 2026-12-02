from functools import partial

import torch
from torch import nn
from torch_geometric.nn import GraphNorm

from dulina.experiments.base import Experiment
from utils.method.model import GINEncoder, GraphCL


def norm_per_graph(norm: nn.Module, x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """Передаёт в GraphNorm номера графов, без них весь батч считался бы одним графом."""
    return norm(x, batch, batch_size=num_graphs)


# GraphNorm (https://arxiv.org/abs/2009.03294, реализация из PyTorch Geometric)
encoder = partial(GINEncoder, make_norm=GraphNorm, apply_norm=norm_per_graph)

GRAPHNORM = Experiment("GraphNorm вместо BatchNorm", build_model=partial(GraphCL, make_encoder=encoder))
