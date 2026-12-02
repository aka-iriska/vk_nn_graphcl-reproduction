from functools import partial

from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

from dulina.experiments.base import Experiment
from utils.method.model import GINEncoder, GraphCL

encoder = partial(GINEncoder, poolings=(global_add_pool, global_mean_pool, global_max_pool))

POOLING = Experiment("сумма, среднее и максимум", build_model=partial(GraphCL, make_encoder=encoder))
