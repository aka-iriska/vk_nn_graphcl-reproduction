import torch
from torch import nn
from torch_geometric.nn import GraphNorm, global_add_pool, global_max_pool, global_mean_pool

from dulina.experiments.catalog import EXPERIMENTS
from dulina.experiments.catalog.graphnorm import norm_per_graph
from dulina.results_layout import experiment_dir
from utils.config import Config


def describe(name: str) -> tuple:
    """Нормировки, число слоёв, объединения вершин и размер вектора графа в выбранном эксперименте."""
    experiment = EXPERIMENTS[name]
    config = Config(**experiment.config_changes)
    model = experiment.build_model(3, config.hidden_dim, config.num_layers)

    encoder = model.encoder
    norm_types = {type(norm) for norm in encoder.norms}

    description = (norm_types, len(encoder.convs), encoder.poolings, encoder.output_dim)
    return description


def test_each_experiment_changes_exactly_one_thing():
    """Три эксперимента отличаются от original только заявленным изменением."""
    three_poolings = (global_add_pool, global_mean_pool, global_max_pool)

    assert list(EXPERIMENTS) == ["original", "graphnorm", "layers5", "pooling"]
    assert describe("original") == ({nn.BatchNorm1d}, 3, (global_add_pool,), 96)
    assert describe("graphnorm") == ({GraphNorm}, 3, (global_add_pool,), 96)
    assert describe("layers5") == ({nn.BatchNorm1d}, 5, (global_add_pool,), 160)
    assert describe("pooling") == ({nn.BatchNorm1d}, 3, three_poolings, 288)


def test_graph_norm_works_inside_each_graph():
    """GraphNorm получает номера графов: соседний граф в батче не влияет на результат."""
    norm = GraphNorm(4)
    x = torch.rand(7, 4)
    batch = torch.tensor([0, 0, 0, 1, 1, 1, 1])

    together = norm_per_graph(norm, x, batch, 2)
    alone = norm_per_graph(norm, x[:3], batch[:3], 1)

    assert torch.allclose(together[:3], alone, atol=1e-6)


def test_every_experiment_has_its_own_folder(tmp_path):
    """Результаты других экспериментов не перезаписывают результаты original."""
    folders = [experiment_dir(tmp_path, name) for name in EXPERIMENTS]

    assert folders[0] == tmp_path / "original"
    assert folders[1] == tmp_path / "graphnorm"
    assert len(set(folders)) == len(EXPERIMENTS)
