from functools import partial

import torch
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

from utils.method.model import GINEncoder, GraphCL


def test_encoder_keeps_row_for_empty_graph():
    """Пустой последний граф батча не уменьшает число строк."""
    encoder = GINEncoder(num_features=3, hidden_dim=8, num_layers=3)
    x = torch.ones(3, 3)
    edge_index = torch.tensor([[0, 1], [1, 0]])
    batch = torch.tensor([0, 0, 1])

    result = encoder(x, edge_index, batch, num_graphs=3)
    empty_row = result[2]

    assert result.shape == (3, 24)
    assert torch.equal(empty_row, torch.zeros(24))


def test_projection_keeps_size():
    """Проекция имеет ту же размерность, что и вектор графа."""
    model = GraphCL(num_features=3, hidden_dim=32, num_layers=3)
    x = torch.ones(4, 3)
    edge_index = torch.tensor([[0, 1], [1, 0]])
    batch = torch.tensor([0, 0, 1, 1])

    result = model(x, edge_index, batch, num_graphs=2)

    assert result.shape == (2, 96)


def test_linear_biases_start_at_zero():
    """Смещения линейных слоёв инициализируются нулями."""
    model = GraphCL(num_features=3, hidden_dim=8, num_layers=2)

    linear_layers = [module for module in model.modules() if isinstance(module, torch.nn.Linear)]
    nonzero_counts = [torch.count_nonzero(layer.bias).item() for layer in linear_layers]

    assert linear_layers
    assert all(count == 0 for count in nonzero_counts)


def small_batch() -> tuple:
    """Батч из двух графов с разными признаками вершин."""
    x = torch.rand(5, 3)
    edge_index = torch.tensor([[0, 1, 2, 3, 3, 4], [1, 0, 3, 2, 4, 3]])
    batch = torch.tensor([0, 0, 1, 1, 1])
    return x, edge_index, batch, 2


def test_default_options_keep_authors_network():
    """Без параметров сеть остаётся исходной: BatchNorm и только сумма по вершинам."""
    encoder = GINEncoder(num_features=3, hidden_dim=8, num_layers=3)

    assert all(isinstance(norm, torch.nn.BatchNorm1d) for norm in encoder.norms)
    assert encoder.poolings == (global_add_pool,)
    assert encoder.output_dim == 24


def test_encoder_concatenates_passed_poolings():
    """Каждый слой отдаёт все объединения вершин подряд, сумма при этом не меняется."""
    plain = GINEncoder(num_features=3, hidden_dim=4, num_layers=2)
    wide = GINEncoder(3, 4, 2, poolings=(global_add_pool, global_mean_pool))
    wide.load_state_dict(plain.state_dict())
    plain.eval()
    wide.eval()
    x, edge_index, batch, num_graphs = small_batch()

    sums = plain(x, edge_index, batch, num_graphs)
    result = wide(x, edge_index, batch, num_graphs)
    sizes = torch.tensor([[2.0], [3.0]])

    assert wide.output_dim == 16
    assert result.shape == (2, 16)
    # порядок столбцов: слой 1 сумма, слой 1 среднее, слой 2 сумма, слой 2 среднее
    assert torch.allclose(result[:, 0:4], sums[:, 0:4])
    assert torch.allclose(result[:, 4:8], sums[:, 0:4] / sizes)
    assert torch.allclose(result[:, 8:12], sums[:, 4:8])


def test_encoder_uses_passed_normalization():
    """Нормировка создаётся переданной фабрикой и получает номера графов."""
    calls = []

    def make_norm(dim):
        """Вместо нормировки возвращает слой, который ничего не меняет."""
        return torch.nn.Identity()

    def apply_norm(norm, x, batch, num_graphs):
        """Запоминает аргументы вызова нормировки."""
        calls.append((type(norm), batch.tolist(), num_graphs))
        return norm(x)

    encoder = GINEncoder(3, 8, 2, make_norm=make_norm, apply_norm=apply_norm)
    x, edge_index, batch, num_graphs = small_batch()
    encoder(x, edge_index, batch, num_graphs)

    assert calls == [(torch.nn.Identity, [0, 0, 1, 1, 1], 2)] * 2


def test_graphcl_head_follows_encoder_size():
    """MLP проекции получает тот размер вектора, который отдаёт кодировщик."""
    make_encoder = partial(GINEncoder, poolings=(global_add_pool, global_mean_pool, global_max_pool))
    model = GraphCL(num_features=3, hidden_dim=8, num_layers=2, make_encoder=make_encoder)
    x, edge_index, batch, num_graphs = small_batch()

    result = model(x, edge_index, batch, num_graphs)

    assert result.shape == (2, 48)
