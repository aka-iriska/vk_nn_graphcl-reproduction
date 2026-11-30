import torch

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
