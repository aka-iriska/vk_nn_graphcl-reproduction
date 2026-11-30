import torch
from torch_geometric.data import Data

from utils.method.augmentations import with_self_loops
from utils.method.views import clean_view, original_views


def keep_same(graph: Data) -> Data:
    """Аугментация, которая ничего не меняет."""
    return graph


def test_clean_view_removes_isolated_and_loops():
    """Вершины без рёбер убираются, номера сдвигаются, петли удаляются."""
    x = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    edge_index = torch.tensor([[0, 2, 2, 3], [2, 0, 2, 3]])
    graph = Data(x=x, edge_index=edge_index, num_nodes=4)

    result = clean_view(graph)
    kept_features = result.x.squeeze(1).tolist()

    assert kept_features == [0.0, 2.0, 3.0]
    assert result.edge_index.tolist() == [[0, 1], [1, 0]]
    assert result.num_nodes == 3


def test_clean_view_empty_graph():
    """Граф без рёбер превращается в граф без вершин."""
    x = torch.ones(3, 2)
    no_edges = torch.empty((2, 0), dtype=torch.long)
    graph = Data(x=x, edge_index=no_edges, num_nodes=3)

    result = clean_view(graph)

    assert result.num_nodes == 0
    assert result.x.shape == (0, 2)


def test_original_views_first_keeps_loops(path_graph):
    """Первый вид это исходный граф с петлями, во втором петель нет."""
    graph = with_self_loops(path_graph)

    first, second = original_views(graph, [keep_same])
    sources, targets = second.edge_index

    assert torch.equal(first.edge_index, graph.edge_index)
    assert (sources != targets).all()
