import torch
from torch_geometric.data import Data

from davidoskiy.views import both_views
from utils.method.augmentations import with_self_loops


def keep_same(graph: Data) -> Data:
    """Аугментация, которая ничего не меняет."""
    return graph


def test_both_views_are_cleaned_independently(path_graph):
    """Оба вида проходят очистку, исходный граф с петлями не меняется."""
    graph = with_self_loops(path_graph)
    old_edges = graph.edge_index.clone()
    calls = []

    def mark(item: Data) -> Data:
        """Считает, сколько раз из графа просят вид."""
        calls.append(item.num_nodes)
        return item

    first, second = both_views(graph, [mark])

    assert len(calls) == 2
    assert first is not graph
    assert second is not graph
    assert torch.equal(first.edge_index, second.edge_index)
    assert (first.edge_index[0] != first.edge_index[1]).all()
    assert (second.edge_index[0] != second.edge_index[1]).all()
    assert first.edge_index.size(1) < graph.edge_index.size(1)
    assert torch.equal(graph.edge_index, old_edges)


def test_both_views_accept_identity_augmentation(path_graph):
    """Два одинаковых прохода очистки дают два одинаковых вида."""
    graph = with_self_loops(path_graph)

    first, second = both_views(graph, [keep_same])

    assert torch.equal(first.x, second.x)
    assert torch.equal(first.edge_index, second.edge_index)
