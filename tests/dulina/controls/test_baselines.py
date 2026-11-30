import numpy as np
import torch
from conftest import make_path_graph

from dulina.controls.baselines import graph_stats, majority_accuracy


def test_majority_accuracy_equals_class_share():
    """Ответ самым частым классом даёт долю этого класса."""
    labels = np.array([0] * 70 + [1] * 30)

    full = majority_accuracy(labels, seed=0, fraction=1.0)
    few = majority_accuracy(labels, seed=0, fraction=0.2)

    assert np.isclose(full, 0.7)
    assert np.isclose(few, 0.7)


def test_graph_stats_counts_nodes_and_labels():
    """Признаки это число вершин и число вершин каждого типа, приведённые к общему масштабу."""
    graphs = [make_path_graph(6, label=0), make_path_graph(12, label=1)]

    features, labels = graph_stats(graphs)

    # две разные по размеру цепочки после стандартизации симметричны относительно нуля
    expected = np.array([[-1.0] * 4, [1.0] * 4])
    assert features.shape == (2, 4)
    assert np.allclose(features, expected)
    assert labels.tolist() == [0, 1]


def test_graph_stats_ignores_edges():
    """Рёбра не влияют на простые признаки."""
    graphs = [make_path_graph(6), make_path_graph(12)]
    before, _ = graph_stats(graphs)

    for graph in graphs:
        graph.edge_index = torch.empty((2, 0), dtype=torch.long)
    after, _ = graph_stats(graphs)

    assert np.array_equal(before, after)
