import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from utils.pipeline.svm_backend import use_svm_backend


def make_path_graph(num_nodes: int, label: int = 0, num_features: int = 3) -> Data:
    """Строит неориентированную цепочку с one-hot признаками."""
    nodes = torch.arange(num_nodes - 1)
    forward = torch.stack([nodes, nodes + 1])
    backward = forward.flip(0)
    edge_index = torch.cat([forward, backward], dim=1)

    feature_ids = torch.arange(num_nodes) % num_features
    one_hot = torch.eye(num_features)
    x = one_hot[feature_ids]

    y = torch.tensor([label])
    graph = Data(x=x, edge_index=edge_index, y=y, num_nodes=num_nodes)
    return graph


@pytest.fixture
def path_graph() -> Data:
    """Цепочка из 20 вершин."""
    graph = make_path_graph(20)
    return graph


@pytest.fixture
def toy_graphs() -> list[Data]:
    """40 маленьких графов двух классов."""
    graphs = []
    for index in range(40):
        label = index % 2

        # графы второго класса заметно длиннее
        num_nodes = 6 + 6 * label + index % 3
        graph = make_path_graph(num_nodes, label=label)
        graphs.append(graph)

    return graphs


@pytest.fixture(autouse=True)
def fixed_seed() -> None:
    """Фиксирует генераторы случайных чисел перед каждым тестом."""
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture(autouse=True)
def cpu_svm():
    """Выбор реализации SVM общий для процесса, поэтому после теста он возвращается на CPU."""
    use_svm_backend("cpu")
    yield
    use_svm_backend("cpu")
