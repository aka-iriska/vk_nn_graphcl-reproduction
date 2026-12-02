from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from utils.method.augmentations import Augmentation

ViewMaker = Callable[[Data, Sequence[Augmentation]], tuple[Data, Data]]


def random_augment(graph: Data, pool: Sequence[Augmentation]) -> Data:
    """Применяет одну случайную аугментацию из набора."""
    index = np.random.randint(len(pool))
    augment = pool[index]

    result = augment(graph)
    return result


def clean_view(graph: Data) -> Data:
    """Убирает вершины без рёбер и петли, как цикл в unsupervised_TU/gsimclr.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""
    # вершина с одной только петлёй считается связанной, поэтому петли удаляются после отбора вершин
    connected_nodes = graph.edge_index.flatten()
    used = torch.zeros(graph.num_nodes, dtype=torch.bool)
    used[connected_nodes] = True

    # новые номера идут подряд только по оставшимся вершинам
    used_counts = torch.cumsum(used.long(), dim=0)
    new_numbers = used_counts - 1

    sources, targets = graph.edge_index
    not_loop = sources != targets
    old_edges = graph.edge_index[:, not_loop]
    edge_index = new_numbers[old_edges]

    features = graph.x[used]
    node_count = int(used.sum())

    result = Data(x=features, edge_index=edge_index, y=graph.y, num_nodes=node_count)
    return result


def original_views(graph: Data, pool: Sequence[Augmentation]) -> tuple[Data, Data]:
    """Пара видов авторов: исходный граф и аугментированный (unsupervised_TU, Shen-Lab/GraphCL)."""
    # TODO(davidoskiy): другая пара видов передаётся в train через make_views
    augmented = random_augment(graph, pool)
    second_view = clean_view(augmented)

    return graph, second_view
