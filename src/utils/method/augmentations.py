from collections.abc import Callable
from functools import partial

import numpy as np
import torch
from torch_geometric.data import Data

from utils.config import Config

Augmentation = Callable[[Data], Data]
NeighborUpdate = Callable[[set[int], set[int]], set[int]]


def replace_edges(graph: Data, edge_index: torch.Tensor) -> Data:
    """Возвращает копию графа с другими рёбрами."""
    copy = Data(x=graph.x, edge_index=edge_index, y=graph.y, num_nodes=graph.num_nodes)
    return copy


def keep_nodes(graph: Data, keep: torch.Tensor) -> Data:
    """Оставляет рёбра между выбранными вершинами без повторов, как плотная матрица в aug.py (Shen-Lab/GraphCL)."""
    sources, targets = graph.edge_index
    both_kept = keep[sources] & keep[targets]
    edge_index = graph.edge_index[:, both_kept]

    if edge_index.numel():
        edge_index = edge_index.unique(dim=1)

    result = replace_edges(graph, edge_index)
    return result


def with_self_loops(graph: Data) -> Data:
    """Добавляет петли вершинам 0..max_index-1, как в unsupervised_TU/aug.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""
    has_edges = graph.edge_index.numel() > 0
    last_node = int(graph.edge_index.max()) if has_edges else 0

    # вершина с максимальным номером остаётся без петли, как у авторов
    nodes = torch.arange(last_node)
    loops = torch.stack([nodes, nodes])
    edge_index = torch.cat([graph.edge_index, loops], dim=1)

    result = replace_edges(graph, edge_index)
    return result


def drop_nodes(graph: Data, ratio: float) -> Data:
    """Лишает рёбер долю вершин; из unsupervised_TU/aug.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""
    drop_count = int(graph.num_nodes * ratio)
    dropped = np.random.choice(graph.num_nodes, drop_count, replace=False)
    dropped = torch.from_numpy(dropped)

    keep = torch.ones(graph.num_nodes, dtype=torch.bool)
    keep[dropped] = False

    result = keep_nodes(graph, keep)
    return result


def permute_edges(graph: Data, ratio: float) -> Data:
    """Удаляет долю рёбер, новые не добавляет; из unsupervised_TU/aug.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""
    edge_count = graph.edge_index.size(1)
    drop_count = int(edge_count * ratio)
    kept = np.random.choice(edge_count, edge_count - drop_count, replace=False)
    kept = torch.from_numpy(kept)

    # TODO(davidoskiy): вариант с добавлением рёбер пишется в своей папке и передаётся в pool
    edge_index = graph.edge_index[:, kept]

    result = replace_edges(graph, edge_index)
    return result


def keep_neighbors(neighbors: set[int], new_neighbors: set[int]) -> set[int]:
    """Не пополняет кандидатов, как опубликованный код (issue #24 в Shen-Lab/GraphCL)."""
    return neighbors


def find_neighbors(graph: Data, node: int) -> set[int]:
    """Множество вершин, в которые идут рёбра из данной."""
    sources, targets = graph.edge_index
    outgoing = targets[sources == node]
    neighbors = set(outgoing.tolist())
    return neighbors


def subgraph(graph: Data, ratio: float, update_neighbors: NeighborUpdate = keep_neighbors) -> Data:
    """Выбирает подграф вокруг случайной вершины; из unsupervised_TU/aug.py (Shen-Lab/GraphCL, LICENSE-GraphCL).

    :param graph: Граф с петлями.
    :param ratio: Доля вершин подграфа.
    :param update_neighbors: Как пополнять кандидатов после выбора вершины.
    :return: Копия графа с рёбрами подграфа.
    """
    start = int(np.random.randint(graph.num_nodes))
    selected = [start]
    neighbors = find_neighbors(graph, start)
    target_size = int(graph.num_nodes * ratio)

    # попыток не больше числа вершин, потому что кандидат может повториться
    for _ in range(graph.num_nodes):
        if len(selected) > target_size or not neighbors:
            break

        candidates = list(neighbors)
        node = int(np.random.choice(candidates))
        if node in selected:
            continue
        selected.append(node)

        # TODO(davidoskiy): другое пополнение кандидатов передаётся через update_neighbors
        new_neighbors = find_neighbors(graph, node)
        neighbors = update_neighbors(neighbors, new_neighbors)

    keep = torch.zeros(graph.num_nodes, dtype=torch.bool)
    keep[selected] = True

    result = keep_nodes(graph, keep)
    return result


def mask_nodes(graph: Data, ratio: float) -> Data:
    """Заменяет признаки доли вершин шумом; из unsupervised_TU/aug.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""
    mask_count = int(graph.num_nodes * ratio)
    masked = np.random.choice(graph.num_nodes, mask_count, replace=False)
    masked = torch.from_numpy(masked)

    feature_count = graph.x.size(1)
    noise = np.random.normal(loc=0.5, scale=0.5, size=(mask_count, feature_count))
    noise = torch.tensor(noise, dtype=graph.x.dtype)

    # признаки копируются, чтобы не изменить исходный граф
    features = graph.x.clone()
    features[masked] = noise

    result = replace_edges(graph, graph.edge_index)
    result.x = features
    return result


def build_pool(config: Config) -> list[Augmentation]:
    """Собирает набор аугментаций random2, random3 или random4."""

    # удаление вершин
    drop = partial(drop_nodes, ratio=config.drop_ratio)
    # удаление рёбер
    edges = partial(permute_edges, ratio=config.edge_ratio)
    # выбрать подграф вокруг случайной вершины
    sample = partial(subgraph, ratio=config.subgraph_ratio)
    # заменит признаки случайных вершин шумом
    mask = partial(mask_nodes, ratio=config.mask_ratio)

    # порядок как в aug.py, от него зависит выбор аугментации при том же seed
    pools = {
        "random2": [drop, sample],
        "random3": [drop, edges, sample],
        "random4": [drop, edges, sample, mask],
    }
    if config.pool not in pools:
        raise ValueError(f"Неизвестный набор аугментаций: {config.pool}")

    return pools[config.pool]
