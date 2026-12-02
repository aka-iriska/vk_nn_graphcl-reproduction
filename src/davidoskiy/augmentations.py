from functools import partial

import numpy as np
import torch
from torch_geometric.data import Data

from utils.config import Config
from utils.method.augmentations import (
    Augmentation,
    NeighborUpdate,
    drop_nodes,
    find_neighbors,
    keep_nodes,
    replace_edges,
    subgraph,
)


def node_count(graph: Data) -> int:
    """Число вершин. У графов TUDataset оно задано."""
    count = graph.num_nodes
    if count is None:
        raise ValueError("У графа не задано число вершин")

    return count


def edge_index_of(graph: Data) -> torch.Tensor:
    """Рёбра графа."""
    edge_index = graph.edge_index
    if edge_index is None:
        raise ValueError("У графа нет рёбер")

    return edge_index


def grow_neighbors(neighbors: set[int], new_neighbors: set[int]) -> set[int]:
    """Пополняет кандидатов соседями выбранной вершины.

    Так записан подграф в приложении статьи. В unsupervised_TU/aug.py результат union
    не сохраняется, поэтому список кандидатов не растёт (issue #24 в Shen-Lab/GraphCL).
    """
    return neighbors | new_neighbors


def growing_subgraph(
    graph: Data,
    ratio: float,
    update_neighbors: NeighborUpdate = grow_neighbors,
) -> Data:
    """Подграф вокруг случайной вершины с пополнением кандидатов.

    :param graph: Граф с петлями.
    :param ratio: Доля вершин подграфа. Цикл идёт, пока вершин не больше этой доли, как в приложении.
    :param update_neighbors: Как пополнять кандидатов после выбора вершины.
    :return: Копия графа с рёбрами подграфа.
    """
    count = node_count(graph)
    start = int(np.random.randint(count))
    selected = [start]
    neighbors = find_neighbors(graph, start)
    target_size = int(count * ratio)
    chosen = {start}

    # Повтор уже выбранной вершины не разыгрывается. В статье такой шаг пропускается,
    # а лимит попыток в опубликованном subgraph не даёт набрать запрошенную долю.
    while len(selected) <= target_size:
        fresh = neighbors - chosen
        if not fresh:
            break

        # порядок номеров фиксирует жеребьёвку при том же seed, шанс у каждой вершины один
        node = int(np.random.choice(sorted(fresh)))
        selected.append(node)
        chosen.add(node)

        new_neighbors = find_neighbors(graph, node)
        neighbors = update_neighbors(neighbors, new_neighbors)

    keep = torch.zeros(count, dtype=torch.bool)
    keep[selected] = True

    result = keep_nodes(graph, keep)
    return result


def perturb_edges(graph: Data, ratio: float) -> Data:
    """Удаляет долю рёбер и добавляет столько же случайных.

    Удаление совпадает с permute_edges при том же seed. Добавление — это закомментированный
    idx_add в unsupervised_TU/aug.py (Shen-Lab/GraphCL, LICENSE-GraphCL): петли и повторы не отбрасываются.
    """
    edges = edge_index_of(graph)
    edge_count = edges.size(1)
    drop_count = int(edge_count * ratio)
    kept = np.random.choice(edge_count, edge_count - drop_count, replace=False)
    kept_edges = edges[:, torch.from_numpy(kept)]

    added = np.random.choice(node_count(graph), size=(drop_count, 2))
    added_edges = torch.tensor(added, dtype=torch.long).t()
    edge_index = torch.cat([kept_edges, added_edges], dim=1)

    result = replace_edges(graph, edge_index)
    return result


def pool_growing(config: Config) -> list[Augmentation]:
    """random2, в котором подграф пополняет кандидатов.

    Общий subgraph умеет принять grow_neighbors, но обрывает обход после числа попыток,
    равного числу вершин, и повтор вершины тратит попытку. Поэтому здесь отдельный обход:
    повтор не разыгрывается, и запрошенная доля, в том числе 80%, набирается.
    """
    drop = partial(drop_nodes, ratio=config.drop_ratio)
    sample = partial(growing_subgraph, ratio=config.subgraph_ratio, update_neighbors=grow_neighbors)

    return [drop, sample]


def pool_with_added_edges(config: Config) -> list[Augmentation]:
    """random3, в котором третья аугментация ещё и добавляет рёбра.

    Подграф остаётся опубликованным, чтобы от B4 этот набор отличался только добавлением рёбер.
    """
    drop = partial(drop_nodes, ratio=config.drop_ratio)
    edges = partial(perturb_edges, ratio=config.edge_ratio)
    sample = partial(subgraph, ratio=config.subgraph_ratio)

    return [drop, edges, sample]
