import numpy as np
import pytest
import torch
from conftest import make_path_graph

from utils.method.augmentations import (
    build_pool,
    drop_nodes,
    mask_nodes,
    permute_edges,
    subgraph,
    with_self_loops,
)
from utils.config import Config

AUGMENTATIONS = [(drop_nodes, 0.1), (permute_edges, 0.1), (subgraph, 0.2), (mask_nodes, 0.1)]


def edge_set(graph) -> set[tuple[int, int]]:
    """Рёбра графа в виде множества пар."""
    pairs = graph.edge_index.t().tolist()
    edges = {tuple(pair) for pair in pairs}
    return edges


def edge_nodes(graph) -> set[int]:
    """Вершины, у которых есть хотя бы одно ребро."""
    flat = graph.edge_index.flatten()
    nodes = set(flat.tolist())
    return nodes


def loop_nodes(graph) -> set[int]:
    """Вершины, у которых есть петля."""
    edges = edge_set(graph)
    loops = {source for source, target in edges if source == target}
    return loops


def test_with_self_loops_skips_last_node(path_graph):
    """Петли получают все вершины кроме последней."""
    result = with_self_loops(path_graph)
    loops = loop_nodes(result)

    assert loops == set(range(19))


@pytest.mark.parametrize("augment, ratio", AUGMENTATIONS)
def test_augmentations_do_not_modify_input(path_graph, augment, ratio):
    """Исходный граф остаётся прежним."""
    graph = with_self_loops(path_graph)
    old_x = graph.x.clone()
    old_edges = graph.edge_index.clone()

    augment(graph, ratio=ratio)

    assert torch.equal(graph.x, old_x)
    assert torch.equal(graph.edge_index, old_edges)


def test_drop_nodes_isolates_expected_count(path_graph):
    """При доле 0.1 из 20 вершин без рёбер остаются две."""
    graph = with_self_loops(path_graph)

    result = drop_nodes(graph, ratio=0.1)
    connected_count = len(edge_nodes(result))

    assert result.num_nodes == 20
    # последняя вершина без петли может остаться без рёбер вместе с удалёнными соседями
    assert connected_count in (17, 18)


def test_permute_edges_only_removes(path_graph):
    """Рёбра только удаляются."""
    graph = with_self_loops(path_graph)
    total = graph.edge_index.size(1)

    result = permute_edges(graph, ratio=0.1)
    expected_count = total - int(total * 0.1)

    assert result.edge_index.size(1) == expected_count
    assert edge_set(result) <= edge_set(graph)


def test_subgraph_stays_in_one_hop():
    """Без пополнения соседей подграф не выходит дальше одного шага от старта."""
    graph = with_self_loops(make_path_graph(30))

    for seed in range(20):
        # стартовую вершину узнаём, повторив первый случайный выбор
        np.random.seed(seed)
        start = int(np.random.randint(30))

        np.random.seed(seed)
        result = subgraph(graph, ratio=0.2)
        distances = [abs(node - start) for node in edge_nodes(result)]

        assert all(distance <= 1 for distance in distances)


def test_subgraph_uses_neighbor_update():
    """Переданная функция пополнения кандидатов вызывается после выбора вершин."""
    graph = with_self_loops(make_path_graph(30))
    calls = []

    def record(neighbors: set[int], new_neighbors: set[int]) -> set[int]:
        """Запоминает вызов и оставляет кандидатов прежними."""
        calls.append((neighbors, new_neighbors))
        return neighbors

    subgraph(graph, ratio=0.2, update_neighbors=record)

    assert calls


def test_mask_nodes_changes_expected_rows(path_graph):
    """Меняются признаки ровно десятой части вершин."""
    result = mask_nodes(path_graph, ratio=0.1)

    differs = result.x != path_graph.x
    changed_rows = differs.any(dim=1)
    changed_count = changed_rows.sum().item()

    assert changed_count == 2


@pytest.mark.parametrize("pool_name, size", [("random2", 2), ("random3", 3), ("random4", 4)])
def test_build_pool_sizes(pool_name, size):
    """В наборе нужное число аугментаций."""
    config = Config(pool=pool_name)
    pool = build_pool(config)

    assert len(pool) == size


def test_build_pool_unknown_name():
    """Опечатка в названии набора даёт ошибку."""
    config = Config(pool="randon2")

    with pytest.raises(ValueError, match="randon2"):
        build_pool(config)
