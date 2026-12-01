import numpy as np
import torch
from conftest import make_path_graph
from torch_geometric.data import Data

from davidoskiy.augmentations import (
    grow_neighbors,
    growing_subgraph,
    perturb_edges,
    pool_growing,
    pool_with_added_edges,
)
from utils.config import Config
from utils.method.augmentations import keep_neighbors, permute_edges, subgraph, with_self_loops


def edge_nodes(graph) -> set[int]:
    """Вершины, у которых есть хотя бы одно ребро."""
    flat = graph.edge_index.flatten()
    return set(flat.tolist())


def two_components() -> Data:
    """Две отдельные цепочки: 0—1—2 и 3—4."""
    sources = [0, 1, 1, 2, 3, 4]
    targets = [1, 0, 2, 1, 4, 3]
    edge_index = torch.tensor([sources, targets])
    graph = Data(x=torch.eye(5), edge_index=edge_index, y=torch.tensor([0]), num_nodes=5)
    return graph


def test_grow_neighbors_unions_without_touching_inputs():
    """Новые соседи добавляются, старые множества остаются прежними."""
    neighbors = {1, 2}
    new_neighbors = {2, 3}

    updated = grow_neighbors(neighbors, new_neighbors)

    assert updated == {1, 2, 3}
    assert neighbors == {1, 2}
    assert new_neighbors == {2, 3}


def test_growing_subgraph_reaches_ratio_and_leaves_one_hop():
    """Исправленный подграф набирает запрошенную долю и уходит дальше соседей старта."""
    num_nodes = 30
    graph = with_self_loops(make_path_graph(num_nodes))

    for seed in range(10):
        np.random.seed(seed)
        start = int(np.random.randint(num_nodes))

        np.random.seed(seed)
        grown = growing_subgraph(graph, ratio=0.2)
        distances = [abs(node - start) for node in edge_nodes(grown)]

        assert len(edge_nodes(grown)) == int(num_nodes * 0.2) + 1
        assert max(distances) > 1


def test_growing_subgraph_is_larger_than_published_one():
    """При том же seed подграф с пополнением больше подграфа из опубликованного кода."""
    graph = with_self_loops(make_path_graph(30))

    np.random.seed(0)
    published = subgraph(graph, ratio=0.2)
    np.random.seed(0)
    grown = growing_subgraph(graph, ratio=0.2)

    assert len(edge_nodes(grown)) > len(edge_nodes(published))


def test_growing_subgraph_can_take_eighty_percent():
    """Доля 0.8 из примера соавтора действительно набирается, лимит попыток ей не мешает."""
    num_nodes = 40
    graph = with_self_loops(make_path_graph(num_nodes))

    grown = growing_subgraph(graph, ratio=0.8)
    count = len(edge_nodes(grown))

    assert count == int(num_nodes * 0.8) + 1
    assert count > num_nodes * 0.75


def test_growing_subgraph_takes_the_whole_graph_at_full_ratio():
    """При доле 1 подграф забирает все вершины цепочки и не выходит за её размер."""
    graph = with_self_loops(make_path_graph(10))

    grown = growing_subgraph(graph, ratio=1.0)

    assert len(edge_nodes(grown)) == 10


def test_without_neighbor_update_walk_stays_in_one_hop():
    """Если кандидатов не пополнять, подграф остаётся среди соседей первой вершины."""
    num_nodes = 30
    graph = with_self_loops(make_path_graph(num_nodes))

    for seed in range(10):
        np.random.seed(seed)
        start = int(np.random.randint(num_nodes))

        np.random.seed(seed)
        result = growing_subgraph(graph, ratio=0.2, update_neighbors=keep_neighbors)
        distances = [abs(node - start) for node in edge_nodes(result)]

        assert distances
        assert max(distances) <= 1
        assert len(distances) <= 3


def test_growing_subgraph_does_not_jump_to_another_component():
    """Кандидаты берутся только из соседей, поэтому другая компонента не попадает в подграф."""
    graph = two_components()
    components = ({0, 1, 2}, {3, 4})

    for seed in range(20):
        np.random.seed(seed)
        result = growing_subgraph(graph, ratio=0.9)

        assert edge_nodes(result) in components


def test_growing_subgraph_records_neighbor_update():
    """После каждой новой вершины вызывается переданное пополнение кандидатов."""
    graph = with_self_loops(make_path_graph(20))
    calls = []

    def record(neighbors: set[int], new_neighbors: set[int]) -> set[int]:
        """Запоминает соседей новой вершины и пополняет список."""
        calls.append(new_neighbors)
        return neighbors | new_neighbors

    growing_subgraph(graph, ratio=0.2, update_neighbors=record)

    assert calls


def test_growing_subgraph_does_not_modify_input():
    """Исходный граф остаётся прежним."""
    graph = with_self_loops(make_path_graph(20))
    old_x = graph.x.clone()
    old_edges = graph.edge_index.clone()

    growing_subgraph(graph, ratio=0.8)

    assert torch.equal(graph.x, old_x)
    assert torch.equal(graph.edge_index, old_edges)


def test_perturb_edges_keeps_removal_and_appends_new_ones():
    """Удалённые рёбра совпадают с permute_edges, затем дописывается 10% новых."""
    graph = with_self_loops(make_path_graph(20))
    edge_count = graph.edge_index.size(1)

    np.random.seed(0)
    removed = permute_edges(graph, ratio=0.1)
    np.random.seed(0)
    both = perturb_edges(graph, ratio=0.1)

    kept_count = removed.edge_index.size(1)
    added_count = both.edge_index.size(1) - kept_count

    assert torch.equal(both.edge_index[:, :kept_count], removed.edge_index)
    assert added_count == int(edge_count * 0.1)
    assert int(both.edge_index.min()) >= 0
    assert int(both.edge_index.max()) < graph.num_nodes


def test_perturb_edges_does_not_modify_input():
    """Исходные рёбра не меняются."""
    graph = with_self_loops(make_path_graph(20))
    old_edges = graph.edge_index.clone()

    perturb_edges(graph, ratio=0.1)

    assert torch.equal(graph.edge_index, old_edges)


def test_pools_read_ratios_from_config():
    """Доли в наборах берутся из Config, а не зашиты внутри функции."""
    growing = pool_growing(Config(drop_ratio=0.2, subgraph_ratio=0.8))
    with_edges = pool_with_added_edges(Config(edge_ratio=0.25, subgraph_ratio=0.2))

    assert [item.func.__name__ for item in growing] == ["drop_nodes", "growing_subgraph"]
    assert growing[0].keywords["ratio"] == 0.2
    assert growing[1].keywords["ratio"] == 0.8
    assert growing[1].keywords["update_neighbors"] is grow_neighbors

    assert [item.func.__name__ for item in with_edges] == ["drop_nodes", "perturb_edges", "subgraph"]
    assert with_edges[1].keywords["ratio"] == 0.25
    assert with_edges[2].func is subgraph
