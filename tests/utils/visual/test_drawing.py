import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from conftest import make_path_graph
from torch_geometric.data import Data

from utils.method.augmentations import with_self_loops
from utils.visual.drawing import describe_changes, draw_comparison, pick_example


def with_edges(graph: Data, pairs: list[tuple[int, int]]) -> Data:
    """Копия графа с заданными направленными рёбрами."""
    edge_index = torch.tensor(pairs).t()
    return Data(x=graph.x.clone(), edge_index=edge_index, y=graph.y, num_nodes=graph.num_nodes)


def test_describe_changes_without_changes():
    """Одинаковые графы не дают отличий."""
    graph = with_self_loops(make_path_graph(5))

    changes = describe_changes(graph, graph)

    assert not changes.removed_nodes
    assert not changes.removed_edges
    assert not changes.one_way_edges
    assert not changes.added_edges
    assert not changes.masked_nodes


def test_describe_changes_removed_node_and_edges():
    """Вершина без рёбер и пропавшие в обе стороны рёбра отмечаются как удалённые."""
    graph = make_path_graph(3)
    augmented = with_edges(graph, [(0, 1), (1, 0)])

    changes = describe_changes(graph, augmented)

    assert changes.removed_nodes == {2}
    assert changes.removed_edges == {(1, 2)}


def test_describe_changes_node_with_loop_stays():
    """Вершина с одной петлёй остаётся в виде, как в clean_view."""
    graph = make_path_graph(3)
    augmented = with_edges(graph, [(0, 1), (1, 0), (2, 2)])

    changes = describe_changes(graph, augmented)

    assert not changes.removed_nodes
    assert changes.removed_edges == {(1, 2)}


def test_describe_changes_one_way_and_added_edges():
    """Ребро, потерявшее одно направление, и новое ребро различаются."""
    graph = make_path_graph(3)
    augmented = with_edges(graph, [(0, 1), (1, 2), (2, 1), (0, 2)])

    changes = describe_changes(graph, augmented)

    assert changes.one_way_edges == {(0, 1)}
    assert changes.added_edges == {(0, 2)}
    assert not changes.removed_edges


def test_describe_changes_masked_nodes():
    """Вершины с изменёнными признаками отмечаются."""
    graph = make_path_graph(4)
    augmented = graph.clone()
    augmented.x[1] = torch.tensor([0.3, 0.2, 0.1])

    changes = describe_changes(graph, augmented)

    assert changes.masked_nodes == {1}


def test_draw_comparison_panels():
    """Рисуются исходный граф и по панели на каждую аугментацию, исходный граф не меняется."""
    graph = with_self_loops(make_path_graph(6))
    smaller = with_edges(graph, [(0, 1), (1, 0)])
    before = graph.edge_index.clone()

    figure = draw_comparison(graph, {"меньше рёбер": smaller, "без изменений": graph})
    titles = [axis.get_title() for axis in figure.axes]
    plt.close(figure)

    assert len(titles) == 3
    assert titles[0].startswith("исходный граф")
    assert titles[1].startswith("меньше рёбер")
    assert "убрано вершин: 4" in titles[1]
    assert torch.equal(graph.edge_index, before)


def test_draw_single_graph_with_panel_size():
    """Без аугментаций рисуется один граф заданного размера."""
    graph = make_path_graph(6)

    figure = draw_comparison(graph, {}, panel_size=(9, 7))
    axis_count = len(figure.axes)
    size = figure.get_size_inches().tolist()
    plt.close(figure)

    assert axis_count == 1
    assert size == [9, 7]


def test_pick_example_by_size():
    """Берётся первый граф подходящего размера."""
    graphs = [make_path_graph(4), make_path_graph(18), make_path_graph(20)]

    example = pick_example(graphs, min_nodes=15, max_nodes=25)

    assert example.num_nodes == 18
