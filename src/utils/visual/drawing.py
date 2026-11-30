import math
from collections.abc import Mapping
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from torch_geometric.data import Data

Edge = tuple[int, int]

# светлые цвета типов вершин, чтобы читались чёрные номера; если типов больше, берётся палитра tab20
TYPE_COLORS = ["#9DC3E6", "#F2C14E", "#CDB4DB", "#8FD3C1", "#F4A6A6", "#CFCFCF"]

REMOVED_COLOR = "#D62728"
ONE_WAY_COLOR = "#FF8C00"
ADDED_COLOR = "#2CA02C"
KEPT_COLOR = "#555555"
EMPTY_COLOR = "#BBBBBB"


@dataclass(frozen=True)
class GraphChanges:
    """Чем аугментированный граф отличается от исходного; рёбра без направления, петли не считаются."""

    removed_nodes: set[int]
    removed_edges: set[Edge]
    one_way_edges: set[Edge]
    added_edges: set[Edge]
    masked_nodes: set[int]


def directed_edges(graph: Data) -> set[Edge]:
    """Направленные рёбра графа без петель."""
    pairs = graph.edge_index.t().tolist()

    return {(source, target) for source, target in pairs if source != target}


def without_direction(edges: set[Edge]) -> set[Edge]:
    """Рёбра без направления в виде пар (меньший номер, больший номер)."""
    return {(min(edge), max(edge)) for edge in edges}


def describe_changes(original: Data, augmented: Data) -> GraphChanges:
    """Сравнивает граф с результатом аугментации, пока номера вершин совпадают, то есть до clean_view."""
    # вершина с одной петлёй остаётся в виде, поэтому здесь петли учитываются, как в clean_view
    connected = set(augmented.edge_index.flatten().tolist())
    removed_nodes = set(range(original.num_nodes)) - connected

    before = directed_edges(original)
    after = directed_edges(augmented)
    before_pairs = without_direction(before)
    after_pairs = without_direction(after)

    one_way_edges = set()
    for first, second in before_pairs & after_pairs:
        directions = {(first, second), (second, first)}
        if len(directions & after) < len(directions & before):
            one_way_edges.add((first, second))

    differs = (original.x != augmented.x).any(dim=1)
    masked_nodes = set(differs.nonzero().flatten().tolist())

    changes = GraphChanges(
        removed_nodes=removed_nodes,
        removed_edges=before_pairs - after_pairs,
        one_way_edges=one_way_edges,
        added_edges=after_pairs - before_pairs,
        masked_nodes=masked_nodes,
    )
    return changes


def node_types(graph: Data) -> list[int]:
    """Тип каждой вершины по её one-hot признаку."""
    return graph.x.argmax(dim=1).tolist()


def type_color(node_type: int):
    """Цвет вершины данного типа."""
    if node_type < len(TYPE_COLORS):
        return TYPE_COLORS[node_type]

    colormap = matplotlib.colormaps["tab20"]
    return colormap(node_type % 20)


def to_networkx_graph(graph: Data) -> nx.Graph:
    """Неориентированный граф networkx без петель."""
    result = nx.Graph()
    result.add_nodes_from(range(graph.num_nodes))
    result.add_edges_from(without_direction(directed_edges(graph)))

    return result


def make_layout(graph: nx.Graph) -> dict:
    """Расположение вершин, одинаковое при каждом запуске."""
    if nx.is_connected(graph):
        return nx.kamada_kawai_layout(graph)

    return nx.spring_layout(graph, seed=0)


def draw_graph(axis: Axes, graph: nx.Graph, positions: dict, types: list[int], changes: GraphChanges) -> None:
    """Рисует один граф, выделяя отличия от исходного."""
    changed_edges = changes.removed_edges | changes.one_way_edges
    kept_edges = [edge for edge in without_direction(set(graph.edges())) if edge not in changed_edges]

    # у каждого вида рёбер свой цвет и стиль линии
    edge_styles = [
        (kept_edges, KEPT_COLOR, "solid", 1.5),
        (sorted(changes.removed_edges), REMOVED_COLOR, "dashed", 1.0),
        (sorted(changes.one_way_edges), ONE_WAY_COLOR, "solid", 2.0),
        (sorted(changes.added_edges), ADDED_COLOR, "solid", 2.5),
    ]
    for edges, color, style, width in edge_styles:
        if edges:
            nx.draw_networkx_edges(
                graph, positions, edgelist=edges, edge_color=color, style=style, width=width, ax=axis
            )

    nodes = list(graph.nodes())
    fill = ["white" if node in changes.removed_nodes else type_color(types[node]) for node in nodes]
    borders = []
    widths = []
    for node in nodes:
        if node in changes.masked_nodes:
            borders.append("black")
            widths.append(3.0)
        else:
            borders.append(EMPTY_COLOR if node in changes.removed_nodes else "white")
            widths.append(1.2)

    nx.draw_networkx_nodes(
        graph, positions, nodelist=nodes, node_color=fill, edgecolors=borders, linewidths=widths, node_size=220, ax=axis
    )
    # номера вершин помогают сопоставить одну и ту же вершину на соседних рисунках
    nx.draw_networkx_labels(graph, positions, font_size=7, ax=axis)
    axis.set_axis_off()


def panel_title(name: str, changes: GraphChanges) -> str:
    """Заголовок рисунка аугментации со счётчиками изменений."""
    lines = [name, f"убрано вершин: {len(changes.removed_nodes)}, рёбер: {len(changes.removed_edges)}"]

    extra = []
    if changes.one_way_edges:
        extra.append(f"рёбер в одну сторону: {len(changes.one_way_edges)}")
    if changes.added_edges:
        extra.append(f"добавлено рёбер: {len(changes.added_edges)}")
    if changes.masked_nodes:
        extra.append(f"изменены признаки: {len(changes.masked_nodes)}")
    if extra:
        lines.append(", ".join(extra))

    return "\n".join(lines)


def legend_handles(types: list[int], all_changes: list[GraphChanges]) -> list[Line2D]:
    """Подписи только для того, что есть на рисунках."""
    handles = [
        Line2D([], [], marker="o", linestyle="", color=type_color(node_type), label=f"вершина типа {node_type}")
        for node_type in sorted(set(types))
    ]

    if any(changes.removed_nodes for changes in all_changes):
        handles.append(
            Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color=EMPTY_COLOR, label="убранная вершина")
        )
    if any(changes.removed_edges for changes in all_changes):
        handles.append(Line2D([], [], color=REMOVED_COLOR, linestyle="--", label="убранное ребро"))
    if any(changes.one_way_edges for changes in all_changes):
        handles.append(Line2D([], [], color=ONE_WAY_COLOR, label="осталось в одну сторону"))
    if any(changes.added_edges for changes in all_changes):
        handles.append(Line2D([], [], color=ADDED_COLOR, label="новое ребро"))
    if any(changes.masked_nodes for changes in all_changes):
        handles.append(
            Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color="black", label="изменены признаки")
        )

    return handles


def draw_comparison(
    original: Data,
    augmentations: Mapping[str, Data],
    columns: int = 3,
    panel_size: tuple[float, float] = (5, 4.5),
) -> Figure:
    """Исходный граф рядом с результатами аугментаций при одном расположении вершин.

    :param original: Исходный граф.
    :param augmentations: Название и результат аугментации до clean_view; пустой словарь рисует только граф.
    :param columns: Сколько рисунков в ряду.
    :param panel_size: Ширина и высота одного рисунка в дюймах.
    :return: Фигура matplotlib.
    """
    graph = to_networkx_graph(original)
    positions = make_layout(graph)
    types = node_types(original)

    panel_count = len(augmentations) + 1
    columns = min(columns, panel_count)
    rows = math.ceil(panel_count / columns)
    panel_width, panel_height = panel_size
    figure_size = (panel_width * columns, panel_height * rows)
    figure, axes = plt.subplots(rows, columns, figsize=figure_size, squeeze=False)
    flat_axes = list(axes.flat)

    no_changes = GraphChanges(set(), set(), set(), set(), set())
    draw_graph(flat_axes[0], graph, positions, types, no_changes)
    flat_axes[0].set_title(f"исходный граф\nвершин: {graph.number_of_nodes()}, рёбер: {graph.number_of_edges()}")

    all_changes = []
    for axis, (name, augmented) in zip(flat_axes[1:], augmentations.items()):
        changes = describe_changes(original, augmented)
        all_changes.append(changes)

        # новые рёбра добавляются только в копию, расположение вершин остаётся прежним
        panel_graph = graph.copy()
        panel_graph.add_edges_from(changes.added_edges)
        draw_graph(axis, panel_graph, positions, types, changes)
        axis.set_title(panel_title(name, changes))

    for unused_axis in flat_axes[panel_count:]:
        figure.delaxes(unused_axis)

    handles = legend_handles(types, all_changes)
    figure.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return figure


def pick_example(graphs: list[Data], min_nodes: int = 15, max_nodes: int = 25) -> Data:
    """Первый граф, размер которого удобно разглядывать на рисунке."""
    for graph in graphs:
        if min_nodes <= graph.num_nodes <= max_nodes:
            return graph

    raise ValueError(f"Нет графа с числом вершин от {min_nodes} до {max_nodes}")
