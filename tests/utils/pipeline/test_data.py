from pathlib import Path

from utils.pipeline.data import load_dataset


def write_lines(path: Path, lines: list) -> None:
    """Записывает значения в файл по одному на строке."""
    text = "\n".join(str(line) for line in lines)
    path.write_text(text + "\n", encoding="utf-8")


def write_fake_tu(root: Path, name: str, graph_count: int) -> None:
    """Создаёт сырые файлы в формате TUDataset: цепочки с метками и атрибутами вершин."""
    raw_dir = root / name / "raw"
    raw_dir.mkdir(parents=True)

    edges, indicator, node_labels, attributes, graph_labels = [], [], [], [], []
    first_node = 1
    for graph_id in range(1, graph_count + 1):
        label = graph_id % 2
        size = 5 + 5 * label + graph_id % 3

        # нумерация вершин сквозная и начинается с единицы
        for offset in range(size - 1):
            source = first_node + offset
            edges.append(f"{source}, {source + 1}")
            edges.append(f"{source + 1}, {source}")

        indicator += [graph_id] * size
        node_labels += [offset % 3 for offset in range(size)]
        attributes += [0.5] * size
        graph_labels.append(label)
        first_node += size

    write_lines(raw_dir / f"{name}_A.txt", edges)
    write_lines(raw_dir / f"{name}_graph_indicator.txt", indicator)
    write_lines(raw_dir / f"{name}_node_labels.txt", node_labels)
    write_lines(raw_dir / f"{name}_node_attributes.txt", attributes)
    write_lines(raw_dir / f"{name}_graph_labels.txt", graph_labels)


def test_load_dataset_keeps_only_one_hot_labels(tmp_path):
    """Признаки вершин это one-hot метки без непрерывных атрибутов."""
    write_fake_tu(tmp_path, "FAKE", graph_count=6)

    graphs = load_dataset("FAKE", tmp_path)
    first = graphs[0]
    row_sums = first.x.sum(dim=1)

    assert len(graphs) == 6
    assert first.x.size(1) == 3
    assert (row_sums == 1).all()
