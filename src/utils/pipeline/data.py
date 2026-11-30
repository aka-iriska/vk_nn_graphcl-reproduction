import logging
from pathlib import Path

from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset


logger = logging.getLogger(f"graphcl.{__name__}")


def load_dataset(name: str, root: str | Path = "data") -> list[Data]:
    """Загружает TUDataset с one-hot метками вершин, без непрерывных атрибутов."""
    root_path = str(root)
    logger.info("Загрузка %s из %s", name, root_path)
    dataset = TUDataset(root_path, name)

    graph_count = len(dataset)
    graphs = [dataset[index] for index in range(graph_count)]
    logger.info("Датасет %s загружен, графов %d", name, graph_count)
    return graphs
