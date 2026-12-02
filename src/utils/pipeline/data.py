import logging
from pathlib import Path
from typing import cast

from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset


logger = logging.getLogger(f"graphcl.{__name__}")


def load_dataset(name: str, root: str | Path = "data") -> list[Data]:
    """Загружает TUDataset с one-hot метками вершин, без непрерывных атрибутов."""
    root_path = str(root)
    logger.info(f"Загрузка {name} из {root_path}")
    dataset = TUDataset(root_path, name)

    graph_count = len(dataset)
    # по целому индексу датасет отдаёт Data, а в PyG тип объявлен шире
    graphs = [cast(Data, dataset[index]) for index in range(graph_count)]
    logger.info(f"Датасет {name} загружен, графов {graph_count}")
    return graphs
