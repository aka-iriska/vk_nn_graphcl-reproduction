from functools import partial

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from dulina.experiments.labels import stratified_fraction
from utils.pipeline.evaluate import cross_validate


def majority_fold_score(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> float:
    """Точность на фолде, если всегда отвечать самым частым классом обучающей части."""
    classes, counts = np.unique(train_y, return_counts=True)
    most_frequent = classes[counts.argmax()]

    correct = test_y == most_frequent
    return float(correct.mean())


def majority_accuracy(labels: np.ndarray, seed: int, fraction: float) -> float:
    """Точность ответа самым частым классом на тех же фолдах и метках, что и у SVM.

    :param labels: Метки графов.
    :param seed: Задаёт фолды и выбранные метки.
    :param fraction: Доля меток из обучающей части фолда.
    :return: Средняя точность на тестовых фолдах.
    """
    # этому ответу признаки не нужны, поэтому подставляются нули
    placeholder = np.zeros((len(labels), 1))
    selector = partial(stratified_fraction, fraction=fraction)

    accuracy = cross_validate(placeholder, labels, seed, majority_fold_score, selector)
    return accuracy


def graph_stats(graphs: list[Data]) -> tuple[np.ndarray, np.ndarray]:
    """Признаки без нейросети и рёбер: число вершин и число вершин каждого типа, а также метки графов."""
    # признаки вершин это one-hot, поэтому их сумма считает вершины каждого типа
    type_counts = torch.stack([graph.x.sum(dim=0) for graph in graphs]).numpy()
    node_counts = np.array([graph.num_nodes for graph in graphs])
    raw_features = np.column_stack([node_counts, type_counts])

    # общий масштаб, как у сетей после BatchNorm; метки при этом не используются
    scaler = StandardScaler()
    features = scaler.fit_transform(raw_features)

    labels = np.array([int(graph.y) for graph in graphs])
    return features, labels
