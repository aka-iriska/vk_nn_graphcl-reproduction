from functools import partial
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from utils.pipeline.evaluate import svm_accuracy


def stratified_fraction(train_index: np.ndarray, labels: np.ndarray, seed: int, fraction: float) -> np.ndarray:
    """Оставляет долю обучающих объектов с тем же соотношением классов.

    :param train_index: Индексы обучающей части фолда.
    :param labels: Метки всех графов.
    :param seed: При одном seed все варианты получают одни и те же метки.
    :param fraction: Доля от 0 до 1.
    :return: Отсортированные индексы выбранных объектов.
    """
    if fraction >= 1.0:
        return train_index

    train_labels = labels[train_index]
    subset, _ = train_test_split(train_index, train_size=fraction, stratify=train_labels, random_state=seed)

    ordered = np.sort(subset)
    return ordered


def accuracy_by_fraction(embeddings: np.ndarray, labels: np.ndarray, seed: int, fraction: float) -> float:
    """Точность SVM, которому дали только долю меток из обучающей части каждого фолда."""
    selector = partial(stratified_fraction, fraction=fraction)

    accuracy = svm_accuracy(embeddings, labels, seed, select_train=selector)
    return accuracy


def labels_path(results_dir: str | Path, fraction: float) -> Path:
    """Файл с результатами для одной доли меток."""
    percent = round(100 * fraction)

    path = Path(results_dir) / f"labels_{percent}.csv"
    return path
