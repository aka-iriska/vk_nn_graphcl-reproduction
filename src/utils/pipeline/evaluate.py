from collections.abc import Callable

import numpy as np
import torch
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

C_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1000]

# получает индексы обучающей части фолда, все метки и seed, возвращает индексы для обучения SVM
TrainSelector = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def keep_all_train(train_index: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    """SVM обучается на всей обучающей части фолда, как у авторов."""
    return train_index


def make_folds(seed: int) -> StratifiedKFold:
    """10 фолдов оценки; разбиение зависит только от меток и seed."""
    return StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)


def embed(encoder: nn.Module, graphs: list[Data], batch_size: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Считает векторы графов и метки в режиме eval, как get_embeddings в gin.py (Shen-Lab/GraphCL)."""
    was_training = encoder.training
    encoder.eval()

    loader = DataLoader(graphs, batch_size=batch_size)
    embedding_batches = []
    label_batches = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            vectors = encoder(batch.x, batch.edge_index, batch.batch, batch.num_graphs)

            embedding_batches.append(vectors.cpu().numpy())
            label_batches.append(batch.y.cpu().numpy())

    # возвращаем сеть в тот режим, в котором её передали
    encoder.train(was_training)

    embeddings = np.concatenate(embedding_batches)
    labels = np.concatenate(label_batches)
    return embeddings, labels


def svm_accuracy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    seed: int,
    select_train: TrainSelector = keep_all_train,
) -> float:
    """Точность SVC на 10 фолдах, как svc_classify в evaluate_embedding.py (Shen-Lab/GraphCL, LICENSE-GraphCL).

    :param embeddings: Векторы графов.
    :param labels: Метки графов.
    :param seed: Фиксирует разбиение на фолды; у авторов оно случайное.
    :param select_train: Какие объекты обучающей части фолда видит SVM; тестовая часть не меняется.
    :return: Средняя точность на тестовых фолдах.
    """
    folds = make_folds(seed)
    parameters = {"C": C_GRID}
    scores = []

    for fold_train_index, test_index in folds.split(embeddings, labels):
        train_index = select_train(fold_train_index, labels, seed)
        train_x, train_y = embeddings[train_index], labels[train_index]
        test_x, test_y = embeddings[test_index], labels[test_index]

        # без random_state SVC берёт число из общего генератора NumPy и сдвигает аугментации
        classifier = SVC(random_state=seed)

        # C подбирается только на обучающей части фолда
        search = GridSearchCV(classifier, parameters, cv=5, scoring="accuracy", n_jobs=-1)
        search.fit(train_x, train_y)

        score = search.score(test_x, test_y)
        scores.append(score)

    mean_score = float(np.mean(scores))
    return mean_score
