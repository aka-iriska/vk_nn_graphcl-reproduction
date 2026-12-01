from collections.abc import Callable
from functools import partial

import numpy as np
import torch
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from utils.pipeline.svm_backend import current_svm_backend, make_svc, prepare_features

C_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1000]

# получает индексы обучающей части фолда, все метки и seed, возвращает индексы для обучения SVM
TrainSelector = Callable[[np.ndarray, np.ndarray, int], np.ndarray]

# получает обучающие признаки и метки, затем тестовые, возвращает точность на тестовых
FoldScorer = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]


def keep_all_train(train_index: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    """SVM обучается на всей обучающей части фолда, как у авторов."""
    return train_index


def cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int,
    score_fold: FoldScorer,
    select_train: TrainSelector = keep_all_train,
) -> float:
    """Средняя оценка на 10 фолдах; разбиение зависит только от меток и seed.

    :param features: Признаки графов.
    :param labels: Метки графов.
    :param seed: Фиксирует разбиение на фолды.
    :param score_fold: Точность на тестовой части по обучающей.
    :param select_train: Какие объекты обучающей части фолда доступны; тестовая часть не меняется.
    :return: Средняя точность на тестовых фолдах.
    """
    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    scores = []

    for fold_train_index, test_index in folds.split(features, labels):
        train_index = select_train(fold_train_index, labels, seed)
        train_x, train_y = features[train_index], labels[train_index]
        test_x, test_y = features[test_index], labels[test_index]

        score = score_fold(train_x, train_y, test_x, test_y)
        scores.append(score)

    mean_score = float(np.mean(scores))
    return mean_score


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
            # Для SVM берём векторы графов из GIN до преобразования в MLP.
            vectors = encoder(batch.x, batch.edge_index, batch.batch, batch.num_graphs)

            embedding_batches.append(vectors.cpu().numpy())
            label_batches.append(batch.y.cpu().numpy())

    # возвращаем сеть в тот режим, в котором её передали
    encoder.train(was_training)

    embeddings = np.concatenate(embedding_batches)
    labels = np.concatenate(label_batches)
    return embeddings, labels


def svc_fold_score(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    seed: int,
    backend: str = "cpu",
) -> float:
    """Точность SVC на одном фолде, как в evaluate_embedding.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""
    classifier, n_jobs, error_score = make_svc(seed, backend)

    # C подбирается только на обучающей части фолда
    parameters = {"C": C_GRID}
    search = GridSearchCV(classifier, parameters, cv=5, scoring="accuracy", n_jobs=n_jobs, error_score=error_score)
    search.fit(train_x, train_y)

    score = search.score(test_x, test_y)
    return score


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
    # значение передаётся дальше явно: параллельные процессы не видят выбор основного процесса
    backend = current_svm_backend()
    embeddings = prepare_features(embeddings, backend)

    score_fold = partial(svc_fold_score, seed=seed, backend=backend)

    accuracy = cross_validate(embeddings, labels, seed, score_fold, select_train)
    return accuracy
