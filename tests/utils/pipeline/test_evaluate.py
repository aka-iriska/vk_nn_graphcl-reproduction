import numpy as np
import pytest

from utils.pipeline.evaluate import cross_validate, embed, svm_accuracy
from utils.method.model import GINEncoder


def test_svm_accuracy_separable():
    """На разделимых векторах точность равна единице."""
    labels = np.array([0, 1] * 30)
    noise = np.random.rand(60, 4)
    embeddings = labels[:, None] * 10.0 + noise

    accuracy = svm_accuracy(embeddings, labels, seed=0)

    assert accuracy == 1.0


def test_svm_accuracy_keeps_global_numpy_state():
    """Оценка не расходует случайные числа, нужные аугментациям."""
    labels = np.array([0, 1] * 30)
    embeddings = np.random.rand(60, 4)
    np.random.seed(5)
    expected = np.random.rand(3)

    np.random.seed(5)
    svm_accuracy(embeddings, labels, seed=0)
    actual = np.random.rand(3)

    assert np.array_equal(actual, expected)


def test_svm_accuracy_trains_on_selected_indices():
    """SVM обучается только на отобранной части фолда."""
    labels = np.array([0, 1] * 30)
    noise = np.random.rand(60, 4)
    embeddings = labels[:, None] * 10.0 + noise
    sizes = []

    def take_half(train_index, all_labels, seed):
        """Запоминает размер фолда и оставляет половину индексов."""
        sizes.append(len(train_index))
        return train_index[: len(train_index) // 2]

    accuracy = svm_accuracy(embeddings, labels, seed=0, select_train=take_half)

    assert sizes == [54] * 10
    assert accuracy == 1.0


def test_svm_accuracy_fails_when_selection_has_one_class():
    """Отбор действительно влияет на обучение: один класс обучить нельзя."""
    labels = np.array([0, 1] * 30)
    embeddings = np.random.rand(60, 4)

    def only_zeros(train_index, all_labels, seed):
        """Оставляет только объекты нулевого класса."""
        return train_index[all_labels[train_index] == 0]

    with pytest.raises(ValueError):
        svm_accuracy(embeddings, labels, seed=0, select_train=only_zeros)


def test_cross_validate_averages_fold_scores():
    """На каждом из 10 фолдов оценка получает отобранные объекты, а результат это среднее."""
    labels = np.array([0, 1] * 30)
    features = np.arange(60).reshape(60, 1)
    sizes = []

    def take_half(train_index, all_labels, seed):
        """Оставляет половину обучающей части."""
        return train_index[: len(train_index) // 2]

    def count_score(train_x, train_y, test_x, test_y):
        """Запоминает размеры частей и возвращает номер фолда."""
        sizes.append((len(train_x), len(train_y), len(test_x), len(test_y)))
        return float(len(sizes))

    result = cross_validate(features, labels, seed=0, score_fold=count_score, select_train=take_half)

    assert sizes == [(27, 27, 6, 6)] * 10
    assert result == 5.5


def test_embed_shapes_and_mode(toy_graphs):
    """Возвращается по строке на граф, режим сети восстанавливается."""
    encoder = GINEncoder(num_features=3, hidden_dim=8, num_layers=2)
    encoder.train()

    embeddings, labels = embed(encoder, toy_graphs, batch_size=16, device="cpu")
    expected_labels = [index % 2 for index in range(40)]

    assert embeddings.shape == (40, 16)
    assert labels.tolist() == expected_labels
    assert encoder.training
