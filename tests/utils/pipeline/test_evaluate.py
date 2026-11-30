import numpy as np
import pytest

from utils.pipeline.evaluate import embed, svm_accuracy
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


def test_embed_shapes_and_mode(toy_graphs):
    """Возвращается по строке на граф, режим сети восстанавливается."""
    encoder = GINEncoder(num_features=3, hidden_dim=8, num_layers=2)
    encoder.train()

    embeddings, labels = embed(encoder, toy_graphs, batch_size=16, device="cpu")
    expected_labels = [index % 2 for index in range(40)]

    assert embeddings.shape == (40, 16)
    assert labels.tolist() == expected_labels
    assert encoder.training
