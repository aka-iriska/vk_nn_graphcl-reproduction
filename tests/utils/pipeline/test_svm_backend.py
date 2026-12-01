import numpy as np
import pytest
from sklearn.svm import SVC

from utils.pipeline import svm_backend
from utils.pipeline.evaluate import svm_accuracy
from utils.pipeline.svm_backend import use_svm_backend


def test_cuml_svm_uses_same_grid_and_fold_sizes(monkeypatch):
    """GPU-оценка использует выбранные метки и прежний подбор C."""
    labels = np.array([0, 1] * 30)
    embeddings = labels[:, None] * 10.0 + np.random.rand(60, 4)
    fits = []

    class RecordingSVC:
        """Подменяет cuML и записывает входы, доступные обучению."""

        def __init__(self, C, kernel, gamma, output_type):
            """Создаёт CPU-модель для проверки оценки без CUDA."""
            assert output_type == "numpy"
            self.model = SVC(C=C, kernel=kernel, gamma=gamma)

        def fit(self, features, targets):
            """Запоминает размер обучающей части и значение C."""
            assert features.dtype == np.float32
            fits.append((self.model.C, len(targets)))
            self.model.fit(features, targets)

        def predict(self, features):
            """Предсказывает классы на тестовой части."""
            return self.model.predict(features)

    monkeypatch.setattr(svm_backend, "load_cuml_svc", lambda: RecordingSVC)
    use_svm_backend("cuml")
    accuracy = svm_accuracy(embeddings, labels, seed=0)

    assert accuracy == 1.0
    assert len(fits) == 10 * (7 * 5 + 1)
    assert {c for c, _ in fits} == {0.001, 0.01, 0.1, 1, 10, 100, 1000}
    assert [size for _, size in fits if size == 54] == [54] * 10


def test_unknown_svm_backend_is_rejected():
    """Опечатка в названии реализации SVM не проходит молча."""
    with pytest.raises(ValueError):
        use_svm_backend("tpu")


def test_unavailable_gpu_fails_at_once_and_keeps_cpu(monkeypatch):
    """Без GPU ошибка возникает при выборе cuML, а оценка остаётся на scikit-learn."""
    labels = np.array([0, 1] * 30)
    embeddings = labels[:, None] * 10.0 + np.random.rand(60, 4)
    monkeypatch.setattr(svm_backend.torch.cuda, "is_available", lambda: False)
    svm_backend.load_cuml_svc.cache_clear()

    with pytest.raises(RuntimeError):
        use_svm_backend("cuml")

    assert svm_backend.current_svm_backend() == "cpu"
    assert svm_accuracy(embeddings, labels, seed=0) == 1.0


@pytest.mark.parametrize(
    "has_gpu, has_cuml, expected",
    [(True, True, "cuml"), (True, False, "cpu"), (False, True, "cpu"), (False, False, "cpu")],
)
def test_backend_is_chosen_by_machine(monkeypatch, has_gpu, has_cuml, expected):
    """Без явного выбора cuML берётся, только когда есть и GPU, и библиотека."""
    spec = object() if has_cuml else None
    monkeypatch.setattr(svm_backend, "_svm_backend", None)
    monkeypatch.setattr(svm_backend.torch.cuda, "is_available", lambda: has_gpu)
    monkeypatch.setattr(svm_backend, "find_spec", lambda name: spec)

    assert svm_backend.current_svm_backend() == expected
