from functools import cache
from importlib.util import find_spec

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

# cpu это scikit-learn, как у авторов, а cuml это та же модель SVM на NVIDIA GPU
SVM_BACKENDS = ("cpu", "cuml")

# None означает выбор по машине; явное значение задают только тесты
_svm_backend: str | None = None


@cache
def load_cuml_svc():
    """Загружает реализацию SVC из cuML только при выборе GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("Для оценки через cuML нужна доступная NVIDIA GPU.")

    try:
        from cuml.svm import SVC as GpuSVC
    except (ImportError, OSError) as error:
        raise RuntimeError("Для оценки на GPU установите cuML, совместимый с CUDA в этом окружении.") from error

    return GpuSVC


class CumlSVC(ClassifierMixin, BaseEstimator):
    """Использует cuML для fit и predict внутри GridSearchCV."""

    def __init__(self, C: float = 1.0) -> None:
        """Запоминает параметр регуляризации для подбора GridSearchCV."""
        self.C = C

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "CumlSVC":
        """Обучает SVC с RBF-ядром на NVIDIA GPU."""
        gpu_svc = load_cuml_svc()
        self.model_ = gpu_svc(C=self.C, kernel="rbf", gamma="scale", output_type="numpy")
        self.model_.fit(features, labels)
        self.classes_ = np.unique(labels)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Возвращает метки GPU-модели в формате NumPy."""
        labels = self.model_.predict(features)
        return np.asarray(labels).ravel()


def detect_svm_backend() -> str:
    """Возвращает cuml, если есть NVIDIA GPU и установлен cuML, иначе cpu."""
    has_gpu = torch.cuda.is_available()
    has_cuml = find_spec("cuml") is not None

    return "cuml" if has_gpu and has_cuml else "cpu"


def use_svm_backend(backend: str) -> None:
    """Задаёт реализацию SVM для следующих оценок вместо автоматического выбора.

    :param backend: cpu для scikit-learn или cuml для NVIDIA GPU.
    """
    global _svm_backend
    if backend not in SVM_BACKENDS:
        raise ValueError(f"Неизвестная реализация SVM: {backend}")

    # если GPU или cuML недоступны, ошибка должна появиться сразу, а не после обучения
    if backend == "cuml":
        load_cuml_svc()

    _svm_backend = backend


def current_svm_backend() -> str:
    """Возвращает реализацию SVM для следующей оценки: заданную явно или выбранную по машине."""
    return _svm_backend or detect_svm_backend()


def prepare_features(features: np.ndarray, backend: str) -> np.ndarray:
    """Приводит признаки к типу выбранной реализации: для cuml это float32."""
    if backend == "cuml":
        return features.astype(np.float32, copy=False)

    return features


def make_svc(seed: int, backend: str) -> tuple[BaseEstimator, int, float | str]:
    """Создаёт классификатор и настройки GridSearchCV под реализацию SVM.

    :param seed: Фиксирует SVC из scikit-learn.
    :param backend: cpu или cuml.
    :return: Классификатор, n_jobs и error_score.
    """
    if backend == "cuml":
        # один GPU используют последовательно, без отдельных CUDA-контекстов для каждого процесса
        return CumlSVC(), 1, "raise"

    # без random_state SVC берёт число из общего генератора NumPy и сдвигает аугментации
    classifier = SVC(random_state=seed)
    return classifier, -1, np.nan
