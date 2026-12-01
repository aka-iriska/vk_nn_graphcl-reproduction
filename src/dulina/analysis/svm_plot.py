import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from dulina.config import LABEL_FRACTIONS
from dulina.experiments.labels import stratified_fraction


def prepare_points(vectors: np.ndarray, train_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Переводит векторы в две координаты PCA и выбирает видимую область.

    :param vectors: Векторы графов.
    :param train_indices: Обучающие графы, только по ним настраивается PCA.
    :return: Точки всех графов и окно с нижним и верхним углом.
    """
    # Координаты общие для всех панелей. PCA настраивается на обучающей части.
    pca = PCA(n_components=2, svd_solver="full")
    pca.fit(vectors[train_indices])
    points = pca.transform(vectors)

    # Приближаем основное скопление точек. При обучении SVM используются все отобранные графы.
    limits = np.quantile(points, (0.025, 0.975), axis=0)
    padding = np.maximum(np.ptp(limits, axis=0) * 0.04, 0.05)
    lower = limits[0] - padding
    upper = limits[1] + padding
    window = np.stack((lower, upper))

    return points, window


def draw_panel(
    axis: Axes,
    points: np.ndarray,
    labels: np.ndarray,
    selected: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    window: np.ndarray,
    seed: int,
) -> None:
    """Обучает SVM на отмеченных точках и рисует его границу на одной панели.

    :param axis: Панель рисунка.
    :param points: Точки всех графов.
    :param labels: Метки всех графов.
    :param selected: Обучающие графы, метки которых видит SVM.
    :param train_indices: Все обучающие графы.
    :param test_indices: Тестовые графы.
    :param window: Видимая область из prepare_points.
    :param seed: Фиксирует SVM.
    :return: Ничего, рисует на axis.
    """
    hidden = np.setdiff1d(train_indices, selected)
    hidden_points = points[hidden]
    test_points = points[test_indices]

    classifier = SVC(random_state=seed)
    classifier.fit(points[selected], labels[selected])
    DecisionBoundaryDisplay.from_estimator(
        classifier, window, ax=axis, response_method="decision_function", plot_method="contour",
        levels=(-1, 0, 1), colors="#263342", linestyles=("--", "-", "--"),
        linewidths=(0.7, 1.6, 0.7), eps=0, grid_resolution=150, zorder=3,
    )

    axis.scatter(
        hidden_points[:, 0], hidden_points[:, 1], s=11, c="#c9d0d8",
        linewidths=0, label="Обучающие без метки",
    )
    axis.scatter(
        test_points[:, 0], test_points[:, 1], s=21, facecolors="none",
        edgecolors="#606b7b", linewidths=0.8, label="Тестовые графы",
    )

    classes = np.unique(labels)
    for label, color, marker in zip(classes, ("#27658f", "#c54c37"), ("o", "^")):
        class_indices = selected[labels[selected] == label]
        class_points = points[class_indices]
        axis.scatter(
            class_points[:, 0], class_points[:, 1], s=19, c=color, marker=marker,
            alpha=0.75, linewidths=0, label=f"Класс {label}",
        )

    axis.set(xlim=window[:, 0], ylim=window[:, 1])
    axis.set_axisbelow(True)
    axis.grid(color="#e8edf2", linewidth=0.7)


def decorate_figure(figure: Figure, first_axis: Axes) -> None:
    """Добавляет общий заголовок, подписи осей и легенду."""
    first_axis.locator_params(axis="x", nbins=5)
    first_axis.set_ylabel("Вторая компонента PCA")
    figure.suptitle("Граница SVM при разном числе меток", fontsize=15, fontweight="bold")
    figure.supxlabel("Первая компонента PCA", y=0.12)

    handles, legend = first_axis.get_legend_handles_labels()
    figure.legend(handles, legend, loc="lower center", ncol=4, frameon=False)
    figure.subplots_adjust(left=0.08, right=0.99, top=0.76, bottom=0.21, wspace=0.12)


def plot_label_fractions(vectors: np.ndarray, labels: np.ndarray, seed: int) -> Figure:
    """Рисует границы SVM по примеру scikit-learn с DecisionBoundaryDisplay.

    :param vectors: Векторы графов.
    :param labels: Метки графов двух классов.
    :param seed: Фиксирует разбиение и отбор меток.
    :return: Рисунок для 10%, 30% и 100% обучающих меток.
    """
    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError("Для рисунка нужны графы двух классов")

    indices = np.arange(len(labels))
    train_indices, test_indices = train_test_split(indices, test_size=0.1, stratify=labels, random_state=seed)
    points, window = prepare_points(vectors, train_indices)

    fractions = (*LABEL_FRACTIONS, 1.0)
    figure, axes = plt.subplots(1, len(fractions), figsize=(12.8, 4.6), sharex=True, sharey=True)
    for axis, fraction in zip(axes, fractions):
        selected = stratified_fraction(train_indices, labels, seed, fraction)
        draw_panel(axis, points, labels, selected, train_indices, test_indices, window, seed)
        axis.set_title(f"{fraction:.0%} меток\n{len(selected)} из {len(train_indices)} графов")

    decorate_figure(figure, axes[0])
    return figure
