import matplotlib.pyplot as plt
import numpy as np


def test_plot_varies_training_labels_and_keeps_test_graphs():
    """Три панели показывают разные доли обучающих меток и один тестовый набор."""
    from dulina.analysis.svm_plot import plot_label_fractions

    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 50)
    vectors = rng.normal(size=(100, 4))
    vectors[:, 0] += 2 * labels
    figure = plot_label_fractions(vectors, labels, seed=0)

    labeled_counts = []
    test_points = []
    for axis in figure.axes:
        labeled = [series for series in axis.collections if series.get_label().startswith("Класс ")]
        labeled_counts.append(sum(len(series.get_offsets()) for series in labeled))
        test = next(series for series in axis.collections if series.get_label() == "Тестовые графы")
        test_points.append(test.get_offsets())
    plt.close(figure)

    assert labeled_counts == [9, 27, 90]
    assert len(test_points[0]) == 10
    np.testing.assert_array_equal(test_points[0], test_points[1])
    np.testing.assert_array_equal(test_points[0], test_points[2])
