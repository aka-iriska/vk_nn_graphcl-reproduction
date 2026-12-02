import numpy as np

from dulina.experiments.labels import stratified_fraction

LABELS = np.array([0] * 60 + [1] * 40)
TRAIN_INDEX = np.arange(0, 100, 2)


def test_stratified_fraction_keeps_class_balance():
    """Берётся нужная доля обучающих индексов с тем же соотношением классов."""
    subset = stratified_fraction(TRAIN_INDEX, LABELS, seed=0, fraction=0.2)
    class_counts = np.bincount(LABELS[subset]).tolist()

    assert len(subset) == 10
    assert set(subset) <= set(TRAIN_INDEX)
    assert class_counts == [6, 4]


def test_stratified_fraction_depends_only_on_seed():
    """Один seed даёт одни и те же метки всем вариантам, другой seed другие."""
    first = stratified_fraction(TRAIN_INDEX, LABELS, seed=0, fraction=0.2)
    second = stratified_fraction(TRAIN_INDEX, LABELS, seed=0, fraction=0.2)
    other = stratified_fraction(TRAIN_INDEX, LABELS, seed=1, fraction=0.2)

    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_stratified_fraction_full():
    """При доле 1.0 остаются все обучающие индексы."""
    subset = stratified_fraction(TRAIN_INDEX, LABELS, seed=0, fraction=1.0)

    assert np.array_equal(subset, TRAIN_INDEX)
