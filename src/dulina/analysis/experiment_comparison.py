from pathlib import Path

import numpy as np

from dulina.analysis.comparison import (
    ExperimentResults, difference_cells, groups, load_experiment_results, percents,
)
from dulina.config import ORIGINAL
from dulina.experiments.catalog import EXPERIMENTS
from dulina.results_layout import experiment_dir
from utils.runs.results import markdown_table


def load_experiments(results_dir: str | Path, final_epoch: int) -> dict[str, ExperimentResults]:
    """Читает все эксперименты, у которых есть результаты."""
    loaded = {}
    for name in EXPERIMENTS:
        folder = experiment_dir(results_dir, name)
        results = load_experiment_results(folder, final_epoch)

        if results.seeds:
            loaded[name] = results

    return loaded


def change_from_original(
    original: ExperimentResults, changed: ExperimentResults, dataset: str, fraction: float
) -> np.ndarray:
    """Вычитает из graphcl эксперимента graphcl original при тех же seed.

    :param original: Результаты original.
    :param changed: Результаты другого эксперимента.
    :param dataset: Название датасета.
    :param fraction: Доля меток.
    :return: Разности в процентных пунктах; положительная означает, что новая сеть точнее.
    """
    keys = [(dataset, fraction, "graphcl", seed) for seed in changed.seeds[dataset]]

    # строки берутся по seed изменённой сети: без нужного seed в original будет ошибка, а не сдвиг пар
    old = np.array([original.rows[key]["accuracy"] for key in keys])
    new = percents(changed, dataset, fraction, "graphcl")

    return new - 100 * old


def mean_and_spread(values: np.ndarray) -> str:
    """Среднее и стандартное отклонение (ddof=0)."""
    return f"{values.mean():.2f} ± {values.std():.2f}"


def paired_cell(differences: np.ndarray) -> str:
    """Средняя разница, разброс и число seed с приростом одной ячейкой."""
    score, count = difference_cells(differences)

    return f"{score} ({count})"


def weights_cell(results: ExperimentResults, dataset: str, fraction: float) -> str:
    """Ячейка вклада весов: graphcl_recalibrated минус batchnorm_only того же эксперимента."""
    recalibrated = percents(results, dataset, fraction, "graphcl_recalibrated")
    control = percents(results, dataset, fraction, "batchnorm_only")

    return paired_cell(recalibrated - control)


def change_cell(loaded: dict[str, ExperimentResults], name: str, dataset: str, fraction: float) -> str:
    """Ячейка изменения graphcl против исходной сети."""
    if name == ORIGINAL:
        return "-"

    original = loaded.get(ORIGINAL)
    if original is None or dataset not in original.seeds:
        return "нет исходной сети"

    differences = change_from_original(original, loaded[name], dataset, fraction)
    return paired_cell(differences)


def device_names(results: ExperimentResults, dataset: str, fraction: float) -> str:
    """Устройства, на которых посчитана обученная сеть."""
    seeds = results.seeds[dataset]
    devices = {results.rows[(dataset, fraction, "graphcl", seed)].get("device", "") for seed in seeds}

    return ", ".join(sorted(devices))


def experiment_row(loaded: dict[str, ExperimentResults], name: str, dataset: str, fraction: float) -> list:
    """Строка сводной таблицы для одного эксперимента, датасета и доли меток."""
    experiment = EXPERIMENTS[name]
    results = loaded[name]
    untrained = percents(results, dataset, fraction, "untrained")
    trained = percents(results, dataset, fraction, "graphcl")

    cells = [
        dataset,
        f"{round(100 * fraction)}%",
        experiment.title,
        mean_and_spread(untrained),
        mean_and_spread(trained),
        change_cell(loaded, name, dataset, fraction),
        weights_cell(results, dataset, fraction),
        len(results.seeds[dataset]),
        device_names(results, dataset, fraction),
    ]
    return cells


def experiment_table(loaded: dict[str, ExperimentResults]) -> str:
    """Сводная таблица экспериментов: точность, изменение против original и вклад обученных весов."""
    pairs_by_name = {name: groups(results) for name, results in loaded.items()}
    all_pairs = [pair for pairs in pairs_by_name.values() for pair in pairs]
    ordered_pairs = sorted(set(all_pairs))

    # строки одного датасета и одной доли стоят рядом, чтобы эксперименты было удобно сравнивать
    table_rows = [
        experiment_row(loaded, name, dataset, fraction)
        for dataset, fraction in ordered_pairs
        for name in loaded
        if (dataset, fraction) in pairs_by_name[name]
    ]

    columns = [
        "датасет",
        "меток",
        "сеть",
        "untrained",
        "graphcl",
        "graphcl: минус исходная сеть",
        "вклад весов внутри этой сети",
        "seed",
        "устройство",
    ]
    table = markdown_table(columns, table_rows)
    return table


def missing_note(loaded: dict[str, ExperimentResults]) -> str:
    """Перечисляет эксперименты без результатов."""
    absent = [name for name in EXPERIMENTS if name not in loaded]
    if not absent:
        return "Есть результаты всех экспериментов."

    listed = ", ".join(absent)
    return f"Нет результатов: {listed}."
