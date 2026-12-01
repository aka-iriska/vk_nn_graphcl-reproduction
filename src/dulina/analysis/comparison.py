import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dulina.config import COMPARISONS, LABEL_FRACTIONS, VARIANTS
from dulina.results_layout import labels_path, variant_epoch
from utils.runs.results import format_score, load_results, markdown_table, summarize

# (датасет, доля меток, вариант, seed)
ResultKey = tuple[str, float, str, int]


logger = logging.getLogger(f"graphcl.{__name__}")


@dataclass(frozen=True)
class ExperimentResults:
    """Результаты одного эксперимента, разложенные для сравнения.

    :param rows: Строка результата с нужной эпохой по ключу ResultKey.
    :param fractions: Доли меток в порядке чтения.
    :param seeds: Значения seed по датасету.
    """

    rows: dict[ResultKey, dict]
    fractions: list[float]
    seeds: dict[str, list[int]]


def load_experiment_results(
    results_dir: str | Path,
    final_epoch: int,
    fractions: Sequence[float] = LABEL_FRACTIONS,
) -> ExperimentResults:
    """Читает CSV одного эксперимента.

    :param results_dir: Папка эксперимента с results.csv и файлами labels_*.csv.
    :param final_epoch: Эпоха, с которой берутся обученные варианты.
    :param fractions: Доли меньше 1.0; 100% всегда берётся из results.csv.
    :return: Результаты эксперимента.
    """
    results_dir = Path(results_dir)

    logger.info(f"Чтение результатов из {results_dir}")

    paths = {fraction: labels_path(results_dir, fraction) for fraction in fractions}
    paths[1.0] = results_dir / "results.csv"
    rows_by_fraction = {fraction: load_results(path) for fraction, path in paths.items()}
    results = collect_results(rows_by_fraction, final_epoch)
    return results


def collect_results(rows_by_fraction: dict[float, list[dict]], final_epoch: int) -> ExperimentResults:
    """Раскладывает строки CSV по ключу ResultKey и берёт только нужную эпоху каждого варианта."""
    rows = {}
    seen_seeds: dict[str, set[int]] = {}
    for fraction, fraction_rows in rows_by_fraction.items():
        for row in fraction_rows:
            dataset, variant, seed = row["dataset"], row["variant"], row["seed"]
            seen_seeds.setdefault(dataset, set()).add(seed)

            # промежуточные эпохи в сравнении не участвуют
            if row["epoch"] == variant_epoch(variant, final_epoch):
                rows[(dataset, fraction, variant, seed)] = row

    fractions = list(rows_by_fraction)
    seeds = {dataset: sorted(found) for dataset, found in sorted(seen_seeds.items())}

    results = ExperimentResults(rows, fractions, seeds)
    return results


def percents(results: ExperimentResults, dataset: str, fraction: float, variant: str) -> np.ndarray:
    """Точности варианта в процентах по всем seed в одном и том же порядке."""
    seeds = results.seeds[dataset]

    # если какой-то строки нет, здесь будет ошибка: расчёт нужно довести до конца
    values = [results.rows[(dataset, fraction, variant, seed)]["accuracy"] for seed in seeds]

    return 100 * np.array(values)


def groups(results: ExperimentResults) -> list[tuple[str, float]]:
    """Пары (датасет, доля меток)."""
    return [(dataset, fraction) for dataset in results.seeds for fraction in results.fractions]


def accuracy_table(results: ExperimentResults) -> str:
    """Таблица точности всех вариантов: среднее и разброс (ddof=0) по seed."""
    table_rows = []

    for dataset, fraction in groups(results):
        seeds = results.seeds[dataset]
        selected = [results.rows[(dataset, fraction, variant, seed)] for variant in VARIANTS for seed in seeds]

        # у каждого варианта здесь одна эпоха, поэтому summarize даёт по одной строке на вариант
        items = {item["variant"]: item for item in summarize(selected)}
        scores = [format_score(items[variant]) for variant in VARIANTS]

        # перечисляются все устройства, чтобы смешанные результаты были видны
        devices = sorted({row.get("device", "") for row in selected})
        device_list = ", ".join(devices)
        table_rows.append([dataset, f"{round(100 * fraction)}%", *scores, len(seeds), device_list])

    columns = ["датасет", "меток", *VARIANTS, "seed", "устройство"]
    table = markdown_table(columns, table_rows)
    return table


def difference_cells(differences: np.ndarray) -> tuple[str, str]:
    """Средняя разница с разбросом (ddof=0) и число seed с приростом."""
    # порог отсекает ошибки округления у равных чисел
    positive_count = int((differences > 1e-9).sum())

    score = f"{differences.mean():+.2f} ± {differences.std():.2f}"
    count = f"{positive_count} из {len(differences)}"
    return score, count


def comparison_title(variant: str, control: str) -> str:
    """Название сравнения из имён вариантов: что из чего вычитается; главное помечено."""
    title = f"{variant} - {control}"
    is_main = (variant, control) == COMPARISONS[0]

    return f"{title} (главное)" if is_main else title


def difference_table(
    results: ExperimentResults,
    *,
    comparisons: Sequence[tuple[str, str]] = COMPARISONS,
) -> str:
    """Таблица разниц внутри каждого seed: среднее, разброс (ddof=0) и число seed с приростом."""
    table_rows = []

    for dataset, fraction in groups(results):
        for variant, control in comparisons:
            # у одного seed общие инициализация, фолды и метки, поэтому вычитаем попарно
            differences = percents(results, dataset, fraction, variant) - percents(results, dataset, fraction, control)
            score, count = difference_cells(differences)
            title = comparison_title(variant, control)
            table_rows.append([dataset, f"{round(100 * fraction)}%", title, score, count])

    columns = ["датасет", "меток", "сравнение", "разница, пункты", "seed с приростом"]
    table = markdown_table(columns, table_rows)
    return table
