import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from dulina.config import COMPARISONS, LABEL_FRACTIONS, TRAINED_VARIANTS, VARIANTS
from dulina.pipeline.labels import labels_path
from utils.runs.results import format_score, load_results, markdown_table, summarize


logger = logging.getLogger(f"graphcl.{__name__}")


def variant_epoch(variant: str, final_epoch: int) -> int:
    """Эпоха, с которой берётся результат варианта."""
    return final_epoch if variant in TRAINED_VARIANTS else 0


def load_complete_rows(
    results_dir: str | Path,
    final_epoch: int,
    fractions: Sequence[float] = LABEL_FRACTIONS,
) -> dict:
    """Читает результаты и отбирает seed, по которым есть всё и всё посчитано на одном устройстве.

    :param results_dir: Папка с results.csv и файлами labels_*.csv.
    :param final_epoch: Эпоха, с которой берутся обученные варианты.
    :param fractions: Доли меньше 1.0; 100% всегда берётся из results.csv.
    :return: Словарь с ключами rows, fractions, seeds и skipped.
    """
    results_dir = Path(results_dir)
    logger.info("Чтение результатов эксперимента A из %s", results_dir)
    paths = {fraction: labels_path(results_dir, fraction) for fraction in fractions}
    paths[1.0] = results_dir / "results.csv"

    rows = {}
    seen_seeds: dict[str, set[int]] = {}
    for fraction, path in paths.items():
        for row in load_results(path):
            dataset, variant, seed = row["dataset"], row["variant"], row["seed"]
            seen_seeds.setdefault(dataset, set()).add(seed)

            # промежуточные эпохи в сравнении не участвуют
            if row["epoch"] == variant_epoch(variant, final_epoch):
                rows[(dataset, fraction, variant, seed)] = row

    complete_seeds, skipped_seeds = {}, {}
    for dataset, seeds in sorted(seen_seeds.items()):
        complete_seeds[dataset], skipped_seeds[dataset] = [], []

        for seed in sorted(seeds):
            keys = [(dataset, fraction, variant, seed) for fraction in paths for variant in VARIANTS]
            has_everything = all(key in rows for key in keys)
            devices = {rows[key].get("device", "") for key in keys if key in rows}

            is_complete = has_everything and len(devices) == 1
            target = complete_seeds if is_complete else skipped_seeds
            target[dataset].append(seed)

    complete = {"rows": rows, "fractions": list(paths), "seeds": complete_seeds, "skipped": skipped_seeds}
    return complete


def percents(complete: dict, dataset: str, fraction: float, variant: str) -> np.ndarray:
    """Точности варианта в процентах по пригодным seed в одном и том же порядке."""
    seeds = complete["seeds"][dataset]
    values = [complete["rows"][(dataset, fraction, variant, seed)]["accuracy"] for seed in seeds]

    return 100 * np.array(values)


def groups(complete: dict) -> list[tuple[str, float]]:
    """Пары (датасет, доля меток), для которых есть пригодные seed."""
    return [
        (dataset, fraction)
        for dataset, seeds in complete["seeds"].items()
        if seeds
        for fraction in complete["fractions"]
    ]


def accuracy_table(complete: dict) -> str:
    """Таблица точности всех вариантов: среднее и разброс (ddof=0) по пригодным seed."""
    table_rows = []

    for dataset, fraction in groups(complete):
        seeds = complete["seeds"][dataset]
        selected = [complete["rows"][(dataset, fraction, variant, seed)] for variant in VARIANTS for seed in seeds]

        # у каждого варианта здесь одна эпоха, поэтому summarize даёт по одной строке на вариант
        items = {item["variant"]: item for item in summarize(selected)}
        scores = [format_score(items[variant]) for variant in VARIANTS]

        # у пригодного seed все варианты посчитаны на одном устройстве
        devices = items[VARIANTS[0]]["devices"]
        table_rows.append([dataset, f"{round(100 * fraction)}%", *scores, len(seeds), devices])

    columns = ["датасет", "меток", *VARIANTS, "seed", "устройство"]
    table = markdown_table(columns, table_rows)
    return table


def difference_table(complete: dict) -> str:
    """Таблица разниц внутри каждого seed: среднее, разброс (ddof=0) и число seed с приростом."""
    table_rows = []

    for dataset, fraction in groups(complete):
        for title, variant, control in COMPARISONS:
            # у одного seed общие инициализация, фолды и метки, поэтому вычитаем попарно
            differences = percents(complete, dataset, fraction, variant) - percents(complete, dataset, fraction, control)
            # порог отсекает ошибки округления у равных чисел
            positive_count = int((differences > 1e-9).sum())

            score = f"{differences.mean():+.2f} ± {differences.std():.2f}"
            count = f"{positive_count} из {len(differences)}"
            table_rows.append([dataset, f"{round(100 * fraction)}%", title, score, count])

    columns = ["датасет", "меток", "сравнение", "разница, пункты", "seed с приростом"]
    table = markdown_table(columns, table_rows)
    return table


def skipped_note(complete: dict) -> str:
    """Сообщение о seed, которые не вошли в таблицы."""
    if not complete["seeds"]:
        return "Результатов пока нет."

    parts = [f"{dataset}: {seeds}" for dataset, seeds in complete["skipped"].items() if seeds]
    if not parts:
        return "Все найденные seed вошли в таблицы."

    listed = "; ".join(parts)
    return f"Не вошли в таблицы seed без полного набора результатов или с разными устройствами: {listed}."
