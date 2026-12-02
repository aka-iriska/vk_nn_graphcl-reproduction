from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from davidoskiy.config import COMPARISONS, DATASETS, PRIORITIES, VARIANTS
from davidoskiy.experiments.catalog import EXPERIMENTS
from davidoskiy.results_layout import experiment_dir
from utils.runs.results import format_score, load_results, markdown_table, summarize


# (датасет, seed, эпоха)
RowKey = tuple[str, int, int]


@dataclass(frozen=True)
class RunSet:
    """Результаты одного варианта.

    :param rows: Строка CSV по датасету, seed и эпохе.
    :param seeds: Значения seed по датасету, по возрастанию.
    """

    rows: dict[RowKey, dict]
    seeds: dict[str, list[int]]


def load_variant(folder: str | Path) -> RunSet:
    """Читает results.csv одного варианта."""
    raw = load_results(Path(folder) / "results.csv")
    rows = {}
    seen: dict[str, set[int]] = {}

    for row in raw:
        dataset, seed, epoch = row["dataset"], row["seed"], row["epoch"]
        rows[(dataset, seed, epoch)] = row
        seen.setdefault(dataset, set()).add(seed)

    seeds = {dataset: sorted(found) for dataset, found in sorted(seen.items())}
    result = RunSet(rows, seeds)
    return result


def load_runs(results_dir: str | Path, names: tuple[str, ...] = VARIANTS) -> dict[str, RunSet]:
    """Читает варианты, у которых уже есть строки результатов."""
    loaded = {}
    for name in names:
        folder = experiment_dir(results_dir, name)
        if not (folder / "results.csv").exists():
            continue

        runset = load_variant(folder)
        if runset.seeds:
            loaded[name] = runset

    return loaded


def dataset_order(loaded: Mapping[str, RunSet]) -> list[str]:
    """Датасеты: сначала PROTEINS и NCI1, затем остальные по алфавиту."""
    found = {dataset for runset in loaded.values() for dataset in runset.seeds}
    ordered = [dataset for dataset in DATASETS if dataset in found]
    ordered += sorted(found - set(ordered))
    return ordered


def has_epoch(runset: RunSet, dataset: str, epoch: int) -> bool:
    """Есть ли эпоха у всех seed этого датасета."""
    keys = [(dataset, seed, epoch) in runset.rows for seed in runset.seeds[dataset]]
    return all(keys)


def accuracies(runset: RunSet, dataset: str, epoch: int) -> np.ndarray:
    """Точности в процентах по seed в порядке возрастания."""
    seeds = runset.seeds[dataset]
    values = [runset.rows[(dataset, seed, epoch)]["accuracy"] for seed in seeds]
    return 100 * np.array(values)


def score_cell(runset: RunSet, dataset: str, epoch: int) -> str:
    """Среднее и разброс одной эпохи или пометка, что эпохи нет."""
    if not has_epoch(runset, dataset, epoch):
        return "нет"

    seeds = runset.seeds[dataset]
    rows = [runset.rows[(dataset, seed, epoch)] for seed in seeds]
    item = summarize(rows)[0]
    return format_score(item)


def device_cell(runset: RunSet, dataset: str, epoch: int) -> str:
    """Устройства, на которых посчитана выбранная эпоха."""
    names = set()
    for seed in runset.seeds[dataset]:
        row = runset.rows.get((dataset, seed, epoch))
        if row is not None:
            names.add(row.get("device", ""))

    return ", ".join(sorted(names))


def accuracy_table(loaded: Mapping[str, RunSet], final_epoch: int) -> str:
    """Точность до обучения и после последней эпохи: среднее и разброс (ddof=0) по seed."""
    table_rows = []
    for dataset in dataset_order(loaded):
        for name in VARIANTS:
            runset = loaded.get(name)
            if runset is None or dataset not in runset.seeds:
                continue

            devices = device_cell(runset, dataset, final_epoch)
            if not devices:
                devices = device_cell(runset, dataset, 0)

            cells = [
                dataset,
                EXPERIMENTS[name].title,
                score_cell(runset, dataset, 0),
                score_cell(runset, dataset, final_epoch),
                len(runset.seeds[dataset]),
                devices,
            ]
            table_rows.append(cells)

    columns = ["датасет", "вариант", "эпоха 0", f"эпоха {final_epoch}", "seed", "устройство"]
    table = markdown_table(columns, table_rows)
    return table


def difference_cells(differences: np.ndarray) -> tuple[str, str]:
    """Средняя разница с разбросом (ddof=0) и число seed с приростом."""
    positive_count = int((differences > 1e-9).sum())
    score = f"{differences.mean():+.2f} ± {differences.std():.2f}"
    count = f"{positive_count} из {len(differences)}"
    return score, count


def comparison_title(variant: str, control: str) -> str:
    """Название сравнения: что из чего вычитается и какой у пары приоритет."""
    left = EXPERIMENTS[variant].title
    right = EXPERIMENTS[control].title
    priority = PRIORITIES[(variant, control)]
    mark = priority if priority == "дополнительно" else f"приоритет {priority}"

    return f"{left} - {right} ({mark})"


def difference_row(loaded: Mapping[str, RunSet], dataset: str, variant: str, control: str, final_epoch: int) -> list:
    """Одна строка разницы. Неполный расчёт остаётся в таблице явной пометкой."""
    title = comparison_title(variant, control)
    left = loaded.get(variant)
    right = loaded.get(control)
    if left is None or right is None or dataset not in left.seeds or dataset not in right.seeds:
        return [dataset, title, "нет результатов", "—"]

    if left.seeds[dataset] != right.seeds[dataset]:
        return [dataset, title, "разный набор seed", "—"]

    if not has_epoch(left, dataset, final_epoch) or not has_epoch(right, dataset, final_epoch):
        return [dataset, title, "нет эпохи", "—"]

    # у одного seed общие инициализация и фолды, поэтому вычитаем попарно
    differences = accuracies(left, dataset, final_epoch) - accuracies(right, dataset, final_epoch)
    score, count = difference_cells(differences)
    return [dataset, title, score, count]


def difference_table(loaded: Mapping[str, RunSet], final_epoch: int) -> str:
    """Разницы внутри каждого seed на последней эпохе, в процентных пунктах."""
    table_rows = []
    for dataset in dataset_order(loaded):
        for variant, control in COMPARISONS:
            table_rows.append(difference_row(loaded, dataset, variant, control, final_epoch))

    columns = ["датасет", "сравнение", "разница, пункты", "seed с приростом"]
    table = markdown_table(columns, table_rows)
    return table


def untrained_note(loaded: Mapping[str, RunSet]) -> str:
    """Проверяет, что до обучения варианты одного датасета совпадают.

    На эпохе 0 сеть ещё не видела аугментации, поэтому при одном seed точности должны совпасть.
    """
    if not loaded:
        return "Нет результатов."

    notes = []
    for dataset in dataset_order(loaded):
        present = [name for name in VARIANTS if name in loaded and dataset in loaded[name].seeds]
        if len(present) < 2:
            continue

        seed_lists = [loaded[name].seeds[dataset] for name in present]
        if any(seeds != seed_lists[0] for seeds in seed_lists):
            notes.append(f"{dataset}: разный набор seed, эпоха 0 не сверялась.")
            continue

        if any(not has_epoch(loaded[name], dataset, 0) for name in present):
            notes.append(f"{dataset}: эпохи 0 нет, сверка не сделана.")
            continue

        stacked = np.stack([accuracies(loaded[name], dataset, 0) for name in present])
        gap = float((stacked.max(axis=0) - stacked.min(axis=0)).max())
        if gap <= 1e-4:
            notes.append(f"{dataset}: эпоха 0 совпадает у {len(present)} вариантов.")
        else:
            notes.append(f"{dataset}: эпоха 0 расходится до {gap:.2f} п.п.")

    if not notes:
        return "Эпоху 0 сверять не с чем."

    return " ".join(notes)


def missing_note(loaded: Mapping[str, RunSet]) -> str:
    """Перечисляет варианты без результатов."""
    absent = [name for name in VARIANTS if name not in loaded]
    if not absent:
        return "Есть результаты всех вариантов."

    listed = ", ".join(absent)
    return f"Нет результатов: {listed}."
