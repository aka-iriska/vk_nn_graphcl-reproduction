from dulina.analysis.comparison import accuracy_table, difference_table, load_complete_rows, skipped_note
from dulina.config import VARIANTS
from dulina.pipeline.labels import labels_path
from utils.runs.results import save_results

# у каких вариантов результат берётся после обучения
TRAINED = ("graphcl_recalibrated", "graphcl")


def make_result(variant: str, seed: int, accuracy: float, device: str = "cpu", epoch: int | None = None) -> dict:
    """Одна строка результатов; эпоха по умолчанию соответствует варианту."""
    if epoch is None:
        epoch = 20 if variant in TRAINED else 0

    row = {"dataset": "TOY", "variant": variant, "seed": seed, "epoch": epoch, "accuracy": accuracy, "device": device}
    return row


def seed_rows(seed: int, trained_accuracy: float, control_accuracy: float, device: str = "cpu") -> list[dict]:
    """Все варианты одного seed: обученные получают одну точность, остальные другую."""
    rows = []
    for variant in VARIANTS:
        accuracy = trained_accuracy if variant in TRAINED else control_accuracy
        rows.append(make_result(variant, seed, accuracy, device))

    return rows


def write_results(folder, rows: list[dict], few_rows: list[dict]) -> None:
    """Записывает результаты на всех метках и на 10% меток."""
    save_results(folder / "results.csv", rows)
    save_results(labels_path(folder, 0.1), few_rows)


def load_toy(folder) -> dict:
    """Читает пригодные строки для долей 10% и 100%."""
    return load_complete_rows(folder, final_epoch=20, fractions=(0.1,))


def test_paired_differences_show_stable_gain(tmp_path):
    """Прирост виден по каждому seed, даже если разброс между seed больше него."""
    rows = []
    for seed, control in enumerate([0.70, 0.72, 0.74, 0.76, 0.78]):
        rows += seed_rows(seed, control + 0.01, control)
    write_results(tmp_path, rows, rows)

    table = difference_table(load_toy(tmp_path))
    lines = table.splitlines()

    assert "| TOY | 100% | вклад весов (главное) | +1.00 ± 0.00 | 5 из 5 |" in lines


def test_intermediate_epochs_are_ignored(tmp_path):
    """Промежуточная эпоха не попадает в сравнение."""
    rows = seed_rows(0, 0.75, 0.70) + [make_result("graphcl", 0, 0.10, epoch=10)]
    write_results(tmp_path, rows, seed_rows(0, 0.75, 0.70))

    table = difference_table(load_toy(tmp_path))

    assert "| TOY | 100% | метод целиком | +5.00 ± 0.00 | 1 из 1 |" in table.splitlines()


def test_only_seeds_complete_everywhere_are_used(tmp_path):
    """Seed без какой-то доли меток или варианта не участвует ни в одной строке."""
    full = seed_rows(0, 0.75, 0.70) + seed_rows(1, 0.95, 0.70) + seed_rows(2, 0.95, 0.70)
    few_without_one_variant = [row for row in seed_rows(2, 0.9, 0.6) if row["variant"] != "majority"]
    few = seed_rows(0, 0.65, 0.60) + few_without_one_variant
    write_results(tmp_path, full, few)

    complete = load_toy(tmp_path)
    table = difference_table(complete)

    assert complete["seeds"] == {"TOY": [0]}
    assert complete["skipped"] == {"TOY": [1, 2]}
    assert "| TOY | 100% | метод целиком | +5.00 ± 0.00 | 1 из 1 |" in table.splitlines()


def test_seed_with_mixed_devices_is_skipped(tmp_path):
    """Нельзя вычитать числа, посчитанные на разных устройствах."""
    full = seed_rows(0, 0.75, 0.70) + seed_rows(1, 0.75, 0.70)
    few = seed_rows(0, 0.65, 0.60) + seed_rows(1, 0.65, 0.60, device="RTX 5070")
    write_results(tmp_path, full, few)

    complete = load_toy(tmp_path)

    assert complete["seeds"] == {"TOY": [0]}
    assert complete["skipped"] == {"TOY": [1]}


def test_accuracy_table_shows_seeds_and_devices(tmp_path):
    """В таблице точности видно число seed и устройства."""
    full = seed_rows(0, 0.75, 0.70) + seed_rows(1, 0.77, 0.70, device="RTX 5070")
    few = seed_rows(0, 0.65, 0.60) + seed_rows(1, 0.65, 0.60, device="RTX 5070")
    write_results(tmp_path, full, few)

    table = accuracy_table(load_toy(tmp_path))
    last_line = table.splitlines()[-1]

    assert last_line.startswith("| TOY | 100% |")
    assert "76.00 ± 1.00" in last_line
    assert last_line.endswith("| 2 | RTX 5070, cpu |")


def test_tables_without_results(tmp_path):
    """Без результатов остаются только шапки таблиц."""
    complete = load_toy(tmp_path)

    assert len(accuracy_table(complete).splitlines()) == 2
    assert len(difference_table(complete).splitlines()) == 2
    assert skipped_note(complete) == "Результатов пока нет."
