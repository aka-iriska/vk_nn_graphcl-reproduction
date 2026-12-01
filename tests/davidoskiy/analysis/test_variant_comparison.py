from davidoskiy.analysis.comparison import (
    accuracy_table,
    comparison_title,
    difference_table,
    load_runs,
    missing_note,
    untrained_note,
)
from davidoskiy.results_layout import experiment_dir
from utils.runs.results import save_results


def make_row(
    variant: str,
    seed: int,
    epoch: int,
    accuracy: float,
    dataset: str = "TOY",
    device: str = "cpu",
) -> dict:
    """Одна строка results.csv."""
    row = {
        "dataset": dataset,
        "variant": variant,
        "seed": seed,
        "epoch": epoch,
        "accuracy": accuracy,
        "device": device,
    }
    return row


def write_variant(root, name: str, rows: list[dict]) -> None:
    """Записывает строки в папку варианта."""
    save_results(experiment_dir(root, name) / "results.csv", rows)


def paired_rows(name: str, final: list[float], epoch0: float = 0.5, device_for_last: str = "cpu") -> list[dict]:
    """Эпохи 0, 10 и 20 для нескольких seed. Эпоха 10 намеренно другая."""
    rows = []
    for seed, accuracy in enumerate(final):
        device = device_for_last if seed == len(final) - 1 else "cpu"
        rows.append(make_row(name, seed, 0, epoch0, device=device))
        rows.append(make_row(name, seed, 10, 0.99, device=device))
        rows.append(make_row(name, seed, 20, accuracy, device=device))

    return rows


def test_paired_difference_uses_final_epoch(tmp_path):
    """Прирост считается по последней эпохе и по одному и тому же seed, промежуточная эпоха не участвует."""
    write_variant(tmp_path, "base", paired_rows("base", [0.70, 0.80], device_for_last="RTX 5070"))
    write_variant(tmp_path, "b1", paired_rows("b1", [0.71, 0.81], device_for_last="RTX 5070"))
    loaded = load_runs(tmp_path)

    accuracy = accuracy_table(loaded, 20)
    difference = difference_table(loaded, 20)
    title = comparison_title("b1", "base")

    assert "| TOY | код авторов | 50.00 ± 0.00 | 75.00 ± 5.00 | 2 | RTX 5070, cpu |" in accuracy.splitlines()
    assert f"| TOY | {title} | +1.00 ± 0.00 | 2 из 2 |" in difference.splitlines()
    assert "нет результатов" in difference
    assert untrained_note(loaded) == "TOY: эпоха 0 совпадает у 2 вариантов."
    assert missing_note(loaded) == "Нет результатов: b2, b3, b4, b5, b6."


def test_different_seeds_are_not_paired(tmp_path):
    """Разный набор seed не сдвигается в пары молча."""
    write_variant(tmp_path, "base", paired_rows("base", [0.70, 0.80]))
    write_variant(tmp_path, "b1", paired_rows("b1", [0.71]))

    difference = difference_table(load_runs(tmp_path), 20)
    title = comparison_title("b1", "base")

    assert f"| TOY | {title} | разный набор seed | — |" in difference.splitlines()


def test_missing_final_epoch_is_visible(tmp_path):
    """Если последней эпохи нет, в таблице стоит пометка, а не чужая эпоха."""
    write_variant(tmp_path, "base", paired_rows("base", [0.70]))
    write_variant(tmp_path, "b1", [make_row("b1", 0, 0, 0.5)])

    difference = difference_table(load_runs(tmp_path), 20)

    assert "нет эпохи" in difference


def test_untrained_mismatch_is_reported(tmp_path):
    """Расхождение на эпохе 0 видно в сверке."""
    write_variant(tmp_path, "base", paired_rows("base", [0.70, 0.80], epoch0=0.50))
    write_variant(tmp_path, "b1", paired_rows("b1", [0.71, 0.81], epoch0=0.52))

    note = untrained_note(load_runs(tmp_path))

    assert "TOY: эпоха 0 расходится до 2.00 п.п." in note


def test_empty_results_have_headers_only(tmp_path):
    """Без файлов остаются шапки таблиц и список всех вариантов."""
    loaded = load_runs(tmp_path)

    assert len(accuracy_table(loaded, 20).splitlines()) == 2
    assert len(difference_table(loaded, 20).splitlines()) == 2
    assert missing_note(loaded) == "Нет результатов: base, b1, b2, b3, b4, b5, b6."
    assert untrained_note(loaded) == "Нет результатов."
