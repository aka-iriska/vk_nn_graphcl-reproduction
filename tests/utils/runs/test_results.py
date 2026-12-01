import pytest

from utils.config import Config
from utils.runs.results import (
    format_score,
    format_table,
    load_results,
    make_row,
    markdown_table,
    save_results,
    summarize,
)


def make_result(seed: int, accuracy: float, device: str = "cpu") -> dict:
    """Одна строка результатов."""
    row = {"dataset": "TOY", "variant": "graphcl", "seed": seed, "epoch": 20, "accuracy": accuracy, "device": device}
    return row


def test_accuracy_row_has_only_run_key_and_given_values():
    """Строка результата не добавляет ничего сверх ключа запуска и переданных значений."""
    row = make_row(Config(dataset="TOY"), "graphcl", 20, accuracy=0.5, device="cpu")

    assert row == {"dataset": "TOY", "variant": "graphcl", "seed": 0, "epoch": 20, "accuracy": 0.5, "device": "cpu"}


def test_save_results_replaces_same_key(tmp_path):
    """Повторный запуск заменяет строку, а не добавляет вторую."""
    path = tmp_path / "results.csv"
    first_run = [make_result(0, 0.5), make_result(1, 0.6)]
    second_run = [make_result(0, 0.7)]

    save_results(path, first_run)
    save_results(path, second_run)
    rows = load_results(path)
    saved = [(row["seed"], row["accuracy"]) for row in rows]

    assert saved == [(0, 0.7), (1, 0.6)]


def test_load_missing_file(tmp_path):
    """Отсутствующий файл читается как пустой список."""
    path = tmp_path / "none.csv"

    assert load_results(path) == []


def test_summarize_percent():
    """Среднее и разброс считаются в процентах."""
    rows = [make_result(0, 0.70), make_result(1, 0.74)]

    summary = summarize(rows)
    item = summary[0]

    assert item["mean"] == pytest.approx(72.0)
    assert item["std"] == pytest.approx(2.0)
    assert item["runs"] == 2


def test_summarize_lists_devices():
    """В сводке видно, что запуски шли на разных устройствах."""
    rows = [make_result(0, 0.7, "cpu"), make_result(1, 0.7, "RTX 5070")]

    summary = summarize(rows)

    assert summary[0]["devices"] == "RTX 5070, cpu"


def test_markdown_table():
    """Из названий столбцов и строк собирается Markdown-таблица."""
    table = markdown_table(["a", "b"], [[1, "x"], [2, "y"]])

    assert table == "| a | b |\n|---|---|\n| 1 | x |\n| 2 | y |"


def test_format_score():
    """Среднее и разброс пишутся с двумя знаками."""
    item = {"mean": 72.0, "std": 2.0}

    assert format_score(item) == "72.00 ± 2.00"


def test_format_table_has_row():
    """Таблица содержит значение с разбросом."""
    rows = [make_result(0, 0.70), make_result(1, 0.74)]
    summary = summarize(rows)

    table = format_table(summary)

    assert "72.00 ± 2.00" in table
