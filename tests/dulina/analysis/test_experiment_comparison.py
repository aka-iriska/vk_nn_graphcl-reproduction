import pytest

from dulina.analysis.experiment_comparison import experiment_table, load_experiments, missing_note
from dulina.config import TRAINED_VARIANTS, VARIANTS
from dulina.results_layout import labels_path
from utils.runs.results import save_results


def write_net(folder, trained: list[float], untrained: float = 0.60, device: str = "cpu") -> None:
    """Результаты одной сети: по точности обученных вариантов на каждый seed, одинаково для всех долей."""
    rows = []
    for seed, accuracy in enumerate(trained):
        for variant in VARIANTS:
            is_trained = variant in TRAINED_VARIANTS
            row = {
                "dataset": "TOY",
                "variant": variant,
                "seed": seed,
                "epoch": 20 if is_trained else 0,
                "accuracy": accuracy if is_trained else untrained,
                "device": device,
            }
            rows.append(row)

    for path in (folder / "results.csv", labels_path(folder, 0.1), labels_path(folder, 0.3)):
        save_results(path, rows)


def full_label_line(table: str, title: str) -> list[str]:
    """Ячейки строки таблицы для 100% меток и выбранной сети."""
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[1:3] == ["100%", title]:
            return cells

    raise AssertionError(f"нет строки {title}")


def test_change_is_paired_by_seed(tmp_path):
    """Изменённая сеть сравнивается с исходной внутри каждого seed."""
    write_net(tmp_path / "original", [0.70, 0.80])
    write_net(tmp_path / "layers5", [0.71, 0.81])

    table = experiment_table(load_experiments(tmp_path, final_epoch=20))
    original = full_label_line(table, "исходная сеть")
    changed = full_label_line(table, "5 слоёв GIN вместо 3")

    assert original[3:7] == ["60.00 ± 0.00", "75.00 ± 5.00", "-", "+15.00 ± 5.00 (2 из 2)"]
    assert changed[5] == "+1.00 ± 0.00 (2 из 2)"


def test_missing_seed_in_original_is_an_error(tmp_path):
    """Один seed original не растягивается молча на два seed изменённой сети."""
    write_net(tmp_path / "original", [0.70])
    write_net(tmp_path / "pooling", [0.71, 0.81])

    loaded = load_experiments(tmp_path, final_epoch=20)

    with pytest.raises(KeyError):
        experiment_table(loaded)


def test_graph_norm_numbers_are_shown_like_others(tmp_path):
    """У GraphNorm показываются те же столбцы с числами, что и у остальных сетей."""
    write_net(tmp_path / "original", [0.70])
    write_net(tmp_path / "graphnorm", [0.72])

    table = experiment_table(load_experiments(tmp_path, final_epoch=20))
    changed = full_label_line(table, "GraphNorm вместо BatchNorm")

    assert changed[3] == "60.00 ± 0.00"
    assert changed[5] == "+2.00 ± 0.00 (1 из 1)"
    assert changed[6] == "+12.00 ± 0.00 (1 из 1)"


def test_missing_experiments_are_listed(tmp_path):
    """Опыты без результатов не попадают в таблицу и перечисляются отдельно."""
    write_net(tmp_path / "original", [0.70])

    loaded = load_experiments(tmp_path, final_epoch=20)

    assert list(loaded) == ["original"]
    assert missing_note(loaded) == "Нет результатов: graphnorm, layers5, pooling."
