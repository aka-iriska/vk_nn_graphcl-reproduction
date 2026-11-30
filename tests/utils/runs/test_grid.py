from functools import partial

import torch

from utils.config import Config
from utils.runs.experiment import run_grid, run_variant
from utils.runs.results import load_results

SMALL = Config(hidden_dim=8, batch_size=16, epochs=2, eval_epochs=(0, 2))


def test_run_variant_rows(toy_graphs):
    """Строки результатов содержат вариант, seed и окружение."""
    rows, loss_rows = run_variant(SMALL, toy_graphs, "graphcl", device="cpu")

    accuracy_epochs = [row["epoch"] for row in rows]
    loss_epochs = [row["epoch"] for row in loss_rows]
    first_row = rows[0]

    assert accuracy_epochs == [0, 2]
    assert loss_epochs == [1, 2]
    assert first_row["variant"] == "graphcl"
    assert first_row["device"] == "cpu"
    assert first_row["torch"] == torch.__version__


def test_run_grid_writes_each_seed(tmp_path, toy_graphs):
    """Результаты каждого seed попадают в файл."""

    def load_toy(name, root):
        """Подменяет загрузку датасета маленькими графами."""
        return toy_graphs

    run_one = partial(run_variant, variant="graphcl")

    run_grid(run_one, SMALL, ["TOY"], [0, 1], tmp_path, load=load_toy, device="cpu")
    rows = load_results(tmp_path / "results.csv")
    loss_rows = load_results(tmp_path / "losses.csv")
    finished = {(row["dataset"], row["seed"]) for row in rows}

    assert finished == {("TOY", 0), ("TOY", 1)}
    assert len(loss_rows) == 4
