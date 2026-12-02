import logging
import math
from dataclasses import replace

import pytest

import davidoskiy.experiments.runner as runner
from davidoskiy.experiments.catalog import EXPERIMENTS
from davidoskiy.experiments.runner import run_experiment, run_seed
from davidoskiy.results_layout import experiment_dir
from utils.config import Config
from utils.pipeline.train import History
from utils.runs.results import load_results


SMALL = Config(hidden_dim=8, batch_size=16, epochs=1, eval_epochs=(1,))


@pytest.mark.parametrize("name", list(EXPERIMENTS))
def test_run_seed_passes_variant_settings(name, toy_graphs, monkeypatch):
    """В обучение уходят аугментации, виды и изменённый Config именно этого варианта."""
    seen = {}

    def spy(run, pool=None, make_views=None, **kwargs):
        """Запоминает аргументы train и не считает SVM."""
        seen["config"] = run.config
        seen["pool"] = pool
        seen["views"] = make_views
        return History(losses=[0.2], accuracies={1: 0.5})

    monkeypatch.setattr(runner, "train", spy)
    rows, loss_rows = run_seed(SMALL, toy_graphs, "cpu", name=name)

    experiment = EXPERIMENTS[name]
    settings = replace(SMALL, **experiment.config_changes)

    assert rows[0]["variant"] == name
    assert rows[0]["epoch"] == 1
    assert loss_rows[0]["epoch"] == 1
    assert seen["views"] is experiment.make_views
    assert seen["config"].drop_ratio == settings.drop_ratio
    assert seen["config"].subgraph_ratio == settings.subgraph_ratio
    assert seen["config"].pool == settings.pool

    if experiment.make_pool is None:
        assert seen["pool"] is None
        return

    expected = experiment.make_pool(settings)
    assert [item.func for item in seen["pool"]] == [item.func for item in expected]
    assert [item.keywords for item in seen["pool"]] == [item.keywords for item in expected]


def test_unknown_variant_is_rejected(toy_graphs):
    """Опечатка в названии варианта останавливает запуск до обучения."""
    with pytest.raises(ValueError, match="нет-такого"):
        run_seed(SMALL, toy_graphs, "cpu", name="нет-такого")


def test_run_experiment_writes_each_seed(tmp_path, toy_graphs, monkeypatch, caplog):
    """Оба seed попадают в папку варианта, в логе есть его название."""

    def spy(run, pool=None, make_views=None, **kwargs):
        """Возвращает пустую историю обучения."""
        return History(losses=[0.1], accuracies={1: 0.5})

    monkeypatch.setattr(runner, "train", spy)

    def load_toy(name, root):
        """Подменяет датасет маленькими графами."""
        return toy_graphs

    with caplog.at_level(logging.INFO, logger="graphcl"):
        run_experiment("b1", SMALL, ["TOY"], [0, 1], tmp_path, load=load_toy, device="cpu")

    rows = load_results(experiment_dir(tmp_path, "b1") / "results.csv")
    assert {(row["dataset"], row["seed"], row["variant"]) for row in rows} == {("TOY", 0, "b1"), ("TOY", 1, "b1")}
    assert "подграф пополняет соседей" in caplog.text


def test_finished_seed_stays_after_failure(tmp_path, toy_graphs, monkeypatch):
    """Обрыв на следующем seed не стирает уже записанный результат."""
    calls = {"count": 0}

    def spy(run, pool=None, make_views=None, **kwargs):
        """Второй запуск обрывается."""
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("обрыв")
        return History(losses=[0.1], accuracies={1: 0.5})

    monkeypatch.setattr(runner, "train", spy)

    def load_toy(name, root):
        """Подменяет датасет маленькими графами."""
        return toy_graphs

    with pytest.raises(RuntimeError, match="обрыв"):
        run_experiment("base", SMALL, ["TOY"], [0, 1], tmp_path, load=load_toy, device="cpu")

    rows = load_results(experiment_dir(tmp_path, "base") / "results.csv")
    assert {row["seed"] for row in rows} == {0}


def test_b3_trains_on_toy_graphs(toy_graphs):
    """Вариант с двумя аугментированными видами проходит обучение и SVM."""
    rows, loss_rows = run_seed(SMALL, toy_graphs, "cpu", name="b3")

    assert rows[0]["variant"] == "b3"
    assert rows[0]["device"] == "cpu"
    assert 0.0 <= rows[0]["accuracy"] <= 1.0
    assert len(loss_rows) == 1
    assert math.isfinite(loss_rows[0]["loss"])
