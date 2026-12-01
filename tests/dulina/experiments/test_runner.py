import logging

import pytest
import torch
from conftest import make_path_graph

import utils.pipeline.train as training
from dulina.experiments import prepare, runner, scoring
from dulina.experiments.catalog import EXPERIMENTS
from dulina.controls.batchnorm import calibrate_batchnorm
from dulina.config import VARIANTS
from dulina.experiments.runner import run_experiment, run_seed
from dulina.results_layout import labels_path
from utils.config import Config
from utils.runs.experiment import run_variant
from utils.runs.results import load_results


def many_graphs() -> list:
    """200 маленьких графов двух классов: при 10% меток хватает на подбор C."""
    graphs = []
    for index in range(200):
        label = index % 2
        num_nodes = 6 + 6 * label + index % 3
        graphs.append(make_path_graph(num_nodes, label=label))

    return graphs


def test_run_seed_variants(toy_graphs):
    """Один seed даёт все варианты эксперимента A."""
    config = Config(hidden_dim=8, batch_size=16, epochs=2, eval_epochs=(1, 2))

    rows, loss_rows = run_seed(config, toy_graphs, "cpu")
    variants = [(row["variant"], row["epoch"]) for row in rows]
    loss_epochs = [row["epoch"] for row in loss_rows]

    assert variants == [
        ("majority", 0),
        ("graph_stats", 0),
        ("untrained", 0),
        ("batchnorm_only", 0),
        ("graphcl_recalibrated", 2),
        ("graphcl", 1),
        ("graphcl", 2),
    ]
    assert loss_epochs == [1, 2]


def test_run_seed_controls_do_not_change_training(toy_graphs, monkeypatch):
    """Отложенная оценка векторов даёт те же результаты, что и обычный цикл."""
    config = Config(hidden_dim=8, batch_size=16, epochs=2, eval_epochs=(0, 1, 2))

    def unexpected_score(*args, **kwargs):
        """Оценка SVM должна выполняться в отдельном этапе."""
        raise AssertionError("SVM вызван при подготовке векторов")

    with monkeypatch.context() as patch:
        patch.setattr(training, "svm_accuracy", unexpected_score)
        patch.setattr(scoring, "svm_accuracy", unexpected_score)
        prepared = prepare.prepare_seed_embeddings(config, toy_graphs, "cpu")

    rows, losses = scoring.evaluate_full_labels(prepared)

    assert set(prepared.checkpoints) == {0, 1, 2}
    plain_rows, plain_losses = run_variant(config, toy_graphs, "graphcl", device="cpu")
    graphcl = [row["accuracy"] for row in rows if row["variant"] == "graphcl"]
    plain = [row["accuracy"] for row in plain_rows if row["epoch"] > 0]

    assert graphcl == plain
    assert [row["loss"] for row in losses] == [row["loss"] for row in plain_losses]


def test_recalibrated_uses_trained_weights(toy_graphs, monkeypatch):
    """Перенастройка BatchNorm применяется и к необученной, и к обученной сети."""
    config = Config(hidden_dim=8, batch_size=16, epochs=1, eval_epochs=(1,))
    seen_weights = []

    def spy(encoder, graphs, batch_size, device):
        """Запоминает веса первого слоя, с которыми вызвана перенастройка."""
        seen_weights.append(encoder.convs[0].nn[0].weight.detach().clone())
        return calibrate_batchnorm(encoder, graphs, batch_size, device)

    monkeypatch.setattr(prepare, "calibrate_batchnorm", spy)
    run_seed(config, toy_graphs, "cpu")

    assert len(seen_weights) == 2
    assert not torch.equal(seen_weights[0], seen_weights[1])


def test_run_seed_saves_label_fractions(tmp_path, caplog):
    """Для каждой доли меток выводятся и сохраняются точности всех вариантов."""
    config = Config(hidden_dim=8, batch_size=64, epochs=1, eval_epochs=(1,))
    graphs = many_graphs()

    plain_rows, _ = run_seed(config, graphs, "cpu")
    with caplog.at_level(logging.INFO, logger="graphcl"):
        rows, _ = run_seed(config, graphs, "cpu", results_dir=tmp_path)

    assert [row["accuracy"] for row in rows] == [row["accuracy"] for row in plain_rows]
    messages = [record.getMessage() for record in caplog.records if record.name == scoring.logger.name]
    for fraction in (0.1, 0.3):
        saved = load_results(labels_path(tmp_path, fraction))
        variants = sorted(row["variant"] for row in saved)

        assert variants == sorted(VARIANTS)
        percent = round(100 * fraction)
        for row in saved:
            variant = row["variant"]
            accuracy = 100 * row["accuracy"]
            result = f"{variant} при {percent}% меток, точность {accuracy:.2f}%"
            assert result in messages
            if variant != "majority":
                start = f"Оценка SVM для {variant} при {percent}% меток"
                assert messages[messages.index(start) + 1] == result


def test_finished_seed_stays_on_disk_after_failure(tmp_path, monkeypatch):
    """Обрыв на следующем seed не стирает уже посчитанный: на этом держится запуск из ноутбука."""
    config = Config(hidden_dim=8, batch_size=64, epochs=1, eval_epochs=(1,))
    graphs = many_graphs()
    original_run_seed = runner.run_seed

    def failing_run_seed(config, graphs, device=None, **options):
        """Первый seed считается как обычно, второй обрывается."""
        if config.seed == 1:
            raise RuntimeError("обрыв сессии")
        return original_run_seed(config, graphs, device, **options)

    monkeypatch.setattr(runner, "run_seed", failing_run_seed)
    with pytest.raises(RuntimeError, match="обрыв сессии"):
        run_experiment("original", config, ["TOY"], [0, 1], tmp_path, device="cpu", load=lambda name, root: graphs)

    folder = tmp_path / "original"
    paths = [folder / "results.csv", folder / "losses.csv", labels_path(folder, 0.1), labels_path(folder, 0.3)]
    for path in paths:
        assert {row["seed"] for row in load_results(path)} == {0}


def test_other_experiment_keeps_original_results(tmp_path):
    """Эксперимент с другой сетью пишет в свою папку и не трогает результаты original."""
    config = Config(hidden_dim=8, batch_size=64, epochs=1, eval_epochs=(1,))
    graphs = many_graphs()

    def load(dataset, data_root):
        """Отдаёт игрушечные графы вместо датасета."""
        return graphs

    run_experiment("original", config, ["TOY"], [0], tmp_path, device="cpu", load=load)
    original_results = tmp_path / "original" / "results.csv"
    before = original_results.read_text(encoding="utf-8")
    run_experiment("pooling", config, ["TOY"], [0], tmp_path, device="cpu", load=load)

    changed = load_results(tmp_path / "pooling" / "results.csv")
    assert original_results.read_text(encoding="utf-8") == before
    assert {row["variant"] for row in changed} == set(VARIANTS)
    for fraction in (0.1, 0.3):
        assert load_results(labels_path(tmp_path / "pooling", fraction))


def test_run_experiment_applies_network_and_config(tmp_path, monkeypatch):
    """В обучение попадают и строитель сети, и изменения конфига выбранного эксперимента."""
    seen = []
    original_prepare = prepare.prepare_run

    def spy(config, graphs, device=None, **options):
        """Запоминает число слоёв и размер вектора графа."""
        run = original_prepare(config, graphs, device, **options)
        seen.append((config.num_layers, run.model.encoder.output_dim))
        return run

    monkeypatch.setattr(prepare, "prepare_run", spy)
    config = Config(hidden_dim=8, batch_size=64, epochs=1, eval_epochs=(1,))
    graphs = many_graphs()

    def load(dataset, data_root):
        """Отдаёт игрушечные графы вместо датасета."""
        return graphs

    for name in ("layers5", "pooling"):
        run_experiment(name, config, ["TOY"], [0], tmp_path, device="cpu", load=load)

    assert seen == [(5, 40), (3, 72)]


def test_graph_norm_has_no_batchnorm_statistics_to_recalibrate(toy_graphs):
    """У GraphNorm пересчёт BatchNorm ничего не меняет, поэтому пары вариантов совпадают."""
    config = Config(hidden_dim=8, batch_size=16, epochs=1, eval_epochs=(1,))
    build_model = EXPERIMENTS["graphnorm"].build_model

    prepared = prepare.prepare_seed_embeddings(config, toy_graphs, "cpu", build_model=build_model)
    features = {name: vectors for name, (vectors, _) in prepared.features.items()}

    assert (features["batchnorm_only"] == features["untrained"]).all()
    assert (features["graphcl_recalibrated"] == features["graphcl"]).all()
