import torch
from conftest import make_path_graph

from dulina.pipeline import experiment
from dulina.controls.batchnorm import calibrate_batchnorm
from dulina.config import VARIANTS
from dulina.pipeline.experiment import run_seed
from dulina.pipeline.labels import labels_path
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


def test_run_seed_controls_do_not_change_training(toy_graphs):
    """Расчёт контролей не влияет на обучение: graphcl совпадает с обычным запуском."""
    config = Config(hidden_dim=8, batch_size=16, epochs=2, eval_epochs=(0, 2))

    rows, losses = run_seed(config, toy_graphs, "cpu")
    plain_rows, plain_losses = run_variant(config, toy_graphs, "graphcl", device="cpu")
    graphcl = [row["accuracy"] for row in rows if row["variant"] == "graphcl"]
    plain = [row["accuracy"] for row in plain_rows if row["epoch"] == 2]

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

    monkeypatch.setattr(experiment, "calibrate_batchnorm", spy)
    run_seed(config, toy_graphs, "cpu")

    assert len(seen_weights) == 2
    assert not torch.equal(seen_weights[0], seen_weights[1])


def test_run_seed_saves_label_fractions(tmp_path):
    """Для каждой доли меток сохраняются все варианты, основные строки не меняются."""
    config = Config(hidden_dim=8, batch_size=64, epochs=1, eval_epochs=(1,))
    graphs = many_graphs()

    plain_rows, _ = run_seed(config, graphs, "cpu")
    rows, _ = run_seed(config, graphs, "cpu", results_dir=tmp_path)

    assert [row["accuracy"] for row in rows] == [row["accuracy"] for row in plain_rows]
    for fraction in (0.1, 0.3):
        saved = load_results(labels_path(tmp_path, fraction))
        variants = sorted(row["variant"] for row in saved)

        assert variants == sorted(VARIANTS)
