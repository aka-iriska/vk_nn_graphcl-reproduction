import logging
from functools import partial

import torch
from conftest import make_path_graph

from utils.config import Config
from utils.method.augmentations import subgraph
from utils.method.losses import original_loss
from utils.method.model import GraphCL
from utils.pipeline.train import prepare_run, train

SMALL = Config(hidden_dim=8, batch_size=16, epochs=2, eval_epochs=(0, 2))


def final_weights(graphs, config) -> dict:
    """Веса сети после обучения."""
    run = prepare_run(config, graphs, "cpu")
    train(run)

    weights = run.model.state_dict()
    return weights


def assert_same_weights(first: dict, second: dict) -> None:
    """Проверяет совпадение двух наборов весов."""
    for name, value in first.items():
        assert torch.equal(value, second[name]), name


def test_train_returns_history(toy_graphs):
    """Сохраняются лосс по эпохам и точность на выбранных эпохах."""
    run = prepare_run(SMALL, toy_graphs, "cpu")

    history = train(run)
    accuracies = history.accuracies.values()

    assert len(history.losses) == 2
    assert sorted(history.accuracies) == [0, 2]
    assert all(0.0 <= value <= 1.0 for value in accuracies)


def test_train_logs_epoch_progress(toy_graphs, caplog):
    """Обучение сообщает номер эпохи и лосс."""
    config = Config(hidden_dim=8, batch_size=16, epochs=1, eval_epochs=())
    run = prepare_run(config, toy_graphs, "cpu")

    with caplog.at_level(logging.INFO, logger="graphcl"):
        train(run)

    assert any("Эпоха 1/1" in message and "лосс" in message for message in caplog.messages)


def test_prepare_run_keeps_source_graphs(toy_graphs):
    """Подготовка запуска не меняет графы датасета."""
    old_edges = [graph.edge_index.clone() for graph in toy_graphs]

    prepare_run(SMALL, toy_graphs, "cpu")

    for graph, edges in zip(toy_graphs, old_edges):
        assert torch.equal(graph.edge_index, edges)


def test_prepare_run_uses_passed_model_builder(toy_graphs):
    """Сеть строит переданная функция с размерами из данных и конфига."""
    calls = []

    def build_model(num_features, hidden_dim, num_layers):
        """Запоминает размеры и строит сеть поменьше."""
        calls.append((num_features, hidden_dim, num_layers))
        return GraphCL(num_features, hidden_dim=4, num_layers=1)

    run = prepare_run(SMALL, toy_graphs, "cpu", build_model=build_model)

    assert calls == [(3, SMALL.hidden_dim, SMALL.num_layers)]
    assert run.model.encoder.output_dim == 4


def test_evaluation_does_not_change_training(toy_graphs):
    """Оценка во время обучения не влияет на веса."""
    silent = Config(hidden_dim=8, batch_size=16, epochs=2, eval_epochs=())
    noisy = Config(hidden_dim=8, batch_size=16, epochs=2, eval_epochs=(0, 1, 2))

    silent_weights = final_weights(toy_graphs, silent)
    noisy_weights = final_weights(toy_graphs, noisy)

    assert_same_weights(silent_weights, noisy_weights)


def test_train_takes_temperature_from_config(toy_graphs):
    """Температура из конфига передаётся в функцию расчёта лосса."""
    config = Config(hidden_dim=8, batch_size=16, epochs=1, eval_epochs=(), temperature=0.5)
    received = []

    def record_loss(z1, z2, temperature):
        """Запоминает температуру и рассчитывает лосс."""
        received.append(temperature)
        return original_loss(z1, z2, temperature)

    run = prepare_run(config, toy_graphs, "cpu")
    train(run, loss_fn=record_loss)

    assert received
    assert set(received) == {0.5}


def test_train_is_reproducible(toy_graphs):
    """Один seed даёт одинаковые веса."""
    first = final_weights(toy_graphs, SMALL)
    second = final_weights(toy_graphs, SMALL)

    assert_same_weights(first, second)


def test_train_survives_vanishing_views():
    """Графы, которые после подграфа исчезают целиком, не ломают обучение."""
    graphs = [make_path_graph(3, label=index % 2) for index in range(40)]
    config = Config(hidden_dim=8, batch_size=8, epochs=3, eval_epochs=())
    pool = [partial(subgraph, ratio=0.2)]
    run = prepare_run(config, graphs, "cpu")

    history = train(run, pool=pool)
    losses = torch.tensor(history.losses)

    assert torch.isfinite(losses).all()
