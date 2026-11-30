import logging
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from torch_geometric.data import Data

from dulina.controls.baselines import graph_stats, majority_accuracy
from dulina.controls.batchnorm import calibrate_batchnorm
from dulina.analysis.comparison import variant_epoch
from dulina.config import LABEL_FRACTIONS
from dulina.pipeline.labels import accuracy_by_fraction, labels_path
from utils.config import Config
from utils.pipeline.data import load_dataset
from utils.pipeline.evaluate import embed, svm_accuracy
from utils.runs.experiment import Rows, history_rows, run_grid
from utils.runs.results import environment_info, make_row, save_results
from utils.pipeline.train import Run, prepare_run, train

# признаки графов и их метки
Embeddings = tuple[np.ndarray, np.ndarray]


logger = logging.getLogger(f"graphcl.{__name__}")


def recalibrated_embeddings(run: Run) -> Embeddings:
    """Векторы сети с текущими весами и заново настроенными по исходным графам статистиками BatchNorm."""
    config = run.config

    # берутся перемешанные графы: в исходном порядке TUDataset они сгруппированы по классам
    calibrated = calibrate_batchnorm(run.model.encoder, run.train_graphs, config.batch_size, run.device)

    embeddings = embed(calibrated, run.eval_graphs, config.batch_size, run.device)
    return embeddings


def variant_rows(run: Run, accuracies: dict[str, float]) -> list[dict]:
    """Строки результатов по вариантам; эпоха определяется вариантом."""
    config = run.config
    info = environment_info(run.device)

    rows = []
    for variant, accuracy in accuracies.items():
        epoch = variant_epoch(variant, config.epochs)
        row = make_row(config, variant, epoch, accuracy=accuracy, **info)
        rows.append(row)

    return rows


def save_label_fractions(run: Run, features: dict[str, Embeddings], labels: np.ndarray, results_dir: Path) -> None:
    """Считает и сохраняет точность всех вариантов при каждой доле меток.

    :param run: Запуск, из которого взяты векторы.
    :param features: Признаки графов по названию варианта.
    :param labels: Метки графов.
    :param results_dir: Куда писать файлы labels_*.csv.
    """
    config = run.config

    for fraction in LABEL_FRACTIONS:
        percent = 100 * fraction
        logger.info("Оценка вариантов при %.0f%% меток", percent)
        accuracies = {"majority": majority_accuracy(labels, config.seed, fraction)}
        for variant, (vectors, vector_labels) in features.items():
            logger.info("Оценка SVM для %s при %.0f%% меток", variant, percent)
            accuracies[variant] = accuracy_by_fraction(vectors, vector_labels, config.seed, fraction)

        rows = variant_rows(run, accuracies)
        path = labels_path(results_dir, fraction)
        save_results(path, rows)


def run_seed(
    config: Config,
    graphs: list[Data],
    device: str | None = None,
    results_dir: str | Path | None = None,
) -> Rows:
    """Эксперимент A для одного seed: простые планки, контроли и GraphCL из одной инициализации.

    :param config: Параметры запуска.
    :param graphs: Графы датасета.
    :param device: Устройство; по умолчанию выбирается автоматически.
    :param results_dir: Если задан, туда же пишутся результаты при малом числе меток.
    :return: Строки точностей и потерь.
    """
    # сравнениям нужны необученная сеть и результат после последней эпохи
    eval_epochs = tuple(sorted({0, *config.eval_epochs, config.epochs}))
    config = replace(config, eval_epochs=eval_epochs)

    run = prepare_run(config, graphs, device)

    # эти признаки считаются до обучения, пока веса ещё случайные
    logger.info("Подготовка контрольных признаков и пересчёт BatchNorm до обучения")
    untrained = embed(run.model.encoder, run.eval_graphs, config.batch_size, run.device)
    batchnorm_only = recalibrated_embeddings(run)
    stats = graph_stats(run.eval_graphs)

    history = train(run)

    # та же перенастройка BatchNorm, что и у необученной сети, поэтому от контроля отличаются только веса
    logger.info("Пересчёт BatchNorm для обученной сети")
    trained = embed(run.model.encoder, run.eval_graphs, config.batch_size, run.device)
    graphcl_recalibrated = recalibrated_embeddings(run)

    labels = stats[1]
    untrained_accuracy = history.accuracies.pop(0)
    logger.info("Оценка контрольных вариантов при 100% меток")
    controls = {
        "majority": majority_accuracy(labels, config.seed, 1.0),
        "graph_stats": svm_accuracy(*stats, config.seed),
        "untrained": untrained_accuracy,
        "batchnorm_only": svm_accuracy(*batchnorm_only, config.seed),
        "graphcl_recalibrated": svm_accuracy(*graphcl_recalibrated, config.seed),
    }

    control_rows = variant_rows(run, controls)
    graphcl_rows, loss_rows = history_rows(run, history, "graphcl")

    if results_dir is not None:
        features = {
            "graph_stats": stats,
            "untrained": untrained,
            "batchnorm_only": batchnorm_only,
            "graphcl_recalibrated": graphcl_recalibrated,
            "graphcl": trained,
        }
        save_label_fractions(run, features, labels, Path(results_dir))

    accuracy_rows = [*control_rows, *graphcl_rows]
    return accuracy_rows, loss_rows


def run_experiment(
    config: Config,
    datasets: Iterable[str],
    seeds: Iterable[int],
    results_dir: str | Path,
    data_root: str | Path = "data",
    device: str | None = None,
    load: Callable[..., list[Data]] = load_dataset,
) -> list[dict]:
    """Весь эксперимент A по датасетам и seed, включая малое число меток."""
    run_one = partial(run_seed, results_dir=results_dir)

    rows = run_grid(run_one, config, datasets, seeds, results_dir, data_root=data_root, device=device, load=load)
    return rows
