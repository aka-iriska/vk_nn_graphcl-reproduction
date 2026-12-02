import logging
from dataclasses import dataclass, replace

import numpy as np
from torch_geometric.data import Data

from dulina.controls.baselines import graph_stats
from dulina.controls.batchnorm import calibrate_batchnorm
from utils.config import Config
from utils.method.model import GraphCL
from utils.pipeline.evaluate import embed
from utils.pipeline.train import ModelBuilder, Run, prepare_run, train

# векторы графов (или простые признаки) и метки в том же порядке
Embeddings = tuple[np.ndarray, np.ndarray]


logger = logging.getLogger(f"graphcl.{__name__}")


@dataclass(frozen=True)
class SeedEmbeddings:
    """Всё, что нужно для оценок SVM по одной паре датасета и seed.

    :param config: Параметры запуска.
    :param device: Устройство, на котором обучалась сеть.
    :param features: Что сравнивается: векторы и метки каждого варианта, кроме majority.
    :param checkpoints: Векторы и метки обучаемой сети по номеру эпохи; эпоха 0 это untrained, последняя это graphcl.
    :param labels: Метки графов в порядке строк всех векторов.
    :param losses: Лосс по эпохам.
    """

    config: Config
    device: str
    features: dict[str, Embeddings]
    checkpoints: dict[int, Embeddings]
    labels: np.ndarray
    losses: list[float]


def recalibrated_embeddings(run: Run) -> Embeddings:
    """Векторы сети с текущими весами и заново настроенными по исходным графам статистиками BatchNorm."""
    config = run.config

    # берутся перемешанные графы: в исходном порядке TUDataset они сгруппированы по классам
    calibrated = calibrate_batchnorm(run.model.encoder, run.train_graphs, config.batch_size, run.device)

    embeddings = embed(calibrated, run.eval_graphs, config.batch_size, run.device)
    return embeddings


def prepare_seed_embeddings(
    config: Config,
    graphs: list[Data],
    device: str | None = None,
    *,
    build_model: ModelBuilder = GraphCL,
) -> SeedEmbeddings:
    """Один раз обучает GIN и готовит векторы для последующих оценок SVM."""

    # для сравнения нужны векторы до обучения и после последней эпохи
    eval_epochs = tuple(sorted({0, *config.eval_epochs, config.epochs}))
    config = replace(config, eval_epochs=eval_epochs)
    run = prepare_run(config, graphs, device, build_model=build_model)

    logger.info("Подготовка контрольных признаков и пересчёт BatchNorm до обучения")
    batchnorm_only = recalibrated_embeddings(run)
    stats = graph_stats(run.eval_graphs)
    checkpoints = {}

    def cache_embeddings(current_run: Run, epoch: int) -> None:
        """Запоминает векторы выбранной эпохи в массивах NumPy."""
        encoder = current_run.model.encoder
        vectors = embed(encoder, current_run.eval_graphs, config.batch_size, current_run.device)
        checkpoints[epoch] = vectors
        logger.info(f"Векторы {config.dataset}, seed={config.seed}, эпоха {epoch} сохранены в памяти")

    history = train(run, on_evaluation=cache_embeddings)
    logger.info("Пересчёт BatchNorm для обученной сети")
    graphcl_recalibrated = recalibrated_embeddings(run)

    features = {
        "graph_stats": stats,
        "untrained": checkpoints[0],
        "batchnorm_only": batchnorm_only,
        "graphcl_recalibrated": graphcl_recalibrated,
        "graphcl": checkpoints[config.epochs],
    }
    _, labels = stats
    prepared = SeedEmbeddings(config, run.device, features, checkpoints, labels, history.losses)
    return prepared
