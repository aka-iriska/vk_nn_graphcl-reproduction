import logging
from functools import partial

from dulina.config import LABEL_FRACTIONS
from dulina.controls.baselines import majority_accuracy
from dulina.experiments.labels import accuracy_by_fraction
from dulina.experiments.prepare import SeedEmbeddings
from dulina.results_layout import variant_epoch
from utils.pipeline.evaluate import svm_accuracy
from utils.pipeline.train import History
from utils.runs.experiment import Rows, history_rows
from utils.runs.results import environment_info, make_row


logger = logging.getLogger(f"graphcl.{__name__}")


def variant_rows(prepared: SeedEmbeddings, accuracies: dict[str, float]) -> list[dict]:
    """Строки результатов по вариантам; эпоха определяется вариантом."""
    config = prepared.config
    info = environment_info(prepared.device)

    rows = []
    for variant, accuracy in accuracies.items():
        epoch = variant_epoch(variant, config.epochs)
        row = make_row(config, variant, epoch, accuracy=accuracy, **info)
        rows.append(row)

    return rows


def evaluate_label_fractions(prepared: SeedEmbeddings) -> dict[float, list[dict]]:
    """Считает точность при сокращённой разметке по готовым векторам."""
    config = prepared.config
    labels = prepared.labels
    results = {}

    for fraction in LABEL_FRACTIONS:
        percent = 100 * fraction
        logger.info(f"Оценка {config.dataset}, seed={config.seed}, при {percent:.0f}% меток")

        majority_score = majority_accuracy(labels, config.seed, fraction)
        accuracies = {"majority": majority_score}
        majority_percent = 100 * majority_score
        logger.info(f"majority при {percent:.0f}% меток, точность {majority_percent:.2f}%")

        for variant, (vectors, vector_labels) in prepared.features.items():
            logger.info(f"Оценка SVM для {variant} при {percent:.0f}% меток")
            accuracy = accuracy_by_fraction(vectors, vector_labels, config.seed, fraction)
            accuracies[variant] = accuracy
            accuracy_percent = 100 * accuracy
            logger.info(f"{variant} при {percent:.0f}% меток, точность {accuracy_percent:.2f}%")

        results[fraction] = variant_rows(prepared, accuracies)

    return results


def evaluate_checkpoints(prepared: SeedEmbeddings) -> dict[int, float]:
    """Оценивает векторы сохранённых эпох при полной разметке."""
    config = prepared.config
    accuracies = {}
    for epoch, (vectors, vector_labels) in prepared.checkpoints.items():
        logger.info(f"Оценка SVM для {config.dataset}, seed={config.seed}, эпоха {epoch} при 100% меток")
        accuracies[epoch] = svm_accuracy(vectors, vector_labels, config.seed)

    return accuracies


def control_accuracies(prepared: SeedEmbeddings, untrained_accuracy: float) -> dict[str, float]:
    """Возвращает точность всех вариантов, кроме graphcl, при 100% меток.

    :param prepared: Векторы одного seed.
    :param untrained_accuracy: Уже посчитанная точность необученной сети, то есть эпохи 0.
    :return: Точность по названию варианта.
    """
    config = prepared.config
    features = prepared.features
    score = partial(svm_accuracy, seed=config.seed)
    logger.info(f"Оценка контрольных вариантов для {config.dataset}, seed={config.seed}, при 100% меток")

    controls = {
        "majority": majority_accuracy(prepared.labels, config.seed, 1.0),
        "graph_stats": score(*features["graph_stats"]),
        "untrained": untrained_accuracy,
        "batchnorm_only": score(*features["batchnorm_only"]),
        "graphcl_recalibrated": score(*features["graphcl_recalibrated"]),
    }
    return controls


def evaluate_full_labels(prepared: SeedEmbeddings) -> Rows:
    """Оценивает все варианты одного seed при 100% меток.

    :param prepared: Векторы одного seed.
    :return: Два списка строк: точности (контроли и graphcl после каждой эпохи оценки) и лосс по эпохам.
    """
    config = prepared.config
    checkpoint_accuracies = evaluate_checkpoints(prepared)
    controls = control_accuracies(prepared, checkpoint_accuracies[0])
    control_rows = variant_rows(prepared, controls)

    # эпоха 0 уже вошла в контроли как untrained
    trained = {epoch: score for epoch, score in checkpoint_accuracies.items() if epoch > 0}
    history = History(losses=prepared.losses, accuracies=trained)
    graphcl_rows, loss_rows = history_rows(config, prepared.device, history, "graphcl")

    accuracy_rows = [*control_rows, *graphcl_rows]
    return accuracy_rows, loss_rows
