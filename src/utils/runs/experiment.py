import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path

from torch_geometric.data import Data

from utils.config import Config
from utils.pipeline.data import load_dataset
from utils.runs.results import environment_info, load_results, make_row, save_results
from utils.pipeline.train import History, prepare_run, train

# первый список содержит строки с точностью, второй содержит строки с лоссом
Rows = tuple[list[dict], list[dict]]


logger = logging.getLogger(f"graphcl.{__name__}")


def history_rows(config: Config, device: str, history: History, variant: str) -> Rows:
    """Формирует строки с точностью и лоссом из истории обучения."""
    info = environment_info(device)

    accuracy_rows = []
    for epoch, accuracy in sorted(history.accuracies.items()):
        row = make_row(config, variant, epoch, accuracy=accuracy, **info)
        accuracy_rows.append(row)

    loss_rows = []
    for epoch, loss in enumerate(history.losses, start=1):
        row = make_row(config, variant, epoch, loss=loss)
        loss_rows.append(row)

    return accuracy_rows, loss_rows


def run_variant(config: Config, graphs: list[Data], variant: str, device: str | None = None, **options) -> Rows:
    """Обучает один вариант; options это pool, make_views и loss_fn из train."""
    run = prepare_run(config, graphs, device)
    history = train(run, **options)

    rows = history_rows(config, run.device, history, variant)
    return rows


def log_accuracy(rows: list[dict]) -> None:
    """Сообщает точности только что законченного запуска."""
    for row in rows:
        percent = 100 * row["accuracy"]
        logger.info(
            "%s seed=%d %s, эпоха %d, точность %.2f%%",
            row["dataset"],
            row["seed"],
            row["variant"],
            row["epoch"],
            percent,
        )


def run_grid(
    run_one: Callable[..., Rows],
    base: Config,
    datasets: Iterable[str],
    seeds: Iterable[int],
    results_dir: str | Path,
    data_root: str | Path = "data",
    device: str | None = None,
    load: Callable[..., list[Data]] = load_dataset,
) -> list[dict]:
    """Перебирает датасеты и seed, сохраняя результаты после каждого запуска.

    :param run_one: Функция (config, graphs, device=...) со строками точности и лосса.
    :param base: Конфиг, в котором меняются dataset и seed.
    :param datasets: Названия датасетов.
    :param seeds: Значения seed.
    :param results_dir: Куда писать results.csv и losses.csv.
    :param data_root: Папка с данными.
    :param device: Устройство; по умолчанию выбирается автоматически.
    :param load: Функция загрузки датасета.
    :return: Все строки из results.csv.
    """
    results_dir = Path(results_dir)
    results_path = results_dir / "results.csv"
    losses_path = results_dir / "losses.csv"
    seeds = list(seeds)

    for dataset in datasets:
        graphs = load(dataset, data_root)

        for seed in seeds:
            config = replace(base, dataset=dataset, seed=seed)
            started = time.perf_counter()
            logger.info("Запуск %s, seed=%d", dataset, seed)
            accuracy_rows, loss_rows = run_one(config, graphs, device=device)

            save_results(results_path, accuracy_rows)
            save_results(losses_path, loss_rows)
            log_accuracy(accuracy_rows)

            # время одного запуска помогает понять, сколько займут остальные
            elapsed = time.perf_counter() - started
            logger.info("%s seed=%d завершён за %.0f с, результаты в %s", dataset, seed, elapsed, results_dir)

    all_rows = load_results(results_path)
    return all_rows
