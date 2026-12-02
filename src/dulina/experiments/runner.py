import logging
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from pathlib import Path

from torch_geometric.data import Data

from dulina.experiments.catalog import EXPERIMENTS
from dulina.experiments.prepare import prepare_seed_embeddings
from dulina.experiments.scoring import evaluate_full_labels, evaluate_label_fractions
from dulina.results_layout import experiment_dir, labels_path
from utils.config import Config
from utils.method.model import GraphCL
from utils.pipeline.data import load_dataset
from utils.pipeline.train import ModelBuilder
from utils.runs.experiment import Rows, run_grid
from utils.runs.results import save_results


logger = logging.getLogger(f"graphcl.{__name__}")


def save_label_fractions(results_dir: Path, results: dict[float, list[dict]]) -> None:
    """Записывает готовые строки точности в файлы labels_*.csv."""
    for fraction, rows in results.items():
        path = labels_path(results_dir, fraction)
        save_results(path, rows)


def run_seed(
    config: Config,
    graphs: list[Data],
    device: str | None = None,
    results_dir: str | Path | None = None,
    *,
    build_model: ModelBuilder = GraphCL,
) -> Rows:
    """Считает один seed: возвращает строки при 100% меток, а при заданной папке сам пишет только labels_*.csv."""
    prepared = prepare_seed_embeddings(config, graphs, device, build_model=build_model)
    rows = evaluate_full_labels(prepared)

    if results_dir is not None:
        fraction_results = evaluate_label_fractions(prepared)
        save_label_fractions(Path(results_dir), fraction_results)

    return rows


def run_experiment(
    name: str,
    config: Config,
    datasets: Iterable[str],
    seeds: Iterable[int],
    results_dir: str | Path,
    data_root: str | Path = "data",
    device: str | None = None,
    load: Callable[..., list[Data]] = load_dataset,
) -> list[dict]:
    """Запускает эксперимент из каталога по датасетам и seed; результаты пишутся на диск после каждого seed.

    :param name: Ключ из EXPERIMENTS.
    :param config: Параметры авторов; изменения эксперимента накладываются поверх.
    :param datasets: Названия датасетов.
    :param seeds: Значения seed.
    :param results_dir: Общая папка результатов; каждый эксперимент пишет в свою папку внутри неё.
    :param data_root: Папка с данными.
    :param device: Устройство; по умолчанию выбирается автоматически.
    :param load: Функция загрузки датасета.
    :return: Все строки results.csv этого эксперимента.
    """
    experiment = EXPERIMENTS[name]
    changed_config = replace(config, **experiment.config_changes)
    folder = experiment_dir(results_dir, name)
    logger.info(f"Эксперимент {name}: {experiment.title}")

    run_one = partial(run_seed, results_dir=folder, build_model=experiment.build_model)
    rows = run_grid(run_one, changed_config, datasets, seeds, folder, data_root=data_root, device=device, load=load)
    return rows
