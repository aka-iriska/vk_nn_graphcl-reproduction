import logging
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import cast

from torch_geometric.data import Data

from davidoskiy.config import VARIANTS
from davidoskiy.experiments.base import Experiment
from davidoskiy.experiments.catalog import EXPERIMENTS
from davidoskiy.results_layout import experiment_dir
from utils.config import Config
from utils.method.augmentations import Augmentation
from utils.pipeline.data import load_dataset
from utils.pipeline.train import prepare_run, train
from utils.runs.experiment import Rows, history_rows, run_grid


logger = logging.getLogger(f"graphcl.{__name__}")


def known_variants() -> str:
    """Названия вариантов через запятую."""
    return ", ".join(VARIANTS)


def run_seed(
    config: Config,
    graphs: list[Data],
    device: str | None = None,
    *,
    name: str,
) -> Rows:
    """Обучает один вариант на одном seed.

    :param config: Параметры запуска; dataset и seed уже выставлены.
    :param graphs: Графы датасета.
    :param device: Устройство; по умолчанию выбирается автоматически.
    :param name: Ключ из EXPERIMENTS.
    :return: Строки точности и лосса.
    """
    if name not in EXPERIMENTS:
        raise ValueError(f"Неизвестный вариант: {name}. Варианты: {known_variants()}")

    experiment = EXPERIMENTS[name]
    settings = replace(config, **experiment.config_changes)
    pool = None if experiment.make_pool is None else experiment.make_pool(settings)

    prepared = prepare_run(settings, graphs, device)
    history = train(prepared, pool=pool, make_views=experiment.make_views)

    rows = history_rows(settings, prepared.device, history, name)
    return rows


def pool_label(experiment: Experiment, config: Config) -> str:
    """Кратко перечисляет аугментации варианта."""
    if experiment.make_pool is None:
        return config.pool

    pool = experiment.make_pool(config)
    names = [augmentation_name(item) for item in pool]
    return ", ".join(names)


def augmentation_name(augmentation: Augmentation) -> str:
    """Имя функции аугментации. У partial оно хранится в func."""
    wrapped = augmentation.func if isinstance(augmentation, partial) else augmentation
    return cast(str, getattr(wrapped, "__name__"))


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
    """Запускает один вариант по датасетам и seed. Результаты пишутся после каждого seed.

    :param name: Ключ из EXPERIMENTS.
    :param config: Общие параметры; изменения варианта накладываются поверх.
    :param datasets: Названия датасетов.
    :param seeds: Значения seed.
    :param results_dir: Общая папка результатов. У каждого варианта своя папка внутри.
    :param data_root: Папка с данными.
    :param device: Устройство; по умолчанию выбирается автоматически.
    :param load: Функция загрузки датасета.
    :return: Все строки results.csv этого варианта.
    """
    if name not in EXPERIMENTS:
        raise ValueError(f"Неизвестный вариант: {name}. Варианты: {known_variants()}")

    experiment = EXPERIMENTS[name]
    settings = replace(config, **experiment.config_changes)
    folder = experiment_dir(results_dir, name)
    label = pool_label(experiment, settings)
    logger.info(f"Вариант {name}: {experiment.title}; аугментации: {label}; виды: {experiment.make_views.__name__}")

    run_one = partial(run_seed, name=name)
    rows = run_grid(
        run_one,
        config,
        datasets,
        seeds,
        folder,
        data_root=data_root,
        device=device,
        load=load,
    )
    return rows
