import sys
from pathlib import Path

# проект не устанавливается как пакет, поэтому папка src добавляется в путь поиска вручную
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

import argparse
from dataclasses import replace

from dulina.analysis.comparison import accuracy_table, difference_table, load_experiment_results
from dulina.analysis.experiment_comparison import experiment_table, load_experiments, missing_note
from dulina.config import BASE, DATASETS, ORIGINAL, RESULTS_DIR, SEEDS
from dulina.experiments.catalog import EXPERIMENTS
from dulina.experiments.runner import run_experiment
from dulina.results_layout import experiment_dir
from utils.runs.logging_config import configure_logging


def parse_arguments() -> argparse.Namespace:
    """Параметры командной строки."""
    default_data = SRC_DIR.parent / "data"

    parser = argparse.ArgumentParser(description="Эксперимент A: что даёт обучение без меток")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=BASE.epochs)
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=[ORIGINAL])

    arguments = parser.parse_args()
    return arguments


def main() -> None:
    """Запускает эксперимент и печатает сводную таблицу."""
    arguments = parse_arguments()
    configure_logging()

    # как у авторов, оценка идёт в середине и в конце обучения
    middle_epoch = arguments.epochs // 2
    eval_epochs = (0, middle_epoch, arguments.epochs)
    config = replace(BASE, epochs=arguments.epochs, eval_epochs=eval_epochs)
    results_dir = arguments.results

    for name in arguments.experiments:
        run_experiment(
            name,
            config,
            arguments.datasets,
            arguments.seeds,
            results_dir,
            data_root=arguments.data,
            device=arguments.device,
        )
        print_summary(results_dir, name, arguments.epochs)

    # сводная таблица нужна, только если есть что сравнивать с original
    loaded = load_experiments(results_dir, arguments.epochs)
    if any(name != ORIGINAL for name in loaded):
        print("\nСравнение экспериментов:")
        print(experiment_table(loaded))
        print(missing_note(loaded))


def print_summary(results_dir: Path, name: str, epochs: int) -> None:
    """Печатает таблицы одного эксперимента."""
    experiment = EXPERIMENTS[name]
    folder = experiment_dir(results_dir, name)
    results = load_experiment_results(folder, epochs)

    print(f"\n{experiment.title}. Точность, %:")
    print(accuracy_table(results))

    print("\nРазницы внутри одного seed:")
    print(difference_table(results))


if __name__ == "__main__":
    main()
