import sys
from pathlib import Path

# проект не устанавливается как пакет, поэтому папка src добавляется в путь поиска вручную
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

import argparse
from dataclasses import replace

from dulina.analysis.comparison import accuracy_table, difference_table, load_complete_rows, skipped_note
from dulina.config import BASE, DATASETS, RESULTS_DIR, SEEDS
from dulina.pipeline.experiment import run_experiment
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

    run_experiment(
        config,
        arguments.datasets,
        arguments.seeds,
        arguments.results,
        data_root=arguments.data,
        device=arguments.device,
    )

    complete = load_complete_rows(arguments.results, arguments.epochs)
    print("\nТочность, %:")
    print(accuracy_table(complete))

    print("\nРазницы внутри одного seed:")
    print(difference_table(complete))
    print(skipped_note(complete))


if __name__ == "__main__":
    main()
