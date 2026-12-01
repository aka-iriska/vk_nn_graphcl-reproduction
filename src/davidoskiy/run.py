import sys
from pathlib import Path

# проект не устанавливается как пакет, поэтому папка src добавляется в путь поиска вручную
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

import argparse
from dataclasses import replace

from davidoskiy.analysis.comparison import (
    accuracy_table,
    difference_table,
    load_runs,
    missing_note,
    untrained_note,
)
from davidoskiy.config import BASE, DATASETS, RESULTS_DIR, SEEDS, VARIANTS
from davidoskiy.experiments.catalog import EXPERIMENTS
from davidoskiy.experiments.runner import run_experiment
from utils.config import PAPER_RESULTS
from utils.runs.logging_config import configure_logging


def parse_arguments() -> argparse.Namespace:
    """Параметры командной строки."""
    default_data = SRC_DIR.parent / "data"
    description = "Эксперимент B: что меняют расхождения аугментаций кода со статьёй"
    epilog = "\n".join(
        [
            "Варианты:",
            "  base  код авторов: random2, удаление 10% вершин, подграф без роста, один вид исходный",
            "  b1    подграф пополняет список кандидатов соседями новой вершины",
            "  b2    удаляется 20% вершин, как в статье",
            "  b3    оба вида аугментированы независимо; сравнение с b1",
            "  b4    к двум аугментациям кода добавляется удаление рёбер",
            "  b5    третья аугментация удаляет рёбра и добавляет 10% случайных; сравнение с b4",
            "  b6    подграф берёт 80% вершин; сравнение с b1",
            "",
            "Сначала имеет смысл посчитать base, b1 и b2.",
            "Пример: python src/davidoskiy/run.py --experiments base b1 b2 --datasets PROTEINS",
        ]
    )

    parser = argparse.ArgumentParser(
        description=description,
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=BASE.epochs)
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS), default=list(VARIANTS))

    arguments = parser.parse_args()
    return arguments


def print_report(results_dir: Path, final_epoch: int) -> None:
    """Печатает точность, парные разницы и сверку эпохи 0 по уже записанным результатам."""
    loaded = load_runs(results_dir)

    print("\nТочность, %:")
    print(accuracy_table(loaded, final_epoch))

    print("\nРазницы внутри одного seed, процентные пункты:")
    print(difference_table(loaded, final_epoch))
    print()
    print(untrained_note(loaded))
    print(missing_note(loaded))

    paper = ", ".join(f"{name} {mean:.2f} ± {std:.2f}" for name, (mean, std) in PAPER_RESULTS.items())
    print(f"Таблица 4 статьи, обучение без меток: {paper}.")


def main() -> None:
    """Запускает выбранные варианты и печатает сводку по всему, что уже лежит в папке результатов."""
    arguments = parse_arguments()
    configure_logging()

    # эпоха 0 — сеть до обучения, середина и конец — как у авторов, которые смотрят лосс каждые 10 эпох
    eval_epochs = tuple(dict.fromkeys((0, arguments.epochs // 2, arguments.epochs)))
    config = replace(BASE, epochs=arguments.epochs, eval_epochs=eval_epochs)

    for name in arguments.experiments:
        run_experiment(
            name,
            config,
            arguments.datasets,
            arguments.seeds,
            arguments.results,
            data_root=arguments.data,
            device=arguments.device,
        )

    print_report(arguments.results, arguments.epochs)


if __name__ == "__main__":
    main()
