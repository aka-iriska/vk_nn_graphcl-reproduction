"""CLI по образцу davidoskiy/run.py."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import argparse
from dataclasses import replace

from fedin.config import BASE, CORE, DATASETS, SEEDS, RESULTS_DIR
from fedin.experiments.catalog import EXPERIMENTS
from fedin.experiments.runner import run_experiment
from utils.runs.logging_config import configure_logging


def main():
    parser = argparse.ArgumentParser(
        description="Fedin: GraphCL C/D"
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[*EXPERIMENTS, "d0"],
        default=list(CORE),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(SEEDS),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=BASE.epochs,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BASE.batch_size,
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=SRC.parent / "data",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_DIR,
    )
    parser.add_argument("--device", default=None)

    evaluation = parser.add_mutually_exclusive_group()

    evaluation.add_argument(
        "--skip-svm",
        action="store_true",
        help="Smoke test без оценки SVM",
    )
    evaluation.add_argument(
        "--final-only",
        action="store_true",
        help="SVM только после последней эпохи",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Пропускать завершённые seed",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 2:
        parser.error("epochs >= 1, batch-size >= 2")

    configure_logging()

    cfg = replace(
        BASE,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_epochs=tuple(
            sorted({0, args.epochs // 2, args.epochs})
        ),
    )

    names = dict.fromkeys(
        "c0" if name == "d0" else name
        for name in args.experiments
    )

    for name in names:
        run_experiment(
            name,
            cfg,
            args.datasets,
            args.seeds,
            args.results,
            args.data,
            args.device,
            evaluate=not args.skip_svm,
            final_only=args.final_only,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()