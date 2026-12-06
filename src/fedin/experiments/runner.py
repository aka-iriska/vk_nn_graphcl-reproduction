"""Локальный цикл обучения для экспериментов C/D."""

import json
import logging
import math

from dataclasses import asdict, replace
from functools import partial

import torch
from torch_geometric.loader import DataLoader

from fedin.experiments.catalog import EXPERIMENTS
from fedin.losses import (
    scheduled_temperature,
    weighted_info_nce,
)
from fedin.projection import build_model
from fedin.results_layout import experiment_dir, seed_dir
from fedin.weights import graph_descriptors, negative_weights

from utils.method.augmentations import build_pool
from utils.method.views import original_views
from utils.pipeline.data import load_dataset
from utils.pipeline.evaluate import embed, svm_accuracy
from utils.pipeline.train import History, ViewDataset, prepare_run
from utils.runs.experiment import history_rows, run_grid
from utils.runs.results import load_results


logger = logging.getLogger(f"graphcl.{__name__}")


def train_epoch(
    run,
    loader,
    optimizer,
    experiment,
    epoch,
    generator,
):
    cfg = run.config

    tau = (
        scheduled_temperature(epoch, cfg.epochs)
        if experiment.schedule
        else cfg.temperature
    )

    run.model.train()

    total = 0.0
    count = 0.0

    for first, second in loader:
        first = first.to(run.device)
        second = second.to(run.device)

        n = first.num_graphs

        if n < 2:
            raise ValueError(
                "Последний батч содержит один граф: "
                "выберите другой batch_size для всех вариантов"
            )

        h1 = run.model.encoder(
            first.x,
            first.edge_index,
            first.batch,
            n,
        )

        z1 = run.model.head(h1)

        z2 = run.model(
            second.x,
            second.edge_index,
            second.batch,
            second.num_graphs,
        )

        weights = None

        if experiment.weight_mode and (
            experiment.weight_mode
            not in {"embedding", "combined"}
            or epoch > 3
        ):
            desc = (
                graph_descriptors(first)
                if experiment.weight_mode != "embedding"
                else None
            )

            weights = negative_weights(
                h1,
                desc,
                mode=experiment.weight_mode,
                generator=generator,
            )

            loss = weighted_info_nce(
                z1,
                z2,
                tau,
                weights,
            )

        else:
            loss = experiment.loss(z1, z2, tau)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Неконечный loss, {cfg.dataset}, "
                f"seed={cfg.seed}, epoch={epoch}"
            )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += float(loss.detach()) * n
        count += n

    if not count:
        raise ValueError("Пустой датасет")

    return total / count


def run_metadata(
    config,
    name,
    evaluate=True,
    final_only=False,
):
    """Формируем метаданные эксперимента."""

    experiment = EXPERIMENTS[name]

    cfg = replace(
        config,
        temperature=experiment.temperature,
    )

    meta = dict(
        config=asdict(cfg),
        variant=name,
        head=experiment.head,
        loss=(
            "weighted_info_nce"
            if experiment.weight_mode
            else experiment.loss.__name__
        ),
        weight_mode=experiment.weight_mode,
        weight_alpha=0.8,
        weight_beta=0.5,
        embedding_warmup=3,
        schedule=experiment.schedule,
        schedule_high=0.5,
        schedule_low=0.1,
        vicreg_coefficients=[25.0, 25.0, 1.0],
        evaluate=evaluate,
    )

    if final_only and evaluate:
        meta["svm_epochs"] = [cfg.epochs]

    return cfg, json.loads(json.dumps(meta))


def training_metadata(meta):
    """
    Частота SVM не является гиперпараметром
    обучения encoder.
    """

    return {
        key: value
        for key, value in meta.items()
        if key != "svm_epochs"
    }


def check_manifest(manifest, meta):
    """Проверяем совместимость конфигураций."""

    if not manifest.exists():
        return False

    existing = json.loads(
        manifest.read_text(encoding="utf-8")
    )

    if training_metadata(existing) != training_metadata(meta):
        raise ValueError(
            "Настройки отличаются от предыдущего запуска: "
            f"{manifest.parent}; выберите другой --results"
        )

    return True


def completed_seed(
    config,
    name,
    results_dir,
    accuracy_rows,
    loss_rows,
    *,
    evaluate=True,
    final_only=False,
):
    """
    Проверяем, завершён ли конкретный seed.

    Необходимы:
    - совместимый config.json;
    - сохранённые веса;
    - loss всех эпох;
    - необходимые значения accuracy.
    """

    cfg, meta = run_metadata(
        config,
        name,
        evaluate,
        final_only,
    )

    folder = seed_dir(
        results_dir,
        name,
        cfg.dataset,
        cfg.seed,
    )

    if not check_manifest(folder / "config.json", meta):
        return False

    model = folder / "model.pt"

    if not model.is_file() or model.stat().st_size == 0:
        return False

    def epochs_with_value(rows, key):
        return {
            row["epoch"]
            for row in rows
            if (
                row["dataset"],
                row["variant"],
                row["seed"],
            ) == (
                cfg.dataset,
                name,
                cfg.seed,
            )
            and math.isfinite(row[key])
        }

    required_loss_epochs = set(
        range(1, cfg.epochs + 1)
    )

    if not required_loss_epochs.issubset(
        epochs_with_value(loss_rows, "loss")
    ):
        return False

    required_accuracy_epochs = (
        set(meta.get("svm_epochs", cfg.eval_epochs))
        if evaluate
        else set()
    )

    return required_accuracy_epochs.issubset(
        epochs_with_value(accuracy_rows, "accuracy")
    )


def run_seed(
    config,
    graphs,
    device=None,
    *,
    name,
    results_dir,
    evaluate=True,
    final_only=False,
):
    experiment = EXPERIMENTS[name]

    cfg, meta = run_metadata(
        config,
        name,
        evaluate,
        final_only,
    )

    folder = seed_dir(
        results_dir,
        name,
        cfg.dataset,
        cfg.seed,
    )

    folder.mkdir(parents=True, exist_ok=True)

    manifest = folder / "config.json"

    check_manifest(manifest, meta)

    manifest.write_text(
        json.dumps(
            meta,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    run = prepare_run(
        cfg,
        graphs,
        device,
        build_model=partial(
            build_model,
            head=experiment.head,
        ),
    )

    loader = DataLoader(
        ViewDataset(
            run.train_graphs,
            build_pool(cfg),
            original_views,
        ),
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.Adam(
        run.model.parameters(),
        lr=cfg.lr,
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(cfg.seed + 911)

    history = History()

    def evaluate_epoch(epoch):
        if not evaluate:
            return

        h, labels = embed(
            run.model.encoder,
            run.eval_graphs,
            cfg.batch_size,
            run.device,
        )

        if final_only and epoch != cfg.epochs:
            logger.info(
                "%s %s seed=%s epoch=%s: "
                "SVM пропущен (final-only)",
                name,
                cfg.dataset,
                cfg.seed,
                epoch,
            )
            return

        logger.info(
            "%s %s seed=%s epoch=%s: оценка SVM",
            name,
            cfg.dataset,
            cfg.seed,
            epoch,
        )

        history.accuracies[epoch] = svm_accuracy(
            h,
            labels,
            cfg.seed,
        )

        logger.info(
            "%s %s seed=%s epoch=%s: SVM accuracy=%.2f%%",
            name,
            cfg.dataset,
            cfg.seed,
            epoch,
            100 * history.accuracies[epoch],
        )

    if 0 in cfg.eval_epochs:
        evaluate_epoch(0)

    for epoch in range(1, cfg.epochs + 1):

        loss = train_epoch(
            run,
            loader,
            optimizer,
            experiment,
            epoch,
            generator,
        )

        history.losses.append(loss)

        logger.info(
            "%s %s seed=%s epoch=%s loss=%.5f",
            name,
            cfg.dataset,
            cfg.seed,
            epoch,
            loss,
        )

        if epoch in cfg.eval_epochs:
            evaluate_epoch(epoch)

    temporary = folder / "model.pt.tmp"

    torch.save(
        run.model.state_dict(),
        temporary,
    )

    temporary.replace(folder / "model.pt")

    return history_rows(
        cfg,
        run.device,
        history,
        name,
    )


def run_experiment(
    name,
    config,
    datasets,
    seeds,
    results_dir,
    data_root="data",
    device=None,
    *,
    evaluate=True,
    load=load_dataset,
    final_only=False,
    resume=False,
):
    run_one = partial(
        run_seed,
        name=name,
        results_dir=results_dir,
        evaluate=evaluate,
        final_only=final_only,
    )

    directory = experiment_dir(results_dir, name)

    if not resume:
        return run_grid(
            run_one,
            config,
            datasets,
            seeds,
            directory,
            data_root=data_root,
            device=device,
            load=load,
        )

    accuracy_rows = load_results(
        directory / "results.csv"
    )

    loss_rows = load_results(
        directory / "losses.csv"
    )

    seeds = list(seeds)

    for dataset in datasets:

        pending = []

        for seed in seeds:

            cfg = replace(
                config,
                dataset=dataset,
                seed=seed,
            )

            if completed_seed(
                cfg,
                name,
                results_dir,
                accuracy_rows,
                loss_rows,
                evaluate=evaluate,
                final_only=final_only,
            ):
                logger.info(
                    "%s %s seed=%s: "
                    "уже завершён, пропускаем",
                    name,
                    dataset,
                    seed,
                )

            else:
                pending.append(seed)

        if pending:
            run_grid(
                run_one,
                config,
                [dataset],
                pending,
                directory,
                data_root=data_root,
                device=device,
                load=load,
            )

    return load_results(directory / "results.csv")