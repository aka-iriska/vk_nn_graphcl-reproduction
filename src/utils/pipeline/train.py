import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from utils.method.augmentations import Augmentation, build_pool, with_self_loops
from utils.config import Config
from utils.pipeline.evaluate import embed, svm_accuracy
from utils.method.losses import LossFunction, original_loss
from utils.method.model import GraphCL
from utils.method.views import ViewMaker, original_views


logger = logging.getLogger(f"graphcl.{__name__}")


@dataclass
class Run:
    """Подготовленный запуск: параметры, графы с петлями и необученная сеть."""

    config: Config
    device: str
    train_graphs: list[Data]
    eval_graphs: list[Data]
    model: GraphCL


@dataclass
class History:
    """Потери по эпохам и точности SVM в выбранные эпохи."""

    losses: list[float] = field(default_factory=list)
    accuracies: dict[int, float] = field(default_factory=dict)


class ViewDataset(Dataset):
    """Датасет пар видов, новая аугментация при каждом обращении."""

    def __init__(self, graphs: list[Data], pool: Sequence[Augmentation], make_views: ViewMaker) -> None:
        """Запоминает графы и способ строить виды."""
        self.graphs = graphs
        self.pool = pool
        self.make_views = make_views

    def __len__(self) -> int:
        """Число графов."""
        return len(self.graphs)

    def __getitem__(self, index: int) -> tuple[Data, Data]:
        """Пара видов одного графа."""
        graph = self.graphs[index]
        views = self.make_views(graph, self.pool)

        return views


def default_device() -> str:
    """Выбирает GPU, если он доступен."""
    has_gpu = torch.cuda.is_available()
    return "cuda" if has_gpu else "cpu"


def set_seed(seed: int) -> None:
    """Фиксирует генераторы, как setup_seed в gsimclr.py (Shen-Lab/GraphCL)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def prepare_run(config: Config, graphs: list[Data], device: str | None = None) -> Run:
    """Порядок из gsimclr.py (Shen-Lab/GraphCL): seed, перемешивание графов, создание сети."""
    device = device or default_device()
    set_seed(config.seed)

    permutation = torch.randperm(len(graphs))
    order = permutation.tolist()

    eval_graphs = [with_self_loops(graph) for graph in graphs]
    train_graphs = [eval_graphs[index] for index in order]

    num_features = graphs[0].x.size(1)
    model = GraphCL(num_features, config.hidden_dim, config.num_layers)
    model = model.to(device)

    run = Run(config, device, train_graphs, eval_graphs, model)
    return run


def encoder_accuracy(run: Run) -> float:
    """Точность SVM на векторах текущего кодировщика."""
    config = run.config
    embeddings, labels = embed(run.model.encoder, run.eval_graphs, config.batch_size, run.device)

    accuracy = svm_accuracy(embeddings, labels, config.seed)
    return accuracy


def train_epoch(
    run: Run,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: LossFunction,
) -> float:
    """Одна эпоха обучения, возвращает средние потери на граф."""

    run.model.train()
    total_loss = 0.0
    graph_count = 0

    for first, second in loader:
        first = first.to(run.device)
        second = second.to(run.device)

        z1 = run.model(first.x, first.edge_index, first.batch, first.num_graphs)
        z2 = run.model(second.x, second.edge_index, second.batch, second.num_graphs)
        loss = loss_fn(z1, z2, run.config.temperature)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # последний батч меньше остальных, поэтому потери взвешиваются по числу графов
        batch_loss = loss.item()
        total_loss += batch_loss * first.num_graphs
        graph_count += first.num_graphs

    mean_loss = total_loss / graph_count
    return mean_loss


def train(
    run: Run,
    pool: Sequence[Augmentation] | None = None,
    make_views: ViewMaker = original_views,
    loss_fn: LossFunction = original_loss,
) -> History:
    """Контрастивное обучение из unsupervised_TU/gsimclr.py (Shen-Lab/GraphCL, LICENSE-GraphCL).

    :param run: Результат prepare_run.
    :param pool: Аугментации; по умолчанию набор из конфига.
    :param make_views: Как из графа получить два вида.
    :param loss_fn: Функция потерь от проекций и температуры.
    :return: Потери и точности.
    """

    config = run.config
    if pool is None:
        pool = build_pool(config)

    logger.info("Обучение %s, seed=%d, устройство %s, эпох %d", config.dataset, config.seed, run.device, config.epochs)

    # порядок батчей между эпохами не меняется, как у авторов
    dataset = ViewDataset(run.train_graphs, pool, make_views)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)

    parameters = run.model.parameters()
    optimizer = torch.optim.Adam(parameters, lr=config.lr)
    history = History()

    # эпоха 0 это точность необученной сети
    if 0 in config.eval_epochs:
        logger.info("Оценка SVM перед обучением")
        history.accuracies[0] = encoder_accuracy(run)
        logger.info("Точность до обучения %.2f%%", 100 * history.accuracies[0])

    for epoch in range(1, config.epochs + 1):
        loss = train_epoch(run, loader, optimizer, loss_fn)
        history.losses.append(loss)
        logger.info("Эпоха %d/%d завершена, потери %.4f", epoch, config.epochs, loss)

        if epoch in config.eval_epochs:
            logger.info("Оценка SVM после эпохи %d", epoch)
            history.accuracies[epoch] = encoder_accuracy(run)
            logger.info("Точность после эпохи %d составила %.2f%%", epoch, 100 * history.accuracies[epoch])

    return history
