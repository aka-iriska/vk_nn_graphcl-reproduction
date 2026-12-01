import logging
import random
from collections.abc import Callable, Sequence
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

# строит сеть по числу признаков вершины, размеру слоя и числу слоёв
ModelBuilder = Callable[[int, int, int], GraphCL]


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
    """Лосс по эпохам и точность SVM на выбранных эпохах."""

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


def prepare_run(
    config: Config,
    graphs: list[Data],
    device: str | None = None,
    *,
    build_model: ModelBuilder = GraphCL,
) -> Run:
    """Порядок из gsimclr.py (Shen-Lab/GraphCL): seed, перемешивание графов, создание сети.

    :param config: Параметры запуска.
    :param graphs: Графы датасета.
    :param device: Устройство; по умолчанию выбирается автоматически.
    :param build_model: Строит сеть по числу признаков, размеру слоя и числу слоёв; по умолчанию сеть авторов.
    :return: Подготовленный запуск.
    """
    device = device or default_device()
    set_seed(config.seed)

    permutation = torch.randperm(len(graphs))
    order = permutation.tolist()

    eval_graphs = [with_self_loops(graph) for graph in graphs]
    train_graphs = [eval_graphs[index] for index in order]

    num_features = graphs[0].x.size(1)
    model = build_model(num_features, config.hidden_dim, config.num_layers)
    model = model.to(device)

    run = Run(config, device, train_graphs, eval_graphs, model)
    return run


def encoder_accuracy(run: Run) -> float:
    """Точность SVM на векторах текущего кодировщика."""
    config = run.config
    embeddings, labels = embed(run.model.encoder, run.eval_graphs, config.batch_size, run.device)

    accuracy = svm_accuracy(embeddings, labels, config.seed)
    return accuracy


def evaluate_epoch(
    run: Run,
    history: History,
    epoch: int,
    on_evaluation: Callable[[Run, int], None] | None,
) -> None:
    """Оценивает SVM или передаёт выбранную эпоху обработчику."""
    if on_evaluation is not None:
        on_evaluation(run, epoch)
        return

    if epoch == 0:
        stage = "Оценка SVM перед обучением"
        result = "Точность до обучения"
    else:
        stage = f"Оценка SVM после эпохи {epoch}"
        result = f"Точность после эпохи {epoch} составила"

    logger.info(stage)
    accuracy = encoder_accuracy(run)
    history.accuracies[epoch] = accuracy

    percent = 100 * accuracy
    logger.info(f"{result} {percent:.2f}%")


def train_epoch(
    run: Run,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: LossFunction,
) -> float:
    """Обучает сеть одну эпоху и возвращает средний лосс на граф."""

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

        # при усреднении лосса учитываем число графов в каждом батче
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
    *,
    on_evaluation: Callable[[Run, int], None] | None = None,
) -> History:
    """Контрастивное обучение из unsupervised_TU/gsimclr.py (Shen-Lab/GraphCL, LICENSE-GraphCL).

    :param run: Результат prepare_run.
    :param pool: Аугментации; по умолчанию набор из конфига.
    :param make_views: Как из графа получить два вида.
    :param loss_fn: Функция расчёта лосса по векторам двух видов и температуре.
    :param on_evaluation: Обработчик выбранной эпохи вместо стандартной оценки SVM.
    :return: История лосса и точности.
    """

    config = run.config
    if pool is None:
        pool = build_pool(config)

    logger.info(f"Обучение {config.dataset}, seed={config.seed}, устройство {run.device}, эпох {config.epochs}")

    # порядок батчей между эпохами не меняется, как у авторов
    dataset = ViewDataset(run.train_graphs, pool, make_views)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False)

    parameters = run.model.parameters()
    optimizer = torch.optim.Adam(parameters, lr=config.lr)
    history = History()

    # эпоха 0 это точность необученной сети
    if 0 in config.eval_epochs:
        evaluate_epoch(run, history, 0, on_evaluation)

    for epoch in range(1, config.epochs + 1):
        loss = train_epoch(run, loader, optimizer, loss_fn)
        history.losses.append(loss)
        logger.info(f"Эпоха {epoch}/{config.epochs} завершена, лосс {loss:.4f}")

        if epoch in config.eval_epochs:
            evaluate_epoch(run, history, epoch, on_evaluation)

    return history
