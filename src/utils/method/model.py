from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GINConv, global_add_pool

# вызов нормировки: слой, векторы вершин, номера графов и число графов
NormApply = Callable[[nn.Module, torch.Tensor, torch.Tensor, int], torch.Tensor]

# объединение вершин (x, batch, size=...) отдаёт по строке на граф
Pooling = Callable[..., torch.Tensor]


def make_mlp(input_dim: int, hidden_dim: int) -> nn.Sequential:
    """Двухслойный перцептрон Linear-ReLU-Linear."""
    first = nn.Linear(input_dim, hidden_dim)
    activation = nn.ReLU()
    second = nn.Linear(hidden_dim, hidden_dim)

    mlp = nn.Sequential(first, activation, second)
    return mlp


def norm_nodes(norm: nn.Module, x: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
    """Вызов нормировки как у авторов: BatchNorm берёт все вершины батча и не знает о графах."""
    return norm(x)


class GINEncoder(nn.Module):
    """Кодировщик GIN из unsupervised_TU/gin.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int,
        num_layers: int,
        *,
        make_norm: Callable[[int], nn.Module] = nn.BatchNorm1d,
        apply_norm: NormApply = norm_nodes,
        poolings: Sequence[Pooling] = (global_add_pool,),
    ) -> None:
        """Создаёт слои свёртки; петли GINConv не удаляет, как и в PyG 1.6.0.

        :param num_features: Число признаков вершины.
        :param hidden_dim: Размер вектора вершины после слоя.
        :param num_layers: Число слоёв.
        :param make_norm: Создаёт нормировку по размеру вектора; по умолчанию BatchNorm, как у авторов.
        :param apply_norm: Как вызывать нормировку.
        :param poolings: Объединения вершин в вектор графа; по умолчанию только сумма, как у авторов.
        """
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.apply_norm = apply_norm
        self.poolings = tuple(poolings)

        # результаты всех слоёв и всех объединений склеиваются в один вектор графа
        self.output_dim = hidden_dim * num_layers * len(self.poolings)

        for layer in range(num_layers):
            # только первый слой принимает исходные признаки вершин
            is_first = layer == 0
            input_dim = num_features if is_first else hidden_dim

            mlp = make_mlp(input_dim, hidden_dim)
            conv = GINConv(mlp)
            norm = make_norm(hidden_dim)

            self.convs.append(conv)
            self.norms.append(norm)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        """Возвращает по вектору на граф: объединения вершин после каждого слоя, по умолчанию суммы."""
        pooled_layers = []

        for conv, norm in zip(self.convs, self.norms):
            # GINConv суммирует векторы соседей по edge_index,
            # добавляет свой вектор с весом 1 + eps
            # и применяет MLP к каждой вершине отдельно.
            messages = conv(x, edge_index)
            activated = F.relu(messages)
            x = self.apply_norm(norm, activated, batch, num_graphs)

            # batch хранит номер графа для каждой вершины.
            # По этому номеру объединяем векторы вершин (у авторов складываем) и получаем строку на граф.
            # size сохраняет нулевую строку для графа без вершин.
            for pooling in self.poolings:
                pooled = pooling(x, batch, size=num_graphs)
                pooled_layers.append(pooled)

        # Соединяем всё в один вектор на граф (у авторов 3 слоя по 32 числа дают 96).
        embeddings = torch.cat(pooled_layers, dim=1)
        return embeddings


def init_linear(module: nn.Module) -> None:
    """Инициализация Xavier с нулевыми смещениями, как init_emb в gsimclr.py (Shen-Lab/GraphCL)."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class GraphCL(nn.Module):
    """Кодировщик GIN и MLP из unsupervised_TU/gsimclr.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int,
        num_layers: int,
        *,
        make_encoder: Callable[[int, int, int], GINEncoder] = GINEncoder,
    ) -> None:
        """Создаёт кодировщик GIN и отдельный MLP для векторов графов.

        :param num_features: Число признаков вершины.
        :param hidden_dim: Размер вектора вершины после слоя.
        :param num_layers: Число слоёв.
        :param make_encoder: Создаёт кодировщик с атрибутом output_dim; по умолчанию кодировщик авторов.
        """
        super().__init__()
        self.encoder = make_encoder(num_features, hidden_dim, num_layers)

        # размер MLP следует за размером вектора графа
        embedding_dim = self.encoder.output_dim
        self.head = make_mlp(embedding_dim, embedding_dim)

        self.apply(init_linear)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        """Преобразует векторы графов с помощью MLP для расчёта лосса."""
        embeddings = self.encoder(x, edge_index, batch, num_graphs)
        mlp_vectors = self.head(embeddings)

        return mlp_vectors
