import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GINConv, global_add_pool


def make_mlp(input_dim: int, hidden_dim: int) -> nn.Sequential:
    """Двухслойный перцептрон Linear-ReLU-Linear."""
    first = nn.Linear(input_dim, hidden_dim)
    activation = nn.ReLU()
    second = nn.Linear(hidden_dim, hidden_dim)

    mlp = nn.Sequential(first, activation, second)
    return mlp


class GINEncoder(nn.Module):
    """Кодировщик GIN из unsupervised_TU/gin.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""

    def __init__(self, num_features: int, hidden_dim: int, num_layers: int) -> None:
        """Создаёт слои свёртки; петли GINConv не удаляет, как и в PyG 1.6.0."""
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for layer in range(num_layers):
            # только первый слой принимает исходные признаки вершин
            is_first = layer == 0
            input_dim = num_features if is_first else hidden_dim

            mlp = make_mlp(input_dim, hidden_dim)
            conv = GINConv(mlp)
            norm = nn.BatchNorm1d(hidden_dim)

            self.convs.append(conv)
            self.norms.append(norm)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        """Возвращает по вектору на граф: суммы по вершинам после каждого слоя."""
        pooled_layers = []

        for conv, norm in zip(self.convs, self.norms):
            # GINConv суммирует векторы соседей по edge_index,
            # добавляет свой вектор с весом 1 + eps
            # и применяет MLP к каждой вершине отдельно.
            messages = conv(x, edge_index)
            activated = F.relu(messages)
            x = norm(activated)

            # batch хранит номер графа для каждой вершины.
            # Складываем векторы по этому номеру и получаем по одной строке на граф.
            # size сохраняет нулевую строку для графа без вершин.
            pooled = global_add_pool(x, batch, size=num_graphs)
            pooled_layers.append(pooled)

        # Соединяем суммы по слоям в один вектор на граф (3 слоя по 32 числа дают 96).
        embeddings = torch.cat(pooled_layers, dim=1)
        return embeddings


def init_linear(module: nn.Module) -> None:
    """Инициализация Xavier с нулевыми смещениями, как init_emb в gsimclr.py (Shen-Lab/GraphCL)."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class GraphCL(nn.Module):
    """Кодировщик GIN и MLP из unsupervised_TU/gsimclr.py (Shen-Lab/GraphCL, LICENSE-GraphCL)."""

    def __init__(self, num_features: int, hidden_dim: int, num_layers: int) -> None:
        """Создаёт кодировщик GIN и отдельный MLP для векторов графов."""
        super().__init__()
        self.encoder = GINEncoder(num_features, hidden_dim, num_layers)

        # векторы всех слоёв склеиваются, поэтому размер растёт вместе с числом слоёв
        embedding_dim = hidden_dim * num_layers
        self.head = make_mlp(embedding_dim, embedding_dim)

        self.apply(init_linear)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, num_graphs: int) -> torch.Tensor:
        """Преобразует векторы графов с помощью MLP для расчёта потерь."""
        embeddings = self.encoder(x, edge_index, batch, num_graphs)
        mlp_vectors = self.head(embeddings)

        return mlp_vectors
