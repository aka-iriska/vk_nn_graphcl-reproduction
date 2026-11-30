from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Параметры запуска; значения по умолчанию как в unsupervised_TU (Shen-Lab/GraphCL)."""

    dataset: str = "PROTEINS"
    seed: int = 0
    pool: str = "random2"
    drop_ratio: float = 0.1
    subgraph_ratio: float = 0.2
    edge_ratio: float = 0.1
    mask_ratio: float = 0.1
    hidden_dim: int = 32
    num_layers: int = 3
    batch_size: int = 128
    lr: float = 0.01
    epochs: int = 20
    temperature: float = 0.2
    eval_epochs: tuple[int, ...] = (0, 10, 20)
