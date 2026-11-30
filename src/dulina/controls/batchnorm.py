from copy import deepcopy

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


def reset_batchnorm(model: nn.Module) -> None:
    """Сбрасывает статистики BatchNorm и включает их накопление как простого среднего."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.reset_running_stats()
            module.momentum = None


def calibrate_batchnorm(encoder: nn.Module, graphs: list[Data], batch_size: int, device: str) -> nn.Module:
    """Копия кодировщика, у которой по данным настроены только статистики BatchNorm.

    :param encoder: Необученный кодировщик, он не изменяется.
    :param graphs: Графы в перемешанном порядке.
    :param batch_size: Размер батча.
    :param device: Устройство.
    :return: Копия в режиме eval.
    """
    calibrated = deepcopy(encoder)
    reset_batchnorm(calibrated)

    # статистики обновляются только в режиме train, веса без градиентов не меняются
    calibrated.train()
    loader = DataLoader(graphs, batch_size=batch_size)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            calibrated(batch.x, batch.edge_index, batch.batch, batch.num_graphs)

    calibrated.eval()
    return calibrated
