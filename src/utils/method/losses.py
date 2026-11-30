from collections.abc import Callable

import torch

LossFunction = Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]


def unit_rows(z: torch.Tensor) -> torch.Tensor:
    """Нормирует строки; нулевая строка (исчезнувший граф) остаётся нулевой без градиента, у авторов тут возможен NaN."""
    norm = z.norm(dim=1, keepdim=True)
    is_zero = norm == 0

    safe_norm = norm.masked_fill(is_zero, 1.0)
    normalized = z / safe_norm
    zeros = torch.zeros_like(z)

    result = torch.where(is_zero, zeros, normalized)
    return result


def original_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Функция потерь из unsupervised_TU/gsimclr.py (Shen-Lab/GraphCL, LICENSE-GraphCL).

    :param z1: Проекции первых видов, по строке на граф.
    :param z2: Проекции вторых видов в том же порядке.
    :param temperature: Температура.
    :return: Средние потери по батчу.
    """
    first = unit_rows(z1)
    second = unit_rows(z2)
    similarity = first @ second.t()
    scores = torch.exp(similarity / temperature)

    # на диагонали пары видов одного и того же графа
    positive = scores.diagonal()
    row_sums = scores.sum(dim=1)
    negative = row_sums - positive

    # TODO(fedin): другие функции потерь с этой же сигнатурой передаются в train через loss_fn
    ratio = positive / negative
    loss = -torch.log(ratio).mean()
    return loss
