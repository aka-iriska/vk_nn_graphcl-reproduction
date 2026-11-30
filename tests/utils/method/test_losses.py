import math

import torch

from utils.method.losses import original_loss


def pair_score(first: torch.Tensor, second: torch.Tensor, temperature: float) -> float:
    """Экспонента косинусной близости, делённой на температуру."""
    similarity = torch.cosine_similarity(first, second, dim=0).item()
    score = math.exp(similarity / temperature)
    return score


def test_original_loss_matches_formula():
    """Совпадает с расчётом в цикле: положительной пары в знаменателе нет."""
    z1 = torch.randn(5, 4)
    z2 = torch.randn(5, 4)

    total = 0.0
    for n in range(5):
        scores = [pair_score(z1[n], z2[k], 0.2) for k in range(5)]
        positive = scores[n]
        negative = sum(scores) - positive
        total -= math.log(positive / negative)

    expected = total / 5
    result = original_loss(z1, z2, 0.2).item()

    assert math.isclose(result, expected, rel_tol=1e-4)


def test_original_loss_finite_with_zero_row():
    """Нулевой вектор исчезнувшего графа не даёт NaN."""
    z1 = torch.randn(4, 3)
    z2 = torch.randn(4, 3)
    z2[1] = 0
    z2.requires_grad_(True)

    loss = original_loss(z1, z2, 0.2)
    loss.backward()
    zero_row_gradient = z2.grad[1]

    assert torch.isfinite(loss)
    assert torch.isfinite(z2.grad).all()
    assert torch.equal(zero_row_gradient, torch.zeros(3))
