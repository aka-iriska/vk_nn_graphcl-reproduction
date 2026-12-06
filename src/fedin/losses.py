"""Цели обучения C1, C2, C2a, C5, C7. C0 импортируется без изменений."""
import math
import torch
import torch.nn.functional as F
from utils.method.losses import unit_rows, original_loss


def cross_logits(z1, z2, temperature):
    if z1.ndim != 2 or z1.shape != z2.shape or len(z1) < 2:
        raise ValueError('Нужны два одинаковых батча минимум из двух графов')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Температура должна быть положительной')
    return (unit_rows(z1) @ unit_rows(z2).T) / temperature


def stable_original_loss(z1, z2, temperature):
    """Эквивалент C0 через logsumexp; для диагностики, не замена базы."""
    logits = cross_logits(z1, z2, temperature)
    mask = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
    return (torch.logsumexp(logits.masked_fill(mask, -torch.inf), 1) - logits.diag()).mean()


def info_nce(z1, z2, temperature):
    logits = cross_logits(z1, z2, temperature)
    return F.cross_entropy(logits, torch.arange(len(logits), device=logits.device))


def symmetric_info_nce(z1, z2, temperature):
    return (info_nce(z1, z2, temperature) + info_nce(z2, z1, temperature)) / 2


def nt_xent(z1, z2, temperature):
    cross_logits(z1, z2, temperature)
    n = len(z1)
    z = unit_rows(torch.cat((z1, z2)))
    logits = z @ z.T / temperature
    indices = torch.arange(2*n, device=z.device)
    logits = logits.masked_fill(torch.eye(2*n, dtype=torch.bool, device=z.device), -torch.inf)
    return F.cross_entropy(logits, (indices + n) % (2*n))


def weighted_info_nce(z1, z2, temperature, weights):
    """C5. Позитив имеет вес 1; веса негативов не дифференцируются."""
    logits = cross_logits(z1, z2, temperature)
    if weights.shape != logits.shape:
        raise ValueError('Матрица весов должна иметь форму N x N')
    w = weights.detach().to(logits)
    if not torch.isfinite(w).all() or (w < 0).any() or (w > 1).any():
        raise ValueError('Веса должны быть конечными и принадлежать [0, 1]')
    mask = torch.eye(len(w), dtype=torch.bool, device=w.device)
    w = w.masked_fill(mask, 1.)
    return F.cross_entropy(logits + w.log(), torch.arange(len(w), device=w.device))


def vicreg_components(z1, z2, gamma=1., eps=1e-4):
    """Ненормированные проекции, как в VICReg; variance усредняется по видам."""
    if z1.ndim != 2 or z1.shape != z2.shape or len(z1) < 2:
        raise ValueError('VICReg требует минимум два графа и одинаковые размеры проекций')
    inv = F.mse_loss(z1, z2)
    def regularizers(z):
        centered = z - z.mean(0)
        var = F.relu(gamma - (centered.var(0, unbiased=True) + eps).sqrt()).mean()
        cov = centered.T @ centered / (len(z)-1)
        mask = ~torch.eye(z.shape[1], dtype=torch.bool, device=z.device)
        return var, cov[mask].square().sum() / z.shape[1]
    v1, c1 = regularizers(z1)
    v2, c2 = regularizers(z2)
    return inv, (v1+v2)/2, c1+c2


def vicreg(z1, z2, temperature=0.2, *, inv_weight=25., var_weight=25., cov_weight=1.):
    inv, var, cov = vicreg_components(z1, z2)
    return inv_weight*inv + var_weight*var + cov_weight*cov


def scheduled_temperature(epoch, epochs, high=.5, low=.1):
    """C6: cosine decay, первая эпоха high, последняя low."""
    if not 1 <= epoch <= epochs or not 0 < low <= high:
        raise ValueError('Некорректное расписание')
    progress = (epoch-1) / max(epochs-1, 1)
    return low + (high-low)*(1+math.cos(math.pi*progress))/2
