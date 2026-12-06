import math
import torch
from utils.method.losses import unit_rows


def graph_descriptors(batch):
    n = batch.num_graphs
    x, group = batch.x, batch.batch
    dtype = x.dtype
    counts = torch.bincount(group, minlength=n).to(dtype)
    src, dst = batch.edge_index
    edges = batch.edge_index[:, src != dst].unique(dim=1)
    degree = torch.bincount(edges[0], minlength=len(x)).to(dtype)
    def sum_by_graph(v):
        return v.new_zeros(n).index_add_(0, group, v)
    denom = counts.clamp_min(1)
    edge_counts = sum_by_graph(degree)
    mean = edge_counts / denom
    std = (sum_by_graph(degree.square())/denom - mean.square()).clamp_min(0).sqrt()
    density = edge_counts / (counts*(counts-1)).clamp_min(1)
    features = x.new_zeros((n, x.shape[1])).index_add_(0, group, x) / denom[:, None]
    return torch.cat((torch.stack((counts.log1p(), edge_counts.log1p(), mean, std, density), 1), features), 1)


def structure_similarity(descriptors):
    d = descriptors.detach()
    d = (d-d.mean(0))/d.std(0, unbiased=False).clamp_min(1e-6)
    return torch.exp(-torch.cdist(d, d).square()/(2*d.shape[1])).clamp(0, 1)


def negative_weights(h, descriptors=None, *, mode='structure', alpha=.8, beta=.5, generator=None):
    if not 0 <= alpha < 1 or not 0 <= beta <= 1:
        raise ValueError('Требуется 0 <= alpha < 1 и 0 <= beta <= 1')
    with torch.no_grad():
        h = unit_rows(h.detach())
        emb = (h @ h.T).clamp(0, 1)
        if mode == 'embedding':
            q = emb
        else:
            if descriptors is None:
                raise ValueError('Нужны структурные характеристики')
            struct = structure_similarity(descriptors)
            q = beta*struct + (1-beta)*emb if mode == 'combined' else struct
        w = 1-alpha*q
        n = len(w)
        mask = ~torch.eye(n, dtype=torch.bool, device=w.device)
        if mode == 'uniform':
            w = (w.masked_fill(~mask, 0).sum(1)/(n-1))[:, None].expand_as(w).clone()
        elif mode == 'random':
            values = w[mask].reshape(n, n-1)
            order = torch.rand((n, n-1), generator=generator, device='cpu').argsort(1).to(w.device)
            w = w.clone()
            w[mask] = values.gather(1, order).flatten()
        elif mode not in {'structure', 'embedding', 'combined'}:
            raise ValueError(f'Неизвестный режим: {mode}')
        return w.masked_fill(~mask, 1.)
