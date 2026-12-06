"""Geometric metrics on nonzero, finite embeddings (no class labels needed)."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import logsumexp


def unit_rows(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite 2D embedding matrix')
    norms = np.linalg.norm(x, axis=1)
    valid = norms > eps
    normalized = np.zeros_like(x)
    normalized[valid] = x[valid] / norms[valid, None]
    return normalized, valid


def alignment(x, y):
    """Mean squared chord distance between matched unit vectors; return (value, n_valid)."""
    if np.shape(x) != np.shape(y):
        raise ValueError('Positive pairs must have equal shape')
    u, a = unit_rows(x)
    v, b = unit_rows(y)
    valid = a & b
    value = np.mean(np.sum((u[valid] - v[valid]) ** 2, axis=1)) if valid.any() else np.nan
    return float(value), int(valid.sum())


def uniformity(x, t=2.0):
    """log mean exp(-t * squared chord distance) over unordered distinct pairs."""
    if t <= 0:
        raise ValueError('t must be positive')
    u, valid = unit_rows(x)
    n = int(valid.sum())
    if n < 2:
        return float('nan'), n
    distances = pdist(u[valid], metric='sqeuclidean')
    return float(logsumexp(-t * distances) - np.log(distances.size)), n


def effective_rank(x):
    """Entropy rank of singular values of centered raw embeddings, 0 for constant vectors."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite 2D embedding matrix')
    s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    if s.sum() <= 1e-12:
        return 0.0
    p = s[s > 0] / s.sum()
    return float(np.exp(-np.dot(p, np.log(p))))
