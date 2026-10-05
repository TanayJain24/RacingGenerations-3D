"""Crossover operators."""
from __future__ import annotations

import numpy as np


def uniform_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each weight is copied from parent A or parent B with equal probability."""
    return np.where(rng.random(a.shape) < 0.5, a, b)


def layer_crossover(a: np.ndarray, b: np.ndarray, layout, rng: np.random.Generator) -> np.ndarray:
    """Whole neurons (a column of W plus its bias) come from one parent. Kept for experiments."""
    child = a.copy()
    p = len(a)
    for ((fi, fo), _), (ws, bs) in zip(layout.shapes, layout.slices):
        take_b = rng.random((p, fo)) < 0.5
        wa = child[:, ws].reshape(p, fi, fo)
        wb = b[:, ws].reshape(p, fi, fo)
        child[:, ws] = np.where(take_b[:, None, :], wb, wa).reshape(p, -1)
        child[:, bs] = np.where(take_b, b[:, bs], child[:, bs])
    return child
