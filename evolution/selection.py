"""Selection operators."""
from __future__ import annotations

import numpy as np


def rank(fitness: np.ndarray) -> np.ndarray:
    """Indices sorted best-first."""
    return np.argsort(-fitness, kind="stable")


def tournament(candidates: np.ndarray, fitness: np.ndarray, n: int, size: int,
               rng: np.random.Generator) -> np.ndarray:
    """Pick `n` winners; each is the fittest of `size` random candidates."""
    picks = rng.choice(candidates, size=(n, size))
    return picks[np.arange(n), np.argmax(fitness[picks], axis=1)]
