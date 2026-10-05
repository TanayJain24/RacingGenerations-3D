"""Mutation operators."""
from __future__ import annotations

import numpy as np


def gaussian_mutation(genomes: np.ndarray, rate: float, strength: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Each weight is perturbed by N(0, strength) with probability `rate`."""
    mask = rng.random(genomes.shape) < rate
    return genomes + mask * rng.normal(0.0, strength, genomes.shape)
