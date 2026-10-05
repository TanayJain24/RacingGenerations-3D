"""Maps network outputs to driving controls."""
from __future__ import annotations

import numpy as np

from ai.neural_network import NetworkLayout


def outputs_to_actions(out: np.ndarray) -> np.ndarray:
    """(P, 3|4) tanh outputs -> [steering -1..1, throttle 0..1, brake 0..1(, gear shift -1..1)]."""
    return np.column_stack([
        out[:, 0],
        (out[:, 1] + 1) * 0.5,
        np.maximum(out[:, 2], 0.0),
        *([out[:, 3]] if out.shape[1] > 3 else []),
    ])


class Drivers:
    """A batch of neural drivers (one genome per car)."""

    def __init__(self, layout: NetworkLayout, genomes: np.ndarray):
        self.layout = layout
        self.genomes = genomes

    def act(self, observations: np.ndarray) -> np.ndarray:
        return outputs_to_actions(self.layout.forward(self.genomes, observations))
