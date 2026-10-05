"""A tiny feed-forward network, evaluated for a whole population in one NumPy call.

A genome is a flat float vector holding every weight and bias. `NetworkLayout`
knows how to slice it into layers, so a population is just a (P, n_params) matrix.
"""
from __future__ import annotations

import numpy as np


class NetworkLayout:
    def __init__(self, n_inputs: int, hidden: tuple, n_outputs: int = 3):
        self.sizes = [n_inputs, *hidden, n_outputs]
        self.shapes = []      # [(W_shape, b_shape), ...]
        self.slices = []      # [(W_slice, b_slice), ...]
        offset = 0
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            w = slice(offset, offset + fan_in * fan_out)
            offset = w.stop
            b = slice(offset, offset + fan_out)
            offset = b.stop
            self.shapes.append(((fan_in, fan_out), (fan_out,)))
            self.slices.append((w, b))
        self.n_params = offset

    def random_genomes(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Xavier-style initialisation."""
        g = np.zeros((n, self.n_params))
        for ((fi, fo), _), (ws, _) in zip(self.shapes, self.slices):
            g[:, ws] = rng.normal(0, 1 / np.sqrt(fi), (n, fi * fo))
        return g

    def forward(self, genomes: np.ndarray, x: np.ndarray) -> np.ndarray:
        """genomes: (P, n_params), x: (P, n_inputs) -> (P, n_outputs) in (-1, 1)."""
        h = x
        p = len(genomes)
        for ((fi, fo), _), (ws, bs) in zip(self.shapes, self.slices):
            w = genomes[:, ws].reshape(p, fi, fo)
            h = np.tanh(np.einsum("pi,pio->po", h, w) + genomes[:, bs])
        return h

    def trace(self, genome: np.ndarray, x: np.ndarray) -> list[np.ndarray]:
        """Activations of every layer (hidden..., output) for one genome and one input."""
        acts, h = [], x
        for ((fi, fo), _), (ws, bs) in zip(self.shapes, self.slices):
            h = np.tanh(h @ genome[ws].reshape(fi, fo) + genome[bs])
            acts.append(h)
        return acts

    def unpack(self, genome: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """[(W (fan_in, fan_out), b), ...] for one genome."""
        return [(genome[ws].reshape(fi, fo), genome[bs])
                for ((fi, fo), _), (ws, bs) in zip(self.shapes, self.slices)]

    def describe(self) -> str:
        return " → ".join(str(s) for s in self.sizes) + f"  ({self.n_params} params)"
