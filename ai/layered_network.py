"""Layered networks whose depth and widths can change: the brains used by Layer evolution.

A `LayeredGenome` is an ordinary feed-forward tanh network (inputs -> hidden layers -> 3
outputs) stored as a list of (W, b) pairs, plus structural edits:

    add_neuron(layer)     new neuron with zero outgoing weights   (exactly function-preserving)
    remove_neuron(layer)  drop a neuron and its weights
    add_layer(position)   new layer initialised to (near) identity (approximately preserving:
                          tanh(x) ~ x for the small signals inside the network)
    remove_layer(layer)   splice the two weight matrices around it: W1 @ W2 (linear approximation)

`LayeredPolicy` evaluates a population with mixed shapes by grouping drivers that share an
architecture and running one batched einsum per layer per group.
"""
from __future__ import annotations

import numpy as np

from ai.driver import outputs_to_actions
from ai.policy import OUTPUT_LABELS


def _f32(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float32).astype(np.float64)


class LayeredGenome:
    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]):
        self.layers = layers            # [(W (fan_in, fan_out), b (fan_out,)), ...], last = output layer

    # ------------------------------------------------------------ shape
    @property
    def n_inputs(self) -> int:
        return self.layers[0][0].shape[0]

    @property
    def hidden(self) -> tuple[int, ...]:
        return tuple(w.shape[1] for w, _ in self.layers[:-1])

    @property
    def sizes(self) -> list[int]:
        return [self.n_inputs, *self.hidden, self.layers[-1][0].shape[1]]

    @property
    def n_params(self) -> int:
        return int(sum(w.size + b.size for w, b in self.layers))

    def copy(self) -> "LayeredGenome":
        return LayeredGenome([(w.copy(), b.copy()) for w, b in self.layers])

    @classmethod
    def random(cls, n_inputs: int, hidden: tuple[int, ...], n_outputs: int, rng) -> "LayeredGenome":
        sizes = [n_inputs, *hidden, n_outputs]
        return cls([(_f32(rng.normal(0, 1 / np.sqrt(a), (a, b))), np.zeros(b))
                    for a, b in zip(sizes[:-1], sizes[1:])])

    # ------------------------------------------------------- evaluation
    def forward(self, x: np.ndarray) -> list[np.ndarray]:
        acts, h = [], x
        for w, b in self.layers:
            h = np.tanh(h @ w + b)
            acts.append(h)
        return acts

    # ----------------------------------------------------- structure edits
    def add_neuron(self, layer: int, rng) -> None:
        w_in, b_in = self.layers[layer]
        w_out, b_out = self.layers[layer + 1]
        col = _f32(rng.normal(0, 1 / np.sqrt(w_in.shape[0]), (w_in.shape[0], 1)))
        self.layers[layer] = (np.hstack([w_in, col]), np.append(b_in, 0.0))
        self.layers[layer + 1] = (np.vstack([w_out, np.zeros((1, w_out.shape[1]))]), b_out)

    def remove_neuron(self, layer: int, neuron: int) -> None:
        w_in, b_in = self.layers[layer]
        w_out, b_out = self.layers[layer + 1]
        self.layers[layer] = (np.delete(w_in, neuron, axis=1), np.delete(b_in, neuron))
        self.layers[layer + 1] = (np.delete(w_out, neuron, axis=0), b_out)

    def add_layer(self, position: int, rng, noise: float = 0.02) -> None:
        """Insert a hidden layer before layer `position` (0 = right after the inputs)."""
        width = self.layers[position][0].shape[0]          # size of the signal entering that point
        w = _f32(np.eye(width) + rng.normal(0, noise, (width, width)))
        self.layers.insert(position, (w, np.zeros(width)))

    def remove_layer(self, layer: int) -> None:
        """Remove hidden layer `layer`, joining its neighbours with the product of their weights."""
        w1, b1 = self.layers[layer]
        w2, b2 = self.layers[layer + 1]
        self.layers[layer:layer + 2] = [(_f32(w1 @ w2), _f32(b1 @ w2 + b2))]

    # ----------------------------------------------------------- packing
    def flat(self) -> np.ndarray:
        return np.concatenate([np.concatenate([w.ravel(), b]) for w, b in self.layers]).astype(np.float32)

    @classmethod
    def from_flat(cls, sizes: list[int], flat: np.ndarray) -> "LayeredGenome":
        layers, o = [], 0
        for a, b in zip(sizes[:-1], sizes[1:]):
            w = flat[o:o + a * b].reshape(a, b).astype(np.float64)
            o += a * b
            layers.append((w, flat[o:o + b].astype(np.float64)))
            o += b
        return cls(layers)


class LayeredPolicy:
    """A batch of LayeredGenomes, evaluated group-by-architecture."""

    kind = "layers"

    def __init__(self, genomes: list[LayeredGenome]):
        self.genomes = genomes
        groups: dict[tuple, list[int]] = {}
        for i, g in enumerate(genomes):
            groups.setdefault(tuple(g.sizes), []).append(i)
        self._groups = []
        for sizes, idx in groups.items():
            ws = [np.stack([genomes[i].layers[l][0] for i in idx]) for l in range(len(sizes) - 1)]
            bs = [np.stack([genomes[i].layers[l][1] for i in idx]) for l in range(len(sizes) - 1)]
            self._groups.append((np.array(idx), ws, bs))

    @property
    def n(self) -> int:
        return len(self.genomes)

    def outputs(self, obs: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n, self.genomes[0].sizes[-1] if self.genomes else 3))
        for idx, ws, bs in self._groups:
            h = obs[idx]
            for w, b in zip(ws, bs):
                h = np.tanh(np.einsum("pi,pio->po", h, w) + b)
            out[idx] = h
        return out

    def act(self, obs: np.ndarray) -> np.ndarray:
        return outputs_to_actions(self.outputs(obs))

    def subset(self, idx) -> "LayeredPolicy":
        return LayeredPolicy([self.genomes[int(i)] for i in np.atleast_1d(idx)])

    def graph(self, i: int, input_labels: list[str] | None = None) -> dict:
        g = self.genomes[i]
        sizes = g.sizes
        nodes, offsets = [], []
        for col, size in enumerate(sizes):
            offsets.append(len(nodes))
            for r in range(size):
                if col == 0:
                    kind, label = "input", (input_labels[r] if input_labels else f"in {r}")
                elif col == len(sizes) - 1:
                    kind, label = "output", OUTPUT_LABELS[r]
                else:
                    kind, label = "hidden", ""
                nodes.append({"col": col, "kind": kind, "label": label})
        edges = [[offsets[l] + a, offsets[l + 1] + b, round(float(w[a, b]), 3)]
                 for l, (w, _) in enumerate(g.layers) for a in range(w.shape[0]) for b in range(w.shape[1])]
        return {"kind": self.kind, "nodes": nodes, "edges": edges}

    def node_values(self, i: int, obs: np.ndarray) -> list[float]:
        return np.concatenate([obs, *self.genomes[i].forward(obs)]).round(3).tolist()
