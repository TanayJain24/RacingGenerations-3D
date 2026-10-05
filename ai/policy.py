"""Policies: a batch of drivers that map observations to actions.

Every algorithm hands the simulator a `Policy`. The simulator, replays and the car
inspector only use this interface, so fixed-topology networks (GA, MAP-Elites) and
evolving-topology networks (NEAT) are interchangeable:

    policy.n                      number of drivers in the batch
    policy.act(obs)               (n, n_inputs) -> (n, 3) [steering -1..1, throttle 0..1, brake 0..1]
    policy.subset(idx)            a Policy with only those drivers
    policy.graph(i)               structure of driver i's network, for drawing:
                                  {"kind": str, "nodes": [{"col", "kind", "label"}], "edges": [[src, dst, weight]]}
                                  nodes are listed column by column; edges index into `nodes`
    policy.node_values(i, obs)    activation of every node of driver i (same order as graph nodes)
"""
from __future__ import annotations

import numpy as np

from ai.driver import outputs_to_actions
from ai.neural_network import NetworkLayout

OUTPUT_LABELS = ["steer", "throttle", "brake", "gear shift"]


class MLPPolicy:
    """Fixed-topology feed-forward networks; one flat weight vector (genome) per driver."""

    kind = "mlp"

    def __init__(self, layout: NetworkLayout, genomes: np.ndarray):
        self.layout = layout
        self.genomes = np.atleast_2d(genomes)

    @property
    def n(self) -> int:
        return len(self.genomes)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return outputs_to_actions(self.layout.forward(self.genomes, obs))

    def subset(self, idx) -> "MLPPolicy":
        return MLPPolicy(self.layout, self.genomes[np.atleast_1d(idx)])

    def graph(self, i: int, input_labels: list[str] | None = None) -> dict:
        sizes = self.layout.sizes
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
        edges = []
        for l, (w, _) in enumerate(self.layout.unpack(self.genomes[i])):
            for a in range(w.shape[0]):
                for b in range(w.shape[1]):
                    edges.append([offsets[l] + a, offsets[l + 1] + b, round(float(w[a, b]), 3)])
        return {"kind": self.kind, "nodes": nodes, "edges": edges}

    def node_values(self, i: int, obs: np.ndarray) -> list[float]:
        acts = self.layout.trace(self.genomes[i], obs)
        return np.concatenate([obs, *acts]).round(3).tolist()


class MultiPolicy:
    """Several policies raced side by side (e.g. best drivers of different NEAT generations)."""

    kind = "multi"

    def __init__(self, policies: list):
        self.policies = policies
        self.offsets = np.cumsum([0] + [p.n for p in policies])

    @property
    def n(self) -> int:
        return int(self.offsets[-1])

    def _locate(self, i: int):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.policies[k], i - int(self.offsets[k])

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.vstack([p.act(obs[a:b]) for p, a, b in zip(self.policies, self.offsets[:-1], self.offsets[1:])])

    def subset(self, idx):
        return MultiPolicy([self._locate(int(i))[0].subset([self._locate(int(i))[1]]) for i in np.atleast_1d(idx)])

    def graph(self, i: int, input_labels=None) -> dict:
        p, j = self._locate(i)
        return p.graph(j, input_labels)

    def node_values(self, i: int, obs: np.ndarray) -> list[float]:
        p, j = self._locate(i)
        return p.node_values(j, obs)


def combine(policies: list):
    """One policy racing all of `policies`; stays an MLPPolicy when possible (fast path)."""
    if all(isinstance(p, MLPPolicy) for p in policies) and len({id(p.layout) for p in policies}) == 1:
        return MLPPolicy(policies[0].layout, np.vstack([p.genomes for p in policies]))
    return MultiPolicy(policies)
