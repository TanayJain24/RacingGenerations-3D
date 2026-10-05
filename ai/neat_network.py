"""Batched evaluation of evolved-topology (NEAT) feed-forward networks.

Every network is stored in a compact, purely numeric form (also used for snapshots):

    hidden  (P,)  int32    number of hidden nodes of each network
    count   (P,)  int32    number of (enabled) connections of each network
    src     (E,)  uint16   source node slot of every connection (networks concatenated)
    dst     (E,)  uint16   target node slot
    w       (E,)  float32  weight

Node slots inside one network are [inputs..., bias, steer, throttle, brake, hidden...]
(hidden nodes in topological order). Inputs and the bias (= 1) are clamped; every other
node is tanh(sum of incoming weight * activation).

`NEATPolicy.act` evaluates all networks at once, layer by layer: each node gets a depth
(longest path from an input), and at layer d every connection into a depth-d node is
gathered and summed with `np.bincount`. Each connection is touched once per step, and
every node's sum is taken in that network's own connection order, so a network's output
does not depend on which other networks share the batch (replays are bit-exact).
"""
from __future__ import annotations

import numpy as np

from ai.driver import outputs_to_actions

OUTPUT_LABELS = ["steer", "throttle", "brake", "gear shift"]
N_OUT = 3


def empty_nets() -> dict[str, np.ndarray]:
    return {"hidden": np.zeros(0, np.int32), "count": np.zeros(0, np.int32),
            "src": np.zeros(0, np.uint16), "dst": np.zeros(0, np.uint16), "w": np.zeros(0, np.float32)}


class NEATPolicy:
    kind = "neat"

    def __init__(self, n_inputs: int, nets: dict[str, np.ndarray], n_out: int = N_OUT):
        self.n_inputs = int(n_inputs)
        self.n_out = int(n_out)
        self.nets = {
            "hidden": np.asarray(nets["hidden"], np.int32),
            "count": np.asarray(nets["count"], np.int32),
            "src": np.asarray(nets["src"], np.uint16),
            "dst": np.asarray(nets["dst"], np.uint16),
            "w": np.asarray(nets["w"], np.float32),
        }
        self._compile()

    # ------------------------------------------------------------------ build

    @property
    def n(self) -> int:
        return len(self.nets["hidden"])

    @property
    def n_fixed(self) -> int:
        """Slots before the hidden nodes: inputs + bias + outputs."""
        return self.n_inputs + 1 + self.n_out

    def _compile(self) -> None:
        P, nets = self.n, self.nets
        self.stride = N = self.n_fixed + (int(nets["hidden"].max()) if P else 0)
        self.offsets = np.concatenate([[0], np.cumsum(nets["count"], dtype=np.int64)])
        genome = np.repeat(np.arange(P, dtype=np.int64), nets["count"])
        src = genome * N + nets["src"].astype(np.int64)
        dst = genome * N + nets["dst"].astype(np.int64)
        w = nets["w"].astype(np.float64)

        # depth of every slot = longest path from an input (inputs/bias 0, others >= 1)
        depth = np.ones(P * N, dtype=np.int64)
        depth.reshape(P, N)[:, :self.n_inputs + 1] = 0
        for _ in range(N + 1):
            new = depth.copy()
            np.maximum.at(new, dst, depth[src] + 1)
            if np.array_equal(new, depth):
                break
            depth = new
        else:  # pragma: no cover - only for a cyclic network, which NEAT never builds
            raise ValueError("NEAT network contains a cycle")
        self.depth = depth

        # group the connections by the depth of their target node
        self.layers = []
        edge_depth = depth[dst]
        for d in range(1, int(edge_depth.max()) + 1 if len(dst) else 1):
            sel = edge_depth == d
            if not sel.any():
                continue
            nodes, inv = np.unique(dst[sel], return_inverse=True)
            self.layers.append((src[sel], w[sel], inv, nodes))

    # -------------------------------------------------------------- evaluate

    def _forward(self, obs: np.ndarray) -> np.ndarray:
        """(P, n_inputs) -> (P, stride) activation of every slot."""
        P, N, ni = self.n, self.stride, self.n_inputs
        a = np.zeros((P, N))
        a[:, :ni] = obs
        a[:, ni] = 1.0
        flat = a.reshape(-1)
        for src, w, inv, nodes in self.layers:
            flat[nodes] = np.tanh(np.bincount(inv, weights=flat[src] * w, minlength=len(nodes)))
        return a

    def outputs(self, obs: np.ndarray) -> np.ndarray:
        """(P, n_inputs) -> (P, n_out) raw tanh outputs."""
        ni = self.n_inputs
        return self._forward(obs)[:, ni + 1:ni + 1 + self.n_out]

    def act(self, obs: np.ndarray) -> np.ndarray:
        return outputs_to_actions(self.outputs(obs))

    # ----------------------------------------------------------------- views

    def net(self, i: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """(n_hidden, src, dst, w) of network i."""
        a, b = self.offsets[i], self.offsets[i + 1]
        n = self.nets
        return int(n["hidden"][i]), n["src"][a:b], n["dst"][a:b], n["w"][a:b]

    def subset(self, idx) -> "NEATPolicy":
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        n = self.nets
        if len(idx):
            edges = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in idx]).astype(np.int64)
        else:
            edges = np.zeros(0, np.int64)
        return NEATPolicy(self.n_inputs, {"hidden": n["hidden"][idx], "count": n["count"][idx],
                                          "src": n["src"][edges], "dst": n["dst"][edges], "w": n["w"][edges]}, self.n_out)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.nets.items()}

    def graph(self, i: int, input_labels: list[str] | None = None) -> dict:
        ni, nf = self.n_inputs, self.n_fixed
        h, src, dst, w = self.net(i)
        depth = self.depth[i * self.stride:i * self.stride + nf + h]
        out_col = int(depth[nf:].max()) + 1 if h else 1
        nodes, slot_to_node = [], {}

        def add(slot, col, kind, label):
            slot_to_node[slot] = len(nodes)
            nodes.append({"col": col, "kind": kind, "label": label})

        for s in range(ni):
            add(s, 0, "input", input_labels[s] if input_labels and s < len(input_labels) else f"in {s}")
        add(ni, 0, "input", "bias")
        for col in range(1, out_col):
            for s in range(nf, nf + h):
                if depth[s] == col:
                    add(s, col, "hidden", "")
        for k in range(self.n_out):
            add(ni + 1 + k, out_col, "output", OUTPUT_LABELS[k])
        edges = [[slot_to_node[int(a)], slot_to_node[int(b)], round(float(x), 3)] for a, b, x in zip(src, dst, w)]
        return {"kind": self.kind, "nodes": nodes, "edges": edges}

    def node_values(self, i: int, obs: np.ndarray) -> list[float]:
        """Activation of every node of network i, in `graph(i)` node order."""
        ni, nf = self.n_inputs, self.n_fixed
        h = int(self.nets["hidden"][i])
        a = self.subset([i])._forward(np.asarray(obs, dtype=float).reshape(1, -1))[0]
        depth = self.depth[i * self.stride:i * self.stride + nf + h]
        out_col = int(depth[nf:].max()) + 1 if h else 1
        order = list(range(ni + 1))
        for col in range(1, out_col):
            order += [s for s in range(nf, nf + h) if depth[s] == col]
        order += list(range(ni + 1, nf))
        return a[order].round(3).tolist()
