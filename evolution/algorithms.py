"""Search algorithms that the Trainer can run.

An Algorithm owns the population. Each generation the Trainer asks it for a `Policy`
(the batch of drivers to race), races them, and then calls `tell` with their fitness so
the algorithm can breed the next batch.

    alg = make_algorithm(cfg, n_inputs, rng)
    policy = alg.policy()                  # drivers for this generation
    lineage = alg.lineage()                # origin / parents / family hue of each driver
    snap = alg.snapshot()                  # store this generation (to replay it later)
    alg.tell(fitness, info)                # info: {"behaviour": (n, 2), "parts": {...}}
    alg.extra_stats()                      # small dict merged into GenerationStats.extra
    alg.ui_state()                         # optional JSON for the dashboard (e.g. MAP-Elites archive)

Snapshots must be packable into NumPy arrays (`pack_snapshots` / `unpack_snapshots`) and
the algorithm's own state into arrays + a JSON dict (`state_arrays` / `load_state`),
so runs can be saved with `np.savez` (no pickle).
"""
from __future__ import annotations

import numpy as np

from ai.neural_network import NetworkLayout
from ai.policy import MLPPolicy
from config import Config
from evolution.population import ELITE, RANDOM, next_generation_with_lineage
from simulation.race import n_outputs_for

ALGORITHMS = {
    "ga": "Genetic algorithm · fixed network, elitism + tournament selection + crossover + mutation",
    "map_elites": "MAP-Elites · keeps the best driver for every driving style (speed × racing line)",
    "neat": "NEAT · evolves the network's structure (neurons and connections) as well as its weights",
    "layers": "Layer evolution · a layered network that can add and remove whole layers and neurons",
}


def f32(genomes: np.ndarray) -> np.ndarray:
    """Round genomes to float32 precision so stored generations replay bit-for-bit."""
    return genomes.astype(np.float32).astype(np.float64)


def unknown_lineage(n: int) -> dict[str, np.ndarray]:
    return {"origin": np.full(n, -1), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
            "hue": np.linspace(0, 360, n, endpoint=False)}


class Algorithm:
    name = "base"
    uses_layout = False   # True if policies are MLPPolicy over `layout` (genome arrays)

    def __init__(self, cfg: Config, n_inputs: int, rng: np.random.Generator, seed: int | None = None):
        self.cfg = cfg
        self.n_inputs = n_inputs
        self.rng = rng
        self.seed = seed

    # --- required
    def policy(self):
        raise NotImplementedError

    def lineage(self) -> dict[str, np.ndarray]:
        return unknown_lineage(self.policy().n)

    def tell(self, fitness: np.ndarray, info: dict) -> None:
        raise NotImplementedError

    def snapshot(self):
        raise NotImplementedError

    def policy_from_snapshot(self, snap):
        raise NotImplementedError

    def subset_snapshot(self, snap, ids):
        """The snapshot of just these drivers (in this order), for slimmer saves."""
        raise NotImplementedError

    @classmethod
    def pack_snapshots(cls, snaps: list) -> dict[str, np.ndarray]:
        raise NotImplementedError

    @classmethod
    def unpack_snapshots(cls, arrays: dict[str, np.ndarray]) -> list:
        raise NotImplementedError

    # --- optional
    def state_arrays(self) -> tuple[dict[str, np.ndarray], dict]:
        return {}, {}

    def load_state(self, arrays: dict[str, np.ndarray], meta: dict) -> None:
        pass

    def extra_stats(self) -> dict:
        return {}

    def ui_state(self) -> dict | None:
        return None


class GeneticAlgorithm(Algorithm):
    name = "ga"
    uses_layout = True

    def __init__(self, cfg, n_inputs, rng, seed=None):
        super().__init__(cfg, n_inputs, rng, seed)
        self.layout = NetworkLayout(n_inputs, tuple(cfg.network.hidden), n_outputs_for(cfg))
        n = cfg.evolution.population
        self.genomes = f32(self.layout.random_genomes(n, rng))
        self._hue_rng = np.random.default_rng(None if seed is None else seed + 1)
        self._lineage = {"origin": np.full(n, RANDOM), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
                         "hue": self._hue_rng.permutation(np.linspace(0, 360, n, endpoint=False))}

    def policy(self) -> MLPPolicy:
        return MLPPolicy(self.layout, self.genomes)

    def lineage(self):
        return self._lineage

    def tell(self, fitness, info):
        genomes, lin = next_generation_with_lineage(self.genomes, fitness, self.cfg.evolution, self.rng)
        hue = self._lineage["hue"][lin["parent_a"]]
        children = lin["origin"] != ELITE   # elites keep their colour exactly; children drift slightly
        hue = np.where(children, hue + self._hue_rng.normal(0, 4, len(hue)), hue) % 360
        self._lineage = {**lin, "hue": hue}
        self.genomes = f32(genomes)

    def snapshot(self):
        return self.genomes.astype(np.float32)

    def policy_from_snapshot(self, snap):
        return MLPPolicy(self.layout, snap.astype(np.float64))

    def subset_snapshot(self, snap, ids):
        return snap[np.asarray(ids, dtype=int)]

    @classmethod
    def pack_snapshots(cls, snaps):
        return {"genomes": np.concatenate(snaps) if snaps else np.zeros((0, 0), np.float32),
                "sizes": np.array([len(s) for s in snaps], dtype=int)}

    @classmethod
    def unpack_snapshots(cls, arrays):
        sizes = arrays["sizes"]
        if not len(sizes):
            return []
        return np.split(arrays["genomes"], np.cumsum(sizes)[:-1])

    def state_arrays(self):
        return {"genomes": self.genomes, **{f"lin_{k}": v for k, v in self._lineage.items()}}, {}

    def load_state(self, arrays, meta):
        self.genomes = arrays["genomes"]
        if "lin_hue" in arrays:
            self._lineage = {k: arrays[f"lin_{k}"] for k in ("origin", "parent_a", "parent_b", "hue")}
        else:
            self._lineage = unknown_lineage(len(self.genomes))


def make_algorithm(cfg: Config, n_inputs: int, rng: np.random.Generator, seed: int | None = None) -> Algorithm:
    name = cfg.evolution.algorithm
    if name == "ga":
        return GeneticAlgorithm(cfg, n_inputs, rng, seed)
    if name == "map_elites":
        from evolution.map_elites import MapElites
        return MapElites(cfg, n_inputs, rng, seed)
    if name == "neat":
        from evolution.neat import NEAT
        return NEAT(cfg, n_inputs, rng, seed)
    if name == "layers":
        from evolution.layer_evolution import LayerEvolution
        return LayerEvolution(cfg, n_inputs, rng, seed)
    raise KeyError(f"unknown algorithm {name!r}; choose from {list(ALGORITHMS)}")


def algorithm_class(name: str):
    if name == "ga":
        return GeneticAlgorithm
    if name == "map_elites":
        from evolution.map_elites import MapElites
        return MapElites
    if name == "neat":
        from evolution.neat import NEAT
        return NEAT
    if name == "layers":
        from evolution.layer_evolution import LayerEvolution
        return LayerEvolution
    raise KeyError(name)
