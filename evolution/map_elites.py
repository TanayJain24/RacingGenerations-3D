"""MAP-Elites (Mouret & Clune 2015): quality-diversity search over driving styles.

Instead of one population that converges on a single best driver, MAP-Elites keeps an
*archive*: a grid over a 2-D behaviour space (average speed x average distance from
the centre line). Every cell holds the fittest driver ("elite") ever seen with that
driving style. Each generation:

    1. race a batch of drivers                         (`policy()`)
    2. drop each one into its behaviour cell; it stays if the cell was empty or it
       beats the incumbent                              (`tell()`)
    3. breed the next batch: pick uniformly random elites, optionally cross two of them
       (uniform crossover), then mutate (gaussian, or iso+line variation)

The first batch is fully random. Children's parents are archive elites, not cars of
the previous batch, so `lineage()` reports parent_a/parent_b = -1 and exposes the
elite ids in `self.parents` instead.

Cell index = ix * bins_y + iy  (ix: speed bin, iy: offset bin).
"""
from __future__ import annotations

import numpy as np

from ai.neural_network import NetworkLayout
from ai.policy import MLPPolicy
from evolution.algorithms import GeneticAlgorithm, f32
from evolution.crossover import uniform_crossover
from evolution.mutation import gaussian_mutation
from evolution.population import CROSSOVER, ELITE, MUTANT, RANDOM
from simulation.race import n_outputs_for

FINISHED_STATUS = 4      # simulation.environment.FINISHED
HUE_DRIFT = 4.0          # std-dev (degrees) of a child's hue drift away from its parent's


class MapElites(GeneticAlgorithm):
    """Fixed-topology MLP drivers + a behaviour-grid archive of elites.

    Inherits `policy`, `snapshot`, `policy_from_snapshot`, `pack_snapshots` and
    `unpack_snapshots` from GeneticAlgorithm (float32 genome arrays per generation).
    """
    name = "map_elites"
    uses_layout = True

    # "gaussian": child = mutate(elite [x crossover]);  "iso_line": Vassiliades & Mouret 2018
    variation = "gaussian"
    iso_sigma = 0.01
    line_sigma = 0.2

    def __init__(self, cfg, n_inputs, rng, seed=None):
        # deliberately skip GeneticAlgorithm.__init__ (it would build a GA population)
        super(GeneticAlgorithm, self).__init__(cfg, n_inputs, rng, seed)
        me = cfg.map_elites
        self.layout = NetworkLayout(n_inputs, tuple(cfg.network.hidden), n_outputs_for(cfg))
        self.bins = (int(me.bins[0]), int(me.bins[1]))
        self.speed_range = (float(me.speed_range[0]), float(me.speed_range[1]))
        self.offset_range = (float(me.offset_range[0]), float(me.offset_range[1]))
        self.n_cells = self.bins[0] * self.bins[1]
        f = cfg.fitness
        # lowest possible fitness: every penalty at its maximum and no reward at all
        self.min_fitness = -(f.crash_penalty + f.stuck_penalty + 2 * f.steering_penalty + f.brake_penalty)

        # a private generator (seeded from the trainer's) whose state is saved, so resumes are exact
        self._rng = np.random.default_rng(int(rng.integers(2 ** 63)))
        self.generation = 1          # generation number of the batch being evaluated
        self._next_id = 0

        P = self.n_cells
        self.arc_genomes = np.zeros((P, self.layout.n_params))
        self.arc_fitness = np.full(P, -np.inf)
        self.arc_behaviour = np.full((P, 2), np.nan)
        self.arc_hue = np.zeros(P)
        self.arc_found = np.zeros(P, dtype=int)
        self.arc_ids = np.full(P, -1, dtype=int)
        self.arc_finished = np.full(P, -1, dtype=int)   # -1 unknown, 0 no, 1 yes

        n = int(me.random_init) if me.random_init and me.random_init > 0 else cfg.evolution.population
        self.genomes = f32(self.layout.random_genomes(n, self._rng))
        self.parents = np.full((n, 2), -1, dtype=int)   # elite ids of each car's parents
        self.parent_cells = np.full((n, 2), -1, dtype=int)
        self._origin = np.full(n, RANDOM)
        self._hue = self._rng.permutation(np.linspace(0, 360, n, endpoint=False))

    # ------------------------------------------------------------ behaviour grid

    def cell_of(self, behaviour: np.ndarray) -> np.ndarray:
        """(n, 2) behaviours -> (n,) cell indices; out-of-range values clip to edge cells."""
        b = np.nan_to_num(np.atleast_2d(np.asarray(behaviour, dtype=float)), nan=0.0)
        idx = []
        for d, (lo, hi) in enumerate((self.speed_range, self.offset_range)):
            nb = self.bins[d]
            t = (b[:, d] - lo) / max(hi - lo, 1e-12)
            idx.append(np.clip(np.floor(t * nb).astype(int), 0, nb - 1))
        return idx[0] * self.bins[1] + idx[1]

    def cell_xy(self, cell) -> tuple[int, int]:
        return int(cell) // self.bins[1], int(cell) % self.bins[1]

    @property
    def occupied(self) -> np.ndarray:
        return np.flatnonzero(self.arc_ids >= 0)

    # ------------------------------------------------------------------ lineage

    def lineage(self):
        n = len(self.genomes)
        if len(self._hue) != n:   # genomes replaced from outside (e.g. Trainer.genomes setter)
            return {"origin": np.full(n, -1), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
                    "hue": np.linspace(0, 360, n, endpoint=False)}
        return {"origin": self._origin.copy(), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
                "hue": self._hue.copy()}

    # --------------------------------------------------------------------- tell

    def tell(self, fitness, info):
        fitness = np.nan_to_num(np.asarray(fitness, dtype=float), nan=-np.inf)
        n = len(fitness)
        behaviour = np.asarray(info.get("behaviour", np.zeros((n, 2))), dtype=float)
        finished = self._finished(info.get("results"), n)
        hue = self._hue if len(self._hue) == n else np.linspace(0, 360, n, endpoint=False)
        self.insert(self.genomes[:n], fitness, behaviour, hue, finished)
        self.generation += 1
        self._breed(self.cfg.evolution.population)

    @staticmethod
    def _finished(results, n) -> np.ndarray:
        if not results:
            return np.full(n, -1, dtype=int)
        fin = np.all([np.asarray(r.status) == FINISHED_STATUS for r in results], axis=0)
        return fin.astype(int)

    def insert(self, genomes, fitness, behaviour, hue, finished=None) -> np.ndarray:
        """Add evaluated drivers to the archive. Returns a bool mask of who became an elite."""
        n = len(fitness)
        finished = np.full(n, -1, dtype=int) if finished is None else np.asarray(finished, dtype=int)
        cells = self.cell_of(behaviour)
        added = np.zeros(n, dtype=bool)
        # best of the batch per cell (first wins ties), then challenge the incumbent
        order = np.lexsort((np.arange(n), -fitness))
        seen = set()
        for i in order:
            c = int(cells[i])
            if c in seen:
                continue
            seen.add(c)
            if not np.isfinite(fitness[i]):
                continue
            if self.arc_ids[c] < 0 or fitness[i] > self.arc_fitness[c]:
                self.arc_genomes[c] = genomes[i]
                self.arc_fitness[c] = fitness[i]
                self.arc_behaviour[c] = behaviour[i]
                self.arc_hue[c] = hue[i] % 360
                self.arc_found[c] = self.generation
                self.arc_ids[c] = self._next_id
                self.arc_finished[c] = finished[i]
                self._next_id += 1
                added[i] = True
        return added

    def _breed(self, n: int) -> None:
        occ = self.occupied
        rng = self._rng
        if not len(occ):    # nothing valid yet: start over with random drivers
            self.genomes = f32(self.layout.random_genomes(n, rng))
            self.parents = np.full((n, 2), -1, dtype=int)
            self.parent_cells = np.full((n, 2), -1, dtype=int)
            self._origin = np.full(n, RANDOM)
            self._hue = rng.permutation(np.linspace(0, 360, n, endpoint=False))
            return
        ev = self.cfg.evolution
        ca = occ[rng.integers(len(occ), size=n)]
        cb = occ[rng.integers(len(occ), size=n)]
        a, b = self.arc_genomes[ca], self.arc_genomes[cb]
        if self.variation == "iso_line":
            children = (a + rng.normal(0, self.iso_sigma, a.shape)
                        + rng.normal(0, self.line_sigma, (n, 1)) * (b - a))
            cross = np.ones(n, dtype=bool)
        else:
            cross = (rng.random(n) < ev.crossover_rate) & (len(occ) > 1)
            children = a.copy()
            if cross.any():
                children[cross] = uniform_crossover(a[cross], b[cross], rng)
            children = gaussian_mutation(children, ev.mutation_rate, ev.mutation_strength, rng)
        self.genomes = f32(children)
        self.parent_cells = np.column_stack([ca, np.where(cross, cb, -1)])
        self.parents = np.column_stack([self.arc_ids[ca], np.where(cross, self.arc_ids[cb], -1)])
        self._origin = np.where(cross, CROSSOVER, MUTANT)
        self._hue = (self.arc_hue[ca] + rng.normal(0, HUE_DRIFT, n)) % 360

    # ------------------------------------------------------------- replay / UI

    def _check_cells(self, cells) -> np.ndarray:
        cells = np.atleast_1d(np.asarray(cells, dtype=int))
        if np.any((cells < 0) | (cells >= self.n_cells)) or np.any(self.arc_ids[cells] < 0):
            raise IndexError(f"archive cells {cells.tolist()} are not all occupied")
        return cells

    def archive_policy(self, cell_indices) -> MLPPolicy:
        cells = self._check_cells(cell_indices)
        return MLPPolicy(self.layout, self.arc_genomes[cells].copy())

    def archive_lineage(self, cell_indices) -> dict:
        cells = self._check_cells(cell_indices)
        n = len(cells)
        return {"origin": np.full(n, ELITE), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
                "hue": self.arc_hue[cells].copy(), "id": self.arc_ids[cells].copy(),
                "cell": cells.copy(), "fitness": self.arc_fitness[cells].copy(),
                "behaviour": self.arc_behaviour[cells].copy(), "found": self.arc_found[cells].copy()}

    def coverage(self) -> float:
        return len(self.occupied) / self.n_cells

    def qd_score(self) -> float:
        occ = self.occupied
        return float(np.sum(self.arc_fitness[occ] - self.min_fitness)) if len(occ) else 0.0

    def best_cell(self) -> int | None:
        occ = self.occupied
        return int(occ[np.argmax(self.arc_fitness[occ])]) if len(occ) else None

    def extra_stats(self):
        best = self.best_cell()
        return {"archive_size": int(len(self.occupied)), "coverage": float(self.coverage()),
                "qd_score": self.qd_score(),
                "archive_best": float(self.arc_fitness[best]) if best is not None else float("nan")}

    def ui_state(self):
        cells = []
        for c in self.occupied:
            ix, iy = self.cell_xy(c)
            fin = int(self.arc_finished[c])
            cells.append({"cell": int(c), "ix": ix, "iy": iy, "fitness": float(self.arc_fitness[c]),
                          "speed": float(self.arc_behaviour[c, 0]), "offset": float(self.arc_behaviour[c, 1]),
                          "found": int(self.arc_found[c]), "hue": float(self.arc_hue[c]),
                          "id": int(self.arc_ids[c]), "finished": None if fin < 0 else bool(fin)})
        return {"kind": "map_elites", "bins": list(self.bins),
                "x": {"label": "average speed (m/s)", "range": list(self.speed_range)},
                "y": {"label": "distance from centre line (× half-width)", "range": list(self.offset_range)},
                "cells": cells, "coverage": float(self.coverage()), "qd_score": self.qd_score(),
                "best_cell": self.best_cell()}

    # ------------------------------------------------------------- save / load

    def state_arrays(self):
        occ = self.occupied
        arrays = {
            "genomes": self.genomes, "origin": self._origin, "hue": self._hue,
            "parents": self.parents, "parent_cells": self.parent_cells,
            "arc_cells": occ, "arc_genomes": self.arc_genomes[occ], "arc_fitness": self.arc_fitness[occ],
            "arc_behaviour": self.arc_behaviour[occ], "arc_hue": self.arc_hue[occ],
            "arc_found": self.arc_found[occ], "arc_ids": self.arc_ids[occ],
            "arc_finished": self.arc_finished[occ],
        }
        meta = {"generation": self.generation, "next_id": self._next_id, "variation": self.variation,
                "bins": list(self.bins), "rng": self._rng.bit_generator.state}
        return arrays, meta

    def load_state(self, arrays, meta):
        if meta.get("bins") and tuple(meta["bins"]) != self.bins:
            raise ValueError(f"saved archive has bins {meta['bins']}, config has {list(self.bins)}")
        self.genomes = np.asarray(arrays["genomes"], dtype=np.float64)
        n = len(self.genomes)
        self._origin = np.asarray(arrays.get("origin", np.full(n, -1)))
        self._hue = np.asarray(arrays.get("hue", np.linspace(0, 360, n, endpoint=False)), dtype=float)
        self.parents = np.asarray(arrays.get("parents", np.full((n, 2), -1)), dtype=int).reshape(n, 2)
        self.parent_cells = np.asarray(arrays.get("parent_cells", np.full((n, 2), -1)), dtype=int).reshape(n, 2)
        P = self.n_cells
        self.arc_genomes = np.zeros((P, self.layout.n_params))
        self.arc_fitness = np.full(P, -np.inf)
        self.arc_behaviour = np.full((P, 2), np.nan)
        self.arc_hue = np.zeros(P)
        self.arc_found = np.zeros(P, dtype=int)
        self.arc_ids = np.full(P, -1, dtype=int)
        self.arc_finished = np.full(P, -1, dtype=int)
        occ = np.asarray(arrays.get("arc_cells", np.zeros(0, int)), dtype=int)
        if len(occ):
            self.arc_genomes[occ] = arrays["arc_genomes"]
            self.arc_fitness[occ] = arrays["arc_fitness"]
            self.arc_behaviour[occ] = arrays["arc_behaviour"]
            self.arc_hue[occ] = arrays["arc_hue"]
            self.arc_found[occ] = arrays["arc_found"]
            self.arc_ids[occ] = arrays["arc_ids"]
            self.arc_finished[occ] = arrays["arc_finished"]
        self.generation = int(meta.get("generation", self.generation))
        self._next_id = int(meta.get("next_id", int(self.arc_ids.max()) + 1))
        self.variation = meta.get("variation", self.variation)
        if "rng" in meta:
            self._rng.bit_generator.state = meta["rng"]
