"""Layer evolution: a genetic algorithm whose drivers can grow or shrink their brains.

Every driver is a layered tanh network (inputs -> hidden layers -> 3 outputs), but unlike
the plain GA the *shape* is part of the genome. Each child is a copy of a parent with:

    weight mutation        every child (same gaussian mutation as the GA)
    add a neuron           to a random hidden layer           (add_neuron_rate)
    remove a neuron        from a random hidden layer          (remove_neuron_rate)
    add a layer            anywhere, initialised near identity (add_layer_rate)
    remove a layer         splicing its neighbours together    (remove_layer_rate)

Crossover only happens between parents with the same shape. Selection ranks drivers by
fitness minus a small complexity penalty per parameter, so extra neurons and layers only
survive if they actually help.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ai.layered_network import LayeredGenome, LayeredPolicy, _f32
from evolution.algorithms import Algorithm
from evolution.population import CROSSOVER, ELITE, MUTANT, RANDOM
from evolution.selection import rank, tournament
from simulation.race import n_outputs_for



class LayerEvolution(Algorithm):
    name = "layers"

    def __init__(self, cfg, n_inputs, rng, seed=None):
        super().__init__(cfg, n_inputs, rng, seed)
        self._rng = np.random.default_rng(rng.integers(2**63))
        n = cfg.evolution.population
        hidden = tuple(int(h) for h in cfg.layers.initial_hidden)
        self.population = [LayeredGenome.random(n_inputs, hidden, n_outputs_for(cfg), self._rng) for _ in range(n)]
        self._lineage = {"origin": np.full(n, RANDOM), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
                         "hue": self._rng.permutation(np.linspace(0, 360, n, endpoint=False))}
        self.events = Counter()        # structural mutations made when breeding the current population
        self._arch_best: dict[tuple, float] = {}   # best fitness per shape in the last evaluated generation

    # ------------------------------------------------------------ interface
    def policy(self) -> LayeredPolicy:
        return LayeredPolicy(self.population)

    def lineage(self):
        return self._lineage

    def tell(self, fitness, info):
        ev, lc, rng = self.cfg.evolution, self.cfg.layers, self._rng
        sizes = np.array([g.n_params for g in self.population])
        self._arch_best = {}
        for g, f in zip(self.population, fitness):
            key = tuple(g.sizes)
            self._arch_best[key] = max(self._arch_best.get(key, -np.inf), float(f))
        score = np.asarray(fitness) - lc.complexity_penalty * sizes
        order = rank(score)
        n_new = ev.population
        n_elite = min(ev.elite, n_new, len(self.population))
        survivors = order[:max(n_elite, 2, int(round(ev.survivor_frac * len(self.population))))]

        children, origin, pa, pb = [], [], [], []
        for i in order[:n_elite]:
            children.append(self.population[i].copy())
            origin.append(ELITE), pa.append(i), pb.append(-1)
        self.events = Counter()
        for _ in range(n_new - n_elite):
            a = int(tournament(survivors, score, 1, ev.tournament, rng)[0])
            child = self.population[a].copy()
            b = -1
            if rng.random() < ev.crossover_rate:
                b = int(tournament(survivors, score, 1, ev.tournament, rng)[0])
                if self.population[b].sizes == child.sizes and b != a:
                    for l, ((wa, ba), (wb, bb)) in enumerate(zip(child.layers, self.population[b].layers)):
                        child.layers[l] = (np.where(rng.random(wa.shape) < 0.5, wa, wb),
                                           np.where(rng.random(ba.shape) < 0.5, ba, bb))
                else:
                    b = -1
            self._mutate_weights(child)
            self._mutate_structure(child)
            children.append(child)
            origin.append(CROSSOVER if b >= 0 else MUTANT), pa.append(a), pb.append(b)

        pa = np.array(pa)
        hue = self._lineage["hue"][pa]
        drift = np.array([o != ELITE for o in origin])
        hue = np.where(drift, hue + rng.normal(0, 4, len(hue)), hue) % 360
        self._lineage = {"origin": np.array(origin), "parent_a": pa, "parent_b": np.array(pb), "hue": hue}
        self.population = children

    def _mutate_weights(self, g: LayeredGenome) -> None:
        ev, rng = self.cfg.evolution, self._rng
        for l, (w, b) in enumerate(g.layers):
            mw = rng.random(w.shape) < ev.mutation_rate
            mb = rng.random(b.shape) < ev.mutation_rate
            g.layers[l] = (_f32(w + mw * rng.normal(0, ev.mutation_strength, w.shape)),
                           _f32(b + mb * rng.normal(0, ev.mutation_strength, b.shape)))

    def _mutate_structure(self, g: LayeredGenome) -> None:
        lc, rng = self.cfg.layers, self._rng
        n_hidden = len(g.hidden)
        if n_hidden and rng.random() < lc.add_neuron_rate:
            layer = int(rng.integers(n_hidden))
            if g.hidden[layer] < lc.max_neurons:
                g.add_neuron(layer, rng)
                self.events["add neuron"] += 1
        if n_hidden and rng.random() < lc.remove_neuron_rate:
            layer = int(rng.integers(n_hidden))
            if g.hidden[layer] > 1:
                g.remove_neuron(layer, int(rng.integers(g.hidden[layer])))
                self.events["remove neuron"] += 1
        if len(g.hidden) < lc.max_layers and rng.random() < lc.add_layer_rate:
            position = int(rng.integers(len(g.layers)))          # before any layer, incl. the output layer
            if g.layers[position][0].shape[0] <= lc.max_neurons:
                g.add_layer(position, rng)
                self.events["add layer"] += 1
        if len(g.hidden) > max(0, lc.min_layers) and rng.random() < lc.remove_layer_rate:
            g.remove_layer(int(rng.integers(len(g.hidden))))
            self.events["remove layer"] += 1

    # -------------------------------------------------------------- snapshots
    @staticmethod
    def _pack(genomes: list[LayeredGenome], max_layers: int = 8) -> dict[str, np.ndarray]:
        shapes = np.zeros((len(genomes), max_layers + 1), dtype=np.int16)   # [n_hidden, h1, h2, ...]
        for i, g in enumerate(genomes):
            shapes[i, 0] = len(g.hidden)
            shapes[i, 1:1 + len(g.hidden)] = g.hidden
        flats = [g.flat() for g in genomes]
        return {"shapes": shapes, "weights": np.concatenate(flats) if flats else np.zeros(0, np.float32),
                "lengths": np.array([len(f) for f in flats], dtype=np.int32)}

    def _unpack(self, d: dict[str, np.ndarray]) -> list[LayeredGenome]:
        out, o = [], 0
        for shape, length in zip(d["shapes"], d["lengths"]):
            hidden = [int(h) for h in shape[1:1 + int(shape[0])]]
            out.append(LayeredGenome.from_flat([self.n_inputs, *hidden, n_outputs_for(self.cfg)], d["weights"][o:o + length]))
            o += int(length)
        return out

    def snapshot(self):
        return self._pack(self.population)

    def policy_from_snapshot(self, snap):
        return LayeredPolicy(self._unpack(snap))

    def subset_snapshot(self, snap, ids):
        ids = np.asarray(ids, dtype=int)
        starts = np.concatenate([[0], np.cumsum(snap["lengths"])])
        return {"shapes": snap["shapes"][ids], "lengths": snap["lengths"][ids],
                "weights": np.concatenate([snap["weights"][starts[i]:starts[i + 1]] for i in ids])
                if len(ids) else np.zeros(0, np.float32)}

    @classmethod
    def pack_snapshots(cls, snaps):
        if not snaps:
            return {"shapes": np.zeros((0, 9), np.int16), "weights": np.zeros(0, np.float32),
                    "lengths": np.zeros(0, np.int32), "pop": np.zeros(0, int)}
        return {"shapes": np.concatenate([s["shapes"] for s in snaps]),
                "weights": np.concatenate([s["weights"] for s in snaps]),
                "lengths": np.concatenate([s["lengths"] for s in snaps]),
                "pop": np.array([len(s["lengths"]) for s in snaps], dtype=int)}

    @classmethod
    def unpack_snapshots(cls, arrays):
        snaps, o, w = [], 0, 0
        for n in arrays.get("pop", []):
            lengths = arrays["lengths"][o:o + n]
            total = int(lengths.sum())
            snaps.append({"shapes": arrays["shapes"][o:o + n], "lengths": lengths,
                          "weights": arrays["weights"][w:w + total]})
            o, w = o + int(n), w + total
        return snaps

    def state_arrays(self):
        packed = self._pack(self.population)
        return ({**{f"pop_{k}": v for k, v in packed.items()}, **{f"lin_{k}": v for k, v in self._lineage.items()}},
                {"rng": self._rng.bit_generator.state})

    def load_state(self, arrays, meta):
        self.population = self._unpack({k[4:]: v for k, v in arrays.items() if k.startswith("pop_")})
        self._lineage = {k: arrays[f"lin_{k}"] for k in ("origin", "parent_a", "parent_b", "hue")}
        if meta.get("rng"):
            self._rng.bit_generator.state = meta["rng"]

    # ----------------------------------------------------------------- views
    def extra_stats(self):
        hidden = [g.hidden for g in self.population]
        return {"avg_layers": float(np.mean([len(h) for h in hidden])),
                "avg_neurons": float(np.mean([sum(h) for h in hidden])),
                "avg_params": float(np.mean([g.n_params for g in self.population])),
                "architectures": len(set(hidden)),
                "mutations": dict(self.events)}

    def ui_state(self):
        counts = Counter(tuple(g.sizes) for g in self.population)
        stats = self.extra_stats()
        return {"kind": "layers", **stats, "shape_count": stats["architectures"],
                "architectures": [{"sizes": list(s), "count": c, "best_fitness": self._arch_best.get(s)}
                                  for s, c in counts.most_common(12)]}
