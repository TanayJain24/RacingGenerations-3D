"""NEAT: NeuroEvolution of Augmenting Topologies (Stanley & Miikkulainen, 2002).

Networks start minimal (a few direct input -> output connections) and grow hidden
neurons and connections through mutation. The pieces:

* Genomes are lists of connection genes (in, out, weight, enabled, innovation number)
  plus a list of hidden node ids. Node ids: inputs 0..n-1, bias n, outputs n+1..n+3,
  hidden nodes from n+4 upwards.
* Innovation numbers are global: the same structural change (connection a -> b, or
  splitting connection #k) always gets the same innovation / node id, so genes of
  different genomes can be lined up for crossover and for measuring distance.
* Speciation: genomes closer than `compat_threshold` (δ = c_e·E/N + c_d·D/N + c_w·W̄) to a
  species' representative join it. The threshold is nudged so the number of species
  stays near a target (≈ population / 10, at most 10).
* Explicit fitness sharing: each species gets offspring in proportion to the mean of
  its members' (shifted, positive) fitness. Species that have not improved for
  `stagnation` generations are removed (never the one holding the best driver).
* Reproduction inside a species: the champion of every species with >= 5 members is
  copied unchanged (and the overall best always is); the rest are children of the top
  `survival_threshold` fraction, by crossover (genes lined up by innovation number) or
  cloning, followed by mutation (weights, add connection, add node, toggle).

Networks are feed-forward only (a connection that would close a cycle is never added)
and are evaluated in a batch by `ai.neat_network.NEATPolicy`.
"""
from __future__ import annotations

import math

import numpy as np

from ai.neat_network import NEATPolicy, empty_nets
from evolution.algorithms import Algorithm
from evolution.population import CROSSOVER, ELITE, MUTANT, RANDOM
from simulation.race import n_outputs_for

WEIGHT_LIMIT = 8.0
GOLDEN_ANGLE = 137.508


def f32(x):
    return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)


class Genome:
    """Connection genes sorted by innovation number, plus hidden node ids."""

    __slots__ = ("hidden", "inn", "src", "dst", "w", "en")

    def __init__(self, hidden, inn, src, dst, w, en):
        self.hidden = np.asarray(hidden, dtype=np.int64)
        self.inn = np.asarray(inn, dtype=np.int64)
        self.src = np.asarray(src, dtype=np.int64)
        self.dst = np.asarray(dst, dtype=np.int64)
        self.w = np.asarray(w, dtype=np.float64)
        self.en = np.asarray(en, dtype=bool)

    def copy(self) -> "Genome":
        return Genome(self.hidden.copy(), self.inn.copy(), self.src.copy(), self.dst.copy(),
                      self.w.copy(), self.en.copy())

    def sort(self) -> None:
        o = np.argsort(self.inn, kind="stable")
        self.inn, self.src, self.dst, self.w, self.en = self.inn[o], self.src[o], self.dst[o], self.w[o], self.en[o]

    def add(self, inn: int, src: int, dst: int, w: float, en: bool = True) -> None:
        self.inn = np.append(self.inn, inn)
        self.src = np.append(self.src, src)
        self.dst = np.append(self.dst, dst)
        self.w = np.append(self.w, w)
        self.en = np.append(self.en, en)
        self.sort()

    @property
    def n_conn(self) -> int:
        return len(self.inn)

    def reaches(self, start: int, target: int) -> bool:
        """Is there a path start -> ... -> target (over all genes, enabled or not)?"""
        if start == target:
            return True
        adj: dict[int, list[int]] = {}
        for a, b in zip(self.src.tolist(), self.dst.tolist()):
            adj.setdefault(a, []).append(b)
        stack, seen = [start], {start}
        while stack:
            for nxt in adj.get(stack.pop(), ()):
                if nxt == target:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def is_acyclic(self) -> bool:
        nodes = set(self.src.tolist()) | set(self.dst.tolist())
        indeg = {n: 0 for n in nodes}
        adj: dict[int, list[int]] = {}
        for a, b in zip(self.src.tolist(), self.dst.tolist()):
            adj.setdefault(a, []).append(b)
            indeg[b] += 1
        queue = [n for n, d in indeg.items() if d == 0]
        seen = 0
        while queue:
            n = queue.pop()
            seen += 1
            for m in adj.get(n, ()):
                indeg[m] -= 1
                if indeg[m] == 0:
                    queue.append(m)
        return seen == len(nodes)


class Species:
    __slots__ = ("id", "hue", "created", "best", "last_improved", "rep", "members")

    def __init__(self, sid: int, hue: float, created: int, rep: Genome | None = None):
        self.id = sid
        self.hue = float(hue) % 360
        self.created = created
        self.best = -np.inf
        self.last_improved = created
        self.rep = rep
        self.members: list[int] = []


class NEAT(Algorithm):
    name = "neat"
    uses_layout = False

    def __init__(self, cfg, n_inputs, rng, seed=None):
        super().__init__(cfg, n_inputs, rng, seed)
        self.nc = cfg.neat
        self.bias = n_inputs
        self.n_out = n_outputs_for(cfg)
        self.outputs = np.arange(n_inputs + 1, n_inputs + 1 + self.n_out)
        self.next_node = n_inputs + 1 + self.n_out
        self.innovations: dict[tuple[int, int], int] = {}
        self.splits: dict[int, int] = {}       # innovation of a split connection -> its new node id
        self.next_inn = 0
        self.species: dict[int, Species] = {}
        self.next_species = 0
        self.threshold = float(self.nc.compat_threshold)
        self._prev_species: int | None = None
        self.generation = 1
        self.fitness: np.ndarray | None = None
        self._policy: NEATPolicy | None = None

        n = cfg.evolution.population
        self.population = [self._random_genome() for _ in range(n)]
        self.species_of = self._speciate(self.population, [None] * n)
        self._lineage = {"origin": np.full(n, RANDOM), "parent_a": np.full(n, -1), "parent_b": np.full(n, -1),
                         "hue": self._hues()}

    # ------------------------------------------------------------ innovation

    def _innovation(self, src: int, dst: int) -> int:
        key = (int(src), int(dst))
        if key not in self.innovations:
            self.innovations[key] = self.next_inn
            self.next_inn += 1
        return self.innovations[key]

    def _random_genome(self) -> Genome:
        srcs = np.arange(self.n_inputs + 1)
        pairs = [(s, o) for s in srcs for o in self.outputs]
        keep = self.rng.random(len(pairs)) < self.nc.initial_connection_prob
        if not keep.any():
            keep[self.rng.integers(len(pairs))] = True
        pairs = [p for p, k in zip(pairs, keep) if k]
        g = Genome([], [self._innovation(s, d) for s, d in pairs], [s for s, _ in pairs], [d for _, d in pairs],
                   f32(self.rng.normal(0, 1, len(pairs))), np.ones(len(pairs), bool))
        g.sort()
        return g

    # ------------------------------------------------------------- mutation

    def mutate(self, g: Genome) -> Genome:
        nc, rng = self.nc, self.rng
        if g.n_conn and rng.random() < nc.weight_mutate_rate:
            replace = rng.random(g.n_conn) < nc.weight_replace_rate
            w = np.where(replace, rng.normal(0, 1, g.n_conn), g.w + rng.normal(0, nc.weight_perturb_strength, g.n_conn))
            g.w = f32(np.clip(w, -WEIGHT_LIMIT, WEIGHT_LIMIT))
        if rng.random() < nc.add_node_rate:
            self.add_node(g)
        if rng.random() < nc.add_connection_rate:
            self.add_connection(g)
        if g.n_conn and rng.random() < nc.toggle_rate:
            i = rng.integers(g.n_conn)
            g.en[i] = ~g.en[i]
        return g

    def add_node(self, g: Genome) -> bool:
        """Split a random enabled connection a->b into a->new (weight 1) and new->b (old weight)."""
        enabled = np.flatnonzero(g.en)
        if not len(enabled) or len(g.hidden) >= self.nc.max_nodes:
            return False
        i = int(self.rng.choice(enabled))
        a, b, w, inn = int(g.src[i]), int(g.dst[i]), float(g.w[i]), int(g.inn[i])
        node = self.splits.get(inn)
        if node is None or node in g.hidden:
            node = self.next_node
            self.next_node += 1
            self.splits.setdefault(inn, node)
        g.en[i] = False
        g.hidden = np.append(g.hidden, node)
        g.add(self._innovation(a, node), a, node, 1.0)
        g.add(self._innovation(node, b), node, b, w)
        return True

    def add_connection(self, g: Genome, tries: int = 20) -> bool:
        """Connect two unconnected nodes (input/bias/hidden -> hidden/output) without making a cycle."""
        sources = np.concatenate([np.arange(self.n_inputs + 1), g.hidden])
        targets = np.concatenate([self.outputs, g.hidden])
        existing = set(zip(g.src.tolist(), g.dst.tolist()))
        for _ in range(tries):
            a, b = int(self.rng.choice(sources)), int(self.rng.choice(targets))
            if a == b or (a, b) in existing or g.reaches(b, a):
                continue
            g.add(self._innovation(a, b), a, b, float(f32(self.rng.normal(0, 1))))
            return True
        return False

    # ------------------------------------------------------------ crossover

    def crossover(self, a: Genome, b: Genome, fa: float, fb: float) -> Genome:
        """Matching genes from a random parent; disjoint/excess genes from the fitter parent."""
        if fb > fa:
            a, b = b, a
        child = a.copy()
        _, ia, ib = np.intersect1d(a.inn, b.inn, assume_unique=True, return_indices=True)
        if len(ia):
            take_b = self.rng.random(len(ia)) < 0.5
            child.w[ia[take_b]] = b.w[ib[take_b]]
            either_off = ~a.en[ia] | ~b.en[ib]
            child.en[ia] = np.where(either_off, self.rng.random(len(ia)) >= 0.75, True)
        return child

    # ----------------------------------------------------------- speciation

    def distance(self, a: Genome, b: Genome) -> float:
        na, nb = a.n_conn, b.n_conn
        if na == 0 and nb == 0:
            return 0.0
        if na == 0 or nb == 0:
            return self.nc.c_excess * 1.0
        _, ia, ib = np.intersect1d(a.inn, b.inn, assume_unique=True, return_indices=True)
        m = len(ia)
        excess = int((a.inn > b.inn[-1]).sum() + (b.inn > a.inn[-1]).sum())
        disjoint = na + nb - 2 * m - excess
        wbar = float(np.abs(a.w[ia] - b.w[ib]).mean()) if m else 0.0
        n = max(na, nb, 1)
        return self.nc.c_excess * excess / n + self.nc.c_disjoint * disjoint / n + self.nc.c_weight * wbar

    def _target_species(self) -> tuple[int, int]:
        target = int(np.clip(round(self.cfg.evolution.population / 10), 3, 10))
        return max(1, target - 2), target + 2

    def _speciate(self, genomes: list[Genome], parent_species: list[int | None]) -> np.ndarray:
        """Assign genomes to species (existing species' representatives first)."""
        for s in self.species.values():
            s.members = []
        species_of = np.zeros(len(genomes), dtype=np.int64)
        for i, (g, ps) in enumerate(zip(genomes, parent_species)):
            order = list(self.species.values())
            if ps is not None and ps in self.species:
                order.sort(key=lambda s: s.id != ps)
            home = None
            for s in order:
                if s.rep is not None and self.distance(g, s.rep) < self.threshold:
                    home = s
                    break
            if home is None:
                sid = self.next_species
                self.next_species += 1
                if ps is not None and ps in self.species:
                    hue = self.species[ps].hue + self.rng.choice([-1, 1]) * self.rng.uniform(25, 55)
                else:
                    hue = sid * GOLDEN_ANGLE
                home = self.species[sid] = Species(sid, hue, self.generation, rep=g)
            home.members.append(i)
            species_of[i] = home.id
        self.species = {k: s for k, s in self.species.items() if s.members}
        # steer the threshold toward the target species count; hold it while the count is
        # already moving the right way (new species take a few generations to appear/merge)
        lo, hi = self._target_species()
        n, prev = len(self.species), self._prev_species
        if n < lo and (prev is None or n <= prev):
            self.threshold = max(0.3, self.threshold * 0.92)
        elif n > hi and (prev is None or n >= prev):
            self.threshold = min(20.0, self.threshold * 1.08)
        self._prev_species = n
        return species_of

    def _hues(self) -> np.ndarray:
        return np.array([self.species[s].hue for s in self.species_of], dtype=float)

    # --------------------------------------------------------- reproduction

    def _allocate(self, scores: np.ndarray, total: int) -> np.ndarray:
        """Largest-remainder split of `total` offspring in proportion to `scores`."""
        share = scores / scores.sum() * total
        alloc = np.floor(share).astype(int)
        rest = total - alloc.sum()
        if rest > 0:
            alloc[np.argsort(-(share - alloc), kind="stable")[:rest]] += 1
        return alloc

    def tell(self, fitness, info=None):
        nc, rng = self.nc, self.rng
        f = np.asarray(fitness, dtype=float)
        self.fitness = f
        size = self.cfg.evolution.population
        best = int(np.argmax(f))

        # species bookkeeping: best fitness, stagnation, representative = champion
        champions = {}
        for s in self.species.values():
            m = np.array(s.members)
            c = int(m[np.argmax(f[m])])
            champions[s.id] = c
            s.rep = self.population[c]
            if f[c] > s.best:
                s.best = float(f[c])
                s.last_improved = self.generation
        best_sid = int(self.species_of[best])
        alive = [s for s in self.species.values()
                 if s.id == best_sid or self.generation - s.last_improved < nc.stagnation]
        alive.sort(key=lambda s: s.id)

        # explicit fitness sharing on fitness shifted to be positive
        lo, hi = f.min(), f.max()
        shifted = (f - lo) / (hi - lo) + 0.05 if hi > lo else np.ones_like(f)
        scores = np.array([shifted[s.members].mean() for s in alive])
        alloc = self._allocate(scores, size)
        bi = [s.id for s in alive].index(best_sid)
        if alloc[bi] == 0:   # the best driver's species always reproduces
            alloc[np.argmax(alloc)] -= 1
            alloc[bi] = 1

        pools = {}
        for s in alive:
            m = np.array(s.members)
            m = m[np.argsort(-f[m], kind="stable")]
            k = max(2 if len(m) >= 2 else 1, int(math.ceil(nc.survival_threshold * len(m))))
            pools[s.id] = (m, m[:k])

        children, origin, pa, pb, parent_sp = [], [], [], [], []
        for s, n_off in zip(alive, alloc):
            if n_off <= 0:
                continue
            ranked, pool = pools[s.id]
            n_elite = nc.species_elite if len(ranked) >= 5 else 0
            if s.id == best_sid:
                n_elite = max(n_elite, 1)
            n_elite = min(n_elite, n_off, len(ranked))
            for e in ranked[:n_elite]:
                children.append(self.population[e].copy())
                origin.append(ELITE); pa.append(int(e)); pb.append(-1); parent_sp.append(s.id)
            others = [p for sid, (_, p) in pools.items() if sid != s.id]
            for _ in range(n_off - n_elite):
                a = int(rng.choice(pool))
                b = None
                if others and rng.random() < nc.interspecies_rate:
                    b = int(rng.choice(others[rng.integers(len(others))]))
                elif len(pool) >= 2 and rng.random() < nc.crossover_rate:
                    b = int(rng.choice(pool[pool != a]))
                if b is None:
                    child = self.population[a].copy()
                    origin.append(MUTANT); pa.append(a); pb.append(-1)
                else:
                    child = self.crossover(self.population[a], self.population[b], f[a], f[b])
                    origin.append(CROSSOVER); pa.append(a); pb.append(b)
                children.append(self.mutate(child))
                parent_sp.append(s.id)

        # species that did not survive lose their representative before speciating
        alive_ids = {s.id for s in alive}
        self.species = {k: s for k, s in self.species.items() if k in alive_ids}
        self.generation += 1
        self.population = children
        self.species_of = self._speciate(children, parent_sp)
        self._lineage = {"origin": np.array(origin), "parent_a": np.array(pa), "parent_b": np.array(pb),
                         "hue": self._hues()}
        self._policy = None
        self.fitness = None

    # ------------------------------------------------------------- policies

    def compile_genome(self, g: Genome) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """(n_hidden, src slots, dst slots, float32 weights) of the enabled connections."""
        nf = self.n_inputs + 1 + self.n_out
        en = g.en
        src, dst = g.src[en], g.dst[en]
        # hidden nodes in topological order: by longest path from the inputs, then id
        depth = {int(h): 0 for h in g.hidden}
        for _ in range(len(g.hidden) + 1):
            changed = False
            for a, b in zip(src.tolist(), dst.tolist()):
                if b in depth and depth.get(a, 0) + 1 > depth[b]:
                    depth[b] = depth.get(a, 0) + 1
                    changed = True
            if not changed:
                break
        order = sorted(depth, key=lambda h: (depth[h], h))
        slot = {h: nf + k for k, h in enumerate(order)}
        to_slot = np.vectorize(lambda x: slot.get(int(x), int(x)), otypes=[np.int64])
        if len(src):
            src_s, dst_s = to_slot(src), to_slot(dst)
        else:
            src_s = dst_s = np.zeros(0, np.int64)
        return len(order), src_s, dst_s, g.w[en].astype(np.float32)

    def policy_of_genomes(self, genomes: list[Genome]) -> NEATPolicy:
        parts = [self.compile_genome(g) for g in genomes]
        if not parts:
            return NEATPolicy(self.n_inputs, empty_nets(), self.n_out)
        return NEATPolicy(self.n_inputs, {
            "hidden": np.array([p[0] for p in parts], np.int32),
            "count": np.array([len(p[1]) for p in parts], np.int32),
            "src": np.concatenate([p[1] for p in parts]).astype(np.uint16),
            "dst": np.concatenate([p[2] for p in parts]).astype(np.uint16),
            "w": np.concatenate([p[3] for p in parts]).astype(np.float32)}, self.n_out)

    def policy(self) -> NEATPolicy:
        if self._policy is None or self._policy.n != len(self.population):
            self._policy = self.policy_of_genomes(self.population)
        return self._policy

    def lineage(self):
        return self._lineage

    # ------------------------------------------------------------ snapshots

    def snapshot(self) -> dict[str, np.ndarray]:
        return self.policy().to_arrays()

    def policy_from_snapshot(self, snap) -> NEATPolicy:
        return NEATPolicy(self.n_inputs, snap, self.n_out)

    def subset_snapshot(self, snap, ids):
        return self.policy_from_snapshot(snap).subset(list(ids)).to_arrays()

    @classmethod
    def pack_snapshots(cls, snaps):
        if not snaps:
            return {"pop": np.zeros(0, np.int64), **empty_nets()}
        return {"pop": np.array([len(s["hidden"]) for s in snaps], np.int64),
                **{k: np.concatenate([s[k] for s in snaps]) for k in ("hidden", "count", "src", "dst", "w")}}

    @classmethod
    def unpack_snapshots(cls, arrays):
        pop = np.asarray(arrays.get("pop", np.zeros(0, np.int64)), np.int64)
        if not len(pop):
            return []
        g_cut = np.cumsum(pop)
        counts = np.asarray(arrays["count"], np.int64)
        e_cut = np.concatenate([[0], np.cumsum(counts)])[g_cut]
        g_start = np.concatenate([[0], g_cut[:-1]])
        e_start = np.concatenate([[0], e_cut[:-1]])
        out = []
        for gs, ge, es, ee in zip(g_start, g_cut, e_start, e_cut):
            out.append({"hidden": arrays["hidden"][gs:ge], "count": arrays["count"][gs:ge],
                        "src": arrays["src"][es:ee], "dst": arrays["dst"][es:ee], "w": arrays["w"][es:ee]})
        return out

    # ---------------------------------------------------------------- state

    def state_arrays(self):
        pop = self.population
        sp = sorted(self.species.values(), key=lambda s: s.id)
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        arrays = {
            "g_hidden": cat([g.hidden for g in pop], np.int64),
            "g_hidden_count": np.array([len(g.hidden) for g in pop], np.int64),
            "g_inn": cat([g.inn for g in pop], np.int64),
            "g_src": cat([g.src for g in pop], np.int64),
            "g_dst": cat([g.dst for g in pop], np.int64),
            "g_w": cat([g.w for g in pop], np.float64),
            "g_en": cat([g.en for g in pop], bool),
            "g_conn_count": np.array([g.n_conn for g in pop], np.int64),
            "species_of": self.species_of.astype(np.int64),
            "sp_id": np.array([s.id for s in sp], np.int64),
            "sp_hue": np.array([s.hue for s in sp], np.float64),
            "sp_created": np.array([s.created for s in sp], np.int64),
            "sp_best": np.array([s.best for s in sp], np.float64),
            "sp_last_improved": np.array([s.last_improved for s in sp], np.int64),
            "innov_src": np.array([k[0] for k in self.innovations], np.int64),
            "innov_dst": np.array([k[1] for k in self.innovations], np.int64),
            "innov_id": np.array(list(self.innovations.values()), np.int64),
            "split_inn": np.array(list(self.splits), np.int64),
            "split_node": np.array(list(self.splits.values()), np.int64),
            **{f"lin_{k}": np.asarray(v) for k, v in self._lineage.items()},
        }
        meta = {"next_inn": self.next_inn, "next_node": self.next_node, "next_species": self.next_species,
                "generation": self.generation, "threshold": self.threshold,
                "prev_species": self._prev_species}
        return arrays, meta

    def load_state(self, arrays, meta):
        if "g_conn_count" not in arrays:
            return
        hc, cc = arrays["g_hidden_count"], arrays["g_conn_count"]
        hcut, ccut = np.cumsum(hc)[:-1], np.cumsum(cc)[:-1]
        hid = np.split(arrays["g_hidden"], hcut)
        parts = {k: np.split(arrays[f"g_{k}"], ccut) for k in ("inn", "src", "dst", "w", "en")}
        self.population = [Genome(hid[i], *(parts[k][i] for k in ("inn", "src", "dst", "w", "en")))
                           for i in range(len(hc))]
        self.species_of = arrays["species_of"].astype(np.int64)
        self.species = {}
        for sid, hue, created, best, last in zip(arrays["sp_id"], arrays["sp_hue"], arrays["sp_created"],
                                                 arrays["sp_best"], arrays["sp_last_improved"]):
            s = Species(int(sid), float(hue), int(created))
            s.best, s.last_improved = float(best), int(last)
            s.members = np.flatnonzero(self.species_of == sid).tolist()
            s.rep = self.population[s.members[0]] if s.members else None
            self.species[s.id] = s
        self.innovations = {(int(a), int(b)): int(i) for a, b, i in
                            zip(arrays["innov_src"], arrays["innov_dst"], arrays["innov_id"])}
        self.splits = {int(a): int(b) for a, b in zip(arrays["split_inn"], arrays["split_node"])}
        self.next_inn = int(meta["next_inn"])
        self.next_node = int(meta["next_node"])
        self.next_species = int(meta["next_species"])
        self.generation = int(meta["generation"])
        self.threshold = float(meta["threshold"])
        self._prev_species = meta.get("prev_species")
        self._lineage = {k: arrays[f"lin_{k}"] for k in ("origin", "parent_a", "parent_b", "hue")}
        self._policy = None

    # ------------------------------------------------------------ reporting

    def extra_stats(self):
        pop = self.population
        return {"species": len(self.species),
                "avg_hidden_nodes": float(np.mean([len(g.hidden) for g in pop])) if pop else 0.0,
                "avg_connections": float(np.mean([int(g.en.sum()) for g in pop])) if pop else 0.0,
                "compat_threshold": float(self.threshold)}

    def ui_state(self):
        stats = self.extra_stats()
        species = [{"id": int(s.id), "size": len(s.members),
                    "best_fitness": float(s.best) if np.isfinite(s.best) else None,
                    "age": int(self.generation - s.created),
                    "stagnant": int(self.generation - s.last_improved),
                    "hue": round(float(s.hue), 1)}
                   for s in sorted(self.species.values(), key=lambda s: -len(s.members))]
        return {"kind": "neat", "species": species, "avg_hidden_nodes": stats["avg_hidden_nodes"],
                "avg_connections": stats["avg_connections"]}
