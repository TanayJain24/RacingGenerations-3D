"""The evolution loop on TORCS.

Same structure as racecar-simulator's Trainer: an Algorithm (GA, MAP-Elites, NEAT, layer
evolution) proposes a population, every driver races in TORCS, fitness is computed from the
race telemetry, and the algorithm breeds the next generation. Races are run by the
`Evaluator` (parallel TORCS containers, ghost cars).

Everything a generation raced is recorded (drivers, fitness, lineage, behaviour, tracks), and
because TORCS is deterministic in lock-step mode, any generation can be raced again exactly.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from config import Config
from evolution.algorithms import algorithm_class, make_algorithm, unknown_lineage
from evolution.population import fitness_components
from simulation.race import CRASHED, FINISHED, STUCK, WRONG_WAY, Outcome, n_inputs_for
from simulation.track_geometry import load_track


@dataclass
class GenerationStats:
    generation: int
    track: str
    best_fitness: float
    avg_fitness: float
    median_fitness: float
    best_lap: float            # nan if nobody finished (averaged over tracks when racing several)
    avg_lap: float
    completion_rate: float
    crash_rate: float
    stuck_rate: float
    best_progress: float       # fraction of the race distance
    avg_progress: float
    population: int
    mutation_rate: float
    mutation_strength: float
    sim_time: float            # race seconds of the longest race
    wall_time: float
    fitness_best: dict = field(default_factory=dict)
    fitness_avg: dict = field(default_factory=dict)
    algorithm: str = "ga"
    tracks: list = field(default_factory=list)
    per_track: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


class Trainer:
    def __init__(self, cfg: Config | None = None, seed: int | None = None, evaluator=None):
        self.cfg = cfg or Config()
        self.seed = seed if seed is not None else self.cfg.evolution.seed
        self.rng = np.random.default_rng(self.seed)
        self.n_inputs = n_inputs_for(self.cfg)
        self._evaluator = evaluator
        self.reset()

    # ----------------------------------------------------------------- setup
    @property
    def evaluator(self):
        if self._evaluator is None:
            from simulation.evaluator import Evaluator
            self._evaluator = Evaluator(self.cfg)
        return self._evaluator

    def reset(self) -> None:
        self.algorithm = make_algorithm(self.cfg, self.n_inputs, self.rng, self.seed)
        self.generation = 1
        self.history: list[GenerationStats] = []
        self.generation_snapshots: list = []
        # car numbers each snapshot holds (None = the whole population); saves keep only the best
        # driver of most generations, see `prune_snapshots`
        self.generation_kept: list[np.ndarray | None] = []
        self.generation_fitness: list[np.ndarray] = []
        self.generation_lineage: list[dict] = []
        self.generation_behaviour: list[np.ndarray] = []
        self.best_index: list[int] = []
        self.best_fitness_ever = -np.inf
        self.best_generation_ever = 0
        self.last_fitness = None
        self.current_tracks: list[str] = self.tracks_for(self.generation)
        self._base_strength = self.cfg.evolution.mutation_strength   # what the user asked for
        self._set_strength = self.cfg.evolution.mutation_strength    # what we last set
        self._stagnant = 0

    @property
    def layout(self):
        return getattr(self.algorithm, "layout", None)

    @property
    def policy(self):
        return self.algorithm.policy()

    @property
    def lineage(self):
        return self.algorithm.lineage()

    def tracks_for(self, generation: int) -> list[str]:
        race = self.cfg.race
        if race.track_mode == "rotate":
            pool_ = list(race.training_tracks)
            k = max(1, getattr(race, "tracks_per_gen", 1))
            return [pool_[(generation - 1 + j) % len(pool_)] for j in range(k)]
        return [race.track]

    # --------------------------------------------------------------- training
    def run_generation(self, on_progress=None) -> GenerationStats:
        t0 = time.perf_counter()
        policy = self.algorithm.policy()
        self.current_tracks = self.tracks_for(self.generation)
        outcomes = []
        for name in self.current_tracks:
            length = load_track(name).length
            runs = self.evaluator.evaluate(policy, name, length, on_progress=on_progress)
            outcomes.append(Outcome(runs, self.cfg, name, length))
        return self._end_generation(outcomes, time.perf_counter() - t0)

    def run(self, generations: int, callback=None) -> list[GenerationStats]:
        out = []
        for _ in range(generations):
            s = self.run_generation()
            out.append(s)
            if callback:
                callback(s)
        return out

    def _end_generation(self, outcomes: list[Outcome], wall: float) -> GenerationStats:
        cfg = self.cfg
        parts_by_track = [fitness_components(o, cfg.fitness) for o in outcomes]
        parts = {k: np.mean([p[k] for p in parts_by_track], axis=0) for k in parts_by_track[0]}
        fitness = sum(parts.values())
        behaviour = np.mean([o.behaviour() for o in outcomes], axis=0)
        self.last_fitness = fitness
        stats = self._stats(outcomes, fitness, wall)
        b = int(np.argmax(fitness))
        stats.fitness_best = {k: float(v[b]) for k, v in parts.items()}
        stats.fitness_avg = {k: float(v.mean()) for k, v in parts.items()}

        self.generation_snapshots.append(self.algorithm.snapshot())
        self.generation_kept.append(None)
        self.generation_fitness.append(fitness.astype(np.float32))
        self.generation_lineage.append({k: np.asarray(v).copy() for k, v in self.algorithm.lineage().items()})
        self.generation_behaviour.append(behaviour.astype(np.float32))
        self.best_index.append(b)
        improved = fitness[b] > self.best_fitness_ever + 1e-9
        if improved:
            self.best_fitness_ever = float(fitness[b])
            self.best_generation_ever = self.generation
        self._adapt_mutation(improved)

        self.algorithm.tell(fitness, {"behaviour": behaviour, "parts": parts, "results": outcomes})
        stats.extra = self.algorithm.extra_stats()
        self.history.append(stats)
        self.generation += 1
        self.current_tracks = self.tracks_for(self.generation)
        return stats

    def _adapt_mutation(self, improved: bool) -> None:
        """Shrink mutations while stuck (fine-tuning), grow them back on every new best."""
        ev = self.cfg.evolution
        if ev.mutation_strength != self._set_strength:     # the user changed it: that's the new ceiling
            self._base_strength = ev.mutation_strength
        if not ev.adaptive_mutation:
            self._set_strength = ev.mutation_strength
            return
        if improved:
            self._stagnant = 0
            ev.mutation_strength = min(self._base_strength, ev.mutation_strength * ev.adapt_grow)
        else:
            self._stagnant += 1
            if self._stagnant >= ev.adapt_patience:
                self._stagnant = 0
                ev.mutation_strength = max(ev.min_mutation_strength, ev.mutation_strength * ev.adapt_shrink)
        self._set_strength = ev.mutation_strength

    def _stats(self, outcomes: list[Outcome], fitness: np.ndarray, wall: float) -> GenerationStats:
        def nan_or(f, xs):
            xs = np.asarray(xs, dtype=float)
            return float(f(xs)) if np.isfinite(xs).any() else float("nan")

        race_len = lambda o: self.cfg.race.laps * o.track.length  # noqa: E731
        per_track, progress = [], []
        for o in outcomes:
            fin = o.status == FINISHED
            frac = np.clip(o.progress / race_len(o), 0, 1)
            progress.append(frac)
            lap = nan_or(np.nanmin, o.best_lap_times())
            per_track.append({"spec": o.track_name, "name": o.track_name, "completion": float(fin.mean()),
                              "best_lap": lap if np.isfinite(lap) else None, "best_progress": float(frac.max())})
        laps = np.concatenate([o.finish_times() / max(self.cfg.race.laps, 1) for o in outcomes])
        prog = np.mean(progress, axis=0)
        return GenerationStats(
            generation=self.generation, track=outcomes[0].track_name,
            best_fitness=float(fitness.max()), avg_fitness=float(fitness.mean()),
            median_fitness=float(np.median(fitness)),
            best_lap=nan_or(np.nanmean, [np.nan if p["best_lap"] is None else p["best_lap"] for p in per_track]),
            avg_lap=nan_or(np.nanmean, laps),
            completion_rate=float(np.mean([p["completion"] for p in per_track])),
            crash_rate=float(np.mean([(o.status == CRASHED).mean() for o in outcomes])),
            stuck_rate=float(np.mean([np.isin(o.status, [STUCK, WRONG_WAY]).mean() for o in outcomes])),
            best_progress=float(prog.max()), avg_progress=float(prog.mean()),
            population=len(fitness), mutation_rate=self.cfg.evolution.mutation_rate,
            mutation_strength=self.cfg.evolution.mutation_strength,
            sim_time=float(max(o.time for o in outcomes)), wall_time=wall,
            algorithm=self.algorithm.name, tracks=[o.track_name for o in outcomes], per_track=per_track)

    # ------------------------------------------------------------- history views
    def kept_cars(self, generation: int) -> np.ndarray | None:
        """Car numbers still stored for this generation (None = all of them)."""
        return self.generation_kept[generation - 1]

    def policy_of(self, generation: int, ids=None):
        policy = self.algorithm.policy_from_snapshot(self.generation_snapshots[generation - 1])
        kept = self.kept_cars(generation)
        if kept is None:
            return policy if ids is None else policy.subset(ids)
        pos = {int(c): k for k, c in enumerate(kept)}
        ids = kept.tolist() if ids is None else [int(i) for i in ids]
        missing = [i for i in ids if i not in pos]
        if missing:
            raise KeyError(f"generation {generation} only kept car{'s' if len(kept) > 1 else ''} "
                           f"{', '.join(f'#{c}' for c in kept)} (car #{missing[0]} was not saved)")
        return policy.subset([pos[i] for i in ids])

    def best_policy_of(self, generation: int):
        return self.policy_of(generation, [self.best_index[generation - 1]])

    @property
    def best_policy_ever(self):
        return self.best_policy_of(self.best_generation_ever) if self.best_index else None

    def fitness_of(self, generation: int) -> np.ndarray:
        return self.generation_fitness[generation - 1].astype(np.float64)

    def lineage_of(self, generation: int) -> dict:
        if generation - 1 < len(self.generation_lineage):
            return self.generation_lineage[generation - 1]
        return unknown_lineage(len(self.generation_fitness[generation - 1]))

    def specs_of(self, generation: int) -> list[str]:
        h = self.history[generation - 1]
        return h.tracks or [h.track]

    def evaluate(self, policy, track: str):
        """Race any drivers headless on any track (replays, generalisation tests)."""
        runs = self.evaluator.evaluate(policy, track, load_track(track).length)
        return Outcome(runs, self.cfg, track, load_track(track).length)

    # ---------------------------------------------------------------- save / load
    FULL_RECENT = 10    # saves keep every driver of generation 1 and of the last 10 generations

    def prune_snapshots(self) -> None:
        """Keep the whole population only for generation 1 and the last FULL_RECENT generations;
        for every other generation keep just its best driver (enough for replays of the best, the
        ghost and the history). Scores, lineage and stats of every car are kept."""
        n = len(self.generation_snapshots)
        for g in range(2, n - self.FULL_RECENT + 1):
            if self.generation_kept[g - 1] is not None:
                continue
            best = self.best_index[g - 1]
            self.generation_snapshots[g - 1] = self.algorithm.subset_snapshot(self.generation_snapshots[g - 1], [best])
            self.generation_kept[g - 1] = np.array([best], dtype=int)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prune_snapshots()
        alg_arrays, alg_meta = self.algorithm.state_arrays()
        snaps = self.algorithm.pack_snapshots(self.generation_snapshots)
        kept = self.generation_kept
        lin = self.generation_lineage
        np.savez_compressed(
            path,
            **{f"snap_{k}": v for k, v in snaps.items()},
            **{f"alg_{k}": v for k, v in alg_arrays.items()},
            gen_fitness=np.concatenate(self.generation_fitness) if self.generation_fitness else np.zeros(0, np.float32),
            gen_sizes=np.array([len(f) for f in self.generation_fitness], dtype=int),
            gen_behaviour=np.concatenate(self.generation_behaviour) if self.generation_behaviour
            else np.zeros((0, 2), np.float32),
            best_index=np.array(self.best_index, dtype=int),
            kept_sizes=np.array([-1 if k is None else len(k) for k in kept], dtype=int),   # -1 = all cars
            kept_ids=np.concatenate([k for k in kept if k is not None] or [np.zeros(0, int)]).astype(int),
            **{f"lin_{k}": np.concatenate([l[k] for l in lin]) if lin else np.zeros(0)
               for k in ("origin", "parent_a", "parent_b", "hue")},
            meta=json.dumps({"format": 2, "generation": self.generation, "seed": self.seed,
                             "best_fitness_ever": self.best_fitness_ever,
                             "best_generation_ever": self.best_generation_ever,
                             "algorithm": self.algorithm.name, "algorithm_state": alg_meta,
                             "config": self.cfg.to_dict(), "history": [asdict(h) for h in self.history]}),
        )
        return path

    @classmethod
    def load(cls, path: str | Path, evaluator=None) -> "Trainer":
        d = dict(np.load(path, allow_pickle=False))
        meta = json.loads(str(d["meta"]))
        t = cls(Config.from_dict(meta["config"]), meta.get("seed"), evaluator=evaluator)
        t.generation = meta["generation"]
        t.best_fitness_ever = meta["best_fitness_ever"]
        t.best_generation_ever = meta["best_generation_ever"]
        t.history = [GenerationStats(**h) for h in meta["history"]]
        sizes = d.get("gen_sizes", np.zeros(0, int))
        cuts = np.cumsum(sizes)[:-1]
        split = (lambda a: np.split(a, cuts) if len(sizes) else [])
        alg_cls = algorithm_class(meta.get("algorithm", "ga"))
        t.generation_snapshots = alg_cls.unpack_snapshots({k[5:]: v for k, v in d.items() if k.startswith("snap_")})
        t.algorithm.load_state({k[4:]: v for k, v in d.items() if k.startswith("alg_")}, meta.get("algorithm_state", {}))
        t.best_index = d["best_index"].tolist()
        t.generation_kept = [None] * len(t.generation_snapshots)
        if "kept_sizes" in d:
            o = 0
            for g, k in enumerate(d["kept_sizes"]):
                if k >= 0:
                    t.generation_kept[g] = d["kept_ids"][o:o + k].astype(int)
                    o += int(k)
        t.generation_behaviour = split(d["gen_behaviour"])
        t.generation_fitness = split(d["gen_fitness"])
        if "lin_hue" in d and len(d["lin_hue"]):
            parts = {k: split(d[f"lin_{k}"]) for k in ("origin", "parent_a", "parent_b", "hue")}
            t.generation_lineage = [{k: parts[k][i] for k in parts} for i in range(len(sizes))]
        else:
            t.generation_lineage = [unknown_lineage(n) for n in sizes]
        t.current_tracks = t.tracks_for(t.generation)
        return t
