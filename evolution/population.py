"""Fitness evaluation and creation of the next generation."""
from __future__ import annotations

import numpy as np

from config import EvolutionConfig, FitnessConfig
from evolution.crossover import uniform_crossover
from evolution.mutation import gaussian_mutation
from evolution.selection import rank, tournament
from simulation.race import CRASHED, FINISHED, STUCK, WRONG_WAY


# Human-readable description of every fitness term, keyed like FitnessConfig.
# (sign, what the weight multiplies, plain-English explanation)
FITNESS_TERMS = {
    "progress": ("+", "metres driven along the track",
                 "Points for every metre of forward progress along the centre line (capped at the race distance)."),
    "lap_bonus": ("+", "laps completed",
                  "A big one-off bonus for each completed lap, so finishing beats almost-finishing."),
    "time_bonus": ("+", "seconds left on the clock at the finish",
                   "Only for cars that finish: the faster the lap, the more time is left, the more points."),
    "avg_speed": ("+", "average speed (m/s) while racing",
                  "Small reward for driving fast on average, which helps early generations get moving."),
    "crash_penalty": ("−", "1 if the car left the track",
                      "Penalty for driving off the track (the car's centre crossing the edge)."),
    "stuck_penalty": ("−", "1 if stuck or driving the wrong way",
                      "Penalty for gaining less than the stuck distance within the stuck window, or reversing direction."),
    "steering_penalty": ("−", "mean change in steering per step (0–2)",
                         "Penalty for twitchy, zig-zag steering — smooth drivers keep more points."),
    "brake_penalty": ("−", "mean brake input (0–1)",
                      "Small penalty for braking, so the AI only brakes when it actually helps."),
    "sector_bonus": ("+", "seconds ahead of schedule, averaged over checkpoints",
                     "Sector timing: a checkpoint every 100 m; reaching each one sooner earns points, even if the "
                     "car crashes later, so fast-but-risky drivers are not thrown away. The schedule spreads the "
                     "time limit evenly over the race distance."),
}
# FitnessConfig field -> key used in fitness_components()
COMPONENT_OF = {"progress": "progress", "lap_bonus": "laps", "time_bonus": "time", "avg_speed": "speed",
                "crash_penalty": "crash", "stuck_penalty": "stuck", "steering_penalty": "steering",
                "brake_penalty": "brake", "sector_bonus": "sectors"}


def fitness_components(sim, f: FitnessConfig) -> dict[str, np.ndarray]:
    """Each named term of the fitness function (already weighted, penalties negative)."""
    race = sim.cfg.race
    steps = np.maximum(sim.alive_steps, 1)
    finished = sim.status == FINISHED
    time_left = np.where(finished, race.max_time - np.nan_to_num(sim.end_time, nan=race.max_time), 0.0)
    progress = np.clip(sim.progress, 0, race.laps * sim.track.length)
    return {
        "progress": f.progress * progress,
        "laps": f.lap_bonus * np.minimum(sim.laps, race.laps),
        "time": f.time_bonus * time_left,
        "speed": f.avg_speed * sim.speed_sum / steps,
        "crash": -f.crash_penalty * (sim.status == CRASHED),
        "stuck": -f.stuck_penalty * np.isin(sim.status, [STUCK, WRONG_WAY]),
        "steering": -f.steering_penalty * sim.steer_change_sum / steps,
        "brake": -f.brake_penalty * sim.brake_sum / steps,
        "sectors": f.sector_bonus * _sector_credit(sim),
    }


def _sector_credit(sim) -> np.ndarray:
    """Average seconds ahead of schedule over the race's checkpoints (unreached ones count 0)."""
    times = getattr(sim, "checkpoint_times", None)
    if times is None or times.shape[1] == 0:
        return np.zeros(len(sim.status))
    race = sim.cfg.race
    budget = race.max_time * sim.checkpoint_distance / (race.laps * sim.track.length)
    ahead = np.where(np.isnan(times), 0.0, budget[None, :] - times)
    return ahead.mean(axis=1)


def compute_fitness(sim, f: FitnessConfig) -> np.ndarray:
    return sum(fitness_components(sim, f).values())


# How a genome came to exist (see Lineage)
RANDOM, ELITE, MUTANT, CROSSOVER = range(4)
ORIGIN_NAMES = ["random", "elite", "mutant", "crossover", "unknown"]   # index -1 -> "unknown"


def next_generation_with_lineage(genomes: np.ndarray, fitness: np.ndarray, cfg: EvolutionConfig,
                                 rng: np.random.Generator) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Elitism + tournament selection among survivors + crossover + mutation.

    Also returns where every new genome came from: its origin and the indices of its
    parent(s) in the previous generation (-1 if none).
    """
    size = cfg.population
    order = rank(fitness)
    n_elite = min(cfg.elite, size, len(genomes))
    n_survivors = max(n_elite, 2, int(round(cfg.survivor_frac * len(genomes))))
    survivors = order[:n_survivors]

    n_children = size - n_elite
    parents_a = tournament(survivors, fitness, n_children, cfg.tournament, rng)
    parents_b = tournament(survivors, fitness, n_children, cfg.tournament, rng)
    children = genomes[parents_a]
    cross = rng.random(n_children) < cfg.crossover_rate
    if cross.any():
        children[cross] = uniform_crossover(children[cross], genomes[parents_b[cross]], rng)
    children = gaussian_mutation(children, cfg.mutation_rate, cfg.mutation_strength, rng)

    lineage = {
        "origin": np.concatenate([np.full(n_elite, ELITE), np.where(cross, CROSSOVER, MUTANT)]),
        "parent_a": np.concatenate([order[:n_elite], parents_a]),
        "parent_b": np.concatenate([np.full(n_elite, -1), np.where(cross, parents_b, -1)]),
    }
    return np.vstack([genomes[order[:n_elite]], children]), lineage


def next_generation(genomes: np.ndarray, fitness: np.ndarray, cfg: EvolutionConfig,
                    rng: np.random.Generator) -> np.ndarray:
    return next_generation_with_lineage(genomes, fitness, cfg, rng)[0]
