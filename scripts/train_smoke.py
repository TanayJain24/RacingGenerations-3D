"""Smoke test of the whole pipeline: evolve drivers in TORCS for a few generations.

    python -m scripts.train_smoke --gens 5 --population 40 --containers 4 --algorithm ga
"""
from __future__ import annotations

import argparse
import time

from config import Config
from evolution.trainer import Trainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gens", type=int, default=5)
    p.add_argument("--population", type=int, default=40)
    p.add_argument("--containers", type=int, default=4)
    p.add_argument("--cars-per-race", type=int, default=10)
    p.add_argument("--algorithm", default="ga")
    p.add_argument("--track", default="g-track-1")
    p.add_argument("--max-time", type=float, default=90.0)
    a = p.parse_args()

    cfg = Config()
    cfg.evolution.algorithm = a.algorithm
    cfg.evolution.population = a.population
    cfg.torcs.containers = a.containers
    cfg.torcs.cars_per_race = a.cars_per_race
    cfg.race.track = a.track
    cfg.race.max_time = a.max_time
    t = Trainer(cfg, seed=0)
    T = time.time()
    try:
        for _ in range(a.gens):
            s = t.run_generation()
            lap = f"{s.best_lap:.2f}s" if s.best_lap == s.best_lap else "-"
            print(f"gen {s.generation:3d}  best {s.best_fitness:7.0f}  avg {s.avg_fitness:7.0f}  "
                  f"finish {s.completion_rate:4.0%}  crash {s.crash_rate:4.0%}  best lap {lap:>7}  "
                  f"best progress {s.best_progress:4.0%}  wall {s.wall_time:5.1f}s", flush=True)
        print(f"total {time.time() - T:.0f}s")
    finally:
        t.evaluator.close()


if __name__ == "__main__":
    main()
