import numpy as np

from config import Config
from evolution.population import fitness_components
from simulation.client import DOWNSHIFT_RPM, UPSHIFT_RPM, auto_gear
from simulation.race import FINISHED, CarRun, Outcome

RATIOS = {1: 3.0, 2: 1.9, 3: 1.4, 4: 1.1, 5: 0.9, 6: 0.77}


def test_gearbox_upshifts_near_limiter_and_has_hysteresis():
    assert auto_gear(1, 8900, 80) == 1 and auto_gear(1, 9100, 80) == 2
    for g in range(1, 6):                       # rpm right after an upshift stays above the downshift point
        assert UPSHIFT_RPM * RATIOS[g + 1] / RATIOS[g] > DOWNSHIFT_RPM[g + 1]
        assert DOWNSHIFT_RPM[g + 1] * RATIOS[g] / RATIOS[g + 1] < 9152   # downshift never over-revs
    assert auto_gear(3, 6000, 100) == 2 and auto_gear(3, 7000, 100) == 3


def _outcome(cfg, times_per_car):
    runs = []
    for times in times_per_car:
        r = CarRun(cfg, 1000.0)
        r.checkpoint_times = list(times)
        r.status = FINISHED if len(times) == 10 else 1
        r.progress = 100.0 * len(times)
        runs.append(r)
    return Outcome(runs, cfg, "t", 1000.0)


def test_sector_credit_rewards_pace_even_without_finishing():
    cfg = Config()
    cfg.race.max_time = 100.0
    cfg.fitness.sector_bonus = 1.0
    slow_finisher = [10.0 * k for k in range(1, 11)]          # exactly on schedule -> 0 credit
    fast_crasher = [5.0 * k for k in range(1, 9)]             # twice as fast, crashes at 800 m
    parts = fitness_components(_outcome(cfg, [slow_finisher, fast_crasher]), cfg.fitness)
    assert abs(parts["sectors"][0]) < 1e-9
    assert parts["sectors"][1] > 10                           # sum(5k, k=1..8)/10 = 18
    cfg.fitness.sector_bonus = 0.0
    assert np.all(fitness_components(_outcome(cfg, [fast_crasher]), cfg.fitness)["sectors"] == 0)


def test_adaptive_mutation_shrinks_when_stuck_and_grows_on_improvement():
    from evolution.trainer import Trainer
    cfg = Config()
    cfg.evolution.population = 8
    t = Trainer(cfg, seed=0, evaluator=object())
    base = cfg.evolution.mutation_strength
    for _ in range(cfg.evolution.adapt_patience):
        t._adapt_mutation(False)
    assert abs(cfg.evolution.mutation_strength - base * cfg.evolution.adapt_shrink) < 1e-12
    t._adapt_mutation(True)
    assert cfg.evolution.mutation_strength == min(base, base * cfg.evolution.adapt_shrink * cfg.evolution.adapt_grow)
    cfg.evolution.mutation_strength = 0.1                     # user override becomes the new ceiling
    t._adapt_mutation(True)
    assert cfg.evolution.mutation_strength == 0.1
