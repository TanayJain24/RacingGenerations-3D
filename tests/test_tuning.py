import numpy as np

from config import Config
from evolution.population import fitness_components
from simulation.client import TorcsClient, auto_gear
from simulation.race import FINISHED, SHIFT_COOLDOWN, CarRun, Outcome, encode_obs, n_inputs_for, n_outputs_for, to_action


def _sensors(rpm=5000.0, gear=2):
    return {"track": np.full(19, 50.0), "speedX": 100.0, "speedY": 0.0, "angle": 0.0, "trackPos": 0.0,
            "rpm": rpm, "gear": float(gear)}


def test_brain_shifts_gears_with_cooldown():
    c = TorcsClient(port=0)
    c.gear = 2
    up = np.array([0.0, 1.0, 0.0, 0.9])
    assert to_action(up, c, _sensors()).gear == 3
    for _ in range(SHIFT_COOLDOWN):                     # holding the lever does not skip gears
        assert to_action(up, c, _sensors()).gear == 3
    assert to_action(up, c, _sensors()).gear == 4
    hold = np.array([0.0, 1.0, 0.0, 0.2])
    c.shift_wait = 0
    assert to_action(hold, c, _sensors()).gear == 4
    c.gear = 1
    assert to_action(np.array([0.0, 1.0, 0.0, -0.9]), c, _sensors()).gear == 1   # never below 1st
    c.gear, c.shift_wait = 6, 0
    assert to_action(up, c, _sensors()).gear == 6                                 # nor above 6th


def test_three_outputs_use_automatic_gearbox():
    c = TorcsClient(port=0)
    c.gear = 2
    assert to_action(np.array([0.0, 1.0, 0.0]), c, _sensors(rpm=8600)).gear == 3 == auto_gear(2, 8600, 100)


def test_gear_control_adds_inputs_and_output():
    cfg = Config()
    assert cfg.network.gear_control
    assert n_inputs_for(cfg) == 25 and n_outputs_for(cfg) == 4
    obs = encode_obs(_sensors(rpm=7000, gear=3), cfg)
    assert len(obs) == 25 and np.isclose(obs[-2], 0.7) and np.isclose(obs[-1], 0.5)
    cfg.network.gear_control = False
    assert n_inputs_for(cfg) == 23 and n_outputs_for(cfg) == 3 and len(encode_obs(_sensors(), cfg)) == 23


def test_runs_saved_before_gear_control_keep_automatic_gearbox():
    old = Config().to_dict()
    del old["network"]["gear_control"]
    assert Config.from_dict(old).network.gear_control is False
    assert Config.from_dict(Config().to_dict()).network.gear_control is True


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
