"""One car's race in TORCS, seen from the evolution side.

Turns SCR sensor messages into network inputs, decides when a car's run is over
(finished / crashed / stuck / turned around / out of time) and accumulates everything the
fitness function and the dashboard need. Mirrors RaceSimulation in racecar-simulator so the
same fitness terms and algorithms work unchanged.
"""
from __future__ import annotations

import numpy as np

from config import Config
from simulation.client import Action, auto_gear

RACING, CRASHED, STUCK, WRONG_WAY, FINISHED, TIMEOUT = range(6)
STATUS_NAMES = ["racing", "crashed", "stuck", "wrong way", "finished", "timeout"]
DT = 0.02          # SCR control step: 20 ms of race time
MAX_STEER = 0.366  # TORCS steering lock (rad); SCR steer is normalised to it


SHIFT_THRESHOLD = 0.5   # gear-shift output above +0.5 = shift up, below -0.5 = shift down
SHIFT_COOLDOWN = 10     # control steps (0.2 s) between shifts, so one decision is one shift
MAX_RPM = 10000.0


def n_inputs_for(cfg: Config) -> int:
    """19 rangefinders + speed along / across the car + angle to the track + position across it
    (+ engine rpm and current gear when the brain controls the gearbox)."""
    return len(cfg.sensors.ray_angles_deg) + 4 + (2 if cfg.network.gear_control else 0)


def n_outputs_for(cfg: Config) -> int:
    """steering, throttle, brake (+ gear shift when the brain controls the gearbox)."""
    return 4 if cfg.network.gear_control else 3


def encode_obs(s: dict, cfg: Config) -> np.ndarray:
    track = np.asarray(s["track"], dtype=float)
    rays = np.where(track < 0, 0.0, np.minimum(track, cfg.sensors.ray_range)) / cfg.sensors.ray_range
    extra = [s["speedX"] / 300.0, s["speedY"] / 50.0, s["angle"] / np.pi, float(np.clip(s["trackPos"], -1.5, 1.5))]
    if cfg.network.gear_control:
        extra += [s["rpm"] / MAX_RPM, max(s["gear"], 0) / 6.0]
    return np.concatenate([rays, extra])


def to_action(out: np.ndarray, client, s: dict) -> Action:
    """Network actions (steer -1..1, throttle 0..1, brake 0..1[, gear shift -1..1]) -> SCR command.

    With 3 outputs the automatic gearbox picks the gear; with 4 the brain shifts itself. Updates
    `client.gear` (and the shift cooldown) to the gear sent."""
    gear = max(client.gear, 1)
    if len(out) > 3:
        if client.shift_wait > 0:
            client.shift_wait -= 1
        elif out[3] > SHIFT_THRESHOLD and gear < 6:
            gear, client.shift_wait = gear + 1, SHIFT_COOLDOWN
        elif out[3] < -SHIFT_THRESHOLD and gear > 1:
            gear, client.shift_wait = gear - 1, SHIFT_COOLDOWN
    else:
        gear = auto_gear(gear, s["rpm"], s["speedX"])
    client.gear = gear
    return Action(steer=float(out[0]), accel=float(out[1]), brake=float(out[2]), gear=gear)


class CarRun:
    """Bookkeeping for one car's race (one SCR client)."""

    def __init__(self, cfg: Config, track_length: float):
        self.cfg, self.track_length = cfg, track_length
        self.status = RACING
        self.time = 0.0
        self.progress = 0.0            # metres raced (SCR distRaced)
        self.best_progress = 0.0
        self.end_time = float("nan")
        self.laps = 0
        self.lap_times: list[float] = []
        self.speed_sum = self.steer_change_sum = self.brake_sum = self.lateral_abs_sum = 0.0
        self.alive_steps = 0
        self.last_action = np.zeros(3)
        self.checkpoint_times: list[float] = []   # race time when each checkpoint was reached
        self.last_obs: np.ndarray | None = None
        self._check_progress, self._check_time = 0.0, 0.0
        # latest telemetry, for the live map / inspector
        self.dist_from_start = 0.0
        self.track_pos = 0.0
        self.angle = 0.0
        self.speed = 0.0

    @property
    def active(self) -> bool:
        return self.status == RACING

    def observe(self, s: dict) -> np.ndarray:
        obs = encode_obs(s, self.cfg)
        self.last_obs = obs
        self.dist_from_start = float(s["distFromStart"])
        self.track_pos = float(s["trackPos"])
        self.angle = float(s["angle"])
        self.speed = float(s["speedX"]) / 3.6
        return obs

    def record(self, s: dict, act: np.ndarray) -> None:
        """Account for the action just sent, then check whether this car's run is over."""
        if not self.active:
            return
        race = self.cfg.race
        self.time = float(s["curLapTime"]) + sum(self.lap_times)
        self.alive_steps += 1
        self.speed_sum += max(float(s["speedX"]), 0.0) / 3.6
        self.steer_change_sum += abs(float(act[0]) - self.last_action[0])
        self.brake_sum += float(act[2])
        self.lateral_abs_sum += min(abs(float(s["trackPos"])), 1.5)
        self.last_action = np.asarray(act, dtype=float)
        self.progress = float(s["distRaced"])
        self.best_progress = max(self.best_progress, self.progress)
        spacing = race.checkpoint_spacing
        while self.progress >= spacing * (len(self.checkpoint_times) + 1):
            self.checkpoint_times.append(self.time)
        # lap completion: lastLapTime changes when the car crosses the line
        if s["lastLapTime"] > 0 and (not self.lap_times or abs(s["lastLapTime"] - self.lap_times[-1]) > 1e-6) \
                and self.progress > 0.5 * self.track_length * (self.laps + 1):
            self.lap_times.append(float(s["lastLapTime"]))
            self.laps += 1
        if self.laps >= race.laps:
            return self._end(FINISHED, sum(self.lap_times))
        if abs(s["trackPos"]) > 1.0 + race.offtrack_margin:
            return self._end(CRASHED)
        if abs(s["angle"]) > race.wrong_way_angle or self.progress < self.best_progress - 15:
            return self._end(WRONG_WAY)
        if self.time - self._check_time >= race.stuck_time:
            if self.progress - self._check_progress < race.stuck_distance:
                return self._end(STUCK)
            self._check_progress, self._check_time = self.progress, self.time
        if self.time >= race.max_time:
            return self._end(TIMEOUT)

    def _end(self, status: int, at: float | None = None) -> None:
        self.status = status
        self.end_time = self.time if at is None else at


class Outcome:
    """A generation's results on one track, with the attribute names fitness_components() expects."""

    def __init__(self, runs: list[CarRun], cfg: Config, track_name: str, track_length: float):
        self.cfg = cfg
        self.track_name = track_name
        self.track = type("T", (), {"length": track_length, "name": track_name})()
        self.status = np.array([r.status for r in runs])
        self.progress = np.array([r.progress for r in runs])
        self.laps = np.array([r.laps for r in runs])
        self.end_time = np.array([r.end_time for r in runs])
        self.alive_steps = np.array([r.alive_steps for r in runs], dtype=float)
        self.speed_sum = np.array([r.speed_sum for r in runs])
        self.steer_change_sum = np.array([r.steer_change_sum for r in runs])
        self.brake_sum = np.array([r.brake_sum for r in runs])
        self.lateral_abs_sum = np.array([r.lateral_abs_sum for r in runs])
        self.lap_times = [list(r.lap_times) for r in runs]
        spacing = cfg.race.checkpoint_spacing
        self.checkpoint_distance = np.arange(1, int(cfg.race.laps * track_length // spacing) + 1) * spacing
        self.checkpoint_times = np.full((len(runs), len(self.checkpoint_distance)), np.nan)
        for i, r in enumerate(runs):
            t = getattr(r, "checkpoint_times", [])[: len(self.checkpoint_distance)]
            self.checkpoint_times[i, : len(t)] = t
        self.time = float(max((r.time for r in runs), default=0.0))

    def finish_times(self) -> np.ndarray:
        return np.where(self.status == FINISHED, self.end_time, np.nan)

    def best_lap_times(self) -> np.ndarray:
        return np.array([min(t) if t else np.nan for t in self.lap_times])

    def behaviour(self) -> np.ndarray:
        steps = np.maximum(self.alive_steps, 1)
        return np.column_stack([self.speed_sum / steps, self.lateral_abs_sum / steps])
