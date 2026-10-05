"""Proof of concept: a hand-written driver completes laps in headless TORCS.

    python -m scripts.drive_demo --port 3001 --laps 1
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from evoracing.torcs.client import Action, TorcsClient, auto_gear


def simple_driver(s: dict, gear: int) -> Action:
    """Steer towards the track axis, aim for a target speed that drops when a wall is close ahead."""
    angle, pos, speed = s["angle"], s["trackPos"], s["speedX"]
    track = np.asarray(s["track"])
    ahead = track[9]                                          # straight-ahead rangefinder (m)
    target = 60 + min(ahead, 150) * 0.9                       # km/h
    steer = float(np.clip((angle - 0.5 * pos) / 0.366, -1, 1))  # TORCS steer lock is 0.366 rad
    accel = 1.0 if speed < target else 0.0
    brake = float(np.clip((speed - target) / 40, 0, 1))
    return Action(steer=steer, accel=accel, brake=brake, gear=auto_gear(gear, s["rpm"], speed))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=3001)
    p.add_argument("--max-steps", type=int, default=20000)
    a = p.parse_args()

    c = TorcsClient(a.host, a.port)
    c.connect()
    t0, steps, last = time.time(), 0, None
    while steps < a.max_steps:
        s = c.receive()
        if isinstance(s, str):
            print("race ended:", s)
            break
        act = simple_driver(s, c.gear)
        c.gear = act.gear
        c.send(act)
        steps += 1
        last = s
        if steps % 500 == 0:
            print(f"step {steps}: {s['speedX']:.0f} km/h, raced {s['distRaced']:.0f} m, lap time {s['curLapTime']:.1f}s, "
                  f"last lap {s['lastLapTime']:.1f}s, trackPos {s['trackPos']:.2f}")
    dt = time.time() - t0
    print(f"{steps} steps in {dt:.1f}s = {steps / dt:.0f} steps/s = {steps * 0.02 / dt:.1f}x real time")
    if last:
        print(f"distance raced {last['distRaced']:.0f} m, last lap time {last['lastLapTime']:.2f}s")


if __name__ == "__main__":
    main()
