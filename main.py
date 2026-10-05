"""Evolutionary AI drivers in TORCS — start the local web dashboard.

    .venv/bin/python main.py                                  # g-track-1, 100 drivers, 6 TORCS containers
    .venv/bin/python main.py --track forza --population 60
    .venv/bin/python main.py --track-mode rotate --algorithm neat --port 8001
    .venv/bin/python main.py --containers 3 --first-container 20 --port 8010   # a second, independent pool

Stopping the dashboard (Ctrl+C) also removes its TORCS containers.
"""
import argparse
import signal

from config import Config
from evolution.algorithms import ALGORITHMS
from simulation.track_geometry import TRACK_NAMES
from visualization.server import serve


def main() -> None:
    tracks = sorted(t for ts in TRACK_NAMES.values() for t in ts)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", choices=tracks, metavar="TRACK", help="train on this TORCS track (implies --track-mode fixed)")
    p.add_argument("--track-mode", choices=["fixed", "rotate"], help="fixed (default) / rotate through the training tracks")
    p.add_argument("--algorithm", choices=list(ALGORITHMS), help="ga (default) / map_elites / neat / layers")
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--containers", type=int, default=None, help="TORCS containers racing in parallel (default 6)")
    p.add_argument("--first-container", type=int, default=None,
                   help="index of the first container (evo-racer-K, host port 9100+K); lets pools coexist")
    p.add_argument("--cars-per-race", type=int, default=None, help="ghost cars per TORCS race (max 10)")
    p.add_argument("--laps", type=int, default=None)
    p.add_argument("--max-time", type=float, default=None, help="race seconds per car")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--viewer-name", default="evo-torcs-gui", help="container of the 3D view")
    p.add_argument("--viewer-port", type=int, default=6080, help="host port of the 3D view (noVNC)")
    p.add_argument("--viewer-udp", type=int, default=3501, help="host UDP port of the 3D view's SCR driver")
    a = p.parse_args()

    cfg = Config()
    if a.track:
        cfg.race.track = a.track
        cfg.race.track_mode = "fixed"
    if a.track_mode:
        cfg.race.track_mode = a.track_mode
    if a.algorithm:
        cfg.evolution.algorithm = a.algorithm
    if a.population:
        cfg.evolution.population = a.population
    if a.containers:
        cfg.torcs.containers = a.containers
    if a.first_container is not None:
        cfg.torcs.first_container = a.first_container
    if a.cars_per_race:
        cfg.torcs.cars_per_race = a.cars_per_race
    if a.laps:
        cfg.race.laps = a.laps
    if a.max_time:
        cfg.race.max_time = a.max_time
    # `kill` should clean up the containers too, like Ctrl+C
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    serve(cfg, a.host, a.port, a.seed,
          viewer={"name": a.viewer_name, "port_web": a.viewer_port, "port_udp": a.viewer_udp})


if __name__ == "__main__":
    main()
