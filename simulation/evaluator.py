"""Evaluate a whole population in TORCS, in parallel.

The population is split into groups of `cars_per_race` drivers. Each group races one TORCS
race as ghost cars (no car-car contact, same start spot), so every driver gets identical
conditions. Each TORCS container runs a race worker (simulation/racer.py) that drives its
race over localhost UDP; this side only sends one message per race and receives telemetry
snapshots and results over TCP, so OrbStack's port forwarding is not in the per-step path.

    ev = Evaluator(cfg)                    # starts the containers
    runs = ev.evaluate(policy, "g-track-1", track_length)   # one CarRun per driver
    ev.set_speed(1.0); ev.set_paused(True)                  # live pacing for the dashboard
    ev.live, ev.inspect                                     # latest telemetry per car
"""
from __future__ import annotations

import queue
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from config import Config
from simulation import pool
from simulation.racer import recv_msg, send_msg
from simulation.race import CarRun

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "evo-torcs:evo"
RACER_PORT = 7000          # inside the container
HOST_PORT_BASE = 9100      # on the Mac (macOS AirPlay Receiver already listens on 7000 and 5000)


@dataclass
class Task:
    task_id: int
    car_ids: list[int]
    policy: object             # Policy for exactly these cars
    track: str
    track_length: float
    cfg: Config


def racer_name(k: int) -> str:
    return f"evo-racer-{k}"


def start_racers(cfg: Config) -> list[int]:
    """Start one racer container per slot; returns their host TCP ports."""
    t = cfg.torcs
    ports = []
    for k in range(t.first_container, t.first_container + t.containers):
        subprocess.run(["docker", "rm", "-f", racer_name(k)], capture_output=True)
        env = ["-e", "TORCS_GHOST_CARS=1"] if t.ghost_cars else []
        port = HOST_PORT_BASE + k
        # PYTHONDONTWRITEBYTECODE: several containers share the mounted repo; concurrent .pyc
        # writes corrupt each other.
        env += ["-e", "PYTHONDONTWRITEBYTECODE=1"]
        subprocess.run(["docker", "run", "-d", "--name", racer_name(k), "-p", f"{port}:{RACER_PORT}", *env,
                        "-v", f"{ROOT}:/work", "-v", f"{pool.shared_dir(k)}:/shared",
                        t.image if t.image.endswith(":evo") else IMAGE, "racer"],
                       check=True, capture_output=True)
        ports.append(port)
    return ports


def stop_racers(cfg: Config) -> None:
    t = cfg.torcs
    for k in range(t.first_container, t.first_container + t.containers):
        subprocess.run(["docker", "rm", "-f", racer_name(k)], capture_output=True)


class _Link(threading.Thread):
    """One TCP connection to one racer container; runs tasks from the shared queue."""

    def __init__(self, ev: "Evaluator", port: int):
        super().__init__(daemon=True)
        self.ev, self.port = ev, port
        self.sock: socket.socket | None = None
        self.send_lock = threading.Lock()

    def connect(self, wait: float = 60.0) -> None:
        deadline = time.time() + wait
        while True:
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(None)
                self.sock = s
                return
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.3)

    def send(self, msg: dict) -> None:
        with self.send_lock:
            send_msg(self.sock, msg)

    def run(self) -> None:
        while True:
            try:
                self.connect(wait=120)
                self.send({"type": "speed", "value": self.ev.speed})
                self.send({"type": "pause", "value": self.ev.paused})
            except OSError:
                time.sleep(1)
                continue
            task = None
            try:
                while True:
                    task = self.ev.tasks.get()
                    if task is None:
                        return
                    self.send({"type": "race", "task": task})
                    while True:
                        msg = recv_msg(self.sock)
                        if msg["type"] == "live":
                            self.ev._on_live(msg)
                            continue
                        self.ev.results.put(msg)
                        break
                    task = None
            except (OSError, ConnectionError, EOFError):
                # the racer died or restarted: give the race to another container, reconnect
                if task is not None:
                    self.ev.tasks.put(task)
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None
                time.sleep(1)


class Evaluator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.speed = 0.0
        self.paused = False
        ports = start_racers(cfg)
        self.tasks: queue.Queue = queue.Queue()
        self.results: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.live: dict[int, tuple] = {}        # car id -> (id, distFromStart, trackPos, angle, speed m/s, status, progress)
        self.inspect: dict[int, tuple] = {}     # car id -> (obs list, action list)
        self.live_track: str | None = None
        self.links = [_Link(self, p) for p in ports]
        for link in self.links:
            link.start()
        self._task_id = 0

    # -------------------------------------------------------------- control
    def set_speed(self, value: float) -> None:
        self.speed = float(value)
        self._broadcast({"type": "speed", "value": self.speed})

    def set_paused(self, value: bool) -> None:
        self.paused = bool(value)
        self._broadcast({"type": "pause", "value": self.paused})

    def _broadcast(self, msg: dict) -> None:
        for link in self.links:
            if link.sock is not None:
                try:
                    link.send(msg)
                except OSError:
                    pass

    def _on_live(self, msg: dict) -> None:
        with self.lock:
            self.live_track = msg["track"]
            for row in msg["rows"]:
                self.live[row[0]] = row
            self.inspect.update(msg["inspect"])

    # ----------------------------------------------------------- evaluation
    def evaluate(self, policy, track: str, track_length: float, on_progress=None) -> list[CarRun]:
        """Race every driver in `policy` on `track`; returns one CarRun per driver, in order."""
        D = self.cfg.torcs.cars_per_race
        n = policy.n
        with self.lock:
            self.live.clear()
            self.inspect.clear()
            self.live_track = track
        pending = {}
        for start in range(0, n, D):
            ids = list(range(start, min(n, start + D)))
            self._task_id += 1
            pending[self._task_id] = ids
            self.tasks.put(Task(self._task_id, ids, policy.subset(ids), track, track_length, self.cfg))
        runs: list[CarRun | None] = [None] * n
        while pending:
            try:
                msg = self.results.get(timeout=0.1)
            except queue.Empty:
                if on_progress:
                    on_progress()
                continue
            pending.pop(msg["task_id"], None)
            if msg["type"] == "error":
                raise RuntimeError(f"TORCS race failed for cars {msg['car_ids']}:\n{msg['message']}")
            for cid, run in zip(msg["car_ids"], msg["runs"]):
                runs[cid] = run
        return runs

    def close(self) -> None:
        for _ in self.links:
            self.tasks.put(None)
        stop_racers(self.cfg)
