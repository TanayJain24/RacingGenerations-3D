"""Race worker that runs *inside* a TORCS container (`entrypoint.sh racer`).

Talks to TORCS over localhost UDP (fast lock-step SCR), and to the trainer on the Mac over
one TCP connection (port 7000) carrying only coarse messages:

    trainer -> racer   {"type": "race", "task": Task}       race these drivers on this track
                       {"type": "speed", "value": float}    simulated s per real s (0 = max)
                       {"type": "pause", "value": bool}
    racer -> trainer   {"type": "live", ...}                telemetry snapshot (~20 per second)
                       {"type": "done", "task_id", "car_ids", "runs"}
                       {"type": "error", "task_id", "car_ids", "message"}

Messages are length-prefixed pickles (both sides run this repo's code, mounted at /work).
"""
from __future__ import annotations

import os
import pickle
import selectors
import socket
import struct
import subprocess
import time
import traceback

import numpy as np

from simulation.client import Action, TorcsClient
from simulation.race import DT, RACING, TIMEOUT, CarRun, to_action
from simulation.race_config import race_xml

PORT = int(os.environ.get("RACER_PORT", 7000))
RACE_FILE = "/shared/race.xml"
SNAPSHOT_EVERY = float(os.environ.get("SNAPSHOT_EVERY", 0.05))
NEUTRAL = Action(steer=0.0, accel=0.0, brake=1.0, gear=1)


def send_msg(sock: socket.socket, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!I", len(data)) + data)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("connection closed")
        buf += chunk
    return buf


def recv_msg(sock: socket.socket):
    (n,) = struct.unpack("!I", recv_exact(sock, 4))
    return pickle.loads(recv_exact(sock, n))


def _torcs_pids() -> set[str]:
    out = subprocess.run(["pgrep", "-x", "torcs-bin"], capture_output=True, text=True).stdout
    return set(out.split())


def restart_torcs(timeout: float = 10.0) -> None:
    """Kill TORCS and wait until the entrypoint loop has started a *new* process."""
    old = _torcs_pids()
    subprocess.run(["pkill", "-x", "torcs-bin"], capture_output=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        now = _torcs_pids()
        if now and not (now & old):
            time.sleep(0.05)
            return
        time.sleep(0.02)


class Racer:
    def __init__(self, conn: socket.socket):
        self.conn = conn
        self.speed = 0.0
        self.paused = False
        self.track: str | None = None
        self.drivers: int | None = None

    # ---------------------------------------------------------------- control
    def poll_control(self) -> None:
        """Apply any speed / pause messages that arrived (non-blocking)."""
        self.conn.setblocking(False)
        try:
            while True:
                try:
                    head = self.conn.recv(4, socket.MSG_PEEK)
                except BlockingIOError:
                    return
                if len(head) < 4:
                    return
                self.conn.setblocking(True)
                msg = recv_msg(self.conn)
                self.conn.setblocking(False)
                self.handle_control(msg)
        finally:
            self.conn.setblocking(True)

    def handle_control(self, msg: dict) -> None:
        if msg["type"] == "speed":
            self.speed = float(msg["value"])
        elif msg["type"] == "pause":
            self.paused = bool(msg["value"])

    # ------------------------------------------------------------------ races
    def ensure_race_file(self, track: str, laps: int, drivers: int) -> None:
        if (track, drivers) == (self.track, self.drivers):
            return
        with open(RACE_FILE, "w") as f:
            f.write(race_xml(track, laps, drivers))
        restart_torcs()
        self.track, self.drivers = track, drivers

    def run_task(self, task) -> list[CarRun]:
        cfg = task.cfg
        D = cfg.torcs.cars_per_race
        self.ensure_race_file(task.track, cfg.race.laps, D)
        n = len(task.car_ids)
        clients = [TorcsClient(port=3001 + d) for d in range(D)]
        try:
            t0 = time.perf_counter()
            for c in clients:
                c.connect(wait=30)
            t_conn = time.perf_counter() - t0
            runs = [CarRun(cfg, task.track_length) for _ in range(n)]
            brains = [task.policy.subset([d]) for d in range(n)]
            actions = np.zeros((n, 3))
            ticks, last_snap, answered = 0, 0.0, 0
            wall0 = time.perf_counter()
            # TORCS asks the cars in *race-position* order, which changes when cars overtake each
            # other, so answer whichever car is asking (epoll inside the container is cheap).
            sel = selectors.DefaultSelector()
            for d, c in enumerate(clients):
                sel.register(c.sock, selectors.EVENT_READ, d)
            ended = False
            while not ended:
                events = sel.select(timeout=60)
                if not events:
                    raise TimeoutError("TORCS stopped sending sensors")
                for key, _ in events:
                    d = key.data
                    c = clients[d]
                    s = c.receive()
                    if isinstance(s, str):
                        ended = True
                        break
                    answered += 1
                    if answered % D == 0:                    # every car asked once = one 20 ms tick
                        ticks += 1
                    if d >= n:                               # padding slot of a short batch
                        c.send(NEUTRAL)
                        continue
                    run = runs[d]
                    obs = run.observe(s)
                    if not run.active:
                        c.send(NEUTRAL)
                        continue
                    out = brains[d].act(obs[None, :])[0]
                    act = to_action(out, c.gear, s)
                    c.gear = act.gear
                    c.send(act)
                    actions[d] = out
                    run.record(s, out)
                if ended or not any(r.active for r in runs):
                    break
                now = time.perf_counter()
                if now - last_snap > SNAPSHOT_EVERY:
                    last_snap = now
                    self.poll_control()
                    while self.paused:
                        time.sleep(0.05)
                        self.poll_control()
                        wall0 = time.perf_counter() - (ticks * DT / self.speed if self.speed > 0 else 0)
                    self.snapshot(task, runs, actions)
                if self.speed > 0:                            # pace: race_time / speed real seconds
                    lag = ticks * DT / self.speed - (time.perf_counter() - wall0)
                    if lag > 0:
                        time.sleep(min(lag, 0.1))
            sel.close()
            wall = time.perf_counter() - wall0
            print(f"race {task.task_id}: {ticks} ticks ({ticks * DT:.1f}s race) in {wall:.2f}s wall = "
                  f"{answered / max(wall, 1e-9):.0f} car-steps/s; connect {t_conn:.2f}s", flush=True)
            self.snapshot(task, runs, actions)
            for r in runs:
                if r.status == RACING:
                    r._end(TIMEOUT)
            # End the race by relaunching TORCS (~0.1 s). SCR's own restart (meta=1) is unreliable in
            # this build: it either segfaults or leaves TORCS hung with several cars.
            restart_torcs()
            return runs
        finally:
            for c in clients:
                c.close()

    def snapshot(self, task, runs: list[CarRun], actions: np.ndarray) -> None:
        rows = [(cid, r.dist_from_start, r.track_pos, r.angle, r.speed, r.status, r.progress)
                for cid, r in zip(task.car_ids, runs)]
        inspect = {cid: (None if r.last_obs is None else r.last_obs.tolist(), actions[i].tolist())
                   for i, (cid, r) in enumerate(zip(task.car_ids, runs))}
        send_msg(self.conn, {"type": "live", "task_id": task.task_id, "track": task.track,
                             "rows": rows, "inspect": inspect})

    def serve(self) -> None:
        while True:
            msg = recv_msg(self.conn)
            if msg["type"] == "race":
                task = msg["task"]
                try:
                    runs = None
                    for attempt in range(3):
                        try:
                            runs = self.run_task(task)
                            break
                        except (TimeoutError, OSError):
                            self.track = None                 # force a clean TORCS restart
                            restart_torcs()
                            if attempt == 2:
                                raise
                    send_msg(self.conn, {"type": "done", "task_id": task.task_id, "car_ids": task.car_ids,
                                         "runs": runs})
                except Exception:
                    send_msg(self.conn, {"type": "error", "task_id": task.task_id, "car_ids": task.car_ids,
                                         "message": traceback.format_exc()})
            else:
                self.handle_control(msg)


def main() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", PORT))
    srv.listen(1)
    print(f"racer listening on {PORT}", flush=True)
    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            Racer(conn).serve()
        except Exception:
            traceback.print_exc()
        finally:
            conn.close()


if __name__ == "__main__":
    main()
