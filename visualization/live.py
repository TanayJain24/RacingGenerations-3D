"""Live, interruptible evaluation for the dashboard.

`LiveEvaluator` wraps `simulation.evaluator.Evaluator` (same `evaluate()` signature, so it can be
handed to `Trainer(..., evaluator=...)`) and adds what the dashboard needs:

- every `evaluate()` call becomes a `Job` that keeps the latest telemetry of *its own* cars (live
  messages from races that belong to an older, cancelled job are ignored), the final `CarRun`s of
  the groups that are done, and an estimate of each race's clock;
- `abort` (a threading.Event) cancels the running job: queued races are taken off the queue,
  races already on a container are left to finish and their results are discarded later
  (`flush_stale()` runs them out at maximum speed);
- `evaluate_many()` races several (policy, track) pairs at once (generalisation tests).

Nothing in simulation/ is modified: the wrapper only uses the Evaluator's task / result queues
and replaces its `_on_live` hook on the instance.
"""
from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace

import numpy as np

from config import Config
from evolution.population import fitness_components
from simulation.race import RACING
from simulation.track_geometry import load_track

WAITING = 6          # extra status for the UI: the car's group has not started racing yet


class Aborted(Exception):
    """The job was cancelled from the dashboard."""


class Job:
    """One evaluate() call: `policy.n` drivers racing on `track` in groups of `cars_per_race`."""

    def __init__(self, policy, track: str, cfg: Config, track_length: float | None = None):
        self.policy, self.track, self.cfg = policy, track, cfg
        self.geom = load_track(track)
        self.length = float(track_length or self.geom.length)
        self.n = policy.n
        self.tasks: dict[int, list[int]] = {}       # task id -> car ids (indices into policy)
        self.rows: dict[int, tuple] = {}            # car -> (id, dist, trackPos, angle, speed m/s, status, progress)
        self.inspect: dict[int, tuple] = {}         # car -> (obs list | None, action list)
        self.runs: list = [None] * self.n           # final CarRun once the car's group is done
        self.clock: dict[int, float] = {}           # task id -> estimated race seconds
        self.task_done: set[int] = set()
        self._last: dict[int, tuple] = {}
        self.speed_sum = np.zeros(self.n)
        self.speed_cnt = np.zeros(self.n)
        self.brake_sum = np.zeros(self.n)
        self.done = False
        self.meta: dict = {}                        # set by the dashboard (mode, labels, lineage, ...)

    # ------------------------------------------------------------ telemetry
    def on_live(self, msg: dict, speed: float, paused: bool) -> None:
        tid, now = msg["task_id"], time.perf_counter()
        cur = {}
        for row in msg["rows"]:
            cid = int(row[0])
            self.rows[cid] = row
            if row[5] == RACING:
                self.speed_sum[cid] += max(float(row[4]), 0.0)
                self.speed_cnt[cid] += 1
                cur[cid] = (float(row[6]), float(row[4]))
        for cid, (obs, act) in msg["inspect"].items():
            self.inspect[int(cid)] = (obs, act)
            if int(cid) in cur:
                self.brake_sum[int(cid)] += float(act[2])
        # Race clock. Snapshots carry no time stamp, so estimate the race time that passed from
        # how far the moving cars got (distance / speed); fall back to wall time x sim speed.
        prev = self._last.get(tid)
        if prev is None:
            self.clock.setdefault(tid, 0.0)
        else:
            wall = now - prev[0]
            est = [(p - prev[1][c][0]) / (0.5 * (s + prev[1][c][1]))
                   for c, (p, s) in cur.items() if c in prev[1] and min(s, prev[1][c][1]) > 3.0]
            if est:
                dt = float(np.median(est))
            else:
                dt = 0.0 if paused else wall * (speed if speed > 0 else 20.0)
            self.clock[tid] = self.clock.get(tid, 0.0) + float(np.clip(dt, 0.0, max(wall, 0.05) * 400))
        self._last[tid] = (now, cur)

    def on_done(self, tid: int, runs: list) -> None:
        for cid, run in zip(self.tasks[tid], runs):
            self.runs[cid] = run
        self.clock[tid] = max([r.time for r in runs] + [0.0])
        self.task_done.add(tid)
        if len(self.task_done) == len(self.tasks):
            self.done = True

    # ---------------------------------------------------------------- views
    @property
    def time(self) -> float:
        """Race clock of the groups on track now (of the last group once everything is done)."""
        active = [self.clock[t] for t in self.tasks if t in self.clock and t not in self.task_done]
        if active:
            return max(active)
        return max(self.clock.values(), default=0.0)

    def status(self) -> np.ndarray:
        out = np.full(self.n, WAITING, dtype=int)
        for i in range(self.n):
            if self.runs[i] is not None:
                out[i] = self.runs[i].status
            elif i in self.rows:
                out[i] = int(self.rows[i][5])
        return out

    def progress_m(self) -> np.ndarray:
        return np.array([self.runs[i].progress if self.runs[i] is not None
                         else float(self.rows[i][6]) if i in self.rows else 0.0 for i in range(self.n)])

    def poses(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(x, y) in y-DOWN canvas metres, canvas heading, speed m/s, elevation (m, 0 if the track
        geometry has no elevation profile); waiting cars sit on the start line."""
        d = np.zeros(self.n)
        tp = np.zeros(self.n)
        ang = np.zeros(self.n)
        spd = np.zeros(self.n)
        for i, row in self.rows.items():
            if 0 <= i < self.n:
                d[i], tp[i], ang[i], spd[i] = row[1], row[2], row[3], row[4]
        xy = self.geom.position(d, np.clip(tp, -3, 3))
        heading = self.geom.heading_at(d) - ang          # maths convention (CCW, y up)
        xy[:, 1] *= -1                                   # canvas: y down ...
        z = np.asarray(self.geom.height_at(d), dtype=float) if hasattr(self.geom, "height_at") \
            else np.zeros(self.n)
        bank = getattr(self.geom, "banking", None)
        if bank is not None and len(bank) == len(self.geom.center):  # banked road: off-centre cars sit higher / lower
            s = self.geom._s[:-1]
            b = np.interp(np.mod(d, self.geom.length), s, bank)
            z = z + np.tan(b) * np.clip(tp, -1.2, 1.2) * self.geom.width / 2
        return xy, -heading, spd, z                      # ... so headings flip sign too

    def fitness_parts(self) -> dict[str, np.ndarray]:
        """Fitness terms so far: exact for finished groups, an estimate for cars still racing."""
        n, cfg = self.n, self.cfg
        status = self.status()
        racing_status = np.where(status == WAITING, RACING, status)
        prog = self.progress_m()
        laps = np.minimum(np.floor(np.maximum(prog, 0) / max(self.length, 1.0)), cfg.race.laps)
        end_time = np.full(n, np.nan)
        alive = np.maximum(self.speed_cnt, 1)
        speed_sum, steer_sum, brake_sum = self.speed_sum.copy(), np.zeros(n), self.brake_sum.copy()
        for i, r in enumerate(self.runs):
            if r is None:
                continue
            laps[i], end_time[i] = r.laps, r.end_time
            alive[i] = max(r.alive_steps, 1)
            speed_sum[i], steer_sum[i], brake_sum[i] = r.speed_sum, r.steer_change_sum, r.brake_sum
        sim = SimpleNamespace(cfg=cfg, status=racing_status, progress=prog, laps=laps, end_time=end_time,
                              alive_steps=alive, speed_sum=speed_sum, steer_change_sum=steer_sum,
                              brake_sum=brake_sum, track=SimpleNamespace(length=self.length))
        return fitness_components(sim, cfg.fitness)

    def lap_times(self) -> list[list[float]]:
        return [list(r.lap_times) if r is not None else [] for r in self.runs]


class LiveEvaluator:
    """Drop-in evaluator for the Trainer with live telemetry per job and cancellation."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ev = None
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.job: Job | None = None
        self.abort = threading.Event()
        self.stale: set[int] = set()             # cancelled races still running on a container
        self.on_job = None                       # callback(job) when a job starts
        self.on_event = None
        self.closed = False

    def start(self) -> None:
        from simulation.evaluator import Evaluator
        self.ev = Evaluator(self.cfg)
        self.ev._on_live = self._on_live         # per-job telemetry instead of the shared dict
        self.ready.set()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self, every: float = 5.0) -> None:
        """Restart racer containers that disappeared (e.g. removed by a `docker rm` elsewhere).

        The Evaluator's links reconnect on their own and hand an interrupted race to another
        container, so a restarted container just picks up work again.
        """
        import copy
        import subprocess
        from simulation.evaluator import racer_name, start_racers
        t = self.cfg.torcs
        names = {racer_name(k): k for k in range(t.first_container, t.first_container + t.containers)}
        while not self.closed:
            time.sleep(every)
            try:
                out = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True,
                                     text=True, timeout=20).stdout.split()
            except (OSError, subprocess.SubprocessError):
                continue
            if self.closed:
                return
            for name, k in names.items():
                if name not in out:
                    one = copy.deepcopy(self.cfg)
                    one.torcs.first_container, one.torcs.containers = k, 1
                    try:
                        start_racers(one)
                        if self.on_event:
                            self.on_event(f"container {name} had disappeared — restarted it")
                    except Exception as e:  # noqa: BLE001
                        if self.on_event:
                            self.on_event(f"⚠ container {name} is gone and could not be restarted: {e}")

    # ---------------------------------------------------------- pace control
    @property
    def speed(self) -> float:
        return self.ev.speed if self.ev else 0.0

    @property
    def paused(self) -> bool:
        return self.ev.paused if self.ev else False

    def set_speed(self, v: float) -> None:
        if self.ev and float(v) != self.ev.speed:
            self.ev.set_speed(v)

    def set_paused(self, v: bool) -> None:
        if self.ev and bool(v) != self.ev.paused:
            self.ev.set_paused(v)

    def close(self) -> None:
        self.closed = True
        if self.ev:
            self.ev.close()

    # ------------------------------------------------------------- telemetry
    def _on_live(self, msg: dict) -> None:
        with self.lock:
            job = self.job
            if job is not None and msg["task_id"] in job.tasks:
                job.on_live(msg, self.ev.speed, self.ev.paused)

    # ------------------------------------------------------------ evaluation
    def _submit(self, job: Job) -> list:
        from simulation.evaluator import Task
        D = self.cfg.torcs.cars_per_race
        tasks = []
        for start in range(0, job.n, D):
            ids = list(range(start, min(job.n, start + D)))
            self.ev._task_id += 1
            tid = self.ev._task_id
            job.tasks[tid] = ids
            tasks.append(Task(tid, ids, job.policy.subset(ids), job.track, job.length, self.cfg))
        return tasks

    def evaluate(self, policy, track: str, track_length: float | None = None, on_progress=None,
                 job: Job | None = None) -> list:
        """Race every driver in `policy` on `track`; one CarRun per driver (raises Aborted)."""
        self.ready.wait()
        job = job or Job(policy, track, self.cfg, track_length)
        tasks = self._submit(job)
        with self.lock:
            self.job = job
        if self.on_job:
            self.on_job(job)
        for t in tasks:
            self.ev.tasks.put(t)
        self._collect({tid: job for tid in job.tasks}, on_progress)
        return job.runs

    def evaluate_many(self, items: list[tuple], on_progress=None) -> list[Job]:
        """Race several (policy, track) pairs at once; returns their Jobs (not shown live)."""
        self.ready.wait()
        jobs = [Job(p, track, self.cfg) for p, track in items]
        owner, tasks = {}, []
        for job in jobs:
            for t in self._submit(job):
                owner[t.task_id] = job
                tasks.append(t)
        for t in tasks:
            self.ev.tasks.put(t)
        self._collect(owner, on_progress)
        return jobs

    def _collect(self, owner: dict[int, Job], on_progress) -> None:
        pending = set(owner)
        while pending:
            if self.abort.is_set():
                self._cancel(pending)
                raise Aborted()
            try:
                msg = self.ev.results.get(timeout=0.1)
            except queue.Empty:
                if on_progress:
                    try:
                        on_progress()
                    except Aborted:
                        self._cancel(pending)
                        raise
                continue
            tid = msg["task_id"]
            if tid not in pending:
                self.stale.discard(tid)          # result of a cancelled race: ignore
                continue
            pending.discard(tid)
            if msg["type"] == "error":
                self._cancel(pending)
                raise RuntimeError(f"TORCS race failed for cars {msg['car_ids']}:\n{msg['message']}")
            with self.lock:
                owner[tid].on_done(tid, msg["runs"])

    def _cancel(self, pending: set[int]) -> None:
        """Take this job's queued races off the queue; the ones already racing become stale."""
        kept, removed = [], set()
        while True:
            try:
                t = self.ev.tasks.get_nowait()
            except queue.Empty:
                break
            if t is not None and t.task_id in pending:
                removed.add(t.task_id)
            else:
                kept.append(t)
        for t in kept:
            self.ev.tasks.put(t)
        self.stale |= pending - removed

    def flush_stale(self, timeout: float = 180.0) -> None:
        """Run cancelled races that are still on a container to their end, at maximum speed."""
        if not self.stale or self.ev is None:
            return
        speed, paused = self.ev.speed, self.ev.paused
        self.set_speed(0.0)
        self.set_paused(False)
        deadline = time.time() + timeout
        while self.stale and time.time() < deadline:
            try:
                msg = self.ev.results.get(timeout=0.1)
            except queue.Empty:
                continue
            self.stale.discard(msg["task_id"])
        self.set_speed(speed)
        self.set_paused(paused)
