"""Local web dashboard for evolution in TORCS.

A background worker thread owns the TORCS containers: it races generations (`Trainer.run_generation`)
while training runs, or re-races stored drivers for replays (TORCS is deterministic, so a replay is
the original race again). Race telemetry streams to the browser with Server-Sent Events; car poses
come from SCR's (distFromStart, trackPos, angle) mapped onto the track's centre line rebuilt from the
TORCS track files (`simulation.track_geometry`). Only the Python standard library is used for serving.

    GET  /                 the dashboard (visualization/web/index.html)
    GET  /api/track        geometry of the track on screen (y-down canvas metres)
    GET  /api/history      per-generation statistics
    GET  /api/config       current tunables
    GET  /api/lab          algorithm / track-mode state for the Lab tab
    GET  /api/network      weights of a car's network (for the inspector diagram)
    GET  /api/frame        one race frame (same as a stream message)
    GET  /api/stream       SSE stream of race frames
    POST /api/control      {"cmd": ..., ...} commands from the UI
"""
from __future__ import annotations

import json
import math
import threading
import time
import traceback
from dataclasses import asdict, fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from ai.policy import combine
from config import Config, FitnessConfig
from evolution.algorithms import ALGORITHMS
from evolution.population import COMPONENT_OF, FITNESS_TERMS, ORIGIN_NAMES
from evolution.trainer import Trainer
from simulation.race import FINISHED, MAX_STEER, RACING, STATUS_NAMES, CarRun, to_action
from simulation.track_geometry import TRACK_NAMES, load_track
from visualization.human_race import HumanRace
from visualization.live import WAITING, Aborted, Job, LiveEvaluator

WEB_DIR = Path(__file__).parent / "web"
SAVE_PATH = Path(__file__).resolve().parent.parent / "saved_models" / "latest.npz"
FPS = 20                     # racers send telemetry ~20 times per second
COMPARE_COLORS = ["#ff5d5d", "#ffb547", "#e8e05a", "#58e0a0", "#4cc9ff", "#b388ff"]
UI_STATUS = STATUS_NAMES + ["waiting"]
CAR_LENGTH, CAR_WIDTH = 4.6, 1.9
CURRICULA = {
    "fixed": "always the same track — pick it under Overview → Track",
    "rotate": "a different training track every generation, cycling through the training set; "
              "held-out tracks are never trained on",
}
ALL_TRACKS = [t for cat in ("road", "oval", "dirt") for t in TRACK_NAMES.get(cat, [])]


def _clean(x):
    """JSON-safe values (NaN/inf -> None, numpy -> python)."""
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def input_names(cfg: Config) -> list[str]:
    return ([f"ray {a:+d}°" for a in cfg.sensors.ray_angles_deg]
            + ["speed along the car", "sideways speed", "angle to the track", "position across the track"]
            + (["engine rpm", "gear"] if cfg.network.gear_control else []))


_track_info: dict[str, dict] = {}


def track_info(name: str) -> dict:
    if name not in _track_info:
        try:
            t = load_track(name)
            _track_info[name] = {"name": name, "category": t.category, "length": t.length,
                                 "description": f"{t.category} · {t.length / 1000:.2f} km"}
        except Exception as e:  # noqa: BLE001 - a track file we cannot rebuild: still listed, flagged
            _track_info[name] = {"name": name, "category": "?", "length": 0.0, "description": f"unreadable ({e})"}
    return _track_info[name]


class Replay:
    """What to re-race: stored drivers of one generation, several generations, or archive elites."""

    def __init__(self, kind: str, policy, track: str, generation: int | None, labels: list[str],
                 colors: list[str], final_fitness, car_ids: list[int], lineage: dict | None,
                 track_index: int = 0, track_count: int = 1, duration: float | None = None):
        self.kind, self.policy, self.track, self.generation = kind, policy, track, generation
        self.labels, self.colors, self.final_fitness = labels, colors, final_fitness
        self.car_ids, self.lineage = car_ids, lineage
        self.track_index, self.track_count, self.duration = track_index, track_count, duration
        self.paused = False
        self.done = False

    def again(self) -> "Replay":
        r = Replay(self.kind, self.policy, self.track, self.generation, self.labels, self.colors,
                   self.final_fitness, self.car_ids, self.lineage, self.track_index, self.track_count, self.duration)
        r.paused = self.paused
        return r


class _Stop(Exception):
    pass


class Watch3D:
    """Races one driver in TORCS's real 3D view (noVNC in the browser), in a background thread."""

    def __init__(self, name: str = "evo-torcs-gui", port_web: int = 6080, port_udp: int = 3501):
        from simulation.viewer import Viewer3D
        # 1024x576: ~36% fewer pixels than 720p for the software renderer = higher frame rate
        self.viewer = Viewer3D(port_udp=port_udp, port_web=port_web, name=name, width=1024, height=576)
        self.state: dict = {"state": "idle"}
        self.run_lock = threading.Lock()
        self.token: dict | None = None
        self.started_container = False

    def start(self, policy, track: str, cfg: Config, label: str) -> None:
        if self.token is not None:
            self.token["cancel"] = True
        token = {"cancel": False}
        self.token = token
        self.state = {"state": "starting", "url": self.viewer.url, "label": label, "track": track,
                      "note": "starting TORCS's 3D view (5-10 s)…"}
        threading.Thread(target=self._run, args=(token, policy, track, cfg, label), daemon=True).start()

    def stop(self) -> None:
        if self.token is not None:
            self.token["cancel"] = True
        if self.state.get("state") in ("starting", "racing"):
            self.state = {**self.state, "state": "done", "note": "stopped"}

    UDP_SLOTS = 6          # SCR drivers the GUI race can hold (human + 5 AIs): host port_udp .. port_udp+5

    def _ensure_container(self, ghost: bool = True) -> None:
        """Start the GUI container like Viewer3D.start(), but with the same TORCS settings as training.

        TORCS_GHOST_CARS=1 matters even for one car: in ghost mode the grid is a single spot in the
        middle of the track, while a normal race puts the car on the (off-centre) pole position, so
        without it the 3D race starts somewhere the drivers never trained from and can drift off the
        line they learned. TORCS_TIMEOUT_US makes the SCR server wait for our action (lock-step)
        instead of moving on after 0.9 s when the Mac is busy. "Race the AI" can switch ghost mode
        off (real grid + contact), which needs a container restart, and uses up to UDP_SLOTS drivers.
        """
        import subprocess
        v = self.viewer
        if v.running():
            info = subprocess.run(["docker", "inspect", "-f",
                                   "{{range .Config.Env}}{{println .}}{{end}}{{json .HostConfig.PortBindings}}", v.name],
                                  capture_output=True, text=True).stdout
            last = f'"{3000 + self.UDP_SLOTS}/udp"'
            if ("TORCS_GHOST_CARS=1" in info) == ghost and last in info:
                return
        v.shared.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "rm", "-f", v.name], capture_output=True)
        ports = []
        for k in range(self.UDP_SLOTS):
            ports += ["-p", f"{v.port_udp + k}:{3001 + k}/udp"]
        env = ["-e", "TORCS_GHOST_CARS=1"] if ghost else []
        subprocess.run(["docker", "run", "-d", "--name", v.name, "-p", f"{v.port_web}:6080", *ports,
                        "-v", f"{v.shared}:/shared", "-e", "GUI_AUTOSTART=0", "-e", f"GUI_W={v.width}",
                        "-e", f"GUI_H={v.height}", *env, "-e", "TORCS_TIMEOUT_US=5000000", v.image, "gui"],
                       check=True, capture_output=True)
        self.started_container = True

    def _run(self, token, policy, track, cfg, label) -> None:
        """Drive one race in the GUI container, mirroring CarRun's rules (minus the time limit)."""
        import copy
        import socket
        from simulation.client import TorcsClient
        with self.run_lock:
            if token["cancel"]:
                return
            # viewing: no race-time cut-off shorter than a slow lap; crash / stuck / wrong way still end it
            vcfg = copy.deepcopy(cfg)
            vcfg.race.max_time = max(cfg.race.max_time, 900.0)
            run = CarRun(vcfg, load_track(track).length)
            last_lap_timer = 0.0
            mine = lambda: self.token is token  # noqa: E731
            client = None
            try:
                self._ensure_container()
                self.viewer.start()
                if token["cancel"]:
                    return
                if mine():
                    self.state = {**self.state, "note": "TORCS is loading the track…"}
                port = self.viewer.race(track, vcfg.race.laps)
                client = TorcsClient(port=port, timeout=10.0)
                client.connect(wait=30)
                ended, after, silent = None, 0.0, 0
                while True:
                    if token["cancel"]:
                        ended = "stopped"
                        break
                    try:
                        s = client.receive()
                    except socket.timeout:
                        silent += 1
                        if silent >= 3:
                            ended = "TORCS stopped sending sensor data"
                            break
                        continue
                    silent = 0
                    if isinstance(s, str):        # TORCS ended the race (e.g. after the last lap)
                        ended = "race ended by TORCS"
                        # TORCS closes the race as the car crosses the line, before it reports
                        # lastLapTime: count the lap from the last lap timer we saw.
                        if run.active and run.laps < vcfg.race.laps and \
                                run.progress >= 0.98 * run.track_length * vcfg.race.laps:
                            run.lap_times.append(round(last_lap_timer, 3))
                            run.laps += 1
                            run._end(FINISHED, sum(run.lap_times))
                        break
                    last_lap_timer = float(s["curLapTime"])
                    obs = run.observe(s)
                    out = policy.act(obs[None, :])[0]
                    if run.active:
                        run.record(s, out)
                    else:
                        after += 0.02
                        if after > 3.0:                   # keep the camera on it a moment
                            break
                    client.send(to_action(out, client, s))
                    if mine():
                        t = float(s["curLapTime"]) + sum(run.lap_times)
                        self.state = {**self.state, "state": "racing", "note": None,
                                      "status": STATUS_NAMES[run.status], "speed": round(run.speed * 3.6),
                                      "progress": round(run.progress), "laps": run.laps, "lap": run.laps + 1,
                                      "lapsTotal": vcfg.race.laps, "raceTime": round(t, 1),
                                      "lapTimes": [round(x, 2) for x in run.lap_times]}
            except Exception as e:  # noqa: BLE001 - shown in the UI
                traceback.print_exc()
                if mine():
                    self.state = {**self.state, "state": "error", "note": f"could not run the TORCS view: {str(e)[-300:]}"}
                return
            finally:
                if client is not None:
                    client.close()
            if mine():
                laps = [round(x, 2) for x in run.lap_times]
                if run.status == FINISHED:
                    note = "finished · " + " + ".join(f"{x:.2f} s" for x in laps)
                elif run.status != RACING:
                    note = f"{STATUS_NAMES[run.status]} after {run.progress:.0f} m ({run.time:.1f} s)"
                else:
                    note = f"{ended or 'stopped'} after {run.progress:.0f} m"
                self.state = {**self.state, "state": "done", "status": STATUS_NAMES[run.status], "lapTimes": laps,
                              "note": note}


class Lab:
    """Owns the trainer and the TORCS worker; decides what is raced."""

    def __init__(self, cfg: Config, seed: int | None = None, viewer: dict | None = None):
        self.lock = threading.RLock()
        self.lev = LiveEvaluator(cfg)
        self.lev.on_job = self._on_job
        self.lev.on_event = lambda text: setattr(self, "message", text)
        self.trainer = Trainer(cfg, seed, evaluator=self.lev)
        self.running = True
        self.speed = 4.0                 # race seconds per real second; 0 = max
        self.turbo_until: int | None = None
        self.replay: Replay | None = None
        self.skip_until: float | None = None
        self.selected: int | None = None
        self.display: Job | None = None
        self.gen_version = 0
        self.select_version = 0
        self.booting = True
        self.requests: list = []
        self.message = f"Starting {cfg.torcs.containers} TORCS containers…"
        self.v3d = Watch3D(**(viewer or {}))
        self.hr = HumanRace(self.v3d)
        self.hr.on_start, self.hr.on_end = self._race_paused, self._race_resumed
        self.hr.gen_laps = self._gen_laps
        self.last_gen_job: Job | None = None
        self._resume_after_race = None
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    # ================================================================ worker
    def _loop(self) -> None:
        try:
            self.lev.start()
        except Exception as e:  # noqa: BLE001
            self.message = f"⚠ could not start TORCS: {e}"
            traceback.print_exc()
            return
        self.booting = False
        self.message = "Generation 1 — random brains"
        self._apply_pace()
        while True:
            self.lev.abort.clear()
            with self.lock:
                todo, self.requests = self.requests, []
            for fn in todo:
                try:
                    fn()
                except Aborted:
                    self.lev.flush_stale()
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    self.message = f"⚠ {e}"
            if self.lev.abort.is_set():
                continue
            try:
                if self.replay is not None:
                    self._run_replay(self.replay)
                elif self.running or self.turbo_until is not None:
                    self._train_one()
                else:
                    time.sleep(0.05)
            except Aborted:
                self.lev.flush_stale()
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                with self.lock:
                    self.running, self.turbo_until = False, None
                    self.message = f"⚠ {str(e).splitlines()[0][:200]} — training paused"
                self._apply_pace()

    def _request(self, fn) -> None:
        """Run fn on the worker thread, cancelling whatever it is racing now."""
        with self.lock:
            self.requests.append(fn)
        self.lev.abort.set()

    def _apply_pace(self) -> None:
        if self.lev.ev is None:
            return
        rp = self.replay
        if rp is not None:
            speed = 0.0 if self.skip_until is not None else self.speed
            paused = rp.paused and self.skip_until is None
        else:
            speed = 0.0 if self.turbo_until is not None else self.speed
            paused = not self.running and self.turbo_until is None
        self.lev.set_speed(speed)
        self.lev.set_paused(paused)

    def _on_progress(self) -> None:
        job = self.display
        if self.skip_until is not None and job is not None:
            with self.lev.lock:
                now = job.time
            if now >= self.skip_until:
                self.skip_until = None
                self._apply_pace()

    def _on_job(self, job: Job) -> None:
        """A race job started on the containers: show it."""
        with self.lock:
            if not job.meta:                           # a training generation
                t = self.trainer
                job.meta = {"mode": "train", "generation": t.generation,
                            "lineage": {k: np.asarray(v).copy() for k, v in t.lineage.items()},
                            "trackIndex": t.current_tracks.index(job.track) if job.track in t.current_tracks else 0,
                            "trackCount": len(t.current_tracks)}
            if self.selected is not None and self.selected >= job.n:
                self.selected = None
            self.display = job
            self.select_version += 1

    def _train_one(self) -> None:
        self._apply_pace()
        stats = self.trainer.run_generation(on_progress=self._on_progress)
        with self.lock:
            if self.display is not None and self.display.meta.get("mode") == "train":
                self.last_gen_job = self.display
            self.gen_version += 1
            lap = f"{stats.best_lap:.2f}s" if math.isfinite(stats.best_lap) else "—"
            self.message = (f"Gen {stats.generation} on {stats.track}: best {stats.best_fitness:,.0f} · "
                            f"{stats.completion_rate:.0%} finished · best lap {lap} · {stats.wall_time:.0f}s")
            if self.turbo_until is not None and self.trainer.generation >= self.turbo_until:
                self.turbo_until = None
        self._apply_pace()

    def _run_replay(self, rp: Replay) -> None:
        job = Job(rp.policy, rp.track, self.trainer.cfg)
        job.meta = {"mode": "replay", "replay": rp}
        self._apply_pace()
        self.lev.evaluate(rp.policy, rp.track, job=job, on_progress=self._on_progress)
        with self.lock:
            rp.done = True
            self.skip_until = None
        self._apply_pace()
        while self.replay is rp and not self.lev.abort.is_set():     # hold the final state
            time.sleep(0.05)

    # ============================================================== commands
    def command(self, cmd: dict) -> dict:
        c = cmd.get("cmd")
        if c == "test_tracks":
            return self._test_tracks(cmd)            # blocking: never hold the lock while racing
        if self.booting and c not in ("select", "speed", "config"):
            return {"ok": False, "error": "TORCS is still starting — try again in a few seconds"}
        t = self.trainer
        with self.lock:
            if c == "toggle_run":
                if self.replay is not None:
                    self._exit_replay()
                    self.running = True
                else:
                    self.running = not self.running
                    self.message = "Training paused" if not self.running else f"Training — generation {t.generation}"
            elif c == "speed":
                self.speed = max(0.0, float(cmd["value"]))
            elif c == "run_gens":
                self._exit_replay()
                self.running = True
                self.turbo_until = t.generation + int(cmd.get("n", 1))
            elif c == "reset":
                self._exit_replay()
                self.turbo_until = None
                self._request(self._do_reset)
            elif c == "track":
                name = cmd["name"]
                self._exit_replay()
                if name == "__rotate__":
                    self._request(lambda: self._set_tracks("rotate"))
                else:
                    if name not in ALL_TRACKS:
                        return {"ok": False, "error": f"unknown track {name}"}
                    self._request(lambda: self._set_tracks("fixed", name))
            elif c == "track_mode":
                mode = cmd.get("mode")
                if mode not in CURRICULA:
                    return {"ok": False, "error": f"unknown track mode {mode}"}
                self._exit_replay()
                self._request(lambda: self._set_tracks(mode))
            elif c == "algorithm":
                if cmd["name"] not in ALGORITHMS:
                    return {"ok": False, "error": f"unknown algorithm {cmd['name']}"}
                self._exit_replay()
                self.turbo_until = None
                name = cmd["name"]
                self._request(lambda: self._do_algorithm(name))
            elif c == "watch":
                return self._start_replay(cmd)
            elif c == "replay_pause":
                if self.replay is not None:
                    self.replay.paused = not self.replay.paused
            elif c == "replay_track":
                rp = self.replay
                if rp is not None and rp.generation:
                    return self._start_replay({"kind": rp.kind, "gen": rp.generation,
                                               "trackIndex": int(cmd.get("index", 0)), "car": rp.car_ids[0]})
            elif c == "replay_restart":
                if self.replay is not None:
                    self._restart_replay()
            elif c == "seek":
                if self.replay is not None and self.display is not None:
                    target = float(cmd["time"])
                    with self.lev.lock:
                        now = self.display.time
                    if target < now - 0.5 or self.replay.done:
                        self._restart_replay()                 # TORCS can't rewind: race it again ...
                        self.skip_until = target if target > 0.5 else None
                    else:
                        self.skip_until = target               # ... and fast-forward at max speed
                    if self.skip_until is not None:
                        self.message = f"Skipping ahead to t = {target:.0f} s…"
            elif c == "exit_replay":
                self._exit_replay()
            elif c == "select":
                car = cmd.get("car")
                n = self.display.n if self.display is not None else 0
                self.selected = None if car is None or n == 0 else int(np.clip(car, 0, n - 1))
                self.select_version += 1
            elif c == "config":
                self._apply_config(cmd.get("values", {}))
            elif c == "save":
                path = t.save(SAVE_PATH)
                self.message = f"Saved to {path.name}"
            elif c == "load":
                if not SAVE_PATH.exists():
                    return {"ok": False, "error": "no saved run"}
                self._exit_replay()
                self.turbo_until = None
                self._request(self._do_load)
            elif c == "watch3d":
                self.hr.stop()
                return self._watch3d(cmd)
            elif c == "race_ai":
                return self._race_ai(cmd)
            elif c == "race_stop":
                self.hr.stop()
            elif c == "race_restart":
                if not self.hr.restart():
                    return {"ok": False, "error": "no race to restart"}
            elif c == "stop3d":
                self.v3d.stop()
            else:
                return {"ok": False, "error": f"unknown command {c}"}
        self._apply_pace()
        return {"ok": True}

    # ---- worker-side actions (run between races)
    def _do_reset(self) -> None:
        with self.lock:
            self.trainer.reset()
            self.gen_version += 1
            self.select_version += 1
            self.message = "Reset — new random population"

    def _do_algorithm(self, name: str) -> None:
        with self.lock:
            self.trainer.cfg.evolution.algorithm = name
            self.trainer.reset()
            self.gen_version += 1
            self.select_version += 1
            self.message = f"New run with {ALGORITHMS[name].split(' · ')[0]} — generation 1, random brains"

    def _set_tracks(self, mode: str, name: str | None = None) -> None:
        with self.lock:
            race = self.trainer.cfg.race
            race.track_mode = mode
            if name:
                race.track = name
            self.trainer.current_tracks = self.trainer.tracks_for(self.trainer.generation)
            self.gen_version += 1
            self.message = (f"Training on a fixed track: {race.track} (population kept)" if mode == "fixed" else
                            f"Training tracks rotate every generation ({len(race.training_tracks)} tracks; population kept)")

    def _do_load(self) -> None:
        with self.lock:
            torcs = self.trainer.cfg.torcs
            t = Trainer.load(SAVE_PATH, evaluator=self.lev)
            t.cfg.torcs = torcs                       # keep the containers this dashboard started
            self.lev.cfg = t.cfg
            self.trainer = t
            self.gen_version += 1
            self.select_version += 1
            self.message = f"Loaded run at generation {t.generation}"

    # ---- replays
    def _start_replay(self, cmd: dict) -> dict:
        """kind: generation (all cars) | best (its best car) | car (one car) | compare | archive."""
        t = self.trainer
        n = len(t.best_index)
        kind = cmd.get("kind", "generation")
        track_name = cmd.get("track")
        if track_name and track_name not in ALL_TRACKS:
            track_name = None
        if kind == "archive":
            alg = t.algorithm
            if not hasattr(alg, "archive_policy"):
                return {"ok": False, "error": "the archive only exists for MAP-Elites runs"}
            cells = [int(c) for c in cmd.get("cells", [])][: len(COMPARE_COLORS)]
            if not cells:
                return {"ok": False, "error": "pick at least one archive cell"}
            by_cell = {c["cell"]: c for c in (alg.ui_state() or {}).get("cells", [])}
            labels = [f"{by_cell[c]['speed']:.0f} m/s · {by_cell[c]['offset']:.2f} off-centre" if c in by_cell
                      else f"cell {c}" for c in cells]
            track = track_name or t.current_tracks[0]
            rp = Replay("archive", alg.archive_policy(cells), track, None, labels, COMPARE_COLORS[: len(cells)],
                        None, cells, {k: np.asarray(v) for k, v in alg.archive_lineage(cells).items()})
            self.message = f"Racing {len(cells)} MAP-Elites archive driver{'s' if len(cells) > 1 else ''} — different driving styles"
        elif n == 0:
            return {"ok": False, "error": "finish at least one generation first"}
        elif kind == "compare":
            gens = cmd.get("gens") or sorted({1, max(1, n // 4), max(1, n // 2), max(1, 3 * n // 4), n})
            gens = [int(np.clip(g, 1, n)) for g in gens][: len(COMPARE_COLORS)]
            policy = combine([t.best_policy_of(g) for g in gens])
            track = track_name or t.specs_of(gens[-1])[0]
            ids = [t.best_index[g - 1] for g in gens]
            lineage = {k: np.array([t.lineage_of(g)[k][i] for g, i in zip(gens, ids)])
                       for k in ("origin", "parent_a", "parent_b", "hue")}
            rp = Replay("compare", policy, track, None, [f"Gen {g}" for g in gens], COMPARE_COLORS[: len(gens)],
                        None, ids, lineage)
            self.message = "Comparing best drivers: " + ", ".join(f"Gen {g}" for g in gens) + f" on {track}"
        else:
            gen = cmd.get("gen")
            gen = int(np.clip(t.best_generation_ever if gen is None else gen, 1, n))
            fit = t.fitness_of(gen)
            specs = t.specs_of(gen)
            index = int(np.clip(cmd.get("trackIndex", 0), 0, len(specs) - 1))
            track = track_name or specs[index]
            exact = track == specs[0] and len(specs) == 1
            kept = t.kept_cars(gen)
            if kind == "generation" and kept is not None:
                ids = kept.tolist()
                labels, colors = [f"Gen {gen} · car #{c}" for c in ids], ["#4cc9ff"] * len(ids)
                self.message = (f"Generation {gen} only kept its best driver (saves keep every driver of gen 1 "
                                f"and the last {t.FULL_RECENT} generations) — replaying it on {track}")
            elif kind == "generation":
                ids = list(range(len(fit)))
                labels, colors = [], []
                self.message = f"Replaying all {len(ids)} drivers of generation {gen} on {track}"
            else:
                car = t.best_index[gen - 1] if kind == "best" or cmd.get("car") is None else int(cmd["car"])
                ids = [int(np.clip(car, 0, len(fit) - 1))]
                labels, colors = [f"Gen {gen} · car #{ids[0]}"], ["#4cc9ff"]
                self.message = (f"Replaying {'the best driver' if kind == 'best' else f'car #{ids[0]}'} "
                                f"of generation {gen} on {track}")
            try:
                policy = t.policy_of(gen, ids)
            except KeyError as e:
                return {"ok": False, "error": f"{e.args[0]} — only the best driver of each older generation is saved"}
            duration = t.history[gen - 1].sim_time if exact else None
            rp = Replay(kind if kind != "car" else "best", policy, track, gen, labels, colors,
                        fit[ids] if exact else None, ids,
                        {k: np.asarray(v)[ids] for k, v in t.lineage_of(gen).items()},
                        index, len(specs), duration)
            if kind == "generation" and self.selected is not None and self.selected >= len(ids):
                self.selected = None
        if rp.kind != "generation":
            self.selected = 0
        self.select_version += 1
        self.skip_until = None
        if self.replay is None and self.display is not None and self.display.meta.get("mode") == "train" \
                and not self.display.done:
            self.message += f" · live training will re-race generation {t.generation} when you go back"
        self.replay = rp
        self.lev.abort.set()
        return {"ok": True}

    def _restart_replay(self) -> None:
        self.replay = self.replay.again()
        self.skip_until = None
        self.lev.abort.set()

    def _exit_replay(self) -> None:
        if self.replay is not None:
            self.replay = None
            self.skip_until = None
            self.select_version += 1
            self.message = f"Back to live training — generation {self.trainer.generation}"
            self.lev.abort.set()

    # ---- generalisation test
    def _test_tracks(self, cmd: dict) -> dict:
        t = self.trainer
        if self.booting:
            return {"ok": False, "error": "TORCS is still starting"}
        if not t.best_index:
            return {"ok": False, "error": "finish at least one generation first"}
        gen = int(np.clip(cmd.get("gen") or t.best_generation_ever, 1, len(t.best_index)))
        policy = t.best_policy_of(gen)
        trained = {s for g in range(1, len(t.history) + 1) for s in t.specs_of(g)}
        names = list(dict.fromkeys(list(t.specs_of(gen)) + list(t.cfg.race.heldout_tracks)))
        out: dict = {}
        done = threading.Event()

        def run():
            try:
                self.message = f"Generalisation test: racing gen {gen}'s best driver on {len(names)} tracks…"
                self.lev.set_speed(0.0)
                self.lev.set_paused(False)
                jobs = self.lev.evaluate_many([(policy, name) for name in names])
                rows = []
                for name, job in zip(names, jobs):
                    r = job.runs[0]
                    lap = min(r.lap_times) if r.lap_times else None
                    rows.append({"spec": name, "name": f"{name} ({track_info(name)['category']})",
                                 "seen": name in trained, "finished": r.status == FINISHED,
                                 "progress": round(float(np.clip(r.progress / (t.cfg.race.laps * job.length), 0, 1)), 3),
                                 "lap": None if lap is None else round(lap, 2), "status": STATUS_NAMES[r.status]})
                fin = sum(r["finished"] for r in rows)
                self.message = f"Generalisation test: gen {gen}'s best driver finished {fin}/{len(rows)} tracks"
                out.update({"ok": True, "generation": gen, "rows": rows})
            except Aborted:
                out.update({"ok": False, "error": "test interrupted"})
                raise
            except Exception as e:  # noqa: BLE001
                out.update({"ok": False, "error": str(e)[:300]})
            finally:
                done.set()
                self._apply_pace()

        self._request(run)
        done.wait(timeout=1800)
        return _clean(out) if out else {"ok": False, "error": "test timed out"}

    # ---- 3D view
    def _watch3d(self, cmd: dict) -> dict:
        t, job = self.trainer, self.display
        if cmd.get("best") or job is None:
            if not t.best_index:
                return {"ok": False, "error": "finish at least one generation first"}
            g = int(cmd.get("gen") or t.best_generation_ever)
            track = cmd.get("track") if cmd.get("track") in ALL_TRACKS else t.specs_of(g)[0]
            policy, label = t.best_policy_of(g), f"best driver of gen {g}"
        else:
            car = cmd.get("car")
            i = int(np.clip((self.selected or 0) if car is None else car, 0, job.n - 1))
            policy, track = job.policy.subset([i]), job.track
            rp = job.meta.get("replay")
            if rp is not None:
                cid = rp.car_ids[i] if rp.car_ids else i
                label = rp.labels[i] if rp.labels and rp.kind in ("compare", "archive") else \
                    f"gen {rp.generation} · car #{cid}"
            else:
                label = f"gen {job.meta.get('generation')} · car #{i}"
        self.v3d.start(policy, track, t.cfg, label)
        self.message = f"3D view: {label} on {track} (real time)"
        return {"ok": True, "url": self.v3d.viewer.url}

    # ---- race the AI (a human drives in the TORCS view)
    def _race_ai(self, cmd: dict) -> dict:
        """opponents: list of {"kind": "best" | "latest" | "first" | "middle" | "gen", "gen": g}."""
        t = self.trainer
        if not t.best_index:
            return {"ok": False, "error": "finish at least one generation first"}
        n = len(t.best_index)
        picks = cmd.get("opponents") or [{"kind": "best"}]
        opponents, seen = [], set()
        for p in picks[:5]:
            kind = p.get("kind", "best")
            g = {"best": t.best_generation_ever, "latest": n, "first": 1, "middle": max(1, (n + 1) // 2)}.get(
                kind, p.get("gen"))
            g = int(np.clip(int(g or n), 1, n))
            if g in seen:
                continue
            seen.add(g)
            name = {"best": f"best AI (gen {g})", "latest": f"latest gen {g}", "first": "gen 1 (random)",
                    "middle": f"gen {g}"}.get(kind, f"gen {g}")
            opponents.append((t.best_policy_of(g), name))
        track = cmd.get("track") if cmd.get("track") in ALL_TRACKS else t.current_tracks[0]
        laps = int(np.clip(cmd.get("laps", t.cfg.race.laps), 1, 10))
        ghost = bool(cmd.get("ghost", True))
        self.v3d.stop()
        self.hr.start(opponents, track, laps, ghost, t.cfg, aids=bool(cmd.get("aids", True)))
        self.message = (f"Race the AI on {track}: you vs " + ", ".join(lab for _, lab in opponents) +
                        (" (ghosts)" if ghost else " (contact)") + " — training pauses meanwhile")
        return {"ok": True, "url": self.v3d.viewer.url}

    def _race_paused(self) -> None:
        with self.lock:
            self._resume_after_race = (self.running, self.replay.paused if self.replay else None)
            self.running = False
            if self.replay is not None:
                self.replay.paused = True
        self._apply_pace()

    def _race_resumed(self) -> None:
        with self.lock:
            if self._resume_after_race is not None:
                running, rp_paused = self._resume_after_race
                self.running = running or self.running
                if self.replay is not None and rp_paused is not None:
                    self.replay.paused = rp_paused
                self._resume_after_race = None
        self._apply_pace()

    def _gen_laps(self) -> list:
        job = self.last_gen_job
        if job is None or job.track != self.hr.state.get("track"):
            return []
        with self.lev.lock:
            laps = job.lap_times()
        self._gen_laps.__func__.generation = job.meta.get("generation")
        self._gen_laps.__func__.population = job.n
        return [min(x) for x in laps if x]

    def _apply_config(self, v: dict) -> None:
        cfg = self.trainer.cfg
        ev, race = cfg.evolution, cfg.race
        if "population" in v:
            ev.population = int(np.clip(v["population"], 4, 1000))
        if "elite" in v:
            ev.elite = int(np.clip(v["elite"], 0, ev.population))
        for k in ("mutation_rate", "mutation_strength", "crossover_rate", "survivor_frac"):
            if k in v:
                setattr(ev, k, float(v[k]))
        if "laps" in v:
            race.laps = int(np.clip(v["laps"], 1, 10))
        if "max_time" in v:
            race.max_time = float(np.clip(v["max_time"], 10, 1200))
        for k, val in v.get("fitness", {}).items():
            if hasattr(cfg.fitness, k):
                setattr(cfg.fitness, k, float(val))
        self.message = "Settings updated (applied from the next generation)"

    # ============================================================= snapshots
    @staticmethod
    def _lineage(job: Job | None) -> dict | None:
        if job is None:
            return None
        rp = job.meta.get("replay")
        return rp.lineage if rp is not None else job.meta.get("lineage")

    def frame(self) -> dict:
        with self.lock:
            t, job = self.trainer, self.display
            rp = job.meta.get("replay") if job is not None else None
            live_rp = self.replay
            base = {
                "mode": "replay" if live_rp is not None else "train",
                "replayKind": live_rp.kind if live_rp else None,
                "replayGen": live_rp.generation if live_rp else None,
                "replayPaused": live_rp.paused if live_rp else False,
                "replayDone": bool(live_rp and live_rp.done),
                "replayDuration": (live_rp.duration or t.cfg.race.max_time) if live_rp else None,
                "running": self.running, "speed": self.speed,
                "turbo": self.turbo_until is not None or self.speed == 0, "turboUntil": self.turbo_until,
                "skipping": self.skip_until is not None,
                "generation": t.generation, "genVersion": self.gen_version, "selectVersion": self.select_version,
                "algorithm": t.algorithm.name, "trackMode": t.cfg.race.track_mode,
                "message": self.message, "booting": self.booting, "viewer": self.v3d.state, "race": self.hr.state,
                "labels": [], "colors": [], "lapTimes": [],
                "carsPerRace": t.cfg.torcs.cars_per_race, "containers": t.cfg.torcs.containers,
            }
            if job is None or rp is not live_rp:
                # nothing raced yet, or what is on the containers is not what the UI asked for yet
                track = live_rp.track if live_rp is not None else t.current_tracks[0]
                return _clean({**base, "track": track, "trackName": track, "time": 0.0, "n": 0, "alive": 0,
                               "finished": 0, "waiting": 0, "cars": [], "progress": [], "fitness": [],
                               "finalFitness": None, "carIds": None, "speeds": [], "elev": [], "lineage": None,
                               "raceIndex": 1, "raceCount": 1, "leader": None, "focus": None, "selected": None,
                               "focusRays": [], "car": None, "groups": 0})
            with self.lev.lock:
                status = job.status()
                xy, heading, spd, elev = job.poses()
                prog_m = job.progress_m()
                parts = job.fitness_parts()
                lap_times = job.lap_times()
                jtime = job.time
                inspect = dict(job.inspect)
                track_pos = {i: float(r[2]) for i, r in job.rows.items()}
            race_len = t.cfg.race.laps * job.length
            prog = np.clip(prog_m / race_len, -1, 1)
            fit_now = sum(parts.values())
            racing = status == RACING
            n = job.n
            order = np.lexsort((-prog_m, ~racing))
            leader = int(order[0]) if n else None
            sel = self.selected if self.selected is not None and self.selected < n else None
            focus = sel if sel is not None else leader
            if rp is not None:
                final, car_ids, labels, colors = rp.final_fitness, rp.car_ids, rp.labels, rp.colors
                race_index, race_count = rp.track_index + 1, rp.track_count
            else:
                final, car_ids, labels, colors = None, None, [], []
                race_index, race_count = job.meta.get("trackIndex", 0) + 1, job.meta.get("trackCount", 1)
            lin = self._lineage(job)
            obs_f, act_f = inspect.get(focus, (None, None)) if focus is not None else (None, None)
            obs_f = np.zeros(t.n_inputs) if obs_f is None else np.asarray(obs_f, dtype=float)
            nr = len(t.cfg.sensors.ray_angles_deg)
            out = {
                **base,
                "track": job.track, "trackName": job.track,
                "time": round(jtime, 2), "n": n,
                "alive": int(racing.sum()), "finished": int((status == FINISHED).sum()),
                "waiting": int((status == WAITING).sum()),
                "cars": np.column_stack([xy.round(2), heading.round(3), status]).ravel().tolist(),
                "progress": prog.round(3).tolist(),
                "fitness": fit_now.round(0).tolist(),
                "finalFitness": np.asarray(final).round(0).tolist() if final is not None else None,
                "carIds": car_ids, "speeds": spd.round(1).tolist(), "elev": np.round(elev, 2).tolist(),
                "lineage": None if lin is None else {"origin": np.asarray(lin["origin"]).astype(int).tolist(),
                                                     "hue": np.asarray(lin["hue"]).round(1).tolist()},
                "raceIndex": race_index, "raceCount": race_count,
                "leader": leader, "focus": focus, "selected": sel,
                "focusRays": (obs_f[:nr] * t.cfg.sensors.ray_range).round(1).tolist(),
                "labels": labels, "colors": colors,
                "lapTimes": [lt[0] if lt else None for lt in lap_times]
                if rp is not None and rp.kind != "generation" else [],
                "groups": len(job.tasks),
            }
            out["car"] = None if focus is None else self._inspect(
                job, focus, status, obs_f, act_f, spd, prog, prog_m, parts, fit_now, final, car_ids, lap_times,
                track_pos.get(focus, 0.0))
            return _clean(out)

    def _origin(self, job: Job, i: int) -> dict | None:
        lin = self._lineage(job)
        if lin is None:
            return None
        rp = job.meta.get("replay")
        gen = (rp.generation or 0) if rp is not None else job.meta.get("generation", 0)
        info = {"origin": ORIGIN_NAMES[int(lin["origin"][i])], "generation": gen,
                "hue": round(float(lin["hue"][i]), 1), "parents": []}
        if self.trainer.algorithm.name == "map_elites" and info["origin"] in ("mutant", "crossover"):
            info["note"] = "bred from MAP-Elites archive elites (the best driver of a driving style)"
        if gen > 1 and gen - 1 <= len(self.trainer.generation_fitness):
            prev = self.trainer.fitness_of(gen - 1)
            ranks = np.empty(len(prev), int)
            ranks[np.argsort(-prev, kind="stable")] = np.arange(1, len(prev) + 1)
            for key in ("parent_a", "parent_b"):
                p = int(lin[key][i])
                if 0 <= p < len(prev):
                    info["parents"].append({"car": p, "rank": int(ranks[p]), "fitness": round(float(prev[p]), 1),
                                            "of": len(prev)})
        return info

    def _inspect(self, job, i, status, obs, act, spd, prog, prog_m, parts, fit_now, final, car_ids, lap_times,
                 track_pos) -> dict:
        """Everything about one car: what it sees, what its neurons do, what it chooses."""
        act = [0.0, 0.0, 0.0] if act is None else list(act)
        run = job.runs[i]
        D = max(1, self.trainer.cfg.torcs.cars_per_race)
        return {
            "index": i,
            "originalIndex": car_ids[i] if car_ids else i,
            "status": UI_STATUS[int(status[i])],
            "group": i // D + 1, "groups": len(job.tasks),
            "inputs": np.round(obs, 3).tolist(),
            "nodes": job.policy.node_values(i, obs),
            "actions": np.round(act, 3).tolist(),
            "speed": round(float(spd[i]), 2),
            "steeringDeg": round(float(np.rad2deg(act[0] * MAX_STEER)), 1),   # + = left (SCR convention)
            "lateral": round(-track_pos * job.geom.width / 2, 2),             # metres, + = right of centre
            "trackPos": round(track_pos, 3),
            "progress": float(prog[i]), "progressM": round(float(prog_m[i]), 1),
            "laps": int(run.laps) if run is not None else int(max(prog_m[i], 0) // job.length),
            "lapTimes": [round(x, 2) for x in lap_times[i]],
            "fitnessParts": {k: round(float(v[i]), 1) for k, v in parts.items()},
            "fitnessNow": round(float(fit_now[i]), 1),
            "fitnessExact": run is not None,
            "finalFitness": None if final is None else round(float(final[i]), 1),
            "origin": self._origin(job, i),
        }

    def network_json(self, car: int | None = None) -> dict:
        with self.lock:
            job = self.display
            if job is None:
                return {"car": None}
            i = int(np.clip(car if car is not None else (self.selected or 0), 0, job.n - 1))
            graph = job.policy.graph(i, input_names(self.trainer.cfg))
            return _clean({"car": i, "selectVersion": self.select_version, **graph})

    def track_json(self) -> dict:
        with self.lock:
            job, rp = self.display, self.replay
            if rp is not None:
                name = rp.track
            elif job is not None and job.meta.get("replay") is None:
                name = job.track
            else:
                name = self.trainer.current_tracks[0]
            cfg = self.trainer.cfg
        tr = load_track(name)
        step = max(1, len(tr.center) // 1500)
        flip = lambda a: np.column_stack([a[::step, 0], -a[::step, 1]]).round(2).tolist()  # noqa: E731
        elev = getattr(tr, "elevation", None)           # metres per centre-line sample, if the geometry has it
        elev = np.zeros(len(tr.center)) if elev is None else np.asarray(elev, dtype=float)
        return {
            "name": name, "description": track_info(name)["description"], "length": tr.length,
            "halfWidth": tr.width / 2, "left": flip(tr.left), "right": flip(tr.right), "center": flip(tr.center),
            "elevation": elev[::step].round(2).tolist(), "hasElevation": bool(np.any(elev)),
            "banking": (np.zeros(len(tr.center)) if getattr(tr, "banking", None) is None
                        else np.asarray(tr.banking, dtype=float))[::step].round(4).tolist(),
            "start": [0.0, 0.0], "startHeading": 0.0,
            # SCR rangefinder angles: negative = left of the car (scr_server/sensors.cpp). On the
            # y-down canvas a positive rotation turns clockwise (= right), so they are used as is.
            "rayAngles": np.deg2rad(cfg.sensors.ray_angles_deg).round(4).tolist(),
            "rayLength": cfg.sensors.ray_range,
            "carLength": CAR_LENGTH, "carWidth": CAR_WIDTH,
            "tracks": [{"name": n, "description": track_info(n)["description"]} for n in ALL_TRACKS],
        }

    def lab_json(self) -> dict:
        with self.lock:
            t = self.trainer
            race = t.cfg.race
            return _clean({"algorithm": t.algorithm.name, "algorithmUI": t.algorithm.ui_state(),
                           "trackMode": race.track_mode, "curriculumUI": None,
                           "tracksPerGen": 1, "difficulty": None,
                           "currentSpecs": t.current_tracks, "currentNames": t.current_tracks,
                           "trainingTracks": list(race.training_tracks), "heldoutTracks": list(race.heldout_tracks),
                           "fixedTrack": race.track})

    def history_json(self) -> dict:
        with self.lock:
            return _clean({"history": [asdict(h) for h in self.trainer.history]})

    def config_json(self) -> dict:
        with self.lock:
            cfg = self.trainer.cfg
            race = cfg.race
            terms = [{"key": f.name, "component": COMPONENT_OF[f.name], "weight": getattr(cfg.fitness, f.name),
                      "sign": FITNESS_TERMS[f.name][0], "per": FITNESS_TERMS[f.name][1],
                      "description": FITNESS_TERMS[f.name][2]} for f in fields(cfg.fitness)]
            name = self.trainer.current_tracks[0]
            rules = {"laps": race.laps, "maxTime": race.max_time, "stuckTime": race.stuck_time,
                     "stuckDistance": race.stuck_distance,
                     "wrongWayDeg": round(math.degrees(race.wrong_way_angle)),
                     "offtrackMargin": race.offtrack_margin,
                     "trackLength": round(track_info(name)["length"], 1), "trackName": name}
            layout = self.trainer.layout
            network = layout.describe() if layout is not None else \
                {"neat": "NEAT: structure evolves per driver",
                 "layers": "layers and neurons evolve per driver"}.get(self.trainer.algorithm.name, "evolving")
            return {"config": cfg.to_dict(), "network": network,
                    "algorithms": ALGORITHMS, "curricula": CURRICULA,
                    "fitnessTerms": terms, "rules": rules, "fitnessDefaults": asdict(FitnessConfig()),
                    "inputNames": input_names(cfg), "tracks": ALL_TRACKS, "savedRun": SAVE_PATH.exists()}


def make_handler(lab: Lab):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(json.dumps(obj).encode(), "application/json", code)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            routes = {"/api/track": lab.track_json, "/api/history": lab.history_json,
                      "/api/config": lab.config_json, "/api/lab": lab.lab_json, "/api/frame": lab.frame}
            if path in ("/", "/index.html"):
                self._send((WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/network":
                self._json(lab.network_json(int(params["car"]) if params.get("car", "").isdigit() else None))
            elif path in routes:
                self._json(routes[path]())
            elif path == "/api/stream":
                self._stream()
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path == "/api/drive":                  # human driver input (Race the AI), ~20/s
                n = int(self.headers.get("Content-Length", 0))
                try:
                    return self._json(lab.hr.set_input(json.loads(self.rfile.read(n) or b"{}")))
                except Exception as e:  # noqa: BLE001
                    return self._json({"ok": False, "error": str(e)}, 400)
            if self.path != "/api/control":
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                cmd = json.loads(self.rfile.read(n) or b"{}")
                self._json(lab.command(cmd))
            except Exception as e:  # surface errors in the UI instead of killing the thread
                traceback.print_exc()
                self._json({"ok": False, "error": str(e)}, 400)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    data = json.dumps(lab.frame(), separators=(",", ":"))
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(1 / FPS)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        import sys
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            super().handle_error(request, client_address)


def serve(cfg: Config | None = None, host: str = "127.0.0.1", port: int = 8000, seed: int | None = None,
          viewer: dict | None = None) -> None:
    lab = Lab(cfg or Config(), seed, viewer)
    server = QuietServer((host, port), make_handler(lab))
    print(f"Evolutionary Racing (TORCS) lab running at http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("stopping TORCS containers…", flush=True)
        lab.v3d.stop()
        lab.lev.close()
        if lab.v3d.started_container:
            lab.v3d.viewer.stop()
