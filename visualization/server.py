"""Local web dashboard.

A background thread runs the Trainer (live, sped up, or turbo) and the HTTP server
streams snapshots of the race to the browser with Server-Sent Events. Only the Python
standard library is used for serving.

    GET  /                 the dashboard (visualization/web/index.html)
    GET  /api/track        geometry of the track currently on screen
    GET  /api/history      per-generation statistics
    GET  /api/config       current tunables
    GET  /api/network      weights of the selected car's network (for the inspector diagram)
    GET  /api/stream       SSE stream of race frames (~30 fps)
    POST /api/control      {"cmd": ..., ...} commands from the UI
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from config import Config, FitnessConfig
from ai.policy import combine
from evolution.algorithms import ALGORITHMS
from evolution.curriculum import CURRICULA
from evolution.evolution import Race, Trainer
from evolution.population import COMPONENT_OF, FITNESS_TERMS, ORIGIN_NAMES, fitness_components
from simulation.environment import FINISHED, RACING, STATUS_NAMES
from simulation.tracks import TRACKS, TRACK_NAMES, Track, describe_spec, load_track, load_track_spec, make_spec

WEB_DIR = Path(__file__).parent / "web"
SAVE_PATH = Path(__file__).resolve().parent.parent / "saved_models" / "latest.npz"
FPS = 30
COMPARE_COLORS = ["#ff5d5d", "#ffb547", "#e8e05a", "#58e0a0", "#4cc9ff", "#b388ff"]
OUTPUT_NAMES = ["steering", "throttle", "brake"]


def _clean(x):
    """JSON-safe floats (NaN/inf -> None)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def input_names(cfg: Config) -> list[str]:
    s = cfg.sensors
    return ([f"ray {a:+d}°" for a in s.ray_angles_deg]
            + ["speed", "heading error", "lateral offset"]
            + [f"curve {d:g} m ahead" for d in s.lookahead])


class Replay:
    """A re-run of stored genomes. Deterministic, so it reproduces the original race."""

    def __init__(self, race: Race, kind: str, generation: int | None, labels: list[str],
                 colors: list[str], final_fitness: np.ndarray | None, car_ids: list[int]):
        self.race = race
        self.kind = kind                    # "generation" | "best" | "compare" | "car"
        self.generation = generation
        self.labels = labels
        self.colors = colors
        self.final_fitness = final_fitness  # known outcome of each car, if replaying a generation
        self.car_ids = car_ids              # original car index of each replayed car
        self.paused = False
        self.hold = 0.0
        self.lineage: dict | None = None   # origin / parents / family hue of each replayed car
        self.track_index, self.track_count = 0, 1


class Lab:
    """Owns the trainer and decides what is simulated each tick."""

    def __init__(self, cfg: Config, seed: int | None = None):
        self.lock = threading.RLock()
        self.trainer = Trainer(cfg, seed)
        self.running = True
        self.speed = 2.0            # simulated seconds per real second; 0 = max (turbo)
        self.turbo_until: int | None = None
        self.replay: Replay | None = None
        self.selected: int | None = None
        self.gen_version = 0
        self.select_version = 0
        self.message = "Generation 1 — random brains"
        self._acc = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    # ----------------------------------------------------------------- loop

    def _loop(self) -> None:
        last = time.perf_counter()
        while True:
            now = time.perf_counter()
            elapsed, last = min(now - last, 0.1), now
            with self.lock:
                self._tick(elapsed)
            time.sleep(0.004)

    def _tick(self, elapsed: float) -> None:
        dt = self.trainer.cfg.physics.dt
        if self.replay is not None:
            rp = self.replay
            if rp.paused:
                return
            if rp.race.sim.done:
                rp.hold += elapsed
                if rp.hold > 2.5:          # loop the replay
                    self._restart_replay()
                return
            self._acc += elapsed * (self.speed if self.speed else 8.0)
            while self._acc >= dt and not rp.race.sim.done:
                rp.race.step()
                self._acc -= dt
            return

        if not self.running:
            return
        if self.speed == 0 or self.turbo_until is not None:
            deadline = time.perf_counter() + 0.03
            while time.perf_counter() < deadline:
                if self._train_step(5):
                    break
        else:
            self._acc += elapsed * self.speed
            steps = int(self._acc / dt)
            self._acc -= steps * dt
            if steps:
                self._train_step(min(steps, 200))

    def _train_step(self, n: int) -> bool:
        stats = self.trainer.step(n)
        if stats is None:
            return False
        self.gen_version += 1
        self.select_version += 1           # the selected slot now holds a new genome
        lap = f"{stats.best_lap:.2f}s" if math.isfinite(stats.best_lap) else "—"
        self.message = (f"Gen {stats.generation}: best {stats.best_fitness:,.0f} · "
                        f"{stats.completion_rate:.0%} finished · best lap {lap}")
        if self.turbo_until is not None and self.trainer.generation >= self.turbo_until:
            self.turbo_until = None
        return True

    @property
    def race(self) -> Race:
        return self.replay.race if self.replay is not None else self.trainer.race

    # -------------------------------------------------------------- commands

    def command(self, cmd: dict) -> dict:
        c = cmd.get("cmd")
        t = self.trainer
        with self.lock:
            if c == "toggle_run":
                if self.replay is not None:
                    self._exit_replay()
                    self.running = True
                else:
                    self.running = not self.running
            elif c == "speed":
                self.speed = float(cmd["value"])
            elif c == "run_gens":
                self._exit_replay()
                self.running = True
                self.turbo_until = t.generation + int(cmd.get("n", 1))
            elif c == "reset":
                self._exit_replay()
                t.reset()
                self.turbo_until = None
                self.gen_version += 1
                self.select_version += 1
                self.message = "Reset — new random population"
            elif c == "track":
                self._exit_replay()
                t.set_track(cmd["name"], int(cmd.get("seed", 0)))
                self.gen_version += 1
                self.message = f"Training on a fixed track: {cmd['name']} (population kept)"
            elif c == "track_mode":
                self._exit_replay()
                race = t.cfg.race
                if "tracks_per_gen" in cmd:
                    race.tracks_per_gen = int(np.clip(cmd["tracks_per_gen"], 1, 6))
                if "difficulty" in cmd:
                    race.random_difficulty = float(np.clip(cmd["difficulty"], 0, 1))
                t.set_track_mode(cmd["mode"])
                self.gen_version += 1
                self.message = f"Tracks: {CURRICULA[cmd['mode']]} (population kept)"
            elif c == "algorithm":
                if cmd["name"] not in ALGORITHMS:
                    return {"ok": False, "error": f"unknown algorithm {cmd['name']}"}
                self._exit_replay()
                t.cfg.evolution.algorithm = cmd["name"]
                t.reset()
                self.turbo_until = None
                self.gen_version += 1
                self.select_version += 1
                self.message = f"New run with {ALGORITHMS[cmd['name']].split(' · ')[0]} — generation 1, random brains"
            elif c == "test_tracks":
                return self._test_tracks(cmd)
            elif c == "watch":
                return self._start_replay(cmd)
            elif c == "replay_pause":
                if self.replay is not None:
                    self.replay.paused = not self.replay.paused
            elif c == "replay_track":
                if self.replay is not None and self.replay.generation:
                    return self._start_replay({"kind": self.replay.kind, "gen": self.replay.generation,
                                               "trackIndex": int(cmd.get("index", 0)), "car": self.replay.car_ids[0]})
            elif c == "replay_restart":
                if self.replay is not None:
                    self._restart_replay()
            elif c == "seek":
                if self.replay is not None:
                    self._seek(float(cmd["time"]))
            elif c == "exit_replay":
                self._exit_replay()
            elif c == "select":
                car = cmd.get("car")
                self.selected = None if car is None else int(np.clip(car, 0, self.race.sim.n - 1))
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
                self.trainer = Trainer.load(SAVE_PATH)
                self.gen_version += 1
                self.select_version += 1
                self.message = f"Loaded run at generation {self.trainer.generation}"
            else:
                return {"ok": False, "error": f"unknown command {c}"}
        return {"ok": True}

    def _start_replay(self, cmd: dict) -> dict:
        """kind: generation (all cars) | best (its best car) | car (one car) | compare | archive."""
        t = self.trainer
        n = len(t.best_index)
        kind = cmd.get("kind", "generation")
        track_name = cmd.get("track")
        if kind == "archive":
            return self._start_archive_replay(cmd)
        if n == 0:
            return {"ok": False, "error": "finish at least one generation first"}

        if kind == "compare":
            gens = cmd.get("gens") or sorted({1, max(1, n // 4), max(1, n // 2), max(1, 3 * n // 4), n})
            gens = [int(np.clip(g, 1, n)) for g in gens][: len(COMPARE_COLORS)]
            policy = combine([t.best_policy_of(g) for g in gens])
            track = load_track_spec(track_name) if track_name else t.track_of(gens[-1])
            ids = [t.best_index[g - 1] for g in gens]
            self.replay = Replay(t.replay_race(policy, track), "compare", None, [f"Gen {g}" for g in gens],
                                 COMPARE_COLORS[: len(gens)], None, ids)
            self.replay.lineage = {k: np.array([t.lineage_of(g)[k][i] for g, i in zip(gens, ids)])
                                   for k in ("origin", "parent_a", "parent_b", "hue")}
            self.message = "Comparing best drivers: " + ", ".join(f"Gen {g}" for g in gens)
        else:
            gen = cmd.get("gen")
            if gen is None:
                gen = t.best_generation_ever
            gen = int(np.clip(gen, 1, n))
            fit = t.fitness_of(gen)
            specs = t.specs_of(gen)
            index = int(np.clip(cmd.get("trackIndex", 0), 0, len(specs) - 1))
            track = load_track_spec(track_name) if track_name else t.track_of(gen, index)
            # the stored fitness is only "this race's" score when the generation raced one track
            exact = (not track_name or track.spec == specs[0]) and len(specs) == 1
            if kind == "generation":
                ids = list(range(len(fit)))
                labels, colors = [], []
                self.message = f"Replaying all {len(ids)} drivers of generation {gen} on {track.name}"
            else:
                car = t.best_index[gen - 1] if kind == "best" or cmd.get("car") is None else int(cmd["car"])
                ids = [car]
                labels, colors = [f"Gen {gen} · car #{car}"], ["#4cc9ff"]
                self.message = (f"Replaying {'the best driver' if kind == 'best' else f'car #{car}'} "
                                f"of generation {gen} on {track.name}")
            policy = t.policy_of(gen) if kind == "generation" else t.policy_of(gen, ids)
            self.replay = Replay(t.replay_race(policy, track), kind if kind != "car" else "best", gen,
                                 labels, colors, fit[ids] if exact else None, ids)
            self.replay.lineage = {k: np.asarray(v)[ids] for k, v in t.lineage_of(gen).items()}
            self.replay.track_index, self.replay.track_count = index, len(specs)
            if kind == "generation" and self.selected is not None and self.selected >= len(ids):
                self.selected = None
        if self.replay.kind != "generation":
            self.selected = 0
        self.select_version += 1
        self._acc = 0.0
        return {"ok": True}

    def _start_archive_replay(self, cmd: dict) -> dict:
        """MAP-Elites: race elites picked from the archive (one cell, or a spread of styles)."""
        alg = self.trainer.algorithm
        if not hasattr(alg, "archive_policy"):
            return {"ok": False, "error": "the archive only exists for MAP-Elites runs"}
        cells = [int(c) for c in cmd.get("cells", [])][: len(COMPARE_COLORS)]
        if not cells:
            return {"ok": False, "error": "pick at least one archive cell"}
        ui = alg.ui_state() or {}
        by_cell = {c["cell"]: c for c in ui.get("cells", [])}
        labels = [f"{by_cell[c]['speed']:.0f} m/s · {by_cell[c]['offset']:.2f} off-centre" if c in by_cell
                  else f"cell {c}" for c in cells]
        track = load_track_spec(cmd["track"]) if cmd.get("track") else self.trainer.track
        race = self.trainer.replay_race(alg.archive_policy(cells), track)
        self.replay = Replay(race, "archive", None, labels, COMPARE_COLORS[: len(cells)], None, cells)
        self.replay.lineage = {k: np.asarray(v) for k, v in alg.archive_lineage(cells).items()}
        self.selected = 0
        self.select_version += 1
        self._acc = 0.0
        self.message = f"Racing {len(cells)} MAP-Elites archive driver{'s' if len(cells) > 1 else ''} — different driving styles"
        return {"ok": True}

    def _test_tracks(self, cmd: dict) -> dict:
        """Generalisation test: race one driver on tracks it may never have seen."""
        t = self.trainer
        if not t.best_index:
            return {"ok": False, "error": "finish at least one generation first"}
        gen = int(cmd.get("gen") or t.best_generation_ever)
        policy = t.best_policy_of(gen)
        trained = set(s for g in range(1, len(t.history) + 1) for s in t.specs_of(g)) if len(t.history) < 400 \
            else set(t.specs_of(gen))
        specs = ["racetrack", "oval", "large", "hairpins", "technical"] + \
                [make_spec("random", 90_000 + k, d) for k, d in enumerate((0.2, 0.4, 0.6, 0.8))]
        rows = []
        for spec in specs:
            r = t.evaluate(policy, spec)
            lap = r.best_laps[0]
            rows.append({"spec": spec, "name": describe_spec(spec), "seen": spec in trained,
                         "finished": bool(r.status[0] == FINISHED), "progress": round(float(r.progress[0]), 3),
                         "lap": round(float(lap), 2) if np.isfinite(lap) else None,
                         "status": STATUS_NAMES[int(r.status[0])]})
        done = sum(r["finished"] for r in rows)
        self.message = f"Generalisation test: gen {gen}'s best driver finished {done}/{len(rows)} tracks"
        return _clean({"ok": True, "generation": gen, "rows": rows})

    def _restart_replay(self) -> None:
        rp = self.replay
        rp.race = self.trainer.replay_race(rp.race.policy, rp.race.sim.track)
        rp.hold = 0.0

    def _seek(self, target: float) -> None:
        rp = self.replay
        if target < rp.race.sim.time:
            self._restart_replay()
        while rp.race.sim.time + 1e-9 < target and not rp.race.sim.done:
            rp.race.step()
        rp.hold = 0.0

    def _exit_replay(self) -> None:
        if self.replay is not None:
            self.replay = None
            if self.selected is not None and self.selected >= self.trainer.sim.n:
                self.selected = None
            self.select_version += 1
            self.message = f"Back to live training — generation {self.trainer.generation}"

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
            race.max_time = float(np.clip(v["max_time"], 5, 600))
        for k, val in v.get("fitness", {}).items():
            if hasattr(cfg.fitness, k):
                setattr(cfg.fitness, k, float(val))
        self.message = "Settings updated (applied from the next generation)"

    # ------------------------------------------------------------- snapshots

    def frame(self) -> dict:
        with self.lock:
            t, rp = self.trainer, self.replay
            race = self.race
            sim, c = race.sim, race.sim.cars
            alive = sim.status == RACING
            race_len = sim.cfg.race.laps * sim.track.length
            prog = np.clip(sim.progress / race_len, -1, 1)
            parts = fitness_components(sim, t.cfg.fitness)
            fit_now = sum(parts.values())
            order = np.lexsort((-sim.progress, ~alive))
            leader = int(order[0])
            focus = self.selected if self.selected is not None and self.selected < sim.n else leader

            out = {
                "mode": "replay" if rp else "train",
                "replayKind": rp.kind if rp else None,
                "replayGen": rp.generation if rp else None,
                "replayPaused": rp.paused if rp else False,
                "replayDuration": self._replay_duration(),
                "running": self.running,
                "speed": self.speed,
                "turbo": self.turbo_until is not None or self.speed == 0,
                "turboUntil": self.turbo_until,
                "generation": t.generation,
                "genVersion": self.gen_version,
                "selectVersion": self.select_version,
                "track": sim.track.spec or sim.track.name,
                "trackName": sim.track.name,
                "time": round(sim.time, 2),
                "n": sim.n,
                "alive": int(alive.sum()),
                "finished": int((sim.status == FINISHED).sum()),
                "cars": np.column_stack([c.position, c.heading, sim.status]).round(2).ravel().tolist(),
                "progress": prog.round(3).tolist(),
                "fitness": fit_now.round(0).tolist(),
                "finalFitness": rp.final_fitness.round(0).tolist() if rp and rp.final_fitness is not None else None,
                "carIds": rp.car_ids if rp else None,
                "speeds": c.speed.round(1).tolist(),
                "lineage": self._lineage_json(),
                "algorithm": t.algorithm.name,
                "trackMode": t.cfg.race.track_mode,
                "raceIndex": t.race_count[0] if not rp else rp.track_index + 1,
                "raceCount": t.race_count[1] if not rp else rp.track_count,
                "leader": leader,
                "focus": focus,
                "focusRays": sim.rays[focus].round(2).tolist(),
                "selected": self.selected,
                "labels": rp.labels if rp else [],
                "colors": rp.colors if rp else [],
                "lapTimes": [round(float(x), 2) if math.isfinite(x) else None for x in sim.finish_times()][:8]
                if rp and rp.kind != "generation" else [],
                "message": self.message,
            }
            out["car"] = self._inspect(race, focus, parts, fit_now, prog)
            return _clean(out)

    def _current_lineage(self) -> tuple[dict | None, int]:
        """Lineage of the cars on screen and the generation they belong to."""
        if self.replay is None:
            return self.trainer.lineage, self.trainer.generation
        return self.replay.lineage, self.replay.generation or 0

    def _lineage_json(self) -> dict | None:
        lin, _ = self._current_lineage()
        if lin is None:
            return None
        return {"origin": lin["origin"].astype(int).tolist(), "hue": lin["hue"].round(1).tolist()}

    def _origin(self, i: int) -> dict | None:
        """How car i was created, with its parents' standing in the previous generation."""
        lin, gen = self._current_lineage()
        if lin is None:
            return None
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
                if p >= 0:
                    info["parents"].append({"car": p, "rank": int(ranks[p]), "fitness": round(float(prev[p]), 1),
                                            "of": len(prev)})
        return info

    def _replay_duration(self) -> float | None:
        rp = self.replay
        if rp is None:
            return None
        if rp.kind == "generation" and rp.generation and rp.track_count == 1:
            h = self.trainer.history[rp.generation - 1]
            if self.trainer.specs_of(rp.generation)[0] == rp.race.sim.track.spec:
                return round(h.sim_time, 2)
        return self.trainer.cfg.race.max_time

    def _inspect(self, race: Race, i: int, parts: dict, fit_now: np.ndarray, prog: np.ndarray) -> dict:
        """Everything about one car: what it sees, what its neurons do, what it chooses."""
        sim = race.sim
        obs = race.last_obs[i]
        rp = self.replay
        lap_times = sim.lap_times[i]
        return {
            "index": i,
            "originalIndex": rp.car_ids[i] if rp else i,
            "status": STATUS_NAMES[int(sim.status[i])],
            "inputs": obs.round(3).tolist(),
            "nodes": race.policy.node_values(i, obs),   # every neuron's activation, graph order
            "actions": race.last_actions[i].round(3).tolist(),
            "speed": round(float(sim.cars.speed[i]), 2),
            "steeringDeg": round(float(np.rad2deg(sim.cars.steering[i])), 1),
            "lateral": round(float(sim.lateral[i]), 2),
            "progress": float(prog[i]),
            "laps": int(sim.laps[i]),
            "lapTimes": [round(x, 2) for x in lap_times],
            "fitnessParts": {k: round(float(v[i]), 1) for k, v in parts.items()},
            "fitnessNow": round(float(fit_now[i]), 1),
            "finalFitness": None if not rp or rp.final_fitness is None else round(float(rp.final_fitness[i]), 1),
            "origin": self._origin(i),
        }

    def network_json(self, car: int | None = None) -> dict:
        with self.lock:
            race = self.race
            i = int(np.clip(car if car is not None else (self.selected or 0), 0, race.sim.n - 1))
            graph = race.policy.graph(i, input_names(self.trainer.cfg))
            return _clean({"car": i, "selectVersion": self.select_version, **graph})

    def track_json(self) -> dict:
        with self.lock:
            tr = self.race.sim.track
            pos, head = tr.start_pose()
            r = lambda a: a.round(2).tolist()  # noqa: E731
            return {
                "name": tr.name, "description": tr.description, "length": tr.length,
                "halfWidth": tr.half_width, "left": r(tr.left), "right": r(tr.right),
                "center": r(tr.center), "start": r(pos), "startHeading": head,
                "rayAngles": np.deg2rad(self.trainer.cfg.sensors.ray_angles_deg).round(4).tolist(),
                "rayLength": self.trainer.cfg.sensors.ray_length,
                "carLength": 5.0, "carWidth": 2.0,
                "tracks": [{"name": k, "description": v[0]} for k, v in TRACKS.items()],
            }

    def lab_json(self) -> dict:
        with self.lock:
            t = self.trainer
            return _clean({"algorithm": t.algorithm.name, "algorithmUI": t.algorithm.ui_state(),
                           "trackMode": t.cfg.race.track_mode, "curriculumUI": t.curriculum.ui_state(),
                           "tracksPerGen": t.cfg.race.tracks_per_gen, "difficulty": t.cfg.race.random_difficulty,
                           "currentSpecs": t.gen_specs,
                           "currentNames": [describe_spec(x) for x in t.gen_specs]})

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
            rules = {"laps": race.laps, "maxTime": race.max_time, "stuckTime": race.stuck_time,
                     "stuckDistance": race.stuck_distance, "wrongWay": race.wrong_way_distance,
                     "trackLength": round(self.trainer.track.length, 1)}
            layout = self.trainer.layout
            network = layout.describe() if layout is not None else \
                {"neat": "NEAT: structure evolves per driver", "layers": "layers and neurons evolve per driver"}.get(\
                    self.trainer.algorithm.name, "evolving")
            return {"config": cfg.to_dict(), "network": network,
                    "algorithms": ALGORITHMS, "curricula": CURRICULA,
                    "fitnessTerms": terms, "rules": rules, "fitnessDefaults": asdict(FitnessConfig()),
                    "inputNames": input_names(cfg), "tracks": TRACK_NAMES, "savedRun": SAVE_PATH.exists()}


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
                      "/api/config": lab.config_json, "/api/lab": lab.lab_json}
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
            if self.path != "/api/control":
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                cmd = json.loads(self.rfile.read(n) or b"{}")
                self._json(lab.command(cmd))
            except Exception as e:  # surface errors in the UI instead of killing the thread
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


def serve(cfg: Config | None = None, host: str = "127.0.0.1", port: int = 8000, seed: int | None = None) -> None:
    lab = Lab(cfg or Config(), seed)
    server = QuietServer((host, port), make_handler(lab))
    print(f"Evolutionary Racing lab running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
