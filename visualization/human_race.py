""""Race the AI": a human drives one car in TORCS's real 3D view against evolved drivers.

The GUI container (the same one "Watch in 3D" uses) runs one TORCS race with 1 + N `scr_server`
drivers. Slot 0 (UDP 3001, the focused driver, so TORCS's chase camera follows it) is the human,
slots 1..N are AI opponents. This module is their SCR client: every 20 ms tick TORCS asks each car
for an action (in race-position order, so we answer whichever socket is ready); AI cars get their
network's action, the human car gets the latest browser input (POST /api/drive), passed through
simple driver aids: rate-limited keyboard steering with a speed-sensitive lock, throttle ramp,
traction control, ABS, automatic gears and arcade-style reverse.

    hr = HumanRace(watch3d)            # shares the GUI container + its lock with Watch3D
    hr.start(opponents=[(policy, "best driver (gen 34)")], track="g-track-1", laps=1, ghost=True)
    hr.set_input({"steer": 0.4, "throttle": 1, "brake": 0, "digital": True, "t": ms, "seq": n})
    hr.state                           # setup / starting / countdown / racing / done / error + HUD
"""
from __future__ import annotations

import copy
import selectors
import socket
import subprocess
import threading
import time
import traceback

import numpy as np

from simulation.client import Action, TorcsClient, auto_gear
from simulation.race import DT, FINISHED, RACING, STATUS_NAMES, CarRun, to_action
from simulation.race_config import race_xml
from simulation.track_geometry import load_track

OPPONENT_COLORS = ["#ff5d5d", "#ffb547", "#e8e05a", "#58e0a0", "#b388ff"]
NEUTRAL = Action(steer=0.0, accel=0.0, brake=1.0, gear=1)
WHEEL_RADIUS = 0.33          # m, TORCS car1-trb1-ish; only used for the slip estimate of the aids
COUNTDOWN = 3.0              # s; TORCS waits for our first answer (lock-step, 5 s timeout)
CHECK_EVERY = 2.0            # m between the distance checkpoints used for time gaps


class _Gaps:
    """Race time at which a car first reached every CHECK_EVERY metres (for gaps at equal distance)."""

    def __init__(self, n: int = 20000):
        self.t = np.full(n, np.nan)
        self.k = 0

    def add(self, dist: float, now: float) -> None:
        k = min(int(max(dist, 0) / CHECK_EVERY), len(self.t) - 1)
        if k >= self.k:
            self.t[self.k:k + 1] = now
            self.k = k + 1

    def at(self, dist: float) -> float:
        k = int(max(dist, 0) / CHECK_EVERY)
        return float(self.t[k]) if 0 <= k < self.k else float("nan")


class _Lap:
    """Lap counting for the human car (no crash / stuck rules: a human may go off and come back)."""

    def __init__(self, length: float):
        self.length = length
        self.times: list[float] = []
        self.progress = 0.0

    def update(self, s: dict) -> None:
        self.progress = float(s["distRaced"])
        last = float(s["lastLapTime"])
        if last > 0 and (not self.times or abs(last - self.times[-1]) > 1e-6) \
                and self.progress > 0.5 * self.length * (len(self.times) + 1):
            self.times.append(last)


class HumanRace:
    def __init__(self, watch3d):
        self.w = watch3d                     # Watch3D: GUI container, its lock and its viewer
        self.state: dict = {"state": "idle"}
        self.token: dict | None = None
        self.input = {"steer": 0.0, "throttle": 0.0, "brake": 0.0, "digital": True, "seq": -1,
                      "recv": 0.0, "t": 0.0}
        self.input_lock = threading.Lock()
        self.lat: list[float] = []           # client -> server one-way (ms), recent samples
        self.apply_lat: list[float] = []     # server receive -> action sent to TORCS (ms)
        self.on_start = None                 # callbacks (pause / resume training)
        self.on_end = None
        self.last_args: dict | None = None
        self.gen_laps = None                 # callable -> list of lap times of the current generation

    # ------------------------------------------------------------ control
    def start(self, opponents: list[tuple], track: str, laps: int, ghost: bool, cfg, aids: bool = True) -> None:
        self.stop(silent=True)
        token = {"cancel": False}
        self.token = token
        self.last_args = dict(opponents=opponents, track=track, laps=laps, ghost=ghost, cfg=cfg, aids=aids)
        self.state = {"state": "starting", "url": self.w.viewer.url, "track": track, "laps": laps, "ghost": ghost,
                      "aids": aids, "opponents": [{"label": lab, "color": OPPONENT_COLORS[k % 5]}
                                                  for k, (_, lab) in enumerate(opponents)],
                      "note": "starting TORCS's 3D view…"}
        threading.Thread(target=self._run, args=(token,), daemon=True).start()

    def restart(self) -> bool:
        if not self.last_args:
            return False
        self.start(**self.last_args)
        return True

    def stop(self, silent: bool = False) -> None:
        if self.token is not None:
            self.token["cancel"] = True
        if not silent and self.state.get("state") in ("starting", "countdown", "racing"):
            self.state = {**self.state, "state": "done", "note": "race abandoned", "results": None}

    def set_input(self, d: dict) -> dict:
        now = time.time()
        with self.input_lock:
            seq = int(d.get("seq", 0))
            same = d.get("sid") == self.input.get("sid")
            if same and seq <= self.input["seq"] and now - self.input["recv"] < 1.0:
                return {"ok": True}          # out of order (a new page / script has a new sid)
            self.input = {"steer": float(np.clip(d.get("steer", 0), -1, 1)),
                          "throttle": float(np.clip(d.get("throttle", 0), 0, 1)),
                          "brake": float(np.clip(d.get("brake", 0), 0, 1)),
                          "digital": bool(d.get("digital", True)), "seq": seq, "recv": now, "sid": d.get("sid"),
                          "t": float(d.get("t", 0)) / 1000.0, "applied": False}
            if d.get("t"):
                self.lat = (self.lat + [max(0.0, (now - float(d["t"]) / 1000.0) * 1000)])[-50:]
        return {"ok": True}

    # ------------------------------------------------------------ race
    def _gui_race(self, track: str, laps: int, drivers: int) -> int:
        v = self.w.viewer
        v.shared.mkdir(parents=True, exist_ok=True)
        (v.shared / "race.xml").write_text(race_xml(track, laps, drivers))
        r = subprocess.run(["docker", "exec", "-e", "TORCS_CAM_HEAD=0", "-e", "TORCS_CAM=1",
                            "-e", f"GUI_W={v.width}", "-e", f"GUI_H={v.height}", "-e", "GUI_ATTEMPTS=3",
                            "-e", "TORCS_TIMEOUT_US=5000000", v.name, "/gui_race.sh", "/shared/race.xml"],
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError(f"TORCS GUI did not reach the race on {track}:\n{r.stdout[-400:]}{r.stderr[-200:]}")
        return v.port_udp

    def _connect(self, clients: list, port0: int, n: int) -> None:
        """Identify one SCR client per car, in order (appending to `clients` as they connect)."""
        v = self.w.viewer
        for k in range(n):
            if k:                            # car k's port opens once car k-1 is connected
                v.wait_scr_port(k)
            c = TorcsClient(port=port0 + k, timeout=10.0)
            clients.append(c)
            try:
                c.connect(wait=20, fresh_every=2.0)
            except TimeoutError as e:
                raise TimeoutError(f"{e} (car {k + 1}): {v.scr_port_report(k)}") from None

    def _run(self, token: dict) -> None:
        a = self.last_args
        opponents, track, laps, ghost, cfg, aids = (a["opponents"], a["track"], a["laps"], a["ghost"],
                                                    a["cfg"], a["aids"])
        mine = lambda: self.token is token  # noqa: E731

        def say(**kw):
            if mine():
                self.state = {**self.state, **kw}

        with self.w.run_lock:
            if token["cancel"]:
                return
            if self.on_start:
                self.on_start()
            clients: list[TorcsClient] = []
            try:
                n_ai = len(opponents)
                for attempt in (1, 2):
                    self.w._ensure_container(ghost=ghost)
                    self.w.viewer.start()
                    if token["cancel"]:
                        return
                    say(note="TORCS is loading the track…")
                    port0 = self._gui_race(track, laps, 1 + n_ai)
                    if token["cancel"]:
                        return
                    try:
                        self._connect(clients, port0, 1 + n_ai)
                        break
                    except (TimeoutError, RuntimeError):
                        for c in clients:
                            c.close()
                        clients.clear()
                        if attempt == 2 or token["cancel"]:
                            raise
                        traceback.print_exc()
                        # Docker Desktop's UDP forwarding into a container can get stuck on a port
                        # (it survives dashboard restarts while the container lives): a new container
                        # gets fresh forwarding
                        say(note="a car could not connect to TORCS; restarting the 3D view…")
                        self.w.viewer.stop()
                self._drive(token, clients, opponents, track, laps, cfg, aids, say)
            except Exception as e:  # noqa: BLE001 - shown in the UI
                traceback.print_exc()
                msg = str(e)                 # the cause is at the start, TORCS's log at the end
                say(state="error", note="could not run the race: " +
                    (msg if len(msg) <= 400 else f"{msg[:160]} … {msg[-240:]}"))
            finally:
                for c in clients:
                    c.close()
                if self.on_end:
                    self.on_end()

    def _drive(self, token, clients, opponents, track, laps, cfg, aids, say) -> None:
        length = load_track(track).length
        vcfg = copy.deepcopy(cfg)
        vcfg.race.laps = laps
        vcfg.race.max_time = max(cfg.race.max_time * laps, 900.0)
        n_ai = len(opponents)
        runs = [CarRun(vcfg, length) for _ in range(n_ai)]
        brains = [p for p, _ in opponents]
        human = _Lap(length)
        gaps = [_Gaps() for _ in range(1 + n_ai)]
        sel = selectors.DefaultSelector()
        for k, c in enumerate(clients):
            sel.register(c.sock, selectors.EVENT_READ, k)
        # countdown: hold the answer to the first car TORCS asks. TORCS asks the cars one at a time
        # and waits for each answer (lock-step), so the others only ask once this one is answered:
        # holding every car's first answer would make all but the last hit the SCR timeout and
        # leave a stale answer queued on their sockets (the human's inputs a tick late all race).
        first = {}
        while not first:
            events = sel.select(timeout=10)
            if not events:
                raise RuntimeError("TORCS did not send the first sensor data")
            key = events[0][0]
            s = clients[key.data].receive()
            if isinstance(s, str):
                raise RuntimeError("TORCS ended the race before it started")
            first[key.data] = s
        t0 = time.time()
        while time.time() - t0 < COUNTDOWN and not token["cancel"]:
            say(state="countdown", countdown=int(np.ceil(COUNTDOWN - (time.time() - t0))), note=None)
            time.sleep(0.05)
        say(state="racing", countdown=0)

        steer = thr = 0.0
        tc = 1.0
        applied = None
        reverse, rev_hold = False, 0.0
        ticks, hud_t, ended, after_finish = 0, 0.0, None, 0.0
        last_s = {}
        pending = dict(first)                 # sensor messages waiting for an answer
        human_done_at = None
        while not ended:
            if token["cancel"]:
                ended = "abandoned"
                break
            if not pending:
                events = sel.select(timeout=10)
                if not events:
                    ended = "TORCS stopped sending sensor data"
                    break
                for key, _ in events:
                    s = clients[key.data].receive()
                    if isinstance(s, str):
                        ended = "race ended by TORCS"
                        break
                    pending[key.data] = s
                if ended:
                    break
            for k, s in list(pending.items()):
                del pending[k]
                c = clients[k]
                last_s[k] = s
                if k == 0:                                         # ---------------- human
                    ticks += 1
                    now = ticks * DT
                    human.update(s)
                    gaps[0].add(human.progress, now)
                    with self.input_lock:
                        inp = dict(self.input)
                        if not inp.get("applied") and inp["seq"] >= 0:
                            self.input["applied"] = True
                            self.apply_lat = (self.apply_lat + [(time.time() - inp["recv"]) * 1000])[-50:]
                    stale = time.time() - inp["recv"] > 1.5          # page gone / network down: coast + light brake
                    v_kmh = float(s["speedX"])
                    tgt_s, tgt_t, tgt_b = (0.0, 0.0, 0.3) if stale else (inp["steer"], inp["throttle"], inp["brake"])
                    if inp["digital"]:
                        rate = (2.4 if abs(tgt_s) > 0.01 and np.sign(tgt_s) == np.sign(steer) or abs(steer) < 0.02
                                else 5.0) * DT
                        steer += float(np.clip(tgt_s - steer, -rate, rate))
                        thr += float(np.clip(tgt_t - thr, -6 * DT, 4 * DT))
                    else:
                        steer, thr = tgt_s, tgt_t
                    out_s = steer
                    if aids:                                       # speed-sensitive steering lock
                        out_s *= float(np.clip(1.0 / (1.0 + max(v_kmh - 40.0, 0.0) / 90.0), 0.3, 1.0))
                    accel, brake = thr, tgt_b
                    v = max(v_kmh / 3.6, 0.0)
                    spin = np.asarray(s.get("wheelSpinVel", np.zeros(4)), dtype=float) * WHEEL_RADIUS
                    if aids and len(spin) == 4:
                        # traction control: closed loop on rear-wheel slip (smooth, not on/off)
                        slip = (spin[2:].mean() - max(v, spin[:2].mean())) / max(v, 8.0)
                        tc = max(0.25, tc * 0.85) if slip > 0.15 else min(1.0, tc + 0.05)
                        accel *= tc
                        if v < 15:                                 # launch: no full throttle from standstill
                            accel = min(accel, 0.6 + v / 15 * 0.4)
                        if brake > 0.2 and v > 3 and spin[:2].mean() < v * 0.8:   # ABS
                            brake *= 0.6
                    # arcade reverse: hold brake while stopped
                    if not reverse and tgt_b > 0.5 and tgt_t < 0.1 and v_kmh < 3:
                        rev_hold += DT
                        if rev_hold > 0.6:
                            reverse = True
                    elif not reverse:
                        rev_hold = 0.0
                    if reverse and (tgt_t > 0.1 or tgt_b < 0.1):
                        reverse, rev_hold = False, 0.0
                        c.gear = 1
                    if reverse:
                        act = Action(steer=out_s, accel=tgt_b, brake=0.0, gear=-1)
                    else:
                        if c.gear < 1:
                            c.gear = 1
                        act = Action(steer=out_s, accel=accel, brake=brake,
                                     gear=auto_gear(c.gear, s["rpm"], s["speedX"]))
                    c.gear = act.gear
                    c.send(act)
                    applied = (out_s, accel if not reverse else tgt_b, brake if not reverse else 0.0, act.gear)
                    if len(human.times) >= laps and human_done_at is None:
                        human_done_at = now
                else:                                              # ---------------- AI
                    run = runs[k - 1]
                    obs = run.observe(s)
                    out = brains[k - 1].act(obs[None, :])[0]
                    if run.active:
                        run.record(s, out)
                        gaps[k].add(run.progress, ticks * DT)
                        c.send(to_action(out, c, s))
                    else:
                        c.send(NEUTRAL)
            # end: human finished and every AI is done (or 20 s after the human finished)
            if human_done_at is not None:
                if all(not r.active for r in runs) or ticks * DT - human_done_at > 20:
                    ended = "finished"
            if ticks * DT > vcfg.race.max_time:
                ended = "time limit"
            if time.time() - hud_t > 0.05 and 0 in last_s:
                hud_t = time.time()
                say(hud=self._hud(last_s, human, runs, gaps, opponents, laps, ticks * DT, applied, reverse))
        # a lap closed by TORCS at the line (race over) counts
        if ended == "race ended by TORCS" and len(human.times) < laps and 0 in last_s \
                and human.progress > laps * length - 40:
            human.times.append(float(last_s[0]["curLapTime"]) + DT)
        if len(human.times) >= laps and ended in ("race ended by TORCS", "finished", None):
            ended = "finished"
        for r in runs:
            if r.status == RACING and r.laps >= laps:
                r._end(FINISHED, sum(r.lap_times))
        say(state="done", hud=self._hud(last_s, human, runs, gaps, opponents, laps, ticks * DT, None, False),
            results=self._results(human, runs, opponents, laps, ended), note=ended)

    # ------------------------------------------------------------ views
    def _hud(self, last_s, human, runs, gaps, opponents, laps, now, applied, reverse) -> dict:
        s = last_s.get(0, {})
        cur = float(s.get("curLapTime", 0.0))
        dist = [human.progress] + [r.progress for r in runs]
        pos = 1 + sum(d > human.progress for d in dist[1:])
        rows = []
        for k, ((_, label), r) in enumerate(zip(opponents, runs)):
            if r.progress >= human.progress:          # AI ahead: it was here earlier
                t_ai = gaps[k + 1].at(human.progress)
                gap = now - t_ai if np.isfinite(t_ai) else None
            else:                                     # AI behind: we were at its distance earlier
                t_me = gaps[0].at(r.progress)
                gap = -(now - t_me) if np.isfinite(t_me) else None
            rows.append({"label": label, "color": OPPONENT_COLORS[k % 5], "gap": None if gap is None else round(gap, 2),
                         "status": STATUS_NAMES[r.status], "laps": r.laps, "dist": round(r.progress),
                         "lapTimes": [round(x, 2) for x in r.lap_times]})
        lat = sorted(self.lat)
        alat = sorted(self.apply_lat)
        return {"lap": min(len(human.times) + 1, laps), "laps": laps, "lapTime": round(cur, 2), "raceTime": round(now, 2),
                "speed": round(float(s.get("speedX", 0.0))), "gear": -1 if reverse else int(s.get("gear", 0)),
                "rpm": round(float(s.get("rpm", 0.0))), "dist": round(human.progress), "pos": pos, "of": 1 + len(runs),
                "trackPos": round(float(s.get("trackPos", 0.0)), 2),
                "wheels": [round(float(x) * WHEEL_RADIUS, 1) for x in np.atleast_1d(s.get("wheelSpinVel", []))], "lapTimes": [round(x, 2) for x in human.times],
                "opponents": rows,
                "applied": None if applied is None else {"steer": round(applied[0], 2), "throttle": round(applied[1], 2),
                                                         "brake": round(applied[2], 2)},
                "latency": {"net": round(lat[len(lat) // 2], 1) if lat else None,
                            "apply": round(alat[len(alat) // 2], 1) if alat else None}}

    def _results(self, human, runs, opponents, laps, ended) -> dict:
        me = sum(human.times) if len(human.times) >= laps else None
        best = min(human.times) if human.times else None
        rows = [{"label": "You", "color": "#4cc9ff", "total": me, "best": best, "laps": [round(x, 2) for x in human.times],
                 "status": "finished" if me is not None else (ended or "did not finish"), "you": True}]
        for k, ((_, label), r) in enumerate(zip(opponents, runs)):
            done = r.status == FINISHED or len(r.lap_times) >= laps
            rows.append({"label": label, "color": OPPONENT_COLORS[k % 5], "total": sum(r.lap_times) if done else None,
                         "best": min(r.lap_times) if r.lap_times else None, "laps": [round(x, 2) for x in r.lap_times],
                         "status": "finished" if done else STATUS_NAMES[r.status], "you": False})
        rows.sort(key=lambda x: (x["total"] is None, x["total"] or 0))
        out = {"rows": rows, "ended": ended}
        if best is not None and self.gen_laps is not None:
            gl = sorted(x for x in self.gen_laps() if x is not None)
            if gl:
                out["genRank"] = {"rank": 1 + sum(x < best for x in gl), "of": len(gl), "best": gl[0],
                                  "generation": getattr(self.gen_laps, "generation", None),
                                  "population": getattr(self.gen_laps, "population", None)}
        return out
