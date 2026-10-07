"""Watch a driver race in TORCS's 3D view, in the browser.

    from simulation.viewer import watch
    from scripts.drive_demo import simple_driver
    summary = watch(lambda s, c: simple_driver(s, c.gear), track="forza")
    # open the printed URL: http://localhost:6080/vnc.html?autoconnect=true&resize=scale&view_only=true

How it works: a GUI container (`evo-torcs:dev gui`, name `evo-torcs-gui`) runs a 1280x720 virtual
display (Xvfb) streamed to the browser by noVNC. For every race, `Viewer3D.race()` writes the race
file to shared/<name>/race.xml and runs `/gui_race.sh` in the container, which (re)starts TORCS
with a chase camera and clicks through its menus (Race -> Quick Race -> New Race) until the SCR
server is waiting on UDP 3001 (published on the host as `port_udp`). The noVNC connection stays up
across TORCS restarts, so one browser tab can watch many races in a row.

Notes:
- In GUI mode the race runs in real time (~0.9x at 1280x720 with software rendering).
- TORCS's own race restart (SCR meta=1) segfaults in this build: every race() restarts TORCS
  instead (~5-7 s until the SCR server waits for the client).
- When the race is over TORCS shows its results screen and stops sending sensors; `watch()`
  counts laps itself and returns as soon as the requested laps are done.
- Uses only container names `evo-torcs-gui*`; the headless pool (`evo-torcs-0..`) is untouched.
"""
from __future__ import annotations

import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable

from simulation.client import Action, TorcsClient
from simulation.race_config import CATEGORY, race_xml

IMAGE = "evo-torcs:dev"
ROOT = Path(__file__).resolve().parents[1]
GUI_RACE_SH = ROOT / "docker" / "torcs" / "gui_race.sh"


def _docker(*args: str, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check, timeout=timeout)


class Viewer3D:
    """One TORCS GUI container: virtual display + noVNC + TORCS restarted for every race.

    port_udp:  host UDP port of the SCR driver (container port 3001)
    port_web:  host TCP port of noVNC
    camera:    (camera head list, camera id); (0, 1) = chase cam 10 m behind the car (F2 list),
               (0, 0) = 6 m behind, (1, 0) = 20 m behind (F3 list), (0, 2) = bonnet view
    view_only: the browser can only watch (no clicks/keys reach TORCS)
    """

    def __init__(self, port_udp: int = 3501, port_web: int = 6080, name: str = "evo-torcs-gui",
                 width: int = 1280, height: int = 720, camera: tuple[int, int] = (0, 1),
                 view_only: bool = True, image: str = IMAGE):
        self.port_udp, self.port_web, self.name = port_udp, port_web, name
        self.width, self.height, self.camera = width, height, camera
        self.view_only, self.image = view_only, image
        self.shared = ROOT / "shared" / name.replace("evo-torcs-", "")
        self.last_race_seconds: float | None = None   # how long the last race() took
        self.last_race_log = ""                         # output of /gui_race.sh for the last race()

    @property
    def url(self) -> str:
        # quality/compression: local stream, so favour speed (light JPEG, no zlib work)
        url = (f"http://localhost:{self.port_web}/vnc.html?autoconnect=true&resize=scale&reconnect=true"
               "&quality=6&compression=0")
        return url + ("&view_only=true" if self.view_only else "")

    # ------------------------------------------------------------------ container
    def running(self) -> bool:
        r = _docker("inspect", "-f", "{{.State.Running}}", self.name, check=False)
        return r.returncode == 0 and r.stdout.strip() == "true"

    def start(self, timeout: float = 30.0) -> None:
        """Start the GUI container (if not already running) and wait until noVNC answers."""
        self.shared.mkdir(parents=True, exist_ok=True)
        if not self.running():
            _docker("rm", "-f", self.name, check=False)
            _docker("run", "-d", "--name", self.name,
                    "-p", f"{self.port_web}:6080", "-p", f"{self.port_udp}:3001/udp",
                    "-v", f"{self.shared}:/shared",
                    "-e", "GUI_AUTOSTART=0", "-e", f"GUI_W={self.width}", "-e", f"GUI_H={self.height}",
                    self.image, "gui")
        self.sync_scripts()
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://localhost:{self.port_web}/vnc.html", timeout=1) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.3)
        raise TimeoutError(f"noVNC did not come up on port {self.port_web}; see `docker logs {self.name}`")

    def sync_scripts(self) -> None:
        """Copy this checkout's gui_race.sh into the container: the image bakes in the version it
        was built with (~15 min rebuild), which silently goes stale when the script changes."""
        r = _docker("cp", str(GUI_RACE_SH), f"{self.name}:/gui_race.sh", check=False)
        if r.returncode != 0:
            raise RuntimeError(f"could not copy gui_race.sh into {self.name}: {r.stderr.strip()[-300:]}")

    def stop(self) -> None:
        _docker("rm", "-f", self.name, check=False)

    # ------------------------------------------------------------------ races
    def race(self, track: str = "g-track-1", laps: int = 1, attempts: int = 3) -> int:
        """(Re)start TORCS on `track` and get it waiting for the SCR client; returns the UDP port.

        Blocks until the SCR server listens (typically 5-7 s); connect a TorcsClient right after.
        """
        if track not in CATEGORY:
            raise ValueError(f"unknown track {track!r}; see simulation.race_config.TRACKS")
        if not self.running():
            self.start()
        self.shared.mkdir(parents=True, exist_ok=True)
        (self.shared / "race.xml").write_text(race_xml(track, laps, drivers=1))
        t0 = time.time()
        r = _docker("exec", "-e", f"TORCS_CAM_HEAD={self.camera[0]}", "-e", f"TORCS_CAM={self.camera[1]}",
                    "-e", f"GUI_W={self.width}", "-e", f"GUI_H={self.height}", "-e", f"GUI_ATTEMPTS={attempts}",
                    self.name, "/gui_race.sh", "/shared/race.xml", check=False, timeout=60 * attempts)
        self.last_race_seconds = time.time() - t0
        self.last_race_log = r.stdout + r.stderr
        if r.returncode != 0:
            raise RuntimeError(f"TORCS GUI did not reach the race on {track}:\n{r.stdout}{r.stderr}")
        return self.port_udp

    def wait_scr_port(self, index: int, timeout: float = 30.0) -> None:
        """Block until TORCS's SCR driver `index` listens on UDP 3001 + index inside the container.

        TORCS opens car k's port only once car k-1's client has identified. A client that sends to
        the published host port before that can get its UDP flow stuck in Docker Desktop's port
        forwarding (it keeps retrying from the same source port, so the flow never expires), so
        connect only once the port is bound, like gui_race.sh does for car 0.
        """
        port_hex = f"{3001 + index:04X}"
        tries = max(1, int(timeout / 0.1))
        r = _docker("exec", self.name, "sh", "-c",
                    f'for i in $(seq {tries}); do grep -qi ":{port_hex} " /proc/net/udp && exit 0; '
                    'sleep 0.1; done; exit 1', check=False, timeout=timeout + 15)
        if r.returncode != 0:
            raise RuntimeError(f"TORCS did not open the SCR port of car {index + 1} (UDP {3001 + index}) "
                               f"within {timeout:.0f} s; TORCS log:\n{self.log(8)}")

    def scr_port_report(self, index: int) -> str:
        """For error messages: is SCR port 3001 + index bound in the container, how many datagrams
        wait in its receive queue / were dropped (did ours arrive?), and the end of TORCS's log."""
        row = _docker("exec", self.name, "grep", "-i", f":{3001 + index:04X} ", "/proc/net/udp",
                      check=False, timeout=15).stdout.split()
        if len(row) >= 13:   # sl local rem st tx:rx tr:when retrnsmt uid timeout inode ref pointer drops
            rx = int(row[4].split(":")[1], 16)
            sock = f"UDP {3001 + index} bound in the container, {rx} bytes queued, {row[12]} dropped"
        else:
            sock = f"UDP {3001 + index} not bound in the container"
        return f"{sock}; TORCS log:\n{self.log(6)}"

    def screenshot(self, path: str | Path) -> Path:
        """Save a PNG of the whole virtual display (needs imagemagick in the image)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _docker("exec", "-e", "DISPLAY=:1", self.name, "import", "-window", "root", "/tmp/screenshot.png")
        _docker("cp", f"{self.name}:/tmp/screenshot.png", str(path))
        return path

    def log(self, lines: int = 20) -> str:
        """Tail of TORCS's stdout/stderr inside the container."""
        return _docker("exec", self.name, "tail", "-n", str(lines), "/tmp/torcs.log", check=False).stdout


DriveStep = Callable[[dict, TorcsClient], Action]


def watch(drive_step: DriveStep, track: str = "g-track-1", laps: int = 1, viewer: Viewer3D | None = None,
          max_seconds: float | None = None, on_step: Callable[[dict, int], None] | None = None,
          verbose: bool = True) -> dict:
    """Race `drive_step` on `track` in the 3D view until `laps` laps are done; return a summary.

    drive_step(sensors, client) -> Action is called every 20 ms of race time; `client.gear` holds
    the current gear (it's set to the returned action's gear), e.g.
        watch(lambda s, c: simple_driver(s, c.gear), track="forza")
    on_step(sensors, step) is an optional hook (e.g. to take screenshots).
    The race stops early after `max_seconds` of wall time, when TORCS stops sending sensors, or
    on Ctrl-C; the summary's `ended` field says why.
    """
    viewer = viewer or Viewer3D()
    t0 = time.time()
    viewer.start()
    port = viewer.race(track, laps)
    if verbose:
        print(f"watch {track}: TORCS ready in {time.time() - t0:.1f}s -> {viewer.url}")
    client = TorcsClient(port=port, timeout=3.0)
    client.connect(wait=30)
    t_connected = time.time()
    lap_times: list[float] = []
    last, last_lap, steps, ended = None, 0.0, 0, "finished"
    top_speed = 0.0
    try:
        while len(lap_times) < laps:
            if max_seconds is not None and time.time() - t_connected > max_seconds:
                ended = "max_seconds"
                break
            try:
                s = client.receive()
            except socket.timeout:
                ended = "timeout"            # TORCS stopped sending (race over, or TORCS gone)
                break
            if isinstance(s, str):
                ended = s                    # 'shutdown' / 'restart'
                # on ovals TORCS may end the race (shutdown) before reporting the last lap time:
                # count the lap that was in progress, timed by the last curLapTime we saw
                if s == "shutdown" and last is not None and len(lap_times) == laps - 1 \
                        and last["curLapTime"] > 1.0:
                    lap_times.append(round(float(last["curLapTime"]) + 0.02, 3))
                    ended = "finished"
                    if verbose:
                        print(f"  lap {len(lap_times)}: {lap_times[-1]:.2f}s (race ended by TORCS)")
                break
            if s["lastLapTime"] > 0 and s["lastLapTime"] != last_lap:
                last_lap = s["lastLapTime"]
                lap_times.append(last_lap)
                if verbose:
                    print(f"  lap {len(lap_times)}: {last_lap:.2f}s")
            if len(lap_times) >= laps:
                last = s
                break
            action = drive_step(s, client)
            client.gear = action.gear
            client.send(action)
            if on_step is not None:
                on_step(s, steps)
            steps += 1
            top_speed = max(top_speed, s["speedX"])
            last = s
    except KeyboardInterrupt:
        ended = "interrupted"
    finally:
        client.close()
    wall = time.time() - t_connected
    summary = {
        "track": track, "laps": laps, "laps_completed": len(lap_times), "lap_times": lap_times,
        "best_lap": min(lap_times) if lap_times else None,
        "distance": float(last["distRaced"]) if last else 0.0,
        "damage": float(last["damage"]) if last else 0.0,
        "top_speed_kmh": top_speed, "steps": steps, "race_time": steps * 0.02,
        "wall_time": wall, "realtime_factor": steps * 0.02 / wall if wall > 0 else 0.0,
        "startup_seconds": t_connected - t0, "ended": ended, "url": viewer.url,
    }
    if verbose:
        print(f"watch {track}: {ended}, {summary['laps_completed']}/{laps} laps {lap_times}, "
              f"{summary['distance']:.0f} m in {wall:.0f}s wall ({summary['realtime_factor']:.2f}x real time)")
    return summary
