"""Python client for the TORCS SCR (Simulated Car Racing) server.

Each `scr_server` driver inside TORCS listens on UDP port 3001 + driver index. Every game
tick (20 ms of race time) the server sends the car's sensors and waits for our action:

    sensors  <- "(angle 0.01)(speedX 87.3)(track 4.1 5.0 ... 200)(trackPos -0.12)..."
    action   -> "(accel 1)(brake 0)(gear 3)(steer -0.05)(clutch 0)(focus 0)(meta 0)"

TORCS is started with a long UDP timeout, so the race advances in lock-step with the
client: the simulation is exactly as fast as the slowest side.
"""
from __future__ import annotations

import re
import select
import socket
import time
from dataclasses import dataclass, field

import numpy as np

# 19 track-edge rangefinders, -90..90 degrees relative to the car's heading
DEFAULT_ANGLES = (-90, -75, -60, -45, -30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30, 45, 60, 75, 90)
_TOKEN = re.compile(r"\(([a-zA-Z]+) ([^)]*)\)")


def parse_sensors(msg: str) -> dict[str, np.ndarray | float]:
    out: dict[str, np.ndarray | float] = {}
    for key, value in _TOKEN.findall(msg):
        nums = np.array([float(v) for v in value.split()])
        out[key] = nums if nums.size > 1 else float(nums[0])
    return out


@dataclass
class Action:
    steer: float = 0.0     # -1 (full right) .. 1 (full left), as in TORCS
    accel: float = 0.0     # 0..1
    brake: float = 0.0     # 0..1
    gear: int = 1
    clutch: float = 0.0
    meta: int = 0          # 1 = ask TORCS to restart the race

    def encode(self) -> bytes:
        return (f"(accel {self.accel:.4f})(brake {self.brake:.4f})(gear {self.gear})"
                f"(steer {self.steer:.4f})(clutch {self.clutch:.4f})(focus 0)(meta {self.meta})").encode()


def auto_gear(gear: int, rpm: float, speed_kmh: float) -> int:
    """Automatic gearbox (the SCR client must shift gears itself)."""
    if gear < 1:
        return 1
    if rpm > 8500 and gear < 6:
        return gear + 1
    if gear > 1 and rpm < 3500 + 300 * gear and speed_kmh < 30 * gear:
        return gear - 1
    return gear


@dataclass
class TorcsClient:
    host: str = "127.0.0.1"
    port: int = 3001
    driver_id: str = "SCR"
    angles: tuple = DEFAULT_ANGLES
    timeout: float = 60.0      # TORCS waits for us (lock-step), so allow long gaps
    sock: socket.socket = field(init=False, repr=False)

    def __post_init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.5)
        self.gear = 1
        self.shift_wait = 0      # control steps until the brain may shift again (gear_control)

    def connect(self, wait: float = 60.0, fresh_every: float | None = None) -> None:
        """Send the identification message until the server answers ***identified***.

        fresh_every: for connections through Docker Desktop's port forwarding (host -> container):
        after every `fresh_every` s without an answer the hello goes out from a new socket (a new
        source port). The forwarding keeps a flow per client address, and a flow that went dead
        (e.g. its first datagrams hit a port TORCS had not bound yet) stays dead for as long as it
        is used. Older sockets stay open, so a late answer on one still counts.
        """
        hello = f"{self.driver_id}(init {' '.join(str(a) for a in self.angles)})".encode()
        socks = [self.sock]
        deadline = time.time() + wait
        fresh_at = time.time() + fresh_every if fresh_every else float("inf")
        try:
            while time.time() < deadline:
                if time.time() >= fresh_at:
                    socks.append(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
                    fresh_at = time.time() + fresh_every
                socks[-1].sendto(hello, (self.host, self.port))
                # retry quickly: TORCS (re)starts in ~50 ms
                for s in select.select(socks, [], [], 0.02)[0]:
                    try:
                        data, _ = s.recvfrom(4096)
                    except OSError:              # e.g. an ICMP "port unreachable" reported late
                        continue
                    if b"***identified***" in data:
                        self.sock = s
                        self.sock.settimeout(self.timeout)
                        self.gear = 1
                        self.shift_wait = 0
                        return
        finally:
            for s in socks:
                if s is not self.sock:
                    s.close()
        raise TimeoutError(f"TORCS did not answer on {self.host}:{self.port}")

    def receive(self) -> dict | str:
        """Next sensor dict, or the strings 'shutdown' / 'restart' when the race ends."""
        data, _ = self.sock.recvfrom(4096)
        msg = data.decode(errors="ignore").strip("\x00")
        if "***shutdown***" in msg:
            return "shutdown"
        if "***restart***" in msg:
            return "restart"
        return parse_sensors(msg)

    def send(self, action: Action) -> None:
        self.sock.sendto(action.encode(), (self.host, self.port))

    def close(self) -> None:
        self.sock.close()
