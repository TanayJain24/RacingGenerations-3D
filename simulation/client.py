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


# Shift points for car1-trb1 (the SCR car), from its engine and gearbox data: torque peaks at
# 8000 rpm and the limiter is at 9152 rpm, while ratios are 3.0 / 1.9 / 1.4 / 1.1 / 0.9 / 0.77. Wheel
# torque in the current gear stays above the next gear's almost up to the limiter, so upshift at
# 9000 rpm; downshift as soon as the lower gear would land below ~8800 rpm (keeps the engine in its
# power band out of corners). Each upshift lands above the next gear's downshift point (hysteresis).
UPSHIFT_RPM = 9000
DOWNSHIFT_RPM = {2: 5500, 3: 6400, 4: 6800, 5: 7100, 6: 7400}


def auto_gear(gear: int, rpm: float, speed_kmh: float) -> int:
    """Automatic gearbox (the SCR client must shift gears itself)."""
    if gear < 1:
        return 1
    if rpm > UPSHIFT_RPM and gear < 6:
        return gear + 1
    if gear > 1 and rpm < DOWNSHIFT_RPM[gear]:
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

    def connect(self, wait: float = 60.0) -> None:
        """Send the identification message until the server answers ***identified***."""
        hello = f"{self.driver_id}(init {' '.join(str(a) for a in self.angles)})".encode()
        self.sock.settimeout(0.02)   # retry quickly: TORCS (re)starts in ~50 ms
        deadline = time.time() + wait
        while time.time() < deadline:
            self.sock.sendto(hello, (self.host, self.port))
            try:
                data, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            if b"***identified***" in data:
                self.sock.settimeout(self.timeout)
                self.gear = 1
                return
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
