"""Start / stop a pool of headless TORCS containers.

Container k listens on host UDP ports 3001+10k .. 3010+10k (one per driver slot) and reads
its race file from shared/torcs-k/race.xml, which the host rewrites to change the track.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from evoracing.torcs.race_config import race_xml

IMAGE = "evo-torcs:dev"
ROOT = Path(__file__).resolve().parents[2]


def container_name(k: int) -> str:
    return f"evo-torcs-{k}"


def base_port(k: int) -> int:
    return 3001 + 10 * k


def shared_dir(k: int) -> Path:
    d = ROOT / "shared" / f"torcs-{k}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_race(k: int, track: str, laps: int = 1, drivers: int = 1) -> None:
    (shared_dir(k) / "race.xml").write_text(race_xml(track, laps, drivers))


def start(n: int, track: str = "g-track-1", laps: int = 1, drivers: int = 1) -> list[int]:
    ports = []
    for k in range(n):
        write_race(k, track, laps, drivers)
        subprocess.run(["docker", "rm", "-f", container_name(k)], capture_output=True)
        publish = []
        for d in range(10):
            publish += ["-p", f"{base_port(k) + d}:{3001 + d}/udp"]
        subprocess.run(["docker", "run", "-d", "--name", container_name(k), *publish,
                        "-v", f"{shared_dir(k)}:/shared", IMAGE, "headless"], check=True, capture_output=True)
        ports.append(base_port(k))
    return ports


def stop(n: int = 16) -> None:
    for k in range(n):
        subprocess.run(["docker", "rm", "-f", container_name(k)], capture_output=True)
