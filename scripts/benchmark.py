"""Throughput of the TORCS pool: N containers, each racing laps back to back.

    python -m scripts.benchmark --containers 4 --laps-each 5
"""
from __future__ import annotations

import argparse
import threading
import time

from evoracing.torcs import pool
from evoracing.torcs.client import TorcsClient
from scripts.drive_demo import simple_driver


def run_laps(port: int, n: int, out: list) -> None:
    c = TorcsClient(port=port)
    for _ in range(n):
        t0 = time.time()
        c.connect()
        t1 = time.time()
        steps, last = 0, None
        while True:
            s = c.receive()
            if isinstance(s, str):
                break
            a = simple_driver(s, c.gear)
            c.gear = a.gear
            c.send(a)
            steps, last = steps + 1, s
        out.append({"port": port, "connect_wait": t1 - t0, "race_wall": time.time() - t1, "steps": steps,
                    "lap": last["lastLapTime"] if last else None})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--containers", type=int, default=4)
    p.add_argument("--laps-each", type=int, default=5)
    p.add_argument("--track", default="g-track-1")
    a = p.parse_args()
    ports = pool.start(a.containers, track=a.track, laps=1)
    time.sleep(2)
    out: list = []
    t0 = time.time()
    threads = [threading.Thread(target=run_laps, args=(port, a.laps_each, out)) for port in ports]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    laps = len(out)
    print(f"{laps} laps on {a.containers} containers in {wall:.1f}s  ->  {laps / wall:.2f} laps/s "
          f"({wall / laps:.2f}s per lap overall)")
    print(f"avg wait for TORCS to (re)start: {sum(o['connect_wait'] for o in out) / laps:.2f}s, "
          f"avg race wall time: {sum(o['race_wall'] for o in out) / laps:.2f}s")
    print("lap times (determinism check):", sorted({round(o['lap'], 3) for o in out if o['lap']}))


if __name__ == "__main__":
    main()
