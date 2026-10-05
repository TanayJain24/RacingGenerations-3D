"""Watch the hand-written demo driver race in TORCS's 3D view, in the browser.

    python -m scripts.watch_3d --track forza --laps 1
    python -m scripts.watch_3d --track g-track-1 a-speedway forza     # several races in a row
    python -m scripts.watch_3d --stop                                  # remove the GUI container

Open the printed URL (noVNC, auto-connects and scales to the window). The race runs in real time.
"""
from __future__ import annotations

import argparse
import webbrowser

from scripts.drive_demo import simple_driver
from simulation.race_config import TRACKS
from simulation.viewer import Viewer3D, watch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", nargs="+", default=["g-track-1"],
                   help="track(s), one race each: " + ", ".join(t for ts in TRACKS.values() for t in ts))
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--port", type=int, default=3501, help="host UDP port for the SCR driver")
    p.add_argument("--web-port", type=int, default=6080, help="host port of the noVNC page")
    p.add_argument("--camera", type=int, nargs=2, default=(0, 1), metavar=("HEAD", "CAM"),
                   help="TORCS camera: 0 1 = chase cam (default), 0 0 = close chase, 1 0 = far chase, 0 2 = bonnet")
    p.add_argument("--max-seconds", type=float, default=None, help="stop each race after this much wall time")
    p.add_argument("--open", action="store_true", help="open the viewer in the default browser")
    p.add_argument("--interactive", action="store_true", help="let the browser send keys/clicks to TORCS")
    p.add_argument("--stop", action="store_true", help="remove the GUI container and exit")
    a = p.parse_args()

    viewer = Viewer3D(port_udp=a.port, port_web=a.web_port, camera=tuple(a.camera), view_only=not a.interactive)
    if a.stop:
        viewer.stop()
        return
    viewer.start()
    print(f"3D view: {viewer.url}")
    if a.open:
        webbrowser.open(viewer.url)
    for track in a.track:
        watch(lambda s, c: simple_driver(s, c.gear), track=track, laps=a.laps, viewer=viewer,
              max_seconds=a.max_seconds)
    print(f"done; the GUI container keeps running ({viewer.url}); stop it with: python -m scripts.watch_3d --stop")


if __name__ == "__main__":
    main()
