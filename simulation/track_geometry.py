"""Top-down geometry of TORCS tracks, rebuilt from the track XML files.

The SCR protocol never reports x/y positions, only

    distFromStart  metres along the track axis from the start line (wraps at the track length)
    trackPos       lateral offset / (width / 2): 0 on the axis, +1 left edge, -1 right edge
    angle          track-axis heading MINUS car heading (radians; positive = car points to the
                   right of the axis), so  car heading = heading_at(distFromStart) - angle
                   (both conventions verified against TORCS 1.3.7 laps on 16 tracks)

so to draw cars on a map we rebuild each track's centre line the same way TORCS's track
loader (libs/tgf + modules/track/track4.cpp) does: start at the origin heading along +x and
chain the segments of `Main Track/Track Segments` (`segments` in version-3 files):

    str  straight of length `lg`
    lft  left turn of centre-line radius `radius` over `arc`
    rgt  right turn
    `end radius` turns are spirals; TORCS splits them into `steps` sub-arcs of equal length whose
    radius changes linearly from `radius` to `end radius` (steps comes from `profil steps` or
    the segment's (else the Main Track's) `profil steps length`: steps = int(length / steps_length) + 1).

Coordinates are y-up maths convention (x right, y up, heading counter-clockwise from +x).

    from simulation.track_geometry import load_track
    t = load_track("g-track-1")
    xy = t.position(s["distFromStart"], s["trackPos"])
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

TRACKS_DIR = Path(__file__).resolve().parents[1] / "data" / "torcs_tracks"

_UNIT = {None: 1.0, "": 1.0, "m": 1.0, "M": 1.0, "ft": 0.3048, "feet": 0.3048, "km": 1000.0,
         "cm": 0.01, "mm": 0.001, "in": 0.0254, "deg": np.pi / 180, "rad": 1.0, "%": 0.01}


def _scan_tracks() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if TRACKS_DIR.is_dir():
        for cat in sorted(p for p in TRACKS_DIR.iterdir() if p.is_dir()):
            names = sorted(p.name for p in cat.iterdir() if (p / f"{p.name}.xml").is_file())
            if names:
                out[cat.name] = names
    return out


TRACK_NAMES: dict[str, list[str]] = _scan_tracks()


def _num(elem: ET.Element, name: str, default: float | None = None) -> float | None:
    """Value of <attnum name=...> converted to SI (metres / radians), like GfParmGetNum."""
    a = elem.find(f"attnum[@name='{name}']")
    if a is None:
        return default
    unit = a.get("unit")
    if unit not in _UNIT:
        raise ValueError(f"unknown unit {unit!r} for {name}")
    return float(a.get("val")) * _UNIT[unit]


def _parse_xml(path: Path) -> ET.Element:
    text = path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"<!DOCTYPE.*?\]\s*>", "", text, flags=re.S)       # external entity declarations
    text = re.sub(r"&[A-Za-z][\w.-]*;", "", text)                      # &default-surfaces; etc.
    return ET.fromstring(text)


def _segments(main: ET.Element) -> list[tuple[str, float, float, float, int]]:
    """List of (type, length, radius, end_radius, steps) following TORCS's track4 rules."""
    segs = main.find("section[@name='Track Segments']")
    if segs is None:
        segs = main.find("section[@name='segments']")
    if segs is None:
        raise ValueError("no Track Segments section")
    main_stepslg = _num(main, "profil steps length", 0.0) or 0.0
    out = []
    for s in segs.findall("section"):
        t = s.find("attstr[@name='type']").get("val")
        if t == "str":
            length = _num(s, "lg", 0.0)
            r = re_ = 0.0
        elif t in ("lft", "rgt"):
            r = _num(s, "radius", 0.0)
            re_ = _num(s, "end radius", r)
            arc = _num(s, "arc", 0.0)
            length = (r + re_) / 2.0 * arc
        else:
            raise ValueError(f"unknown segment type {t!r}")
        stepslg = _num(s, "profil steps length", main_stepslg) or 0.0
        steps = int(length / stepslg) + 1 if stepslg else 1
        steps = int(_num(s, "profil steps", steps))
        if t == "str":
            out.append((t, length, 0.0, 0.0, 1))
        else:
            out.append((t, arc, r, re_, steps))
    return out


def _elevation_profile(main: ET.Element, segs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-segment (start z, end z, start banking, end banking) following track4's rules.

    z start defaults to the previous segment's end; z end is given directly ("z end") or from
    the grade (in %, carried over from the previous segment): z_end = z_start + grade * length.
    Banking (radians, positive = left side higher) is linear across a segment. Used only for
    drawing the 3D map, so the spline smoothing TORCS applies on top is approximated linearly.
    """
    sec = main.find("section[@name='Track Segments']")
    if sec is None:
        sec = main.find("section[@name='segments']")
    lengths = [a if t == "str" else (r + re_) / 2.0 * a for t, a, r, re_, _ in segs]
    zs_, ze_, bs_, be_ = [], [], [], []
    z, grade, bank = 0.0, 0.0, 0.0
    for elem, length in zip(sec.findall("section"), lengths):
        z0 = _num(elem, "z start", z)
        grade = _num(elem, "grade", grade)                 # carried over when not given
        z1 = _num(elem, "z end", None)
        if z1 is None:
            z1 = z0 + grade * length
        b0 = _num(elem, "banking start", bank)
        b1 = _num(elem, "banking end", b0)
        zs_.append(z0); ze_.append(z1); bs_.append(b0); be_.append(b1)
        z, bank = z1, b1
    return np.array(lengths), np.array([zs_, ze_]).T, np.array([bs_, be_]).T


def _build_centre(segs, ds: float = 1.0):
    """Chain the segments analytically; return dense (s, x, y, heading) arrays (heading unwrapped)."""
    pieces = []                                   # (length, start x, y, heading, curvature sign, radius)
    x = y = h = 0.0
    for t, a, r, re_, steps in segs:
        if t == "str":
            subs = [(a, 0.0)]
        elif r == re_:
            subs = [(r * a, r)]
        else:                                     # spiral: equal-length sub-arcs, linear radius
            steps = max(steps, 2)
            radii = r + (re_ - r) * np.arange(steps) / (steps - 1)
            lg = a / np.sum(1.0 / radii)          # sum(lg / r_i) == arc
            subs = [(lg, ri) for ri in radii]
        sign = {"str": 0.0, "lft": 1.0, "rgt": -1.0}[t]
        for lg, rad in subs:
            pieces.append((lg, x, y, h, sign, rad))
            if sign == 0.0:
                x += lg * np.cos(h)
                y += lg * np.sin(h)
            else:
                dh = sign * lg / rad
                x += sign * rad * (np.sin(h + dh) - np.sin(h))
                y -= sign * rad * (np.cos(h + dh) - np.cos(h))
                h += dh
    starts = np.cumsum([0.0] + [p[0] for p in pieces])
    length = float(starts[-1])
    n = max(int(round(length / ds)), 8)
    s = np.linspace(0.0, length, n + 1)           # includes the closing point s = length
    idx = np.clip(np.searchsorted(starts, s, side="right") - 1, 0, len(pieces) - 1)
    u = s - starts[idx]
    P = np.array([p[1:] for p in pieces])         # x, y, h, sign, radius
    px, py, ph, sg, rad = (P[idx, k] for k in range(5))
    curved = sg != 0.0
    hh = ph + np.where(curved, sg * u / np.where(curved, rad, 1.0), 0.0)
    xx = np.where(curved, px + sg * rad * (np.sin(hh) - np.sin(ph)), px + u * np.cos(ph))
    yy = np.where(curved, py - sg * rad * (np.cos(hh) - np.cos(ph)), py + u * np.sin(ph))
    return length, s, np.column_stack([xx, yy]), hh, (x, y, h)


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


class TorcsTrack:
    """Centre line and edges of a TORCS track, sampled every ~1 m from the start line."""

    def __init__(self, name: str, category: str, path: Path):
        root = _parse_xml(path)
        main = root.find("section[@name='Main Track']")
        self.name = name
        self.category = category
        self.width = float(_num(main, "width", 15.0))
        self.segments = _segments(main)
        length, s, xy, h, end = _build_centre(self.segments)
        self.length = length
        # closure diagnostics: where the last segment ends vs the start (0, 0, heading 0)
        self.closure_error = float(np.hypot(end[0], end[1]))
        self.closure_heading_error = float(abs(_wrap(end[2])))
        self.turns = int(round(end[2] / (2 * np.pi)))       # +1 counter-clockwise, -1 clockwise
        self._s, self._xy, self._h = s, xy, h               # include the closing sample
        self.center = xy[:-1]
        self.heading = _wrap(h[:-1])
        normal = np.column_stack([-np.sin(h[:-1]), np.cos(h[:-1])])   # points to the left
        self.left = self.center + normal * self.width / 2
        self.right = self.center - normal * self.width / 2
        # elevation (m) and banking (rad, + = left side higher) of every centre-line sample
        try:
            seg_len, z, bank = _elevation_profile(main, self.segments)
            starts = np.concatenate([[0.0], np.cumsum(seg_len)])
            k = np.clip(np.searchsorted(starts, s, side="right") - 1, 0, len(seg_len) - 1)
            u = np.clip((s - starts[k]) / np.maximum(seg_len[k], 1e-9), 0, 1)
            elev = z[k, 0] + (z[k, 1] - z[k, 0]) * u
            elev -= (elev[-1] - elev[0]) * s / length          # close the loop vertically
            self.closure_height_error = float(abs(z[-1, 1] - z[0, 0]))
            self._elev = elev
            self.elevation = elev[:-1]
            self.banking = (bank[k, 0] + (bank[k, 1] - bank[k, 0]) * u)[:-1]
        except Exception:                                  # flat fallback
            self._elev = np.zeros_like(s)
            self.elevation = np.zeros(len(self.center))
            self.banking = np.zeros(len(self.center))
            self.closure_height_error = float("nan")

    def _interp(self, dist_from_start):
        d = np.mod(np.asarray(dist_from_start, dtype=float), self.length)
        x = np.interp(d, self._s, self._xy[:, 0])
        y = np.interp(d, self._s, self._xy[:, 1])
        h = np.interp(d, self._s, self._h)
        return x, y, h

    def position(self, dist_from_start, track_pos) -> np.ndarray:
        """(x, y) of a car at `distFromStart` metres with SCR `trackPos` (+1 left edge, -1 right)."""
        x, y, h = self._interp(dist_from_start)
        off = np.asarray(track_pos, dtype=float) * self.width / 2
        return np.stack([x - off * np.sin(h), y + off * np.cos(h)], axis=-1)

    def height_at(self, dist_from_start) -> np.ndarray:
        """Track elevation (m) at `distFromStart`."""
        d = np.mod(np.asarray(dist_from_start, dtype=float), self.length)
        return np.interp(d, self._s, self._elev)

    def heading_at(self, dist_from_start) -> np.ndarray:
        """Track-axis heading (radians, CCW from +x, wrapped to [-pi, pi)). Car heading = this - angle."""
        return _wrap(self._interp(dist_from_start)[2])

    def __repr__(self):
        return (f"TorcsTrack({self.name!r}, {self.category}, length={self.length:.1f} m, "
                f"width={self.width:.1f} m, {len(self.segments)} segments)")


@lru_cache(maxsize=None)
def load_track(name: str) -> TorcsTrack:
    for category, names in TRACK_NAMES.items():
        if name in names:
            return TorcsTrack(name, category, TRACKS_DIR / category / name / f"{name}.xml")
    raise KeyError(f"unknown track {name!r}; known: {sorted(n for v in TRACK_NAMES.values() for n in v)}")
