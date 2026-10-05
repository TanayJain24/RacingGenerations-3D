import numpy as np
import pytest

from simulation.track_geometry import TRACK_NAMES, TorcsTrack, load_track

ALL = [n for names in TRACK_NAMES.values() for n in names]


def test_track_names():
    assert set(TRACK_NAMES) == {"road", "oval", "dirt"}
    assert len(ALL) == 38


@pytest.mark.parametrize("name", ALL)
def test_loads_and_closes(name):
    t = load_track(name)
    assert isinstance(t, TorcsTrack) and t.name == name
    assert t.length > 500 and t.width > 0
    n = len(t.center)
    assert abs(n - t.length) <= 2                                   # ~1 m sampling
    for arr in (t.center, t.left, t.right):
        assert arr.shape == (n, 2) and np.isfinite(arr).all()
    assert t.heading.shape == (n,)
    # the loop closes: the point at distFromStart = length is the start again
    assert t.closure_error < 1.0
    assert t.closure_heading_error < 1e-3
    np.testing.assert_allclose(t.position(t.length - 1e-9, 0), t.center[0], atol=1.0)
    # consecutive centre samples are ~1 m apart (no jumps)
    step = np.hypot(*np.diff(t.center, axis=0).T)
    assert step.max() < 1.1 and step.min() > 0.9
    # edges are width apart
    np.testing.assert_allclose(np.hypot(*(t.left - t.right).T), t.width, rtol=1e-9)


@pytest.mark.parametrize("name", ["g-track-1", "forza", "michigan", "dirt-3", "wheel-2"])
def test_position_on_centre_and_edges(name):
    t = load_track(name)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(t.center), 200)
    d = idx * t.length / len(t.center)                              # exact sample positions
    np.testing.assert_allclose(t.position(d, 0.0), t.center[idx], atol=1e-6)
    np.testing.assert_allclose(t.position(d, 1.0), t.left[idx], atol=1e-6)
    np.testing.assert_allclose(t.position(d, -1.0), t.right[idx], atol=1e-6)
    np.testing.assert_allclose(np.cos(t.heading_at(d) - t.heading[idx]), 1.0, atol=1e-9)
    # between samples the interpolated point stays on the centre line (within cm)
    dm = d + 0.5
    p = t.position(dm, 0.0)
    assert np.min(np.hypot(*(p[:, None, :] - t.center[None, ::1, :]).transpose(2, 0, 1)), axis=1).max() < 0.6
    # left edge is to the left of the heading direction
    h = t.heading_at(d)
    off = t.position(d, 1.0) - t.position(d, 0.0)
    assert np.all(-np.sin(h) * off[:, 0] + np.cos(h) * off[:, 1] > 0)


def test_vectorised_and_wrapping():
    t = load_track("g-track-1")
    assert t.position(10.0, 0.0).shape == (2,)
    assert np.ndim(t.heading_at(10.0)) == 0
    d = np.linspace(0, t.length, 12).reshape(3, 4)
    assert t.position(d, 0.3).shape == (3, 4, 2)
    assert t.position(d, np.full((3, 4), -0.5)).shape == (3, 4, 2)
    assert t.heading_at(d).shape == (3, 4)
    np.testing.assert_allclose(t.position(5.0 + t.length, 0.2), t.position(5.0, 0.2), atol=1e-9)
    np.testing.assert_allclose(t.position(-5.0, 0.2), t.position(t.length - 5.0, 0.2), atol=1e-9)
    # start line at the origin, heading +x
    np.testing.assert_allclose(t.position(0.0, 0.0), [0.0, 0.0], atol=1e-9)
    assert abs(t.heading_at(0.0)) < 1e-9


def test_cached_and_unknown():
    assert load_track("forza") is load_track("forza")
    with pytest.raises(KeyError):
        load_track("no-such-track")


def test_known_lengths_match_torcs():
    # max distFromStart observed in TORCS 1.3.7 laps (one 20 ms step short of the lap length)
    measured = {"g-track-1": 2057.27, "e-track-2": 5380.46, "forza": 5783.93, "michigan": 2311.61,
                "a-speedway": 1908.14, "dirt-3": 2205.72, "wheel-2": 6205.40, "alpine-1": 6355.61,
                "brondehach": 3919.23, "ruudskogen": 3274.20, "corkscrew": 3608.26, "street-1": 3822.79,
                "wheel-1": 4328.53, "dirt-6": 3147.29, "e-track-5": 1621.58, "g-track-3": 2842.82}
    for name, d in measured.items():
        assert 0 <= load_track(name).length - d < 0.5, name


def test_elevation_profiles_are_plausible_and_closed():
    alpine = load_track("alpine-1")
    assert alpine.elevation.shape == (len(alpine.center),)
    assert 100 < alpine.elevation.max() - alpine.elevation.min() < 200      # a mountain road
    assert abs(alpine.height_at(0.0) - alpine.height_at(alpine.length)) < 1e-6   # loop closes
    flat = load_track("michigan")
    assert np.ptp(flat.elevation) < 0.5
    np.testing.assert_allclose(alpine.height_at([10.0, 20.0]), np.interp([10, 20], np.arange(len(alpine.elevation)) * alpine.length / len(alpine.elevation), alpine.elevation), atol=0.5)
