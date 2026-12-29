"""Time-tagged Cartesian paths."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native


def _track(times, positions):
    t = np.require(_native.as_f64(times, "times"), requirements=["A"])
    p = np.require(_native.as_f64(positions, "positions"), requirements=["A"])
    if t.ndim != 1 or p.shape not in ((len(t), 2), (len(t), 3)):
        raise ValueError("expected (n,) times and (n, 2) or (n, 3) positions")
    return t, p


def _call(name, *args):
    code, info = _native.call(name, *args)
    if code == _native.ERR_RANGE:
        raise ValueError("check increasing track times, coordinates, radius and shared time domain")
    if code != _native.OK:
        raise _native.unexpected(name, code)
    return int(info[0])


def resample_track(times: ArrayLike, positions: ArrayLike, queries: ArrayLike) -> NDArray[np.float64]:
    """Linearly sample within the track domain, retaining query shape."""
    t, p = _track(times, positions)
    x = np.require(_native.as_f64(queries, "queries"), requirements=["A"])
    out = np.empty(np.shape(queries) + (p.shape[1],))
    _call("geo_resample_track", t, p, p.shape[1], x, out)
    return out


def track_derivatives(times: ArrayLike, positions: ArrayLike) -> tuple[NDArray, NDArray]:
    """Estimate velocity and acceleration at each input time."""
    t, p = _track(times, positions)
    out = np.empty((len(t), 2, p.shape[1]))
    _call("geo_track_derivatives", t, p, p.shape[1], out)
    return out[:, 0], out[:, 1]


def _encounters(t, p, s, q, radius):
    t, p = _track(t, p)
    s, q = _track(s, q)
    if p.shape[1] != q.shape[1]:
        raise ValueError("track dimensions must agree")
    out = np.empty(2*(len(t)+len(s)))
    size = _call("geo_encounters", t, p, s, q, p.shape[1], float(radius), out)
    return out[:size]


def closest_approach(t: ArrayLike, p: ArrayLike, s: ArrayLike, q: ArrayLike) -> tuple[float, float]:
    """Return earliest time and distance of minimum separation on the common time domain."""
    out = _encounters(t, p, s, q, 0)
    return float(out[0]), float(out[1])


def encounter_intervals(t: ArrayLike, p: ArrayLike, s: ArrayLike, q: ArrayLike,
                        radius: float) -> NDArray[np.float64]:
    """Return closed time intervals with separation at most radius."""
    return _encounters(t, p, s, q, radius)[2:].reshape(-1, 2).copy()
