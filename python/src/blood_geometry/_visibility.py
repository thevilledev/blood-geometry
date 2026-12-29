from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._batch import evaluate

from . import _native
from ._ellipsoid import WGS84


def line_of_sight(start: ArrayLike, end: ArrayLike, axes: ArrayLike) -> NDArray[np.bool_]:
    """Return a visibility mask for segments against a centred ellipsoid."""
    return evaluate("geo_line_of_sight", (), (start, (3,)), (end, (3,)), (axes, (3,)),
                    shared="geo_line_of_sight_shared",
                    broadcast="geo_line_of_sight_broadcast", shared_dtype=np.bool_).astype(bool, copy=False)


def look_angles(origin: ArrayLike, target: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Return azimuth and elevation in degrees, then slant range in metres."""
    return evaluate("geo_look_angles", (3,), (origin, (3,)), (target, (3,)), (ellipsoid, (2,)))


def ground_intercept(origin: ArrayLike, direction: ArrayLike, axes: ArrayLike) -> NDArray[np.float64]:
    """Return the first forward surface point or three NaNs."""
    return evaluate("geo_ground_intercept", (3,), (origin, (3,)), (direction, (3,)), (axes, (3,)))


def footprint_boundary(origin: ArrayLike, direction: ArrayLike, axes: ArrayLike, half_angle: ArrayLike, clock: ArrayLike) -> NDArray[np.float64]:
    """Intersect the circular cone boundary at a clock angle in radians."""
    return evaluate("geo_footprint_boundary", (3,), (origin, (3,)), (direction, (3,)), (axes, (3,)), (half_angle, ()), (clock, ()))


def sensor_footprint(origin: ArrayLike, direction: ArrayLike, axes: ArrayLike,
                     half_angle: ArrayLike, samples: int = 64) -> NDArray[np.float64]:
    """Return (..., samples, 3) XYZ rings, clipping missed rim rays to the limb."""
    import operator
    count = operator.index(samples)
    if count < 3:
        raise ValueError("a footprint needs at least three samples")
    angles = np.linspace(0, 2*np.pi, count, endpoint=False)
    return footprint_boundary(np.expand_dims(origin, -2), np.expand_dims(direction, -2),
                              np.expand_dims(axes, -2), np.expand_dims(half_angle, -1), angles)


def visibility_windows(times: ArrayLike, values: ArrayLike, threshold: float = 0) -> NDArray[np.float64]:
    """Return intervals at or above threshold for linearly interpolated observations."""
    t = np.require(_native.as_f64(times, "times"), requirements=["A"])
    v = np.require(_native.as_f64(values, "values"), requirements=["A"])
    if t.ndim != 1 or t.shape != v.shape:
        raise ValueError("expected matching vectors of times and values")
    out = np.empty(2*len(t))
    code, info = _native.call("geo_visibility_windows", t, v, float(threshold), out)
    if code == _native.ERR_RANGE:
        raise ValueError("expected increasing times and finite samples")
    if code != _native.OK:
        raise _native.unexpected("geo_visibility_windows", code)
    return out[:int(info[0])].reshape(-1, 2).copy()
