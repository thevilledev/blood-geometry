"""Map tiles, date-line crossings, Cartesian scene frames and planar clipping."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native


def _check(export, code, info, name, other=None):
    if code == _native.OK:
        return
    if code in (_native.ERR_NOT_FINITE, _native.ERR_RANGE):
        source = other if other and info[1] else name
        raise ValueError(f"{source} has an invalid coordinate at flat index {int(info[0])}")
    if code == _native.ERR_BOUNDS:
        raise ValueError("bounds must satisfy xmin <= xmax and ymin <= ymax")
    raise _native.unexpected(export, code)


def _rows(value, name, width):
    data = np.require(_native.as_f64(value, name), requirements=["A"])
    if data.shape[-1:] != (width,):
        raise ValueError(f"{name} must have shape (..., {width})")
    return data


def _transform(export, points, width, name):
    rows = _rows(points, name, width)
    out = np.empty_like(rows)
    _check(export, *_native.call(export, rows, out), name)
    return out


def lonlat_to_mercator(lonlat: ArrayLike) -> NDArray[np.float64]:
    """Project (..., 2) longitude and latitude in degrees to Web Mercator metres.

    Accepts ±180° longitude and ±85.0511287798066° latitude, including both
    limits. Raises ValueError outside the square tile world.
    """
    return _transform("geo_lonlat_to_mercator", lonlat, 2, "lonlat")


def mercator_to_lonlat(xy: ArrayLike) -> NDArray[np.float64]:
    """Convert (..., 2) x, y metres in the XYZ world to longitude and latitude in degrees."""
    return _transform("geo_mercator_to_lonlat", xy, 2, "xy")


def geodetic_to_ecef(points: ArrayLike) -> NDArray[np.float64]:
    """Convert (..., 3) WGS84 lon°, lat°, ellipsoidal height (m) to ECEF XYZ metres."""
    return _transform("geo_geodetic_to_ecef", points, 3, "points")


def ecef_to_enu(xyz: ArrayLike, origin: ArrayLike) -> NDArray[np.float64]:
    """Return local east, north, up metres for (..., 3) Earth-centred XYZ metres.

    Supply a single WGS84 origin as longitude, latitude (degrees), height (metres).
    """
    rows = _rows(xyz, "xyz", 3)
    anchor = _rows(origin, "origin", 3)
    if anchor.shape != (3,):
        raise ValueError("origin must have shape (3,)")
    out = np.empty_like(rows)
    export = "geo_ecef_to_enu"
    _check(export, *_native.call(export, rows, anchor, out), "xyz", "origin")
    return out


def tile_bounds(z: int, x: int, y: int) -> NDArray[np.float64]:
    """Return [west, south, east, north] in Web Mercator metres for XYZ tile z/x/y."""
    try:
        z, x, y = map(operator.index, (z, x, y))
    except TypeError:
        raise ValueError("tile coordinates must be integers") from None
    if not (0 <= z <= 30 and 0 <= x < (1 << z) and 0 <= y < (1 << z)):
        raise ValueError("expected zoom 0 to 30 and x, y from 0 to 2**z - 1")
    out = np.empty(4, dtype=np.float64)
    _check("geo_tile_bounds", *_native.call("geo_tile_bounds", z, x, y, out), "tile")
    return out


def _segments(lines):
    rows = _rows(lines, "lines", 2)
    if rows.ndim != 3 or rows.shape[1] != 2:
        raise ValueError("lines must have shape (n, 2, 2)")
    return rows


def split_antimeridian(lines: ArrayLike) -> tuple[NDArray[np.uint64], NDArray[np.float64]]:
    """Split (n, 2, 2) lon/lat segments across ±180°, following the shorter longitude span.

    Return offsets and segments. Each input segment yields one or two consecutive
    rows. Latitude is interpolated linearly in degrees along a crossing.
    """
    rows = _segments(lines)
    parts = np.empty((len(rows), 2, 2, 2), dtype=np.float64)
    counts = np.empty(len(rows), dtype=np.uint64)
    export = "geo_split_antimeridian"
    _check(export, *_native.call(export, rows, parts, counts), "lines")
    offsets = np.empty(len(rows) + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return offsets, parts[np.arange(2) < counts[:, None]]


def clip_lines(lines: ArrayLike, bounds: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Clip directed (n, 2, 2) projected segments to [xmin, ymin, xmax, ymax].

    Return an array of the same shape and a boolean hit mask. Misses have
    NaN coordinates. Point contacts have equal endpoints.
    """
    rows = _segments(lines)
    box = _rows(bounds, "bounds", 4)
    if box.shape != (4,):
        raise ValueError("bounds must have shape (4,)")
    out = np.empty_like(rows)
    valid = np.empty(len(rows), dtype=np.int8)
    export = "geo_clip_lines"
    code, info = _native.call(export, rows, box, out, valid)
    _native.raise_for_coords(code, info, [("lines", rows), ("bounds", box)])
    _check(export, code, info, "lines", "bounds")
    return out, valid.view(np.bool_)
