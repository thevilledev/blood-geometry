"""Orthogonal plane fitting and local normals for Cartesian point clouds."""

from __future__ import annotations

import operator
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native

_ERR_NO_PLANE = -18


class PlaneFit(NamedTuple):
    """Centroid, unit normal and root mean squared perpendicular residual."""

    centroid: NDArray[np.float64]
    normal: NDArray[np.float64]
    rms: float


def _cloud(points: ArrayLike) -> NDArray[np.float64]:
    return np.require(_native.as_points(points, "points", 3), requirements=["A"])


def fit_plane(points: ArrayLike) -> PlaneFit:
    """Fit a plane to Cartesian points of shape ``(n, 3)`` by centered PCA.

    Returns the centroid, unit normal and RMS perpendicular residual.
    The normal's largest absolute component is positive, favoring x, then
    y, then z for ties. Coordinates must be zero or have magnitude between
    ``MIN_COORD`` and ``MAX_COORD``, inclusive.

    Raises ``GeometryError`` if the rows do not determine a unique plane.
    """
    rows = _cloud(points)
    out = np.empty(7, dtype=np.float64)
    code, info = _native.call("geo_fit_plane", rows, out)
    _native.raise_for_coords(code, info, [("points", rows)])
    if code == _ERR_NO_PLANE:
        raise _native.GeometryError("the points do not determine a unique plane")
    if code != _native.OK:
        raise _native.unexpected("geo_fit_plane", code)
    return PlaneFit(out[:3], out[3:6], float(out[6]))


def point_normals(
    points: ArrayLike, k: int = 16
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Estimate a unit normal at each input row from up to k nearest points.

    Return ``(normals, valid)`` of shapes ``(n, 3)`` and ``(n,)``. Neighborhoods
    include the query position and break distance ties by original row ID.
    A nonunique fit yields a zero normal and a false mask entry. Use k >= 3.
    Normal signs and coordinate limits follow :func:`fit_plane`.
    """
    rows = _cloud(points)
    try:
        count = operator.index(k)
    except TypeError:
        raise ValueError("k must be an integer of at least 3") from None
    if not 3 <= count < 2**64:
        raise ValueError("k must be an integer from 3 to 2**64 - 1")
    normals = np.empty_like(rows)
    valid = np.empty(len(rows), dtype=np.uint8)
    code, info = _native.call("geo_point_normals", rows, np.uint64(count), normals, valid)
    _native.raise_for_coords(code, info, [("points", rows)])
    if code != _native.OK:
        raise _native.unexpected("geo_point_normals", code)
    return normals, valid.view(np.bool_)
