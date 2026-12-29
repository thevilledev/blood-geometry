"""Piecewise-linear terrain contours on indexed triangles."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native

_ERR_CONTOUR = -16


def _check(export, code, info, vertices, heights, levels):
    if code == _native.OK:
        return
    if code in (_native.ERR_NOT_FINITE, _native.ERR_RANGE):
        inputs = [("vertices", vertices), ("heights", heights), ("levels", levels)]
        _native.raise_for_coords(code, info, [inputs[int(info[1])]])
    if code == _ERR_CONTOUR:
        raise ValueError("contours require nonzero-area triangles with at most two faces per edge")
    if code == _native.ERR_TOO_MANY:
        raise ValueError("too many vertices, triangles or segments")
    raise _native.unexpected(export, code)


def contour_segments(
    vertices: ArrayLike, triangles: ArrayLike, heights: ArrayLike, levels: ArrayLike
) -> tuple[NDArray[np.uint64], NDArray[np.float64]]:
    """Extract undirected contour segments at one or more heights.

    Pass projected vertices of shape (n, 2), triangle indices of shape (m, 3),
    one finite height per vertex and a scalar or vector of finite levels.
    The input triangles define the domain, including any gaps and holes.

    Returns (offsets, segments). For level i, use segments[offsets[i]:offsets[i+1]].
    Segments have shape (k, 2, 2) with two x,y endpoints per row. Levels keep
    their input order, including duplicates. Within each level, rows follow
    face order. Flat faces and isolated points produce no segments. An exact
    level edge adjacent to a non-flat face appears once.
    """
    xy = _native.as_points(vertices, "vertices", 2)
    faces = _native.as_indices(triangles, "triangles", 3, len(xy))
    z = _native.as_f64(heights, "heights")
    if z.shape != (len(xy),):
        raise ValueError("heights must have one value per vertex")
    requested = _native.as_f64(levels, "levels")
    if requested.ndim != 1:
        raise ValueError("levels must be a scalar or a one-dimensional array")
    inputs = (xy, faces, z, requested)
    offsets = np.empty(len(requested) + 1, dtype=np.uint64)
    code, info = _native.call("geo_contour_offsets", *inputs, offsets)
    _check("geo_contour_offsets", code, info, xy, z, requested)
    count = int(offsets[-1])
    if count > np.iinfo(np.intp).max // 32:
        raise OverflowError("too many contour segments for one array")
    segments = np.empty((count, 2, 2), dtype=np.float64)
    if count:
        code, info = _native.call("geo_contour_fill", *inputs, offsets, segments)
        _check("geo_contour_fill", code, info, xy, z, requested)
    return offsets, segments
