"""Clipped planar Voronoi cells in input order."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native


def _call(export, points, bounds, *outputs):
    code, info = _native.call(export, points, bounds, *outputs)
    _native.raise_for_coords(code, info, [("points", points), ("bounds", bounds)])
    if code == _native.ERR_BOUNDS:
        raise ValueError("bounds must have xmin < xmax and ymin < ymax")
    if code == _native.ERR_TOO_MANY:
        raise ValueError(f"too many sites: {len(points)}")
    if code != _native.OK:
        raise _native.unexpected(export, code)
    return int(info[0]), int(info[1])


def voronoi_cells(points: ArrayLike, bounds: ArrayLike) -> tuple[NDArray[np.uint64], NDArray[np.float64]]:
    """Clip the nearest-site regions of (n, 2) points to a rectangle.

    Pass (xmin, ymin, xmax, ymax) bounds with positive width and height in
    the same projected coordinate system as the points. Sites outside the
    rectangle can have cells inside it.

    Returns (offsets, vertices). Slice vertices[offsets[i]:offsets[i+1]]
    for the cell of site i. The uint64 offsets have length n + 1 and count
    rows of the (k, 2) float64 vertex array. Rings are counter-clockwise
    with implicit closure. Empty and zero-area intersections have empty
    slices. Coincident sites give their cell to the first input row.

    Bisector intersections are approximate. Adjacent cells can differ
    slightly at shared corners due to floating-point rounding.
    """
    sites = np.require(_native.as_points(points, "points", 2), requirements=["A"])
    box = np.require(_native.as_f64(bounds, "bounds"), requirements=["A"])
    if box.shape != (4,):
        raise ValueError(f"bounds must have shape (4,), not {box.shape}")
    n, size = _call("geo_voronoi_size", sites, box)
    offsets = np.empty(n, dtype=np.uint64)
    vertices = np.empty((size // 2, 2), dtype=np.float64)
    _call("geo_voronoi_cells", sites, box, offsets, vertices)
    return offsets, vertices
