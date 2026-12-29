"""Single-polygon location and indexed joins over projected coordinates."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native


def _pack(polygons):
    if isinstance(polygons, np.ndarray) and polygons.ndim == 3 and polygons.shape[2] == 2:
        # A regular stack of exteriors has one ring per polygon. Keep
        # the same private snapshot across the count and fill calls.
        count, width, _ = polygons.shape
        data = _native.as_f64(polygons, "polygons").reshape(-1, 2).copy()
        ids = np.arange(count + 1, dtype=np.uint64)
        return data, ids * width, ids

    rings = []
    vertex_offsets = [0]
    ring_offsets = [0]

    def append(ring, i, j=None):
        if (type(ring) is np.ndarray and ring.ndim == 2 and ring.shape[1] == 2
                and ring.dtype is _native._F64):
            vertices = ring
        else:
            name = f"polygons[{i}].exterior" if j is None else f"polygons[{i}].holes[{j}]"
            vertices = _native.as_points(ring, name, 2)
        rings.append(vertices)
        vertex_offsets.append(vertex_offsets[-1] + len(vertices))

    for i, polygon in enumerate(polygons):
        try:
            exterior, holes = polygon
            holes = iter(holes)
        except (TypeError, ValueError):
            raise ValueError(f"polygons[{i}] must be an (exterior, holes) pair") from None
        append(exterior, i)
        for j, hole in enumerate(holes):
            append(hole, i, j)
        ring_offsets.append(len(rings))
    vertices = np.concatenate(rings) if rings else np.empty((0, 2))
    return vertices, np.array(vertex_offsets, dtype=np.uint64), np.array(ring_offsets, dtype=np.uint64)


def _check(export, code, info, vertices, queries):
    if code == _native.OK:
        return
    _native.raise_for_coords(code, info, [("vertices", vertices), ("queries", queries)])
    if code == _native.ERR_BAD_POLYGON:
        raise ValueError("each polygon ring must have at least three non-collinear vertices")
    if code == _native.ERR_TOO_MANY:
        raise ValueError("too many polygon vertices or query points")
    raise _native.unexpected(export, code)


def locate_polygon(
    exterior: ArrayLike, queries: ArrayLike, holes: Sequence[ArrayLike] = ()
) -> NDArray[np.int8]:
    """Classify projected points against one polygon with optional holes.

    Pass a simple exterior and disjoint holes strictly inside it. Each ring
    is an (n, 2) array in either winding order, optionally closed. Ring
    topology is a caller precondition. All rings and queries must use the
    same projected x, y coordinates.

    Returns one int8 code per row of the (m, 2) queries. Both shell and hole
    edges give BOUNDARY. Hole interiors give OUTSIDE. Other points strictly
    within the shell give INSIDE.
    """
    vertices, rings, _ = _pack([(exterior, holes)])
    points = np.require(_native.as_points(queries, "queries", 2), requirements=["A"])
    labels = np.empty(len(points), dtype=np.int8)
    code, info = _native.call("geo_locate_polygon", vertices, rings, points, labels)
    _check("geo_locate_polygon", code, info, vertices, points)
    return labels


def spatial_join(
    queries: ArrayLike, polygons: Sequence[tuple[ArrayLike, Sequence[ArrayLike]]] | np.ndarray
) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.int8]]:
    """Find every polygon covering each projected point, including boundaries.

    Pass queries of shape (m, 2) and a sequence of (exterior, holes) pairs.
    For equal-size simple polygons, a NumPy array of shape (p, n, 2)
    can supply all exteriors directly. The requirements
    for each polygon are the same as for locate_polygon. Separate polygons
    can overlap, share edges or be identical.

    Returns (offsets, ids, labels). Use offsets[i]:offsets[i+1] to select
    the matches for query i from ids and labels. Polygon IDs are ascending
    input indices within each slice. Both offsets and IDs are uint64.
    Labels are int8 codes, either INSIDE or BOUNDARY. An empty slice means
    that no polygon covers that point.
    """
    vertices, rings, partitions = _pack(polygons)
    points = np.require(_native.as_points(queries, "queries", 2), requirements=["A"])
    counts = np.empty(len(points), dtype=np.uint64)
    code, info = _native.call("geo_spatial_join_count", vertices, rings, partitions, points, counts)
    _check("geo_spatial_join_count", code, info, vertices, points)
    offsets = _native.match_offsets(counts)
    ids = np.empty(int(offsets[-1]), dtype=np.uint64)
    labels = np.empty(len(ids), dtype=np.int8)
    if len(ids):
        code, info = _native.call("geo_spatial_join_fill", vertices, rings, partitions, points, offsets, ids, labels)
        _check("geo_spatial_join_fill", code, info, vertices, points)
    return offsets, ids, labels
