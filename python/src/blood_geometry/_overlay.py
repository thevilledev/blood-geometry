"""Planar area operations and reusable polygon joins."""
from __future__ import annotations

from typing import Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._polygons import _pack

_Polygons = Union[Sequence[Tuple[ArrayLike, Sequence[ArrayLike]]], np.ndarray]


def _check(name, code, info):
    if code == _native.ERR_BAD_POLYGON:
        raise _native.GeometryError("invalid polygon or unrepresentable overlay topology")
    if code in (_native.ERR_RANGE, _native.ERR_NOT_FINITE, _native.ERR_TOO_MANY):
        raise ValueError(f"{name} invalid coordinate or size at {info[0]}")
    if code != _native.OK:
        raise _native.unexpected(name, code)


def _overlay(first, second, operation):
    name = "geo_polygon_overlay"
    args = (*_pack(first), *_pack(second), operation)
    code, info = _native.call(name, *args, np.empty(0), np.empty(0, np.uint64), np.empty(0, np.uint64))
    if code != _native.ERR_OUTPUT:
        _check(name, code, info)
    xy = np.empty((int(info[0]) // 2, 2))
    rings = np.empty(int(info[1]), np.uint64)
    polygons = np.empty(int(info[2]), np.uint64)
    _check(name, *_native.call(name, *args, xy, rings, polygons))
    result = []
    for start, stop in zip(polygons[:-1], polygons[1:]):
        parts = [xy[rings[i]:rings[i+1]] for i in range(int(start), int(stop))]
        result.append((parts[0], parts[1:]))
    return result


def polygon_union(first: _Polygons, second: _Polygons = ()) -> list:
    """Union projected (shell, holes) pairs, dissolving overlaps within either input."""
    return _overlay(first, second, 0)


def polygon_intersection(first: _Polygons, second: _Polygons) -> list:
    """Return shared area as (shell, holes) pairs. Edge-only and point-only contacts are empty."""
    return _overlay(first, second, 1)


def polygon_difference(first: _Polygons, second: _Polygons) -> list:
    """Subtract the area of the second polygon collection from the first."""
    return _overlay(first, second, 2)


class PolygonIndex:
    """Build a snapshot for repeated spatial_join queries.

    Supply (exterior, holes) pairs or a NumPy stack of equal-length
    exteriors with shape (polygon_count, vertex_count, 2).
    """

    def __init__(self, polygons: _Polygons):
        xy, rings, parts = _pack(polygons)
        self._size = len(parts)-1
        code, info = _native.call("geo_box_size", np.uint64(self._size))
        _check("geo_box_size", code, info)
        boxes = np.empty(int(info[0]))
        links = np.empty(int(info[1]), np.uint64)
        self._buffers = (xy, rings, parts, boxes, links)
        name = "geo_polygon_index_build"
        _check(name, *_native.call(name, *self._buffers))
        for array in self._buffers:
            array.flags.writeable = False

    def __len__(self) -> int:
        return self._size

    def query(self, queries: ArrayLike) -> tuple[NDArray, NDArray, NDArray]:
        """Return uint64 offsets, ascending polygon IDs and boundary/interior codes."""
        points = np.require(_native.as_points(queries, "queries", 2), requirements=["A"])
        offsets = np.empty(len(points)+1, np.uint64)
        name = "geo_polygon_index_query"
        # One match per point covers disjoint regions in a single traversal.
        capacity = len(points)
        for _ in range(2):
            ids = np.empty(capacity, np.uint64)
            labels = np.empty(capacity, np.int8)
            code, info = _native.call(name, *self._buffers, points, offsets, ids, labels)
            if code != _native.ERR_OUTPUT:
                _check(name, code, info)
                size = int(info[0])
                return offsets, ids[:size], labels[:size]
            capacity = int(info[0])
        raise _native.unexpected(name, code)
