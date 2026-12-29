"""Exact nearest and radius searches and density clustering on point clouds."""

from __future__ import annotations

import math
import operator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native

_ERR_BAD_KDTREE = -12


def _rows(value: ArrayLike, name: str) -> NDArray[np.float64]:
    rows = np.require(_native.as_f64(value, name), requirements=["A"])
    if rows.ndim != 2 or rows.shape[1] == 0:
        raise ValueError(f"{name} must have shape (n, d) with d > 0, not {rows.shape}")
    return rows


def _integer(value: int, name: str, minimum: int) -> np.uint64:
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        number = operator.index(value)
        if minimum <= number < 2**64:
            return np.uint64(number)
    except TypeError:
        pass
    raise ValueError(f"{name} must be an integer from {minimum} to 2**64 - 1")


def _radius(value: float) -> float:
    array = np.asarray(value)
    if array.ndim == 0 and array.dtype.kind in "fiu":
        radius = float(array)
        if math.isfinite(radius) and radius >= 0:
            return radius
    raise ValueError("radius must be a nonnegative finite number")


def _call(export, *args, name="queries", rows=None):
    code, info = _native.call(export, *args)
    if code == _native.OK:
        return
    if rows is not None:
        _native.raise_for_coords(code, info, [(name, rows)])
    if code == _ERR_BAD_KDTREE:
        raise ValueError("invalid KDTree arrays")
    if code == _native.ERR_TOO_MANY:
        raise OverflowError("too many KDTree elements")
    raise _native.unexpected(export, code)


class KDTree:
    """An exact index over a point cloud of shape ``(n, d)``, with ``d > 0``.

    Coordinates must be zero or have magnitude from ``MIN_COORD`` to ``MAX_COORD``.
    The index owns a copy of the input. Duplicate positions retain separate row IDs.
    Queries are batches of shape ``(m, d)``. Neighbor IDs are zero-based ``uint64``
    indices into the original input. Results are ordered by Euclidean distance
    and then by ID. Radii are ordinary distances and include the boundary.
    """

    __slots__ = ("_dim", "_points", "_links")

    def __init__(self, points: ArrayLike) -> None:
        rows = _rows(points, "points")
        data = np.empty_like(rows)
        links = np.empty(2 * len(rows), dtype=np.uint64)
        _call("geo_kdtree_build", np.uint64(rows.shape[1]), rows, data, links, name="points", rows=rows)
        self._set(data, links)

    def _set(self, points, links):
        points.setflags(write=False)
        links.setflags(write=False)
        self._dim = np.uint64(points.shape[1])
        self._points = points
        self._links = links

    def __len__(self) -> int:
        return len(self._points)

    def to_arrays(self) -> dict[str, NDArray[Any]]:
        """Read-only arrays suitable for ``np.savez(path, **tree.to_arrays())``."""
        return {"points": self._points.view(), "links": self._links.view()}

    @classmethod
    def from_arrays(cls, points: ArrayLike, links: ArrayLike) -> "KDTree":
        """Validate and reopen a saved tree.

        Writable arrays are copied. Compatible read-only arrays, including memory
        maps, may be reused and must remain unchanged.
        """
        rows = _rows(points, "points")
        data = np.asarray(links)
        if data.ndim != 1 or data.dtype.kind not in "iu" or (data.dtype.kind == "i" and np.any(data < 0)):
            raise ValueError("KDTree links must be a vector of nonnegative integers")
        data = np.require(data, dtype=np.uint64, requirements=["C", "A"])
        if rows.flags.writeable:
            rows = rows.copy()
        if data.flags.writeable:
            data = data.copy()
        _call("geo_kdtree_check", np.uint64(rows.shape[1]), rows, data, name="points", rows=rows)
        self = cls.__new__(cls)
        self._set(rows, data)
        return self

    def __reduce__(self):
        return type(self).from_arrays, (self._points, self._links)

    def _queries(self, queries):
        return np.require(_native.as_points(queries, "queries", int(self._dim)), requirements=["A"])

    def nearest(
        self, queries: ArrayLike, k: int = 1
    ) -> tuple[NDArray[np.uint64], NDArray[np.float64]]:
        """Return ``(ids, distances)`` of shape ``(m, min(k, n))``.

        A zero k or an empty index gives zero columns. A single nearest
        neighbor still has a column dimension.
        """
        rows = self._queries(queries)
        count = _integer(k, "k", 0)
        shape = len(rows), min(int(count), len(self))
        ids = np.empty(shape, dtype=np.uint64)
        distances = np.empty(shape, dtype=np.float64)
        _call("geo_kdtree_nearest", self._dim, self._points, self._links, rows, count, ids, distances, rows=rows)
        np.sqrt(distances, out=distances)
        return ids, distances

    def _count(self, rows, radius):
        counts = np.empty(len(rows), dtype=np.uint64)
        _call("geo_kdtree_count", self._dim, self._points, self._links, rows, radius, counts, rows=rows)
        return counts

    def count(self, queries: ArrayLike, radius: float) -> NDArray[np.uint64]:
        """Count neighbors within the inclusive radius for each query."""
        return self._count(self._queries(queries), _radius(radius))

    def within(
        self, queries: ArrayLike, radius: float
    ) -> tuple[NDArray[np.uint64], NDArray[np.uint64], NDArray[np.float64]]:
        """Return ``(offsets, ids, distances)`` for an inclusive radius search.

        Query ``i`` occupies ``offsets[i]:offsets[i + 1]`` in both result vectors.
        An empty batch yields offsets ``[0]`` and no neighbors.
        """
        rows = self._queries(queries)
        radius = _radius(radius)
        offsets = _native.match_offsets(self._count(rows, radius))
        ids = np.empty(int(offsets[-1]), dtype=np.uint64)
        distances = np.empty(len(ids), dtype=np.float64)
        if len(ids):
            _call("geo_kdtree_within", self._dim, self._points, self._links, rows,
                  radius, offsets, ids, distances, rows=rows)
            np.sqrt(distances, out=distances)
        return offsets, ids, distances

    def dbscan(self, radius: float, min_points: int = 5) -> NDArray[np.int64]:
        """Return one signed cluster label per input row, using -1 for noise.

        Each seed counts toward ``min_points``. Cluster IDs start at zero in
        seed order. The first cluster to reach a shared border point keeps it.
        """
        radius = _radius(radius)
        minimum = _integer(min_points, "min_points", 1)
        labels = np.empty(len(self), dtype=np.int64)
        _call("geo_kdtree_dbscan", self._dim, self._points, self._links, radius, minimum, labels)
        return labels
