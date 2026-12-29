"""Batch rectangle intersection and nearest-box queries on a packed R-tree."""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native


def _rectangles(value: ArrayLike, name: str) -> NDArray[np.float64]:
    return np.require(_native.as_points(value, name, 4), requirements=["A"])


def _check(export, code, info, name, rectangles):
    if code == _native.OK:
        return
    _native.raise_for_coords(code, info, [(name, rectangles)])
    if code == _native.ERR_BOUNDS:
        raise ValueError(f"{name}[{int(info[0])}] must have xmin <= xmax and ymin <= ymax")
    if code == _native.ERR_TOO_MANY:
        raise ValueError(f"too many rectangles in {name}")
    if code == _native.ERR_BAD_BOX:
        raise ValueError("invalid BoxIndex arrays")
    raise _native.unexpected(export, code)


class BoxIndex:
    """A packed R-tree over closed, axis-aligned rectangles in projected x, y coordinates.

    Pass an array of shape ``(n, 4)`` with rows ``(xmin, ymin, xmax, ymax)``. Edges and
    corners count as intersections. Points and line segments with zero width or height
    are valid. Each rectangle keeps its original row ID, including duplicate rectangles.

    The index owns its packed data, so changes to the input do not affect it.
    Coordinates must be zero or have magnitude from ``MIN_COORD`` to ``MAX_COORD``.
    Invalid shapes, coordinates and inverted bounds raise ``ValueError``.
    """

    __slots__ = ("_size", "_boxes", "_links")

    def __init__(self, items: ArrayLike) -> None:
        rows = _rectangles(items, "items")
        size = np.uint64(len(rows))
        code, info = _native.call("geo_box_size", size)
        _check("geo_box_size", code, info, "items", rows)
        boxes = np.empty((int(info[0]) // 4, 4), dtype=np.float64)
        links = np.empty(int(info[1]), dtype=np.uint64)
        code, info = _native.call("geo_box_build", rows, boxes, links)
        _check("geo_box_build", code, info, "items", rows)
        self._set(size, boxes, links)

    def _set(self, size, boxes, links):
        boxes.setflags(write=False)
        links.setflags(write=False)
        self._size = size
        self._boxes = boxes
        self._links = links

    def __len__(self) -> int:
        return int(self._size)

    def to_arrays(self) -> dict[str, NDArray[Any]]:
        """Read-only arrays suitable for ``np.savez(path, **index.to_arrays())``."""
        size = np.asarray(self._size)
        size.setflags(write=False)
        return {"size": size, "boxes": self._boxes.view(), "links": self._links.view()}

    @classmethod
    def from_arrays(cls, size, boxes, links) -> "BoxIndex":
        """Validate and reopen the packed arrays from :meth:`to_arrays`.

        Writable arrays are copied. Contiguous read-only arrays with matching dtypes,
        including memory maps, may be reused and must remain unchanged.

        Raises:
            ValueError: for malformed arrays, invalid IDs, inconsistent offsets or bounds.
        """
        nodes = _rectangles(boxes, "boxes")
        n = np.asarray(size)
        if n.ndim != 0 or n.dtype.kind not in "iu" or not 0 <= int(n) <= len(nodes):
            raise ValueError("invalid BoxIndex size")
        count = np.uint64(n)
        data = np.asarray(links)
        if data.ndim != 1 or data.dtype.kind not in "iu" or (data.dtype.kind == "i" and np.any(data < 0)):
            raise ValueError("BoxIndex links must be a vector of nonnegative integers")
        data = np.require(data, dtype=np.uint64, requirements=["C", "A"])
        if nodes.flags.writeable:
            nodes = nodes.copy()
        if data.flags.writeable:
            data = data.copy()
        code, info = _native.call("geo_box_check", count, nodes, data)
        if code == _native.ERR_SHAPE:
            raise ValueError("invalid BoxIndex array lengths")
        _check("geo_box_check", code, info, "boxes", nodes)
        self = cls.__new__(cls)
        self._set(count, nodes, data)
        return self

    def __reduce__(self):
        return type(self).from_arrays, (self._size, self._boxes, self._links)

    def _count(self, rows: NDArray[np.float64]) -> NDArray[np.uint64]:
        counts = np.empty(len(rows), dtype=np.uint64)
        code, info = _native.call("geo_box_count", self._size, self._boxes, self._links, rows, counts)
        _check("geo_box_count", code, info, "queries", rows)
        return counts

    def count(self, queries: ArrayLike) -> NDArray[np.uint64]:
        """Number of intersecting rectangles for each row in ``queries`` of shape ``(m, 4)``.

        Returns a ``uint64`` array of shape ``(m,)`` without allocating any ID arrays.
        """
        return self._count(_rectangles(queries, "queries"))

    def query(self, queries: ArrayLike) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
        """Return the intersecting row IDs for each query rectangle of shape ``(m, 4)``.

        Both ``offsets`` and ``ids`` are one-dimensional ``uint64`` arrays. For query ``i``,
        use ``ids[offsets[i]:offsets[i + 1]]``. These IDs are in ascending order. An empty
        batch returns offsets ``[0]`` and no IDs.
        """
        rows = _rectangles(queries, "queries")
        offsets = _native.match_offsets(self._count(rows))
        ids = np.empty(int(offsets[-1]), dtype=np.uint64)
        if len(ids):
            code, info = _native.call("geo_box_fill", self._size, self._boxes, self._links, rows, offsets, ids)
            _check("geo_box_fill", code, info, "queries", rows)
        return offsets, ids

    def nearest(
        self, points: ArrayLike, k: int = 1
    ) -> tuple[NDArray[np.uint64], NDArray[np.float64]]:
        """Return the nearest rectangles for each point of shape ``(m, 2)``.

        Both ``ids`` and ``distances`` have shape ``(m, min(k, n))``. Distances
        are Euclidean gaps to the closed rectangles, zero on or inside one.
        Ties favor lower input row IDs. An empty index or k=0 gives zero
        columns. A single neighbor still has a column dimension.
        """
        rows = np.require(_native.as_points(points, "points", 2), requirements=["A"])
        try:
            if isinstance(k, (bool, np.bool_)):
                raise TypeError
            count = operator.index(k)
        except TypeError:
            raise ValueError("k must be a nonnegative integer") from None
        if not 0 <= count < 2**64:
            raise ValueError("k must be an integer from 0 to 2**64 - 1")
        shape = len(rows), min(count, len(self))
        ids = np.empty(shape, dtype=np.uint64)
        distances = np.empty(shape, dtype=np.float64)
        code, info = _native.call(
            "geo_box_nearest", self._size, self._boxes, self._links, rows, np.uint64(count), ids, distances
        )
        _check("geo_box_nearest", code, info, "points", rows)
        np.sqrt(distances, out=distances)
        return ids, distances
