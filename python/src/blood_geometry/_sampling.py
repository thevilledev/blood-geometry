"""Barycentric interpolation for projected triangles and 3D ray hits."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native

_ERR_BAD_MESH = -13


class _Interpolation:
    face: NDArray[np.int64]
    barycentric: NDArray[np.float64]

    def interpolate(
        self, triangles: ArrayLike, values: ArrayLike, *, fill_value: float = np.nan
    ) -> NDArray[np.float64]:
        """Interpolate per-vertex values using the weights from this query.

        Pass the original triangle indices and a real array of shape (vertices, ...).
        The float64 result has the query shape followed by all trailing dimensions
        of the values. Misses receive fill_value, which defaults to NaN.
        """
        data = np.asarray(values)
        if data.ndim == 0 or data.dtype.kind not in "fiub":
            raise ValueError("values must be a real array with one row per vertex")
        faces = _native.as_indices(triangles, "triangles", 3, len(data))
        rows = self.face.reshape(-1)
        width = math.prod(data.shape[1:])
        # Avoid converting an entire large attribute table for a handful of
        # samples. Keep NumPy's handling of extended precision and array fills.
        direct = data.dtype == np.float64 and data.flags.c_contiguous and data.flags.aligned
        fill = np.asarray(fill_value)
        scalar_fill = fill.ndim == 0 and fill.dtype.kind in "fiub"
        if width and scalar_fill and (direct or (len(data) <= len(rows) and data.itemsize <= 8)):
            out = np.empty(self.face.shape + data.shape[1:], dtype=np.float64)
            code, info = _native.call(
                "geo_interpolate",
                np.require(faces, requirements=["A"]),
                np.require(rows, dtype=np.int64, requirements=["C", "A"]),
                np.require(self.barycentric, dtype=np.float64, requirements=["C", "A"]),
                np.require(data, dtype=np.float64, requirements=["C", "A"]),
                np.uint64(width),
                float(fill),
                out,
            )
            if code == _native.ERR_INDEX:
                raise ValueError("the query refers to a face outside triangles")
            if code == _native.ERR_SHAPE:
                raise ValueError("each query needs three barycentric weights")
            if code != _native.OK:
                raise _native.unexpected("geo_interpolate", code)
            return out
        if np.any(rows >= len(faces)):
            raise ValueError("the query refers to a face outside triangles")
        result = np.full((len(rows),) + data.shape[1:], fill_value, dtype=np.float64)
        valid = rows >= 0
        # A miss must never index the last face, even when the mesh is empty.
        if valid.any():
            vertices = faces[rows[valid]]
            weights = self.barycentric.reshape(-1, 3)[valid]
            result[valid] = np.einsum("ij,ij...->i...", weights, data[vertices])
        return result.reshape(self.face.shape + data.shape[1:])


@dataclass(frozen=True)
class TriangleSamples(_Interpolation):
    """Face IDs and barycentric weights returned by TriMesh2D.locate."""

    #: Zero-based row of the containing triangle, or -1 outside the domain.
    face: NDArray[np.int64]
    #: Three weights in the input triangle's vertex order. All zero on a miss.
    barycentric: NDArray[np.float64]

    @property
    def valid(self) -> NDArray[np.bool_]:
        """Whether the query belongs to a triangle, including its boundary."""
        return self.face >= 0


class TriMesh2D:
    """An indexed planar triangle mesh with reusable point location.

    Pass projected vertices of shape (n, 2) and integer triangles of shape (m, 3).
    Both windings are accepted. Each face must have nonzero area, and at most
    two faces may share an edge. Coordinates use the same limits as orient2d.
    Construction copies the input and builds a packed R-tree over face bounds.
    """

    __slots__ = ("_vertices", "_triangles", "_neighbors", "_boxes", "_links")

    def __init__(self, vertices: ArrayLike, triangles: ArrayLike) -> None:
        verts = _native.as_points(vertices, "vertices", 2).copy()
        tris = _native.as_indices(triangles, "triangles", 3, len(verts)).copy()
        code, info = _native.call("geo_box_size", np.uint64(len(tris)))
        if code != _native.OK:
            raise ValueError("too many triangles")
        boxes = np.empty(int(info[0]), dtype=np.float64)
        links = np.empty(int(info[1]), dtype=np.uint64)
        neighbors = np.empty(tris.shape, dtype=np.int64)
        code, info = _native.call("geo_trimesh_build", verts, tris, neighbors, boxes, links)
        _native.raise_for_coords(code, info, [("vertices", verts)])
        if code == _ERR_BAD_MESH:
            if int(info[0]) < len(tris):
                raise ValueError(f"triangles[{int(info[0])}] has zero area")
            raise ValueError("more than two triangles share an edge")
        if code == _native.ERR_TOO_MANY:
            raise ValueError("too many vertices or triangles")
        if code != _native.OK:
            raise _native.unexpected("geo_trimesh_build", code)
        for array in (verts, tris, neighbors, boxes, links):
            array.setflags(write=False)
        self._vertices = verts
        self._triangles = tris
        self._neighbors = neighbors
        self._boxes = boxes
        self._links = links

    def __reduce__(self):
        # Rebuild the index and restore read-only arrays when unpickling.
        return type(self), (self._vertices, self._triangles)

    @property
    def vertices(self) -> NDArray[np.float64]:
        """Read-only projected coordinates in input order."""
        return self._vertices.view()

    @property
    def triangles(self) -> NDArray[np.uint32]:
        """Read-only triples of vertex indices in input order."""
        return self._triangles.view()

    @property
    def neighbors(self) -> NDArray[np.int64]:
        """Neighbor across the edge opposite each corner, or -1 on a boundary."""
        return self._neighbors.view()

    def locate(self, queries: ArrayLike) -> TriangleSamples:
        """Locate points of shape (..., 2). The lowest face ID wins ties.

        The results have the leading shape of the queries. Holes, gaps between
        disconnected components and points beyond the mesh have face -1.
        """
        points = _native.as_f64(queries, "queries")
        if points.shape[-1] != 2:
            raise ValueError(f"queries must have shape (..., 2), not {points.shape}")
        shape = points.shape[:-1]
        rows = np.require(points.reshape(-1, 2), requirements=["A"])
        out = np.empty((len(rows), 4), dtype=np.float64)
        code, info = _native.call(
            "geo_trimesh_locate", self._vertices, self._triangles, self._boxes, self._links, rows, out
        )
        _native.raise_for_coords(code, info, [("queries", points)])
        if code == _native.ERR_TOO_MANY:
            raise ValueError("too many queries")
        if code != _native.OK:
            raise _native.unexpected("geo_trimesh_locate", code)
        return TriangleSamples(
            face=out[:, 0].astype(np.int64).reshape(shape),
            barycentric=out[:, 1:].reshape(shape + (3,)).copy(),
        )

    def interpolate(
        self, queries: ArrayLike, values: ArrayLike, *, fill_value: float = np.nan
    ) -> NDArray[np.float64]:
        """Locate queries and interpolate one per-vertex array. Misses default to NaN."""
        return self.locate(queries).interpolate(self._triangles, values, fill_value=fill_value)
