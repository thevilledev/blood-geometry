"""Triangle-mesh queries backed by a bounding volume hierarchy."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._native import GeometryError
from ._sampling import _Interpolation

_STATE_VERSION = 1
_ERR_BAD_INTERVAL = -15


@dataclass(frozen=True)
class RayHits(_Interpolation):
    """The result of :meth:`BVH.ray_cast`. Each field has one entry per ray."""

    #: Distance to the first hit, in multiples of the ray's direction vector. ``inf`` on a miss.
    t: NDArray[np.float64]
    #: Index of the triangle hit, or -1 on a miss.
    face: NDArray[np.int64]
    #: Weights of the hit point on the triangle's three vertices, summing to 1. Zeros on a miss.
    barycentric: NDArray[np.float64]
    #: The hit point, ``origin + t * direction``. NaN on a miss.
    position: NDArray[np.float64]

    @property
    def hit(self) -> NDArray[np.bool_]:
        """Whether each ray hit the mesh."""
        return self.face >= 0


@dataclass(frozen=True)
class ClosestPoints:
    """The result of :meth:`BVH.closest_point`. Each field has one entry per query."""

    #: The nearest point on the mesh.
    point: NDArray[np.float64]
    #: The distance to it.
    distance: NDArray[np.float64]
    #: Index of a triangle the point is on.
    face: NDArray[np.int64]


def _frozen(array: NDArray[Any]) -> NDArray[Any]:
    array.setflags(write=False)
    return array


def _queries(value: ArrayLike, name: str) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """`value` of shape (..., 3) as a contiguous (n, 3) array, plus its leading shape."""
    array = _native.as_f64(value, name)
    if array.ndim == 0 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3), not {array.shape}")
    return array.reshape(-1, 3), array.shape[:-1]


def _raise_for_numbers(code: int, info: NDArray[np.uint64], array: NDArray[np.float64], name: str) -> None:
    """Raises `ValueError` if `code` says a number in `array` (rows of 3) is unusable."""
    if code not in (_native.ERR_NOT_FINITE, _native.ERR_RANGE):
        return
    row, col = divmod(int(info[0]), 3)
    value = float(array.reshape(-1, 3)[row, col])
    if code == _native.ERR_NOT_FINITE:
        raise ValueError(f"{name}[{row}, {col}] is {value}: coordinates must be finite")
    if name == "directions":
        raise ValueError(
            f"{name}[{row}, {col}] is {value!r}: the largest component of a direction must be "
            f"zero or have a magnitude from {_native.MIN_COORD:g} to {_native.MAX_COORD:g}"
        )
    raise ValueError(f"{name}[{row}, {col}] is {value!r}: magnitudes above {_native.MAX_COORD:g} are not supported")


def _broadcast_rows(array, lead, width=1):
    """Keep one shared vector or scalar compact, including singleton axes."""
    if array.size != width or 0 in lead:
        shape = lead if width == 1 else lead + (width,)
        if array.shape != shape:
            array = np.broadcast_to(array, shape)
    return np.require(array, requirements=["C", "A"])


def _rays(origins, directions, *bounds):
    o = _native.as_f64(origins, "origins")
    d = _native.as_f64(directions, "directions")
    for array, name in ((o, "origins"), (d, "directions")):
        if array.ndim == 0 or array.shape[-1] != 3:
            raise ValueError(f"{name} must have shape (..., 3), not {array.shape}")
    try:
        lead = np.broadcast_shapes(o.shape[:-1], d.shape[:-1], *(b.shape for b in bounds))
    except ValueError:
        raise ValueError("the ray inputs do not broadcast together") from None
    return _broadcast_rows(o, lead, 3), _broadcast_rows(d, lead, 3), lead


def _ray_bound(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    return np.asarray(array, dtype=np.float64)


class RayPlan:
    """Candidate triangles for a batch of rays on one immutable BVH.

    Create this with :meth:`BVH.prepare_rays`. Each call can change both
    inputs. Rays leaving their prepared region use ordinary traversal.
    """

    __slots__ = ("_tree", "_data", "_shape")

    def __init__(self, tree: "BVH", origins: ArrayLike, directions: ArrayLike, *,
                 origin_margin: float = 0.0, direction_margin: float = 0.0) -> None:
        o, d, self._shape = _rays(origins, directions)
        radius, spread = float(origin_margin), float(direction_margin)
        if not (np.isfinite(radius) and radius >= 0 and np.isfinite(spread) and spread >= 0):
            raise ValueError("ray margins must be finite and nonnegative")
        self._tree = tree
        self._data = np.empty(self._shape + (31,), dtype=np.float64)
        code, info = _native.call("geo_bvh_prepare_rays", *tree._mesh(), o, d, radius, spread, self._data)
        _raise_for_numbers(code, info, d if int(info[1]) else o, "directions" if int(info[1]) else "origins")
        if code != _native.OK:
            raise _native.unexpected("geo_bvh_prepare_rays", code)
        self._data.flags.writeable = False

    @property
    def nbytes(self) -> int:
        """Plan storage in bytes, excluding the shared BVH."""
        return self._data.nbytes

    def ray_cast(self, origins: ArrayLike, directions: ArrayLike) -> RayHits:
        """Recompute first hits for rays with the original broadcast shape."""
        o, d, lead = _rays(origins, directions)
        if lead != self._shape:
            raise ValueError(f"expected rays with broadcast shape {self._shape}, got {lead}")
        return self._tree._ray_hits(o, d, lead, self._data)


class BVH:
    """A bounding volume hierarchy over a triangle mesh, for fast spatial queries.

    The mesh is copied, so later changes to the arrays you pass don't affect the BVH. Queries
    take many inputs at once and run on several threads; they may also be called from several
    Python threads at once.

    A BVH is plain arrays: it can be pickled, or saved with :meth:`to_arrays` and reopened with
    :meth:`from_arrays`, including from memory-mapped files.

    Args:
        vertices: shape ``(n, 3)``.
        faces: shape ``(m, 3)``, integer indices into ``vertices``. Vertices shared between
            triangles must be shared by index for :meth:`signed_distance` to see a closed
            surface; :func:`merge_vertices` does that for triangle soup.

    Raises:
        ValueError: if a shape or index is wrong, or a coordinate is not finite.
    """

    __slots__ = ("_vertices", "_faces", "_boxes", "_links", "_order", "_normals", "_lock")

    def __init__(self, vertices: ArrayLike, faces: ArrayLike) -> None:
        verts = np.array(_native.as_points(vertices, "vertices", 3), copy=True)
        tris = np.array(_native.as_indices(faces, "faces", 3, len(verts)), copy=True)
        most = max(2 * len(tris) - 1, 0)
        boxes = np.empty((most, 6), dtype=np.float64)
        links = np.empty((most, 2), dtype=np.uint32)
        order = np.empty(len(tris), dtype=np.uint32)
        code, info = _native.call("geo_bvh_build", verts, tris, boxes, links, order)
        _raise_for_numbers(code, info, verts, "vertices")
        if code == _native.ERR_TOO_MANY:
            raise ValueError("the mesh has too many vertices or faces")
        if code != _native.OK:
            raise _native.unexpected("geo_bvh_build", code)
        nodes = int(info[0])
        self._set(verts, tris, boxes[:nodes].copy(), links[:nodes].copy(), order)

    def _set(self, verts, tris, boxes, links, order) -> None:
        self._vertices = _frozen(verts)
        self._faces = _frozen(tris)
        self._boxes = _frozen(boxes)
        self._links = _frozen(links)
        self._order = _frozen(order)
        self._normals = None
        self._lock = threading.Lock()

    @property
    def vertices(self) -> NDArray[np.float64]:
        """The mesh vertices, shape ``(n, 3)``. Read-only."""
        return self._vertices

    @property
    def faces(self) -> NDArray[np.uint32]:
        """The mesh triangles, shape ``(m, 3)``. Read-only."""
        return self._faces

    @property
    def node_count(self) -> int:
        """How many nodes the hierarchy has."""
        return len(self._links)

    @property
    def bounds(self) -> NDArray[np.float64]:
        """The mesh's bounding box, shape ``(2, 3)``: low corner, then high. NaN if empty."""
        if len(self._boxes) == 0:
            return np.full((2, 3), np.nan)
        return self._boxes[0].reshape(2, 3).copy()

    def __repr__(self) -> str:
        return f"BVH(vertices={len(self._vertices)}, faces={len(self._faces)}, nodes={self.node_count})"

    def refit(self, vertices: ArrayLike) -> "BVH":
        """Return a new BVH for moved vertices with the same mesh connectivity.

        Pass one row per original vertex, in the same order. Only vertex data
        and node bounds change. The new hierarchy shares the read-only faces,
        links and triangle order. Signed-distance normals are recomputed on
        demand. The original hierarchy remains usable.
        """
        verts = _native.as_points(vertices, "vertices", 3)
        if verts.shape != self._vertices.shape:
            raise ValueError(f"vertices must have shape {self._vertices.shape}, not {verts.shape}")
        verts = verts.copy()
        boxes = np.empty_like(self._boxes)
        code, info = _native.call("geo_bvh_refit", verts, self._faces, self._links, self._order, boxes)
        _raise_for_numbers(code, info, verts, "vertices")
        if code == _native.ERR_BAD_BVH:
            raise ValueError("invalid BVH topology")
        if code != _native.OK:
            raise _native.unexpected("geo_bvh_refit", code)
        updated = type(self).__new__(type(self))
        updated._set(verts, self._faces, boxes, self._links, self._order)
        return updated

    # -- storage ----------------------------------------------------------------------------

    def to_arrays(self) -> dict[str, NDArray[Any]]:
        """The arrays that make up this BVH, for saving with ``numpy.savez`` or similar."""
        return {
            "vertices": self._vertices,
            "faces": self._faces,
            "boxes": self._boxes,
            "links": self._links,
            "order": self._order,
        }

    @classmethod
    def from_arrays(cls, vertices, faces, boxes, links, order) -> "BVH":
        """Rebuilds a BVH from :meth:`to_arrays` output without building the hierarchy again.

        Arrays of the right dtype and layout are used without copying, so memory-mapped arrays
        stay memory-mapped; do not change them afterwards. The hierarchy is checked fully
        against the mesh first, so arrays from an untrusted file cannot give wrong answers.

        Raises:
            ValueError: if the arrays are not a BVH for this mesh.
        """
        verts = _native.as_points(vertices, "vertices", 3)
        tris = _native.as_indices(faces, "faces", 3, len(verts))
        try:
            node_boxes = np.ascontiguousarray(boxes, dtype=np.float64)
            node_links = _native.as_u32(links, "links")
            tri_order = _native.as_u32(order, "order")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"not BVH arrays: {exc}") from None
        if node_boxes.ndim != 2 or node_boxes.shape[1] != 6 or node_links.ndim != 2 or node_links.shape[1] != 2:
            raise ValueError("not BVH arrays: boxes must have shape (k, 6) and links (k, 2)")
        if tri_order.ndim != 1:
            raise ValueError("not BVH arrays: order must have shape (m,)")
        code, info = _native.call("geo_bvh_check", verts, tris, node_boxes, node_links, tri_order)
        _raise_for_numbers(code, info, verts, "vertices")
        if code == _native.ERR_BAD_BVH:
            raise ValueError("these arrays are not a BVH for this mesh")
        if code != _native.OK:
            raise _native.unexpected("geo_bvh_check", code)
        # Views, so that marking them read-only leaves the caller's arrays as they were.
        verts, tris, node_boxes, node_links, tri_order = (
            a.view() for a in (verts, tris, node_boxes, node_links, tri_order)
        )
        self = cls.__new__(cls)
        self._set(verts, tris, node_boxes, node_links, tri_order)
        return self

    def __getstate__(self) -> dict[str, Any]:
        return {"version": _STATE_VERSION, **self.to_arrays()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        if state.get("version") != _STATE_VERSION:
            raise ValueError(f"cannot load a BVH pickled as version {state.get('version')!r}")
        other = BVH.from_arrays(state["vertices"], state["faces"], state["boxes"], state["links"], state["order"])
        self._set(other._vertices, other._faces, other._boxes, other._links, other._order)

    # -- queries ----------------------------------------------------------------------------

    def _mesh(self):
        return self._vertices, self._faces, self._boxes, self._links, self._order

    def prepare_rays(self, origins: ArrayLike, directions: ArrayLike, *,
                     origin_margin: float = 0.0, direction_margin: float = 0.0) -> RayPlan:
        """Prepare repeated first-hit queries on this mesh.

        Margins are absolute per-component changes from each initial ray.
        Use the original units of the input vectors. Larger margins can
        increase the number of candidates. Zero permits a fixed input.
        """
        return RayPlan(self, origins, directions, origin_margin=origin_margin,
                       direction_margin=direction_margin)

    def ray_cast(self, origins: ArrayLike, directions: ArrayLike) -> RayHits:
        """Finds the first triangle each ray hits.

        A ray starts at its origin and runs forever along its direction. Both sides of a
        triangle can be hit. A ray exactly through an edge or a vertex shared by triangles hits
        one of them: it cannot slip between, so a ray that enters a closed mesh is always
        caught. A ray that only grazes the surface, within rounding error, may go either way.

        Args:
            origins: shape ``(..., 3)``.
            directions: shape ``(..., 3)``, broadcast against ``origins``. They need not have
                unit length; ``t`` is measured in multiples of the direction. A zero direction
                misses.

        Returns:
            A :class:`RayHits` whose fields have the broadcast leading shape.

        Raises:
            ValueError: if a shape is wrong or a number is not finite.
        """
        o, d, lead = _rays(origins, directions)
        return self._ray_hits(o, d, lead)

    def _ray_hits(self, o, d, lead, plan=None) -> RayHits:
        t = np.empty(lead, dtype=np.float64)
        face = np.empty(lead, dtype=np.int64)
        bary = np.empty(lead + (3,), dtype=np.float64)
        position = np.empty_like(bary)
        name = "geo_bvh_ray_hits" if plan is None else "geo_bvh_ray_hits_prepared"
        extra = () if plan is None else (plan,)
        code, info = _native.call(name, *self._mesh(), o, d, *extra, t, face, bary, position)
        _raise_for_numbers(code, info, d if int(info[1]) else o, "directions" if int(info[1]) else "origins")
        if code != _native.OK:
            raise _native.unexpected(name, code)
        return RayHits(t=t, face=face, barycentric=bary, position=position)

    def occluded(
        self, origins: ArrayLike, directions: ArrayLike, t_max: ArrayLike = np.inf, *, t_min: ArrayLike = 0.0
    ) -> NDArray[np.bool_]:
        """Test whether any triangle blocks each ray in the closed interval.

        The position at ``t`` is ``origin + t * direction``. For a segment from
        A to B, use ``occluded(A, B - A, t_max=1)``. Increase ``t_min`` to skip
        a starting surface. Both sides count and a zero direction misses.

        Origins and directions have shape ``(..., 3)``. The bounds broadcast
        with their leading dimensions. Each ray needs a finite, nonnegative
        lower bound and an upper bound at least as large, possibly infinity.
        """
        lo = _ray_bound(t_min, "t_min")
        hi = _ray_bound(t_max, "t_max")
        o, d, lead = _rays(origins, directions, lo, hi)
        lo = _broadcast_rows(lo, lead)
        hi = _broadcast_rows(hi, lead)
        flags = np.empty(lead, dtype=np.uint8)
        code, info = _native.call("geo_bvh_occluded_broadcast", *self._mesh(), o, d, lo, hi, flags)
        _raise_for_numbers(code, info, d if int(info[1]) else o, "directions" if int(info[1]) else "origins")
        if code == _ERR_BAD_INTERVAL:
            raise ValueError(f"ray {int(info[0])} requires finite t_min and 0 <= t_min <= t_max")
        if code != _native.OK:
            raise _native.unexpected("geo_bvh_occluded_broadcast", code)
        return flags.view(np.bool_)

    def closest_point(self, queries: ArrayLike) -> ClosestPoints:
        """Finds the point on the mesh nearest to each query.

        Args:
            queries: shape ``(..., 3)``.

        Returns:
            A :class:`ClosestPoints` whose fields have the leading shape of ``queries``.

        Raises:
            ValueError: if the shape is wrong, a number is not finite, or the mesh is empty.
        """
        q, lead = _queries(queries, "queries")
        if len(self._faces) == 0:
            raise ValueError("the mesh has no triangles, so it has no closest point")
        out = np.empty((len(q), 5), dtype=np.float64)
        code, info = _native.call("geo_bvh_closest", *self._mesh(), q, out)
        _raise_for_numbers(code, info, q, "queries")
        if code != _native.OK:
            raise _native.unexpected("geo_bvh_closest", code)
        return ClosestPoints(
            point=out[:, :3].reshape(lead + (3,)).copy(),
            distance=out[:, 3].reshape(lead).copy(),
            face=out[:, 4].astype(np.int64).reshape(lead),
        )

    def _load_normals(self):
        with self._lock:
            if self._normals is None:
                edge_n = np.empty((len(self._faces), 9), dtype=np.float64)
                vert_n = np.empty((len(self._vertices), 3), dtype=np.float64)
                code, info = _native.call("geo_mesh_normals", self._vertices, self._faces, edge_n, vert_n)
                if code != _native.OK:
                    raise _native.unexpected("geo_mesh_normals", code)
                self._normals = (_frozen(edge_n), _frozen(vert_n), bool(info[0]), int(info[1]))
            return self._normals

    @property
    def is_closed(self) -> bool:
        """Whether the mesh is a closed surface with consistent winding.

        That is: every edge is shared by exactly two triangles, which run along it in opposite
        directions. :meth:`signed_distance` needs this.
        """
        return self._load_normals()[2]

    def signed_distance(self, queries: ArrayLike) -> NDArray[np.float64]:
        """The distance from each query to the mesh, negative inside it.

        The sign comes from the angle-weighted pseudonormal at the nearest point, which is
        reliable at edges and vertices as well as on faces. It does not depend on whether the
        triangles are wound clockwise or counter-clockwise, as long as they are consistent.

        Args:
            queries: shape ``(..., 3)``.

        Returns:
            ``float64`` with the leading shape of ``queries``.

        Raises:
            ValueError: if the shape is wrong or a number is not finite.
            GeometryError: if the mesh is not closed (see :attr:`is_closed`), so it has no
                inside.
        """
        q, lead = _queries(queries, "queries")
        edge_n, vert_n, closed, inward = self._load_normals()
        if not closed:
            raise GeometryError(
                "signed distance needs a closed mesh with consistent winding: every edge must be "
                "shared by exactly two triangles. If vertices are repeated per triangle, call "
                "merge_vertices first"
            )
        out = np.empty((len(q), 5), dtype=np.float64)
        code, info = _native.call("geo_bvh_signed_distance", *self._mesh(), edge_n, vert_n, inward, q, out)
        _raise_for_numbers(code, info, q, "queries")
        if code != _native.OK:
            raise _native.unexpected("geo_bvh_signed_distance", code)
        return out[:, 3].reshape(lead).copy()


def merge_vertices(vertices: ArrayLike, faces: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.uint32]]:
    """Merges vertices with identical coordinates and reindexes the faces.

    Formats such as STL store three separate vertices per triangle. Merging them lets
    :class:`BVH` see which triangles share edges.

    Args:
        vertices: shape ``(n, 3)``.
        faces: shape ``(m, 3)``.

    Returns:
        ``(vertices, faces)`` with each distinct position once. Faces keep their order.
    """
    verts = _native.as_points(vertices, "vertices", 3)
    tris = _native.as_indices(faces, "faces", 3, len(verts))
    # Treat -0.0 and 0.0 as the same position.
    unique, inverse = np.unique(verts + 0.0, axis=0, return_inverse=True)
    return np.ascontiguousarray(unique), inverse.reshape(-1)[tris].astype(np.uint32)
