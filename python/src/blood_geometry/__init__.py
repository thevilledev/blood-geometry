"""Robust computational geometry for NumPy, written in Blood.

Functions accept NumPy arrays. Predicates decide signs exactly, so results are
correct on degenerate input: collinear points, points on one circle, duplicates and grids.

>>> import numpy as np, blood_geometry as bg
>>> pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
>>> bg.convex_hull(pts).tolist()
[0, 1, 3, 2]
>>> len(bg.delaunay(pts))
2
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._contours import contour_segments
from ._voronoi import voronoi_cells
from . import _native
from ._maps import (
    clip_lines,
    ecef_to_enu,
    geodetic_to_ecef,
    lonlat_to_mercator,
    mercator_to_lonlat,
    split_antimeridian,
    tile_bounds,
)
from ._native import MAX_COORD, MIN_COORD, BloodTrapError, GeometryError
from ._kdtree import KDTree
from ._boxes import BoxIndex
from ._polygons import locate_polygon, spatial_join
from ._mesh import BVH, ClosestPoints, RayHits, RayPlan, merge_vertices
from ._sampling import TriMesh2D, TriangleSamples

from ._topology import MeshTopology, mesh_topology, vertex_normals

__version__ = "0.2.0"

from ._planes import PlaneFit, fit_plane, point_normals

from ._transforms import (
    transform_points2d,
    transform_vectors2d,
    compose2d,
    inverse2d,
    transform_points3d,
    transform_vectors3d,
    compose3d,
    inverse3d,
    quaternion_matrix,
    slerp,
)

from ._primitives import (
    ray_sphere,
    ray_ellipsoid,
    ray_plane,
    ray_box,
    ray_capsule,
    closest_segment3d,
    segment_distance3d,
    box_distance3d,
    segment_intersection,
)

from ._ellipsoid import (
    geodetic_to_cartesian,
    ecef_to_geodetic,
    geodesic_inverse,
    geodesic_destination,
    enu_to_ecef,
    ned_to_ecef,
    ecef_to_ned,
    cartesian_to_enu,
    WGS84,
)

from ._numerics import (
    lerp,
    hermite,
    cubic_spline,
    polynomial_root,
)

from ._tracks import (
    resample_track,
    track_derivatives,
    closest_approach,
    encounter_intervals,
)

from ._orbits import (
    elements_to_state,
    state_to_elements,
    propagate_two_body,
    orbital_apsides,
    rtn_matrix,
    inertial_to_fixed,
    fixed_to_inertial,
)

from ._visibility import (
    line_of_sight,
    look_angles,
    ground_intercept,
    footprint_boundary,
    sensor_footprint,
    visibility_windows,
)

from ._overlay import (
    polygon_union,
    polygon_intersection,
    polygon_difference,
    PolygonIndex,
)

__all__ = [
    "polygon_union",
    "polygon_intersection",
    "polygon_difference",
    "PolygonIndex",
    "line_of_sight",
    "look_angles",
    "ground_intercept",
    "footprint_boundary",
    "sensor_footprint",
    "visibility_windows",
    "elements_to_state",
    "state_to_elements",
    "propagate_two_body",
    "orbital_apsides",
    "rtn_matrix",
    "inertial_to_fixed",
    "fixed_to_inertial",
    "resample_track",
    "track_derivatives",
    "closest_approach",
    "encounter_intervals",
    "lerp",
    "hermite",
    "cubic_spline",
    "polynomial_root",
    "geodetic_to_cartesian",
    "ecef_to_geodetic",
    "geodesic_inverse",
    "geodesic_destination",
    "enu_to_ecef",
    "ned_to_ecef",
    "ecef_to_ned",
    "cartesian_to_enu",
    "WGS84",
    "ray_sphere",
    "ray_ellipsoid",
    "ray_plane",
    "ray_box",
    "ray_capsule",
    "closest_segment3d",
    "segment_distance3d",
    "box_distance3d",
    "segment_intersection",
    "transform_points2d",
    "transform_vectors2d",
    "compose2d",
    "inverse2d",
    "transform_points3d",
    "transform_vectors3d",
    "compose3d",
    "inverse3d",
    "quaternion_matrix",
    "slerp",
    "BOUNDARY",
    "BVH",
    "BloodTrapError",
    "BoxIndex",
    "ClosestPoints",
    "GeometryError",
    "INSIDE",
    "KDTree",
    "MAX_COORD",
    "MIN_COORD",
    "MeshTopology",
    "OUTSIDE",
    "PlaneFit",
    "fit_plane",
    "point_normals",
    "RayHits",
    "RayPlan",
    "TriMesh2D",
    "TriangleSamples",
    "constrained_delaunay",
    "clip_lines",
    "convex_hull",
    "contour_segments",
    "voronoi_cells",
    "delaunay",
    "ecef_to_enu",
    "geodetic_to_ecef",
    "incircle",
    "locate_polygon",
    "locate_ring",
    "lonlat_to_mercator",
    "mercator_to_lonlat",
    "merge_vertices",
    "mesh_topology",
    "vertex_normals",
    "orient2d",
    "split_antimeridian",
    "tile_bounds",
    "signed_area",
    "simplify_indices",
    "triangulate_polygon",
    "spatial_join",
]

Duplicates = Literal["merge", "raise"]
Region = Literal["all", "interior"]

# Location codes shared with geo_locate_ring.
OUTSIDE = 0
BOUNDARY = 1
INSIDE = 2


def _predicate(export: str, arrays: Sequence[ArrayLike], names: Sequence[str]):
    """Broadcasts arrays of shape (..., 2) together, runs one export over the rows."""
    inputs = [_native.as_f64(a, name) for a, name in zip(arrays, names)]
    for array, name in zip(inputs, names):
        if array.ndim == 0 or array.shape[-1] != 2:
            raise ValueError(f"{name} must have shape (..., 2), not {array.shape}")
    try:
        full = np.broadcast_shapes(*(a.shape for a in inputs))
    except ValueError:
        shapes = ", ".join(f"{n} {a.shape}" for n, a in zip(names, inputs))
        raise ValueError(f"shapes do not broadcast together: {shapes}") from None
    flat = [np.ascontiguousarray(np.broadcast_to(a, full)).reshape(-1, 2) for a in inputs]
    out = np.empty(len(flat[0]), dtype=np.int8)
    code, info = _native.call(export, *flat, out)
    if code in (_native.ERR_NOT_FINITE, _native.ERR_RANGE):
        # Report the position in the caller's own array, not in the broadcast copy.
        for name, array in zip(names, inputs):
            positions = np.broadcast_to(np.arange(array.size).reshape(array.shape), full)
            error = _native.coord_error(code, name, array, int(positions.reshape(-1)[int(info[0])]))
            if error is not None:
                raise error
    if code != _native.OK:
        raise _native.unexpected(export, code)
    if len(full) == 1:
        return int(out[0])
    return out.reshape(full[:-1])


def orient2d(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> NDArray[np.int8] | int:
    """The orientation of point triples: 1 counter-clockwise, -1 clockwise, 0 collinear.

    Each argument has shape ``(..., 2)`` and they broadcast together, so a single point can be
    tested against many. The result has the broadcast shape without the last axis, as ``int8``;
    three single points give a plain ``int``.

    The sign is exact for all finite coordinates that are zero or have a magnitude from
    ``MIN_COORD`` to ``MAX_COORD``. Large inputs are processed on several threads.

    Raises:
        ValueError: if a shape is wrong or a coordinate is not finite or out of range.
    """
    # Dense arrays need neither broadcasting nor a packing pass.
    if (type(a) is np.ndarray and type(b) is np.ndarray and type(c) is np.ndarray
            and a.ndim == 2 and a.shape[1] == 2 and a.shape == b.shape == c.shape and a.size
            and a.dtype is _native._F64 and b.dtype is _native._F64 and c.dtype is _native._F64
            and a.flags.carray and b.flags.carray and c.flags.carray
            and isinstance(_native.lib, _native.ctypes.CDLL)):
        return _native.orient_rows(a, b, c)
    return _predicate("geo_orient2d", (a, b, c), ("a", "b", "c"))


def incircle(a: ArrayLike, b: ArrayLike, c: ArrayLike, d: ArrayLike) -> NDArray[np.int8] | int:
    """Where ``d`` lies relative to the circle through ``a``, ``b``, ``c``.

    Returns 1 if ``d`` is inside, -1 if outside and 0 if on the circle, given that ``a``, ``b``,
    ``c`` turn counter-clockwise. If they turn clockwise the sign is flipped; if they are
    collinear the result is the side of their line that ``d`` is on, with an arbitrary but
    consistent sign.

    Shapes, broadcasting, exactness and errors are as for :func:`orient2d`.
    """
    return _predicate("geo_incircle", (a, b, c, d), ("a", "b", "c", "d"))


def convex_hull(points: ArrayLike) -> NDArray[np.uint32]:
    """The convex hull of 2D points, as indices into ``points``.

    The corners are in counter-clockwise order, starting from the leftmost point (the lowest one
    if several are leftmost). Only true corners are returned: points inside the hull, on one of
    its edges, or equal to a lower-indexed point are left out.

    Degenerate input never fails: no points give an empty result, points that are all equal give
    one index, and points all on one line give the two end points.

    Args:
        points: shape ``(n, 2)``.

    Returns:
        Shape ``(h,)``, ``uint32``.

    Raises:
        ValueError: if the shape is wrong or a coordinate is not finite or out of range.
    """
    pts = _native.as_points(points, "points", 2)
    out = np.empty(len(pts), dtype=np.uint32)
    code, info = _native.call("geo_convex_hull", pts, out)
    _native.raise_for_coords(code, info, [("points", pts)])
    if code == _native.ERR_TOO_MANY:
        raise ValueError(f"too many points: {len(pts)}")
    if code != _native.OK:
        raise _native.unexpected("geo_convex_hull", code)
    return out[: int(info[0])].copy()


def _check_duplicates(duplicates: str, count: int) -> None:
    if duplicates not in ("merge", "raise"):
        raise ValueError(f"duplicates must be 'merge' or 'raise', not {duplicates!r}")
    if duplicates == "raise" and count:
        noun = "point coincides" if count == 1 else "points coincide"
        raise GeometryError(f"{count} {noun} with an earlier point")


def delaunay(points: ArrayLike, *, duplicates: Duplicates = "merge") -> NDArray[np.uint32]:
    """The Delaunay triangulation of 2D points.

    No point lies strictly inside the circumcircle of any triangle, and the triangles exactly
    cover the convex hull. Where four or more points share a circle the triangulation is not
    unique; the choice made is deterministic for a given input.

    Args:
        points: shape ``(n, 2)``.
        duplicates: what to do with points equal to a lower-indexed point. ``"merge"`` (the
            default) leaves them out, so they appear in no triangle. ``"raise"`` raises
            :class:`GeometryError`.

    Returns:
        Shape ``(m, 3)``, ``uint32``: indices into ``points``, counter-clockwise. ``m`` is 0 if
        there are fewer than three distinct points or they all lie on one line.

    Raises:
        ValueError: if the shape is wrong or a coordinate is not finite or out of range.
        GeometryError: if ``duplicates="raise"`` and points coincide.
    """
    if duplicates not in ("merge", "raise"):
        raise ValueError(f"duplicates must be 'merge' or 'raise', not {duplicates!r}")
    pts = _native.as_points(points, "points", 2)
    tris = np.empty(6 * len(pts), dtype=np.uint32)
    code, info = _native.call("geo_delaunay2d", pts, tris)
    _native.raise_for_coords(code, info, [("points", pts)])
    if code == _native.ERR_TOO_MANY:
        raise ValueError(f"too many points: {len(pts)}")
    if code != _native.OK:
        raise _native.unexpected("geo_delaunay2d", code)
    _check_duplicates(duplicates, int(info[1]))
    return tris[: 3 * int(info[0])].reshape(-1, 3).copy()


def constrained_delaunay(
    points: ArrayLike,
    segments: ArrayLike,
    *,
    region: Region = "all",
    duplicates: Duplicates = "merge",
) -> NDArray[np.uint32]:
    """A Delaunay triangulation that contains every given segment as edges.

    The result is as close to Delaunay as the segments allow: every edge that is not part of a
    segment still passes the empty-circle test against its two triangles.

    No points are added. Segments may share end points, overlap along a line, or pass through
    other points (they are split there). Two segments that cross where there is no point cannot
    both be edges, so that raises :class:`GeometryError`: add the crossing point to ``points``.

    Args:
        points: shape ``(n, 2)``.
        segments: shape ``(k, 2)``, integer indices into ``points``.
        region: ``"all"`` returns every triangle of the convex hull. ``"interior"`` returns only
            triangles enclosed by segments, using the even-odd rule: a closed loop encloses its
            inside, and a loop within a loop is a hole.
        duplicates: as for :func:`delaunay`. With ``"merge"``, a segment end that is a duplicate
            point is treated as the point it equals.

    Returns:
        Shape ``(m, 3)``, ``uint32``, counter-clockwise.

    Raises:
        ValueError: if a shape or index is wrong, or a coordinate is not finite or out of range.
        GeometryError: if segments cross, or ``duplicates="raise"`` and points coincide.
    """
    if region not in ("all", "interior"):
        raise ValueError(f"region must be 'all' or 'interior', not {region!r}")
    if duplicates not in ("merge", "raise"):
        raise ValueError(f"duplicates must be 'merge' or 'raise', not {duplicates!r}")
    pts = _native.as_points(points, "points", 2)
    segs = _native.as_indices(segments, "segments", 2, len(pts))
    tris = np.empty(6 * len(pts), dtype=np.uint32)
    code, info = _native.call("geo_cdt2d", pts, segs, 1 if region == "interior" else 0, tris)
    _native.raise_for_coords(code, info, [("points", pts)])
    if code == _native.ERR_TOO_MANY:
        raise ValueError(f"too many points: {len(pts)}")
    if code == _native.ERR_CROSSING:
        k, u, v = int(info[0]), int(info[1]), int(info[2])
        a, b = int(segs[k, 0]), int(segs[k, 1])
        raise GeometryError(
            f"segment {k} (points {a} and {b}) crosses an earlier segment, along its edge "
            f"between points {u} and {v}; add the crossing point to the input to allow this"
        )
    if code != _native.OK:
        raise _native.unexpected("geo_cdt2d", code)
    _check_duplicates(duplicates, int(info[1]))
    return tris[: 3 * int(info[0])].reshape(-1, 3).copy()


def signed_area(ring: ArrayLike) -> float:
    """Signed area of one planar ring, in squared coordinate units.

    Pass projected x, y coordinates of shape ``(n, 2)``. The closing vertex may be repeated or
    omitted. Counter-clockwise rings give positive area, clockwise rings give negative area,
    and fewer than three vertices give zero.

    Raises:
        ValueError: if the shape is wrong or a coordinate is not finite or out of range.
    """
    vertices = _native.as_points(ring, "ring", 2)
    out = np.empty(1, dtype=np.float64)
    code, info = _native.call("geo_signed_area", vertices, out)
    _native.raise_for_coords(code, info, [("ring", vertices)])
    if code == _native.ERR_TOO_MANY:
        raise ValueError(f"too many ring vertices: {len(vertices)}")
    if code != _native.OK:
        raise _native.unexpected("geo_signed_area", code)
    return float(out[0])


def locate_ring(ring: ArrayLike, queries: ArrayLike) -> NDArray[np.int8]:
    """Classifies projected x, y points against one ring using the even-odd rule.

    Points on an edge or vertex are on the boundary, even for a degenerate ring. All points
    are outside an empty ring. Reversing the ring leaves the results unchanged.

    Args:
        ring: shape ``(n, 2)``. The closing vertex may be repeated or omitted.
        queries: shape ``(m, 2)``, in the same coordinate system as the ring.

    Returns:
        Shape ``(m,)``, ``int8``, with one of ``OUTSIDE`` (0), ``BOUNDARY`` (1) or ``INSIDE`` (2)
        per query.

    Raises:
        ValueError: if a shape is wrong or a coordinate is not finite or out of range.
    """
    vertices = _native.as_points(ring, "ring", 2)
    points = _native.as_points(queries, "queries", 2)
    out = np.empty(len(points), dtype=np.int8)
    code, info = _native.call("geo_locate_ring", vertices, points, out)
    _native.raise_for_coords(code, info, [("ring", vertices), ("queries", points)])
    if code == _native.ERR_TOO_MANY:
        raise ValueError("too many ring vertices or queries")
    if code != _native.OK:
        raise _native.unexpected("geo_locate_ring", code)
    return out


def simplify_indices(points: ArrayLike, tolerance: float) -> NDArray[np.uint64]:
    """Simplifies a planar line with Douglas–Peucker and returns the retained row indices.

    Both endpoints are kept even when their coordinates coincide. Use the same indices for
    each per-point attribute, e.g. ``points[kept]`` and ``times[kept]``. Simplification can create
    self-intersections. Use a topology-preserving algorithm to simplify polygons.

    Args:
        points: shape ``(n, 2)``, in traversal order.
        tolerance: finite nonnegative distance in the same units as the points.

    Returns:
        A one-dimensional ``uint64`` array of increasing indices into ``points``.

    Raises:
        ValueError: if the shape or tolerance is invalid, or a coordinate is not finite or
            out of range.
    """
    pts = _native.as_points(points, "points", 2)
    scalar = np.asarray(tolerance)
    if scalar.ndim != 0 or scalar.dtype.kind not in "fiu":
        raise ValueError("tolerance must be a real scalar")
    distance = float(scalar)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    out = np.empty(len(pts), dtype=np.uint64)
    code, info = _native.call("geo_simplify_indices", pts, distance, out)
    _native.raise_for_coords(code, info, [("points", pts)])
    if code == _native.ERR_TOO_MANY:
        raise ValueError(f"too many points: {len(pts)}")
    if code != _native.OK:
        raise _native.unexpected("geo_simplify_indices", code)
    return out[: int(info[0])].copy()


def _ring(value: ArrayLike, name: str) -> NDArray[np.float64]:
    ring = _native.as_points(value, name, 2)
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    if len(ring) < 3:
        raise ValueError(f"{name} needs at least 3 distinct vertices, not {len(ring)}")
    return ring


def triangulate_polygon(
    exterior: ArrayLike, holes: Sequence[ArrayLike] = ()
) -> tuple[NDArray[np.float64], NDArray[np.uint32]]:
    """Triangulates a polygon, optionally with holes.

    Each ring is a sequence of vertices in either direction; the closing vertex may be repeated
    or omitted. The triangulation is constrained Delaunay and adds no points.

    Args:
        exterior: shape ``(k, 2)``: the outer boundary.
        holes: rings inside the exterior to leave empty.

    Returns:
        ``(vertices, triangles)``. ``vertices`` is the rings stacked in order, shape ``(n, 2)``;
        ``triangles`` has shape ``(m, 3)``, ``uint32``, indexing ``vertices``, counter-clockwise.

    Raises:
        ValueError: if a ring is malformed or a coordinate is not finite or out of range.
        GeometryError: if ring edges cross each other.
    """
    rings = [_ring(exterior, "exterior")]
    rings.extend(_ring(hole, f"holes[{i}]") for i, hole in enumerate(holes))
    vertices = np.concatenate(rings)
    segments = []
    start = 0
    for ring in rings:
        index = np.arange(start, start + len(ring), dtype=np.uint32)
        segments.append(np.stack([index, np.roll(index, -1)], axis=1))
        start += len(ring)
    triangles = constrained_delaunay(vertices, np.concatenate(segments), region="interior")
    return vertices, triangles
