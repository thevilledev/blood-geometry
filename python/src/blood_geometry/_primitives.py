from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._batch import evaluate


def ray_sphere(origin: ArrayLike, direction: ArrayLike, center: ArrayLike, radius: ArrayLike) -> NDArray[np.float64]:
    """Intersect forward rays with a sphere. Misses return NaN."""
    return evaluate("geo_ray_sphere", (2,), (origin, (3,)), (direction, (3,)), (center, (3,)), (radius, ()))


def ray_ellipsoid(origin: ArrayLike, direction: ArrayLike, center: ArrayLike, axes: ArrayLike) -> NDArray[np.float64]:
    """Intersect forward rays with a ellipsoid. Misses return NaN."""
    return evaluate("geo_ray_ellipsoid", (2,), (origin, (3,)), (direction, (3,)), (center, (3,)), (axes, (3,)))


def ray_plane(origin: ArrayLike, direction: ArrayLike, point: ArrayLike, normal: ArrayLike) -> NDArray[np.float64]:
    """Intersect forward rays with a plane. Misses return NaN."""
    return evaluate("geo_ray_plane", (), (origin, (3,)), (direction, (3,)),
                    (point, (3,)), (normal, (3,)), shared="geo_ray_plane_shared",
                    broadcast="geo_ray_plane_broadcast")


def ray_box(origin: ArrayLike, direction: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> NDArray[np.float64]:
    """Intersect forward rays with a box. Misses return NaN."""
    return evaluate("geo_ray_box", (2,), (origin, (3,)), (direction, (3,)), (lower, (3,)), (upper, (3,)))


def ray_capsule(origin: ArrayLike, direction: ArrayLike, a: ArrayLike, b: ArrayLike, radius: ArrayLike) -> NDArray[np.float64]:
    """Intersect forward rays with a capsule. Misses return NaN."""
    return evaluate("geo_ray_capsule", (2,), (origin, (3,)), (direction, (3,)), (a, (3,)), (b, (3,)), (radius, ()))


def closest_segment3d(point: ArrayLike, a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Project onto a closed segment, including zero-length segments."""
    return evaluate("geo_closest_segment3d", (3,), (point, (3,)), (a, (3,)), (b, (3,)))


def segment_distance3d(point: ArrayLike, a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Return the Euclidean point-to-segment distance."""
    return evaluate("geo_segment_distance3d", (), (point, (3,)), (a, (3,)), (b, (3,)))


def box_distance3d(point: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> NDArray[np.float64]:
    """Return the signed distance to a box, negative inside."""
    return evaluate("geo_box_distance3d", (), (point, (3,)), (lower, (3,)), (upper, (3,)))


def segment_intersection(first: ArrayLike, second: ArrayLike) -> NDArray[np.float64]:
    """Return two planar contact endpoints or NaNs for disjoint segments."""
    return evaluate("geo_segment_intersection", (2, 2), (first, (2, 2)), (second, (2, 2)))
