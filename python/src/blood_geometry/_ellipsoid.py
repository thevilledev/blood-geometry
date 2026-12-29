from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._batch import evaluate

WGS84 = (6378137.0, 1.0 / 298.257223563)


def geodetic_to_cartesian(points: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Convert geodetic longitude, latitude and height to Cartesian coordinates."""
    return evaluate("geo_geodetic_to_cartesian", (3,), (points, (3,)), (ellipsoid, (2,)))


def ecef_to_geodetic(xyz: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Convert body-fixed Cartesian metres to longitude, latitude and height."""
    return evaluate("geo_ecef_to_geodetic", (3,), (xyz, (3,)), (ellipsoid, (2,)))


def geodesic_inverse(start: ArrayLike, end: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Return surface distance in metres and initial bearing in degrees."""
    return evaluate("geo_geodesic_inverse", (2,), (start, (2,)), (end, (2,)), (ellipsoid, (2,)))


def geodesic_destination(start: ArrayLike, bearing: ArrayLike, distance: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Follow an initial bearing in degrees for a nonnegative distance in metres."""
    return evaluate("geo_geodesic_destination", (2,), (start, (2,)), (bearing, ()), (distance, ()), (ellipsoid, (2,)))


def enu_to_ecef(points: ArrayLike, origin: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Convert ENU TO ECEF using geodetic origins."""
    return evaluate("geo_enu_to_ecef", (3,), (points, (3,)), (origin, (3,)), (ellipsoid, (2,)))


def ned_to_ecef(points: ArrayLike, origin: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Convert NED TO ECEF using geodetic origins."""
    return evaluate("geo_ned_to_ecef", (3,), (points, (3,)), (origin, (3,)), (ellipsoid, (2,)))


def ecef_to_ned(points: ArrayLike, origin: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Convert ECEF TO NED using geodetic origins."""
    return evaluate("geo_ecef_to_ned", (3,), (points, (3,)), (origin, (3,)), (ellipsoid, (2,)))


def cartesian_to_enu(points: ArrayLike, origin: ArrayLike, ellipsoid: ArrayLike = WGS84) -> NDArray[np.float64]:
    """Convert CARTESIAN TO ENU using geodetic origins."""
    return evaluate("geo_cartesian_to_enu", (3,), (points, (3,)), (origin, (3,)), (ellipsoid, (2,)))
