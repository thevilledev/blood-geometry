from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._batch import evaluate


def transform_points2d(matrix: ArrayLike, points: ArrayLike) -> NDArray[np.float64]:
    """Apply affine matrices to 2D points."""
    return evaluate("geo_transform_points2d", (2,), (matrix, (2, 3)), (points, (2,)),
                    shared="geo_transform_points_shared",
                    broadcast="geo_transform_points_broadcast",
                    scratch="geo_transform_points_scratch", prefix=(2,))


def transform_vectors2d(matrix: ArrayLike, vectors: ArrayLike) -> NDArray[np.float64]:
    """Apply affine matrices to 2D vectors."""
    return evaluate("geo_transform_vectors2d", (2,), (matrix, (2, 3)), (vectors, (2,)),
                    shared="geo_transform_vectors_shared",
                    broadcast="geo_transform_vectors_broadcast",
                    scratch="geo_transform_vectors_scratch", prefix=(2,))


def compose2d(left: ArrayLike, right: ArrayLike) -> NDArray[np.float64]:
    """Compose 2D affine matrices, right operand first."""
    return evaluate("geo_compose2d", (2, 3), (left, (2, 3)), (right, (2, 3)))


def inverse2d(matrix: ArrayLike) -> NDArray[np.float64]:
    """Invert 2D affine matrices, including translation."""
    return evaluate("geo_inverse2d", (2, 3), (matrix, (2, 3)))


def transform_points3d(matrix: ArrayLike, points: ArrayLike) -> NDArray[np.float64]:
    """Apply affine matrices to 3D points."""
    return evaluate("geo_transform_points3d", (3,), (matrix, (3, 4)), (points, (3,)),
                    shared="geo_transform_points_shared",
                    broadcast="geo_transform_points_broadcast",
                    scratch="geo_transform_points_scratch", prefix=(3,))


def transform_vectors3d(matrix: ArrayLike, vectors: ArrayLike) -> NDArray[np.float64]:
    """Apply affine matrices to 3D vectors."""
    return evaluate("geo_transform_vectors3d", (3,), (matrix, (3, 4)), (vectors, (3,)),
                    shared="geo_transform_vectors_shared",
                    broadcast="geo_transform_vectors_broadcast",
                    scratch="geo_transform_vectors_scratch", prefix=(3,))


def compose3d(left: ArrayLike, right: ArrayLike) -> NDArray[np.float64]:
    """Compose 3D affine matrices, right operand first."""
    return evaluate("geo_compose3d", (3, 4), (left, (3, 4)), (right, (3, 4)))


def inverse3d(matrix: ArrayLike) -> NDArray[np.float64]:
    """Invert 3D affine matrices, including translation."""
    return evaluate("geo_inverse3d", (3, 4), (matrix, (3, 4)))


def quaternion_matrix(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Convert scalar-last quaternions to active rotation matrices."""
    return evaluate("geo_quaternion_matrix", (3, 3), (quaternion, (4,)))


def slerp(start: ArrayLike, end: ArrayLike, fraction: ArrayLike) -> NDArray[np.float64]:
    """Interpolate scalar-last rotations on the shortest arc for fractions in [0, 1]."""
    return evaluate("geo_slerp", (4,), (start, (4,)), (end, (4,)), (fraction, ()))
