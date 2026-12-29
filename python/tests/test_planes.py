import numpy as np
import pytest

import blood_geometry as bg


def reference(points):
    shifted = points - points[0]
    offset = shifted.mean(axis=0)
    centered = shifted - offset
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular[1] - singular[2] <= 64 * np.finfo(float).eps * singular[0]:
        return None
    normal = vt[-1]
    peak = np.flatnonzero(abs(normal) >= abs(normal).max() - 64 * np.finfo(float).eps)[0]
    if normal[peak] < 0:
        normal = -normal
    rms = np.linalg.norm(centered @ normal) / np.sqrt(len(points))
    return points[0] + offset, normal, rms


@pytest.mark.parametrize("scale", [1e-50, 1.0, 1e50])
def test_fit_matches_numpy_on_a_noisy_plane(scale, rng):
    xy = rng.normal(size=(1_000, 2))
    z = xy @ [0.2, -0.5] + rng.normal(scale=0.01, size=len(xy))
    points = np.column_stack((xy, z)) * scale
    expected = reference(points)
    result = bg.fit_plane(points)
    assert isinstance(result, bg.PlaneFit)
    np.testing.assert_allclose(result.centroid, expected[0], atol=scale * 1e-13)
    np.testing.assert_allclose(result.normal, expected[1], atol=1e-13)
    assert result.rms == pytest.approx(expected[2], rel=1e-12, abs=0)


def test_large_common_shift_does_not_change_the_normal():
    points = 1e15 + np.array([[0, 0, 0], [1, 0, 2], [0, 1, -3]])
    result = bg.fit_plane(points)
    np.testing.assert_allclose(result.normal, np.array([-2, 3, 1]) / np.sqrt(14), atol=1e-14)
    assert result.rms < 1e-14


def test_largest_component_ties_prefer_x():
    points = np.array([[1, 1, 1], [1, 1, 0], [0, 0, 1], [0, 0, 0]])
    for rows in (points, points[::-1], points[[3, 1, 0, 2]]):
        np.testing.assert_allclose(bg.fit_plane(rows).normal, np.array([1, -1, 0]) / np.sqrt(2), atol=1e-14)


@pytest.mark.parametrize("k", [3, 8, 16, 2**64 - 1])
def test_local_estimates_match_exhaustive_search_with_ties(k, rng):
    data = rng.integers(-4, 5, size=(100, 3))
    data[:5] = data[0]
    points = np.asfortranarray(data, dtype=np.float64)[::-1]
    normals, valid = bg.point_normals(points, k)
    assert normals.shape == points.shape and normals.dtype == np.float64
    assert valid.shape == (len(points),) and valid.dtype == np.bool_
    for i, query in enumerate(points):
        distances = ((points - query) ** 2).sum(axis=1)
        ids = np.argsort(distances, kind="stable")[:k]
        expected = reference(points[ids])
        assert valid[i] == (expected is not None)
        if expected is not None:
            np.testing.assert_allclose(normals[i], expected[1], atol=1e-12)
        else:
            np.testing.assert_array_equal(normals[i], np.zeros(3))


@pytest.mark.parametrize("points", [
    np.empty((0, 3)), np.ones((2, 3)), np.ones((100, 3)), np.arange(60).reshape(-1, 3),
    np.concatenate((np.eye(3), -np.eye(3))),
])
def test_ambiguous_planes_are_rejected_or_masked(points):
    with pytest.raises(bg.GeometryError, match="unique plane"):
        bg.fit_plane(points)
    normals, valid = bg.point_normals(points, max(3, len(points)))
    assert not valid.any()
    np.testing.assert_array_equal(normals, np.zeros_like(points))


def test_mixed_neighborhood_quality():
    points = [[0, 0, 1], [10, 0, 0], [1, 0, 1], [11, 0, 0], [0, 1, 1], [12, 0, 0]]
    normals, valid = bg.point_normals(points, k=3)
    assert valid.tolist() == [True, False, True, False, True, False]
    np.testing.assert_array_equal(normals[valid, 2], np.ones(3))
    np.testing.assert_array_equal(normals[~valid], np.zeros((3, 3)))


def test_invalid_arguments():
    for value in (0, 1, 2, -1, 2**64, 3.5, True):
        with pytest.raises(ValueError, match="k"):
            bg.point_normals(np.ones((5, 3)), value)
    for operation in (bg.fit_plane, bg.point_normals):
        for points in (np.ones((4, 2)), np.ones((2, 2, 3)), [1, 2, 3]):
            with pytest.raises(ValueError, match="shape"):
                operation(points)
        for value in (np.inf, np.nan, 1e-70, 1e70):
            with pytest.raises(ValueError, match=r"points\[2, 1\]"):
                operation([[0, 0, 0], [1, 1, 1], [2, value, 2]])
