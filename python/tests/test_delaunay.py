import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import blood_geometry as bg
from helpers import area2, check_triangulation, triangle_set

coords = st.integers(min_value=-6, max_value=6).map(float)
grid_clouds = st.lists(st.tuples(coords, coords), min_size=0, max_size=30)
# Nonzero coordinates below 1e-60 are outside the supported range, so snap them to zero.
floats = st.floats(min_value=-100, max_value=100, allow_nan=False).map(lambda x: x if abs(x) >= 1e-60 else 0.0)
clouds = st.lists(st.tuples(floats, floats), min_size=0, max_size=25)


def hull_area2(points):
    hull = bg.convex_hull(points).tolist()
    if len(hull) < 3:
        return 0
    return area2(points, [[hull[0], hull[i], hull[i + 1]] for i in range(1, len(hull) - 1)])


def check_delaunay(points, tris):
    points = np.asarray(points, float).reshape(-1, 2)
    check_triangulation(points, tris)
    assert area2(points, tris) == hull_area2(points), "triangles cover the hull exactly"
    distinct = {tuple(p) for p in points.tolist()}
    used = {tuple(points[i]) for i in np.unique(tris)}
    if len(tris):
        assert used == distinct, "every distinct point is a vertex"


def test_result_shape_and_dtype():
    tris = bg.delaunay([[0, 0], [1, 0], [0, 1], [1, 1]])
    assert tris.dtype == np.uint32 and tris.shape == (2, 3)
    assert tris.flags.owndata and tris.flags.writeable


@pytest.mark.parametrize(
    "points",
    [np.empty((0, 2)), [[1, 2]], [[1, 2], [3, 4]], [[0, 0], [1, 1], [2, 2], [5, 5]], [[7, 7]] * 5],
)
def test_too_few_or_collinear_points_give_no_triangles(points):
    tris = bg.delaunay(points)
    assert tris.shape == (0, 3) and tris.dtype == np.uint32


@settings(max_examples=250, deadline=None)
@given(grid_clouds)
def test_grid_points(points):
    pts = np.array(points, float).reshape(-1, 2)
    check_delaunay(pts, bg.delaunay(pts))


@settings(max_examples=250, deadline=None)
@given(clouds)
def test_arbitrary_points(points):
    pts = np.array(points, float).reshape(-1, 2)
    check_delaunay(pts, bg.delaunay(pts))


def test_lattice_and_circle():
    lattice = np.stack(np.meshgrid(np.arange(12.0), np.arange(9.0)), -1).reshape(-1, 2)
    tris = bg.delaunay(lattice)
    assert len(tris) == 2 * 11 * 8
    check_delaunay(lattice, tris)
    ring = np.array([[5, 0], [4, 3], [3, 4], [0, 5], [-3, 4], [-4, 3], [-5, 0], [-4, -3], [-3, -4], [0, -5], [3, -4], [4, -3]], float)
    tris = bg.delaunay(ring)
    assert len(tris) == 10
    check_delaunay(ring, tris)


def test_duplicates_merge_by_default_and_can_raise():
    pts = np.array([[0, 0], [4, 0], [0, 4], [4, 0], [1, 1], [0, 0]], float)
    tris = bg.delaunay(pts)
    assert len(tris) == 3
    assert set(np.unique(tris).tolist()) == {0, 1, 2, 4}, "the lowest index of each duplicate is kept"
    with pytest.raises(bg.GeometryError, match="2 points coincide"):
        bg.delaunay(pts, duplicates="raise")
    assert len(bg.delaunay(pts[:5], duplicates="merge")) == 3
    with pytest.raises(ValueError, match="duplicates must be"):
        bg.delaunay(pts, duplicates="drop")


@pytest.mark.parametrize("n", [3, 4, 50, 5000])
def test_matches_scipy_on_scattered_points(n, rng):
    scipy_spatial = pytest.importorskip("scipy.spatial")
    pts = rng.random((n, 2))
    ours = bg.delaunay(pts)
    theirs = scipy_spatial.Delaunay(pts).simplices
    assert triangle_set(ours) == triangle_set(theirs)


@pytest.mark.parametrize("scale", [1e-50, 1e50])
def test_extreme_scales(scale, rng):
    pts = rng.random((300, 2)) * scale
    tris = bg.delaunay(pts)
    assert len(tris) > 500
    check_triangulation(pts, tris)


def test_large_input_counts(rng):
    n = 200_000
    pts = rng.random((n, 2))
    tris = bg.delaunay(pts)
    hull = bg.convex_hull(pts)
    # Euler's formula, given no three hull points are collinear.
    assert len(tris) == 2 * n - 2 - len(hull)
    assert tris.max() == n - 1


def test_inputs_of_any_layout_are_accepted(rng):
    pts = rng.random((40, 2))
    want = triangle_set(bg.delaunay(pts))
    padded = np.zeros((80, 4))
    padded[::2, ::2] = pts
    readonly = pts.copy()
    readonly.setflags(write=False)
    for variant in (padded[::2, ::2], np.asfortranarray(pts), pts.tolist(), readonly):
        assert triangle_set(bg.delaunay(variant)) == want
    assert triangle_set(bg.delaunay(pts.astype(np.float32))) == triangle_set(bg.delaunay(pts.astype(np.float32).astype(float)))


def test_input_is_not_modified(rng):
    pts = rng.random((100, 2))
    before = pts.copy()
    bg.delaunay(pts)
    assert np.array_equal(pts, before)


@pytest.mark.parametrize(
    "points, message",
    [
        ([0.0, 1.0], r"points must have shape \(n, 2\)"),
        (np.zeros((3, 3)), r"points must have shape \(n, 2\)"),
        ([[0, 0], [1, 0], [np.nan, 1]], r"points\[2, 0\] is nan"),
        ([[0, 0], [1, 0], [0, -np.inf]], r"points\[2, 1\] is -inf"),
        ([[0, 0], [1, 0], [0, 1e61]], r"points\[2, 1\] is 1e\+61"),
        ([[0, 0], [1, 0], [0, 5e-324]], r"points\[2, 1\] is 5e-324"),
    ],
)
def test_bad_input_raises_value_error(points, message):
    with pytest.raises(ValueError, match=message):
        bg.delaunay(points)
