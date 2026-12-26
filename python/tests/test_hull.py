import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import blood_geometry as bg
from helpers import exact_orient

coords = st.integers(min_value=-8, max_value=8).map(float)
grid_clouds = st.lists(st.tuples(coords, coords), min_size=0, max_size=40)


def check_hull(points, hull):
    points = np.asarray(points, float).reshape(-1, 2)
    hull = hull.tolist()
    assert len(set(hull)) == len(hull)
    distinct = {tuple(p) for p in points.tolist()}
    if len(hull) < 3:
        # Fewer than three corners only when the points are on one line (or fewer).
        assert len(hull) == min(len(distinct), 2)
        if len(hull) == 2:
            a, b = points[hull[0]], points[hull[1]]
            assert all(exact_orient(a, b, p) == 0 for p in points)
            assert tuple(a) == min(distinct) and tuple(b) == max(distinct)
        return
    h = len(hull)
    for i in range(h):
        a, b, c = points[hull[i]], points[hull[(i + 1) % h]], points[hull[(i + 2) % h]]
        assert exact_orient(a, b, c) == 1, "every corner turns left"
        assert all(exact_orient(a, b, p) >= 0 for p in points), "no point is outside"
    assert tuple(points[hull[0]]) == min(distinct)


def test_square_with_extras():
    pts = np.array([[1, 1], [0, 0], [0, 1], [1, 0], [0.5, 0], [0.5, 0.5], [0, 0]], float)
    hull = bg.convex_hull(pts)
    assert hull.dtype == np.uint32
    assert hull.tolist() == [1, 3, 0, 2]


@pytest.mark.parametrize(
    "points, want",
    [
        (np.empty((0, 2)), []),
        ([[3, 4]], [0]),
        ([[3, 4], [3, 4], [3, 4]], [0]),
        ([[2, 2], [0, 0], [3, 3], [1, 1], [3, 3]], [1, 2]),
        ([[0, 0], [1, 0]], [0, 1]),
    ],
)
def test_degenerate_inputs(points, want):
    assert bg.convex_hull(points).tolist() == want


@settings(max_examples=300, deadline=None)
@given(grid_clouds)
def test_hull_is_convex_and_contains_everything(points):
    pts = np.array(points, float).reshape(-1, 2)
    check_hull(pts, bg.convex_hull(pts))


def test_matches_scipy_on_scattered_points(rng):
    scipy_spatial = pytest.importorskip("scipy.spatial")
    for n in (3, 10, 1000, 50_000):
        pts = rng.random((n, 2))
        ours = bg.convex_hull(pts)
        theirs = scipy_spatial.ConvexHull(pts).vertices
        assert set(ours.tolist()) == set(theirs.tolist())
        # Same cyclic order: both are counter-clockwise.
        start = int(np.where(theirs == ours[0])[0][0])
        assert np.array_equal(np.roll(theirs, -start), ours)


def test_points_on_a_circle_are_all_corners():
    ring = np.array([[5, 0], [4, 3], [3, 4], [0, 5], [-3, 4], [-4, 3], [-5, 0], [-4, -3], [-3, -4], [0, -5], [3, -4], [4, -3]], float)
    assert len(bg.convex_hull(ring)) == 12
    check_hull(ring, bg.convex_hull(ring))


def test_bad_input():
    with pytest.raises(ValueError, match=r"points must have shape \(n, 2\)"):
        bg.convex_hull([[0, 0, 0]])
    with pytest.raises(ValueError, match=r"points\[1, 1\] is nan"):
        bg.convex_hull([[0, 0], [1, np.nan]])
