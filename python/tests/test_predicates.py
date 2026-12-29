import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

import blood_geometry as bg
from helpers import exact_incircle, exact_orient

finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False).map(lambda x: x if abs(x) >= 1e-60 else 0.0)
point = st.tuples(finite, finite)
small_int = st.integers(min_value=-50, max_value=50).map(float)
grid_point = st.tuples(small_int, small_int)


def test_orient2d_single_points_give_int():
    assert bg.orient2d([0, 0], [1, 0], [0, 1]) == 1
    assert bg.orient2d([0, 0], [0, 1], [1, 0]) == -1
    assert bg.orient2d([0, 0], [1, 1], [2, 2]) == 0
    assert isinstance(bg.orient2d([0, 0], [1, 0], [0, 1]), int)


def test_orient2d_batch_shape_and_dtype():
    a = np.zeros((5, 2))
    b = np.tile([1.0, 0.0], (5, 1))
    c = np.array([[0, 1], [0, -1], [2, 0], [3, 3], [-1, -1e-300 * 0]])
    out = bg.orient2d(a, b, c)
    assert out.dtype == np.int8 and out.shape == (5,)
    assert out.tolist() == [1, -1, 0, 1, 0]


def test_orient2d_broadcasts():
    c = np.array([[0.0, 1.0], [0.0, -1.0], [5.0, 0.0]])
    assert bg.orient2d([0, 0], [1, 0], c).tolist() == [1, -1, 0]
    grid = bg.orient2d(np.zeros((2, 1, 2)), [1, 0], c)
    assert grid.shape == (2, 3)


def test_incircle_basics():
    a, b, c = [0, 0], [1, 0], [0, 1]
    assert bg.incircle(a, b, c, [0.5, 0.5]) == 1
    assert bg.incircle(a, b, c, [2, 2]) == -1
    assert bg.incircle(a, b, c, [1, 1]) == 0
    assert bg.incircle(a, c, b, [0.5, 0.5]) == -1
    out = bg.incircle(a, b, c, np.array([[0.5, 0.5], [2, 2], [1, 1]]))
    assert out.dtype == np.int8 and out.tolist() == [1, -1, 0]


def test_classic_floating_point_failure_is_decided_exactly():
    # Points a hair off the line y = x: naive double arithmetic misjudges many of them.
    base = 0.5
    offsets = np.arange(64)
    px = np.nextafter(base, 1.0) + offsets * np.spacing(base)
    pts = np.stack(np.meshgrid(px, px), -1).reshape(-1, 2)
    got = bg.orient2d(pts, [12.0, 12.0], [24.0, 24.0])
    want = [exact_orient(p, (12.0, 12.0), (24.0, 24.0)) for p in pts]
    assert got.tolist() == want
    naive = np.sign((pts[:, 0] - 24.0) * (12.0 - 24.0) - (pts[:, 1] - 24.0) * (12.0 - 24.0))
    assert (naive != np.array(want)).any(), "this input should defeat naive arithmetic"


@settings(max_examples=300, deadline=None)
@given(point, point, point)
def test_orient2d_matches_exact_arithmetic(a, b, c):
    assert bg.orient2d(a, b, c) == exact_orient(a, b, c)


@settings(max_examples=300, deadline=None)
@given(grid_point, grid_point, grid_point)
def test_orient2d_matches_exact_arithmetic_on_grids(a, b, c):
    assert bg.orient2d(a, b, c) == exact_orient(a, b, c)


@settings(max_examples=300, deadline=None)
@given(point, point, st.floats(min_value=-2, max_value=3), st.integers(-3, 3), st.integers(-3, 3))
def test_orient2d_matches_exact_arithmetic_near_a_line(a, b, t, nx, ny):
    cx = a[0] + t * (b[0] - a[0])
    cy = a[1] + t * (b[1] - a[1])
    for _ in range(abs(nx)):
        cx = np.nextafter(cx, np.inf if nx > 0 else -np.inf)
    for _ in range(abs(ny)):
        cy = np.nextafter(cy, np.inf if ny > 0 else -np.inf)
    c = (float(cx), float(cy))
    assume(all(v == 0 or abs(v) >= bg.MIN_COORD for v in c))
    assert bg.orient2d(a, b, c) == exact_orient(a, b, c)


@settings(max_examples=300, deadline=None)
@given(point, point, point, point)
def test_incircle_matches_exact_arithmetic(a, b, c, d):
    assert bg.incircle(a, b, c, d) == exact_incircle(a, b, c, d)


@settings(max_examples=300, deadline=None)
@given(grid_point, grid_point, grid_point, grid_point)
def test_incircle_matches_exact_arithmetic_on_grids(a, b, c, d):
    assert bg.incircle(a, b, c, d) == exact_incircle(a, b, c, d)


# Powers of two, so that scaling keeps the points exactly on one circle.
@pytest.mark.parametrize("scale", [2.0**-166, 2.0**-66, 1.0, 2.0**66, 2.0**166])
def test_predicates_are_exact_across_scales(scale, rng):
    ring = np.array([[5, 0], [4, 3], [3, 4], [0, 5], [-3, 4], [-4, 3], [-5, 0], [-4, -3], [-3, -4], [0, -5], [3, -4], [4, -3]], float)
    pick = rng.integers(0, 12, size=(200, 4))
    pts = ring[pick] * scale
    got = bg.incircle(pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3])
    assert not got.any(), "points on one circle"
    moved = pts[:, 3].copy()
    # One step up; from zero, a step that stays inside the supported range.
    moved[:, 0] = np.where(moved[:, 0] == 0, scale * 2.0**-20, np.nextafter(moved[:, 0], np.inf))
    got = bg.incircle(pts[:, 0], pts[:, 1], pts[:, 2], moved)
    want = [exact_incircle(*row[:3], m) for row, m in zip(pts, moved)]
    assert got.tolist() == want


def test_large_batch_runs_in_parallel_and_matches(rng):
    n = 200_000
    a, b, c = rng.integers(0, 4, size=(3, n, 2)).astype(float)
    got = bg.orient2d(a, b, c)
    det = (a[:, 0] - c[:, 0]) * (b[:, 1] - c[:, 1]) - (a[:, 1] - c[:, 1]) * (b[:, 0] - c[:, 0])
    assert np.array_equal(got, np.sign(det).astype(np.int8))


def test_inputs_of_any_layout_are_accepted():
    a = np.zeros((6, 4))[::2, ::2]  # strided
    b = np.asfortranarray(np.tile([1.0, 0.0], (3, 1)))
    c = np.array([[0, 1], [0, -1], [2, 0]], dtype=np.int32)
    c.setflags(write=False)
    assert bg.orient2d(a, b, c).tolist() == [1, -1, 0]
    assert bg.orient2d(a.astype(np.float32), b.tolist(), c).tolist() == [1, -1, 0]


def test_empty_batch():
    out = bg.orient2d(np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)))
    assert out.shape == (0,) and out.dtype == np.int8


@pytest.mark.parametrize(
    "args, message",
    [
        (([0, 0, 0], [1, 0], [0, 1]), r"a must have shape \(\.\.\., 2\)"),
        ((np.zeros((3, 2)), np.zeros((4, 2)), [0, 1]), "do not broadcast"),
        (([0, np.nan], [1, 0], [0, 1]), r"a\[1\] is nan"),
        (([0, 0], [np.inf, 0], [0, 1]), r"b\[0\] is inf"),
        (([0, 0], [1, 0], [[0, 1], [1e80, 0]]), r"c\[1, 0\] is 1e\+80"),
        ((np.zeros((4, 2)), [1, np.inf], np.ones((4, 2))), r"b\[1\] is inf"),
        (([0, 0], [1, 0], [0, 1e-80]), r"c\[1\] is 1e-80"),
        ((["x", "y"], [1, 0], [0, 1]), "array of real numbers"),
        (([0j, 1j], [1, 0], [0, 1]), "array of real numbers"),
    ],
)
def test_bad_input_raises_value_error(args, message):
    with pytest.raises(ValueError, match=message):
        bg.orient2d(*args)


def test_range_limits_are_inclusive():
    big, tiny = bg.MAX_COORD, bg.MIN_COORD
    assert bg.orient2d([0, 0], [big, 0], [0, big]) == 1
    assert bg.orient2d([0, 0], [tiny, 0], [0, tiny]) == 1
    assert bg.orient2d([big, big], [-big, -big], [tiny, -tiny]) == exact_orient((big, big), (-big, -big), (tiny, -tiny))


@pytest.mark.parametrize("n", [1, 15, 16, 17, 4095, 4096, 4097])
def test_dense_pairs_keep_exact_signs_and_error_positions(n):
    a, b, c = np.random.default_rng(42).standard_normal((3, n, 2))
    a[::3] = 0.5 * (b[::3] + c[::3])
    a[1::5] = c[1::5]
    expected = [exact_orient(*points) for points in zip(a, b, c)]
    np.testing.assert_array_equal(bg.orient2d(a, b, c), expected)
    a.setflags(write=False)
    np.testing.assert_array_equal(bg.orient2d(a, b, c), expected)
    a.setflags(write=True)
    for name, array in zip("abc", (a, b, c)):
        array[-1, 1] = np.nan
        with pytest.raises(ValueError, match=rf"{name}\[{n-1}, 1\]"):
            bg.orient2d(a, b, c)
        array[-1, 1] = -0.0
