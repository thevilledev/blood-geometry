import numpy as np
import pytest

import blood_geometry as bg


def test_repeated_positions_keep_original_rows():
    points = np.array([[0, 0], [1, 1], [1, 1], [1, 0.5], [0, 0]])
    times = np.arange(5) * 10
    heights = np.array([4.0, 4.5, 5.0, 4.0, 3.5])
    kept = bg.simplify_indices(points, tolerance=0.4)
    assert kept.dtype == np.uint64
    assert kept.tolist() == [0, 1, 4]
    assert times[kept].tolist() == [0, 10, 40]
    assert heights[kept].tolist() == [4.0, 4.5, 3.5]


@pytest.mark.parametrize(
    "points, expected",
    [
        (np.empty((0, 2)), []),
        ([[2, 1]], [0]),
        ([[2, 1], [2, 1]], [0, 1]),
        (np.zeros((20, 2)), [0, 19]),
        ([[0, 0], [1, 1], [2, 2]], [0, 2]),
    ],
)
def test_degenerate_lines(points, expected):
    assert bg.simplify_indices(points, 0).tolist() == expected


def test_distance_to_segment_at_tolerance():
    points = np.array([[0, 3, 1], [0, 0, 0]], dtype=np.float32).T
    points.setflags(write=False)
    assert bg.simplify_indices(points, np.nextafter(2.0, 0.0)).tolist() == [0, 1, 2]
    assert bg.simplify_indices(points, np.float32(2)).tolist() == [0, 2]


def test_matches_shapely_line_simplification(rng):
    geometry = pytest.importorskip("shapely.geometry")
    points = rng.normal(size=(500, 2)).cumsum(axis=0)
    line = geometry.LineString(points)
    for tolerance in (0.25, 1, 5):
        kept = bg.simplify_indices(points, tolerance)
        expected = line.simplify(tolerance, preserve_topology=False)
        np.testing.assert_array_equal(points[kept], np.asarray(expected.coords))


@pytest.mark.parametrize("value", [-0.1, np.inf, -np.inf, np.nan, 1j, None, [1.0], "1"])
def test_invalid_tolerance_even_for_empty_line(value):
    with pytest.raises(ValueError, match="tolerance"):
        bg.simplify_indices(np.empty((0, 2)), value)


def test_invalid_points():
    with pytest.raises(ValueError, match="points must have shape"):
        bg.simplify_indices([[1, 2, 3]], 1)
    for value in (np.nan, np.inf, 1e61, -1e-61):
        with pytest.raises(ValueError, match=r"points\[1, 0\]"):
            bg.simplify_indices([[0, 0], [value, 1]], 1)
