import numpy as np
import pytest

import blood_geometry as bg


SHELL = np.array([[0, 0], [6, 0], [6, 6], [0, 6]], dtype=float)
HOLE = np.array([[1, 1], [3, 1], [3, 3], [1, 3]], dtype=float)
EAST = np.array([[6, 0], [12, 0], [6, 6]], dtype=float)
OVERLAP = np.array([[1, 1], [5, 1], [5, 5], [1, 5]], dtype=float)
PARCELS = [(SHELL, [HOLE]), (EAST, []), (OVERLAP, [])]
EMPTY = np.empty((0, 2))


def test_holes_winding_closure_and_boundary():
    points = [[-1, 0], [0, 0], [0, 2], [2, 2], [1, 2], [3, 3], [4, 4], [4.5, 4.5], [5.5, 5.5]]
    expected = [bg.OUTSIDE, bg.BOUNDARY, bg.BOUNDARY, bg.OUTSIDE, bg.BOUNDARY,
                bg.BOUNDARY, bg.BOUNDARY, bg.OUTSIDE, bg.INSIDE]
    for shell in (SHELL, np.vstack((SHELL, SHELL[0]))[::-1]):
        closed = np.vstack((HOLE, HOLE[0]))
        labels = bg.locate_polygon(shell, points, holes=[HOLE[::-1], closed / 2 + 3.5])
        assert labels.dtype == np.int8
        assert labels.tolist() == expected
        np.testing.assert_array_equal(bg.locate_polygon(shell, points), bg.locate_ring(shell, points))


def test_all_matches_have_their_original_ids_and_labels():
    queries = [[2, 2], [6, 3], [4, 4], [11, 4], [3, 2], [20, 0]]
    offsets, ids, labels = bg.spatial_join(queries, PARCELS)
    assert offsets.dtype == ids.dtype == np.uint64
    assert labels.dtype == np.int8
    assert offsets.tolist() == [0, 1, 3, 5, 5, 7, 7]
    assert ids.tolist() == [2, 0, 1, 0, 2, 0, 2]
    assert labels.tolist() == [bg.INSIDE, bg.BOUNDARY, bg.BOUNDARY, bg.INSIDE, bg.INSIDE,
                               bg.BOUNDARY, bg.INSIDE]


def test_join_matches_exhaustive_polygon_location():
    rng = np.random.default_rng(42)
    polygons = [(SHELL + delta, [HOLE + delta]) for delta in rng.integers(0, 15, (80, 2))]
    polygons += [polygons[0], polygons[0]]
    points = rng.integers(-2, 22, (500, 2))[::2]
    points.setflags(write=False)
    offsets, ids, labels = bg.spatial_join(points, polygons)
    all_labels = np.column_stack([bg.locate_polygon(shell, points, holes) for shell, holes in polygons])
    assert len(offsets) == len(points) + 1 and offsets[0] == 0 and offsets[-1] == len(ids)
    for i, row in enumerate(all_labels):
        span = slice(offsets[i], offsets[i + 1])
        expected = np.flatnonzero(row != bg.OUTSIDE)
        np.testing.assert_array_equal(ids[span], expected)
        np.testing.assert_array_equal(labels[span], row[expected])


def test_join_matches_shapely():
    geometry = pytest.importorskip("shapely.geometry")
    parcels = [geometry.Polygon(shell, holes) for shell, holes in PARCELS]
    queries = np.stack(np.meshgrid(np.arange(-1, 14), np.arange(-1, 8)), axis=-1).reshape(-1, 2)
    offsets, ids, labels = bg.spatial_join(queries, PARCELS)
    for i, point in enumerate(map(geometry.Point, queries)):
        expected = [
            (j, bg.INSIDE if parcel.contains(point) else bg.BOUNDARY)
            for j, parcel in enumerate(parcels) if parcel.covers(point)
        ]
        span = slice(offsets[i], offsets[i + 1])
        assert list(zip(ids[span], labels[span])) == expected


def test_empty_inputs_and_unmatched_points():
    assert bg.locate_polygon(SHELL, EMPTY).shape == (0,)
    for queries, polygons in [(EMPTY, []), (EMPTY, PARCELS), (SHELL, []), (SHELL + 100, PARCELS)]:
        offsets, ids, labels = bg.spatial_join(queries, polygons)
        assert offsets.tolist() == [0] * (len(queries) + 1)
        assert len(ids) == len(labels) == 0


@pytest.mark.parametrize("ring", [EMPTY, SHELL[:2], [[0, 0], [1, 1], [0, 0]], [[0, 0], [1, 1], [2, 2]]])
def test_bad_rings_rejected_even_without_queries(ring):
    with pytest.raises(ValueError, match="non-collinear"):
        bg.locate_polygon(ring, EMPTY)
    with pytest.raises(ValueError, match="non-collinear"):
        bg.spatial_join(EMPTY, [(SHELL, [ring])])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e-61, 1e61])
def test_bad_coordinates(value):
    bad = SHELL.copy()
    bad[3, 1] = value
    with pytest.raises(ValueError, match=r"queries\[3, 1\]"):
        bg.spatial_join(bad, [])
    with pytest.raises(ValueError, match=r"vertices\[3, 1\]"):
        bg.locate_polygon(bad, EMPTY)


def test_wrong_shapes_and_incomplete_pairs():
    with pytest.raises(ValueError, match="queries must have shape"):
        bg.spatial_join([1, 2], PARCELS)
    with pytest.raises(ValueError, match="exterior must have shape"):
        bg.locate_polygon(np.ones((4, 3)), EMPTY)
    with pytest.raises(ValueError, match=r"holes\[0\] must have shape"):
        bg.locate_polygon(SHELL, EMPTY, [np.ones(3)])
    with pytest.raises(ValueError, match="pair"):
        bg.spatial_join(EMPTY, [SHELL])


def test_stacked_exteriors_keep_an_independent_index_snapshot():
    stack = np.stack((SHELL, OVERLAP)).astype(">f8")[:, ::-1]
    queries = [[0., 0.], [3., 3.], [6., 3.], [10., 10.]]
    expected = bg.spatial_join(queries, [(ring, ()) for ring in stack])
    index = bg.PolygonIndex(stack)
    actual = bg.spatial_join(queries, stack)
    stack.fill(0.)
    for result in (index.query(queries), actual):
        for a, b in zip(result, expected):
            np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="polygon"):
        bg.spatial_join(queries, stack[:, :2])
    assert not bg.spatial_join(queries, stack[:0])[1].size
