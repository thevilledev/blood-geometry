import numpy as np
import pytest

import blood_geometry as bg


PARCEL = np.array([[0, 0], [10, 0], [10, 10], [5, 5], [0, 10]], dtype=float)


@pytest.mark.parametrize("closed", [False, True])
def test_concave_ring_in_either_direction(closed):
    ring = np.vstack((PARCEL, PARCEL[0])) if closed else PARCEL
    queries = [[5, 4], [5, 6], [5, 5], [0, 3], [5, 0], [7, 7], [-1, 0]]
    expected = [bg.INSIDE, bg.OUTSIDE, bg.BOUNDARY, bg.BOUNDARY, bg.BOUNDARY, bg.BOUNDARY, bg.OUTSIDE]
    assert (bg.OUTSIDE, bg.BOUNDARY, bg.INSIDE) == (0, 1, 2)
    for vertices, area in ((ring, 75.0), (ring[::-1], -75.0)):
        assert bg.signed_area(vertices) == area
        labels = bg.locate_ring(vertices, queries)
        assert labels.dtype == np.int8
        assert labels.tolist() == expected


def test_empty_and_degenerate_rings():
    empty = np.empty((0, 2))
    assert bg.locate_ring(PARCEL, empty).shape == (0,)
    for ring in (empty, [[1, 1]], [[0, 0], [2, 2]], [[0, 0], [1, 1], [1, 1], [2, 2]]):
        assert bg.signed_area(ring) == 0.0
        location = bg.BOUNDARY if len(ring) else bg.OUTSIDE
        assert bg.locate_ring(ring, [[1, 1], [0, 1]]).tolist() == [location, bg.OUTSIDE]


def test_projected_coordinates_with_small_offsets():
    # Naive shoelace products lose the area at this offset.
    ring = PARCEL + 2.0**40
    assert bg.signed_area(ring) == 75.0
    x, y = ring[3]
    queries = [[x, np.nextafter(y, -np.inf)], [x, y], [x, np.nextafter(y, np.inf)]]
    assert bg.locate_ring(ring, queries).tolist() == [bg.INSIDE, bg.BOUNDARY, bg.OUTSIDE]


def test_matches_shapely():
    geometry = pytest.importorskip("shapely.geometry")
    grid = np.arange(-1, 12, dtype=np.int32)
    queries = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    queries.setflags(write=False)
    polygon = geometry.Polygon(PARCEL)
    assert bg.signed_area(PARCEL) == polygon.area
    expected = []
    for point in map(geometry.Point, queries):
        if polygon.contains(point):
            expected.append(bg.INSIDE)
        elif polygon.touches(point):
            expected.append(bg.BOUNDARY)
        else:
            expected.append(bg.OUTSIDE)
    assert bg.locate_ring(PARCEL, queries).tolist() == expected


@pytest.mark.parametrize("size", [bg.MIN_COORD, bg.MAX_COORD])
def test_limits_are_inclusive(size):
    ring = [[0, 0], [size, 0], [size, size], [0, size]]
    assert bg.signed_area(ring) == size * size
    assert bg.locate_ring(ring, [[size, 0], [-size, 0]]).tolist() == [bg.BOUNDARY, bg.OUTSIDE]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1e-61, 1e61])
def test_invalid_coordinates_report_the_input_and_index(value):
    bad = [[1, 1], [0, value]]
    empty = np.empty((0, 2))
    with pytest.raises(ValueError, match=r"ring\[1, 1\]"):
        bg.signed_area(bad)
    with pytest.raises(ValueError, match=r"ring\[1, 1\]"):
        bg.locate_ring(bad, empty)
    with pytest.raises(ValueError, match=r"queries\[1, 1\]"):
        bg.locate_ring(empty, bad)


def test_invalid_shapes():
    with pytest.raises(ValueError, match="ring must have shape"):
        bg.signed_area([[1, 2, 3]])
    with pytest.raises(ValueError, match="ring must have shape"):
        bg.locate_ring([1, 2], PARCEL)
    with pytest.raises(ValueError, match="queries must have shape"):
        bg.locate_ring(PARCEL, [[0, 1, 2]])
