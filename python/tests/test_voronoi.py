import numpy as np
import pytest

import blood_geometry as bg


BOX = (-1, -1, 1, 1)


def rings(points, bounds=BOX):
    offsets, vertices = bg.voronoi_cells(points, bounds)
    assert offsets.dtype == np.uint64 and offsets.shape == (len(points) + 1,)
    assert offsets[0] == 0 and offsets[-1] == len(vertices)
    assert np.all(offsets[1:] >= offsets[:-1])
    assert vertices.dtype == np.float64 and vertices.shape == (len(vertices), 2)
    assert np.all(vertices >= np.asarray(bounds[:2]))
    assert np.all(vertices <= np.asarray(bounds[2:]))
    return [vertices[a:b] for a, b in zip(offsets, offsets[1:])]


def test_empty_singleton_and_duplicates_have_one_span_per_input_row():
    assert not rings(np.empty((0, 2)))
    first, duplicate = rings([[7, 8], [7, 8]])
    assert first.tolist() == [[-1, -1], [1, -1], [1, 1], [-1, 1]]
    assert duplicate.shape == (0, 2)
    cells = rings([[0, 0], [1, 1], [0, 0], [1, 0], [1, 1]])
    assert [len(c) > 0 for c in cells] == [True, True, False, True, False]


def test_collinear_sites_in_original_order_and_outside_sites():
    cells = rings([[0, 1], [0, -1], [0, 0], [0, -1], [0, 4]])
    assert [bg.signed_area(c) for c in cells] == [1, 1, 2, 0, 0]
    # Two sites outside the rectangle can split it between them.
    assert [bg.signed_area(c) for c in rings([[-4, 0], [4, 0]])] == [2, 2]
    # The second and third cells touch just an edge and a corner, respectively.
    assert [len(c) for c in rings([[0, 0], [2, 0], [2, 2]])] == [4, 0, 0]


def test_exhaustive_distances_and_coverage():
    rng = np.random.default_rng(42)
    points = rng.uniform(-1.5, 1.5, (200, 2))[::2]
    points.setflags(write=False)
    cells = rings(points)
    areas = np.array([bg.signed_area(c) for c in cells])
    assert sum(areas) == pytest.approx(4.0, abs=1e-12)
    for i, cell in enumerate(cells):
        if not len(cell):
            continue
        assert areas[i] > 0 and not np.array_equal(cell[0], cell[-1])
        distance = np.sum((cell[:, None] - points) ** 2, axis=2)
        np.testing.assert_allclose(distance[:, i], distance.min(axis=1), atol=1e-13)
    # Strictly interior random samples each have a unique nearest site.
    samples = rng.uniform(-1, 1, (500, 2))
    owners = np.argmin(np.sum((samples[:, None] - points) ** 2, axis=2), axis=1)
    for i, cell in enumerate(cells):
        np.testing.assert_array_equal(bg.locate_ring(cell, samples) == bg.INSIDE, owners == i)


def test_cells_match_scipy_clipped_by_shapely():
    spatial = pytest.importorskip("scipy.spatial")
    geometry = pytest.importorskip("shapely.geometry")
    points = np.random.default_rng(8).uniform(-2, 2, (50, 2))
    # Distant auxiliary sites bound every real region without competing in the box.
    extra = [[-20, -20], [-20, 20], [20, 20], [20, -20]]
    diagram = spatial.Voronoi(np.vstack([points, extra]))
    box = geometry.box(*BOX)
    for i, cell in enumerate(rings(points)):
        region = diagram.regions[diagram.point_region[i]]
        assert -1 not in region
        expected = geometry.Polygon(diagram.vertices[region]).intersection(box)
        actual = geometry.Polygon(cell) if len(cell) else geometry.Polygon()
        assert actual.is_valid
        assert actual.symmetric_difference(expected).area < 1e-12


def test_large_projected_origin_and_tiny_site_separation():
    x = 2.0**40
    left, right = rings([[x, x], [x + 2, x]], [x, x, x + 4, x + 2])
    assert [bg.signed_area(left), bg.signed_area(right)] == [2, 6]
    left, right = rings([[0, 0], [2, 0]], [-bg.MAX_COORD, -1, bg.MAX_COORD, 1])
    assert left[:, 0].max() == 1 and right[:, 0].min() == 1
    left, right = rings([[0, 0], [2 * bg.MIN_COORD, 0]])
    assert left[:, 0].max() == pytest.approx(bg.MIN_COORD, rel=1e-14, abs=0)
    assert right[:, 0].min() == pytest.approx(bg.MIN_COORD, rel=1e-14, abs=0)


@pytest.mark.parametrize("bounds", [[0, 1, 2], [[-1, -1], [1, 1]], [1, 0, 1, 1], [0, 3, 1, 2]])
def test_invalid_bounds_even_without_points(bounds):
    with pytest.raises(ValueError, match="bounds"):
        bg.voronoi_cells(np.empty((0, 2)), bounds)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e-61, 1e61])
def test_coordinate_contract(value):
    with pytest.raises(ValueError, match=r"points\[0, 1\]"):
        bg.voronoi_cells([[0, value]], BOX)
    with pytest.raises(ValueError, match=r"bounds\[3\]"):
        bg.voronoi_cells([[0, 0]], [0, 0, 1, value])


def test_invalid_point_shape():
    with pytest.raises(ValueError, match="points must have shape"):
        bg.voronoi_cells([1, 2], BOX)
