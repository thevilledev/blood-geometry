import numpy as np
import pytest

import blood_geometry as bg


def test_projected_tile_edges_and_round_trip():
    limit = 85.0511287798066
    extent = 20037508.342789244
    world = bg.tile_bounds(0, 0, 0)
    np.testing.assert_array_equal(world, [-extent, -extent, extent, extent])
    points = np.array([[-180, -limit], [180, limit], [0, 0], [24.9384, 60.1699]])
    projected = bg.lonlat_to_mercator(points)
    np.testing.assert_array_equal(projected[:2].ravel(), world)
    np.testing.assert_array_equal(projected[2], [0, 0])
    np.testing.assert_allclose(bg.mercator_to_lonlat(projected), points, rtol=0, atol=1e-12)
    assert bg.tile_bounds(30, 12, 4)[2] == bg.tile_bounds(30, 13, 4)[0]
    assert bg.tile_bounds(30, 12, 4)[1] == bg.tile_bounds(30, 12, 5)[3]
    assert bg.lonlat_to_mercator(np.empty((0, 2))).shape == (0, 2)


def test_forward_inverse_and_scene_frames_match_proj():
    proj = pytest.importorskip("pyproj")
    points = np.array([[24.9384, 60.1699], [-74, 40.7], [151.21, -33.87], [0, 0],
                       [-180, -85.0511287798066], [180, 85.0511287798066]])
    forward = proj.Transformer.from_crs(4326, 3857, always_xy=True)
    expected = np.column_stack(forward.transform(*points.T))
    np.testing.assert_allclose(bg.lonlat_to_mercator(points), expected, atol=1e-7, rtol=0)
    heights = np.arange(len(points)) * 100
    xyz = bg.geodetic_to_ecef(np.column_stack((points, heights)))
    ecef = proj.Transformer.from_crs(4979, 4978, always_xy=True)
    np.testing.assert_allclose(xyz, np.column_stack(ecef.transform(*points.T, heights)), atol=1e-7, rtol=0)
    frame = proj.Transformer.from_pipeline(
        "+proj=topocentric +ellps=WGS84 +lon_0=24.9384 +lat_0=60.1699 +h_0=12"
    )
    enu = bg.ecef_to_enu(xyz, [24.9384, 60.1699, 12])
    np.testing.assert_allclose(enu, np.column_stack(frame.transform(*xyz.T)), atol=1e-7, rtol=0)


def test_split_crossings_and_endpoint_conventions():
    lines = np.array([[[179, 1], [-178, 4]], [[-178, 4], [179, 1]],
                      [[-180, 0], [179, 1]], [[180, 0], [-180, 1]], [[0, 0], [180, 0]]])
    offsets, parts = bg.split_antimeridian(lines)
    assert offsets.tolist() == [0, 2, 4, 5, 6, 7]
    np.testing.assert_array_equal(parts[:2], [[[179, 1], [180, 2]], [[-180, 2], [-178, 4]]])
    np.testing.assert_array_equal(parts[2:4], parts[:2][::-1, ::-1])
    assert np.all(np.abs(parts[:, 1, 0] - parts[:, 0, 0]) <= 180)
    assert bg.split_antimeridian(np.empty((0, 2, 2)))[1].shape == (0, 2, 2)


def test_clipping_preserves_row_order_direction_and_closed_contacts():
    lines = np.array([[[-1, 1], [1, -1]], [[4, 2], [0, 2]], [[1, 1], [1, 1]],
                      [[3, 0], [4, 4]], [[-2, -2], [4, 4]]], dtype=float)
    clipped, valid = bg.clip_lines(lines, [0, 0, 2, 2])
    assert valid.dtype == np.bool_
    assert valid.tolist() == [True, True, True, False, True]
    assert np.isnan(clipped[3]).all()
    np.testing.assert_allclose(clipped[valid], [[[0, 0], [0, 0]], [[2, 2], [0, 2]],
                                               [[1, 1], [1, 1]], [[0, 0], [2, 2]]], atol=1e-15)


def test_clipped_lines_match_shapely(rng):
    geom = pytest.importorskip("shapely.geometry")
    lines = rng.uniform(-5, 5, (500, 2, 2))
    bounds = [-1, -2, 3, 2]
    box = geom.box(*bounds)
    clipped, valid = bg.clip_lines(lines, bounds)
    for line, result, hit in zip(lines, clipped, valid):
        intersection = geom.LineString(line).intersection(box)
        assert hit == (not intersection.is_empty)
        if hit:
            np.testing.assert_allclose(result, np.asarray(intersection.coords), atol=1e-13)


@pytest.mark.parametrize("tile", [(31, 0, 0), (1, 2, 0), (0, -1, 0), (2, 0, 1.5), (1, 2**32, 1)])
def test_bad_tiles_never_wrap(tile):
    with pytest.raises(ValueError):
        bg.tile_bounds(*tile)


def test_invalid_domains():
    for point in ([180.01, 1], [0, 86], [np.nan, 0], [0, np.inf], [1, 2, 3]):
        with pytest.raises(ValueError):
            bg.lonlat_to_mercator(point)
    with pytest.raises(ValueError):
        bg.mercator_to_lonlat([20037509, 0])
    with pytest.raises(ValueError):
        bg.ecef_to_enu([1, 2, 3], [0, 91, 0])
    with pytest.raises(ValueError):
        bg.geodetic_to_ecef([0, 0, np.nan])
    with pytest.raises(ValueError):
        bg.clip_lines([[[0, 0], [1, 1]]], [1, 2, 0, 0])
    with pytest.raises(ValueError):
        bg.clip_lines([[[0, 0], [1, 1e-70]]], [0, 0, 1, 1])
    with pytest.raises(ValueError):
        bg.split_antimeridian([[0, 1], [2, 3]])
