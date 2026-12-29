import numpy as np
import pytest
import blood_geometry as bg


def test_frames_and_sphere():
    points = [[-179, 60, 300], [45, -80, 600000], [0, 0, -30]]
    xyz = bg.geodetic_to_ecef(points)
    np.testing.assert_allclose(bg.ecef_to_geodetic(xyz), points, atol=1e-8)
    np.testing.assert_allclose(bg.geodetic_to_cartesian(points), xyz)
    np.testing.assert_allclose(bg.enu_to_ecef(bg.ecef_to_enu(xyz, points[0]), points[0]), xyz, atol=1e-8)
    np.testing.assert_allclose(bg.ned_to_ecef(bg.ecef_to_ned(xyz, points[0]), points[0]), xyz, atol=1e-8)
    np.testing.assert_allclose(bg.ecef_to_geodetic([0, 0, 2], (1, 0)), [0, 90, 1])
    with pytest.raises(ValueError):
        bg.ecef_to_geodetic([0, 0, 0])
    with pytest.raises(ValueError):
        bg.geodesic_inverse([0, 0], [180, 0])


def test_geodesic_against_proj():
    geod = pytest.importorskip("pyproj").Geod(ellps="WGS84")
    rng = np.random.default_rng(42)
    a, b = rng.uniform([-180,-89], [180,89], (2,256,2))
    bearing, _, dist = geod.inv(*a.T, *b.T)
    d, az = bg.geodesic_inverse(a, b).T
    np.testing.assert_allclose(d, dist, rtol=0, atol=1e-4)
    np.testing.assert_allclose(az, bearing % 360, rtol=0, atol=1e-8)
    np.testing.assert_allclose(bg.geodesic_destination(a,az,d), b, rtol=0, atol=1e-8)
