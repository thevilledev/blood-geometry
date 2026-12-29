"""Fit a sloping patch of surveyed ground and estimate local surface normals."""

import numpy as np

from blood_geometry import fit_plane, point_normals


def main():
    x, y = np.meshgrid(np.arange(16), np.arange(12))
    z = 120 + 0.2 * x - 0.1 * y
    points = np.column_stack((500_000 + x.ravel(), 6_700_000 + y.ravel(), z.ravel()))
    plane = fit_plane(points)
    signed_offsets = (points - plane.centroid) @ plane.normal
    normals, valid = point_normals(points, k=12)
    print("Center (m)", plane.centroid)
    print("Unit normal", plane.normal)
    print("RMS residual (m)", plane.rms)
    print("Valid local normals", valid.sum(), "of", len(valid))
    assert np.max(np.abs(signed_offsets)) < 1e-10
    assert valid.all()
    np.testing.assert_allclose(normals @ plane.normal, 1.0, atol=1e-12)


if __name__ == "__main__":
    main()
