"""Median wall time of batched spatial operations, including NumPy marshalling."""

from statistics import median
from timeit import repeat

import numpy as np

import blood_geometry as bg


def measure(label, count, operation):
    operation()
    seconds = median(repeat(operation, number=1, repeat=5))
    print(f"{label:25s} {count:8d} {seconds*1000:10.3f} ms")


def main():
    n = 10_000
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(n, 3))
    affine = np.eye(3, 4)
    t = np.linspace(0, 100, n)
    observer = [0, 0, 2]
    axes = [1, 1, 1]
    measure("transform points", n, lambda: bg.transform_points3d(affine, xyz))
    measure("ray ellipsoid", n, lambda: bg.ray_ellipsoid(observer, xyz, [0, 0, 0], axes))
    measure("inverse geodesy", n, lambda: bg.ecef_to_geodetic(xyz, (1, 0)))
    measure("natural spline", n, lambda: bg.cubic_spline(t, xyz[:, 0], t))
    measure("resample track", n, lambda: bg.resample_track(t, xyz, t))
    measure("two-body propagation", n, lambda: bg.propagate_two_body([1, 0, 0, 0, 1, 0], t, 1))
    measure("visibility", n, lambda: bg.line_of_sight(observer, xyz, axes))

    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    grid = [(square + [i, j], []) for i in range(50) for j in range(50)]
    points = rng.uniform(0, 50, (n, 2))
    index = bg.PolygonIndex(grid)
    measure("build polygon index", len(grid), lambda: bg.PolygonIndex(grid))
    measure("one-shot spatial join", n, lambda: bg.spatial_join(points, grid))
    measure("reused polygon index", n, lambda: index.query(points))
    a = [(square, [])]
    b = [(square + 0.5, [])]
    measure("polygon intersection", 1, lambda: bg.polygon_intersection(a, b))


if __name__ == "__main__":
    main()
