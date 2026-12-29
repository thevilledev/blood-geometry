"""Sample a terrain and reuse its vertex colors and UVs for a 3D ray hit."""

import numpy as np

import blood_geometry as bg


def main():
    # Projected metre offsets. The survey has a gap in its centre.
    shell = [[0, 0], [60, 0], [60, 60], [0, 60]]
    gap = [[20, 20], [40, 20], [40, 40], [20, 40]]
    vertices, triangles = bg.triangulate_polygon(shell, holes=[gap])
    mesh = bg.TriMesh2D(vertices, triangles)
    height = 50 + 0.1 * vertices[:, 0] - 0.2 * vertices[:, 1]
    uv = vertices / 60
    colors = np.column_stack((uv, 1 - uv[:, 0]))

    queries = [[12, 18], [30, 30], [40, 30], [75, 12]]
    samples = mesh.locate(queries)
    elevations = samples.interpolate(mesh.triangles, height)
    print("Inside the survey", samples.valid)
    print("Elevation (m)", elevations)
    np.testing.assert_array_equal(samples.valid, [True, False, True, False])
    np.testing.assert_allclose(elevations, [47.6, np.nan, 48, np.nan])

    # Pick the same terrain in 3D. A ray through the survey gap misses.
    terrain = bg.BVH(np.column_stack((vertices, height)), triangles)
    origins = np.column_stack((queries, np.full(len(queries), 100)))
    hits = terrain.ray_cast(origins, [0, 0, -1])
    print("RGB at hits", hits.interpolate(terrain.faces, colors)[hits.hit])
    print("UV at hits", hits.interpolate(terrain.faces, uv)[hits.hit])
    np.testing.assert_allclose(hits.position[:, 2], elevations)
    np.testing.assert_allclose(hits.interpolate(terrain.faces, uv), samples.interpolate(mesh.triangles, uv))


if __name__ == "__main__":
    main()
