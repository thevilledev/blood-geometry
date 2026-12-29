"""Pick a triangle and interpolate a smooth rendering normal at the hit."""

import numpy as np

import blood_geometry as bg


def main():
    # A tent roof with an open base. Each side shares its indices with its neighbors.
    vertices = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    topology = bg.mesh_topology(vertices, faces)
    assert topology.boundary_loops[0].tolist() == [0, 1, 2, 3]
    assert not topology.winding_conflicts.size
    normals = bg.vertex_normals(vertices, faces)

    # Orthographic camera looking straight down. The second ray misses.
    hits = bg.BVH(vertices, faces).ray_cast([[0.25, -0.5, 2], [2, 2, 2]], [0, 0, -1])
    assert hits.hit.tolist() == [True, False]
    for i in np.flatnonzero(hits.hit):
        corners = faces[hits.face[i]]
        weights = hits.barycentric[i]
        position = hits.position[i]
        np.testing.assert_allclose(weights @ vertices[corners], position)
        normal = weights @ normals[corners]
        length = np.linalg.norm(normal)
        if length > 0:
            normal /= length
        print(f"face {hits.face[i]}  position {position}  shading normal {normal}")


if __name__ == "__main__":
    main()
