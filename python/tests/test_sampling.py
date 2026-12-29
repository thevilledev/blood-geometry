import pickle

import numpy as np
import pytest

import blood_geometry as bg


def test_neighbors_and_shared_edge_ties_in_mixed_winding():
    vertices = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    triangles = np.array([[0, 1, 2], [0, 3, 2]], dtype=np.uint32)
    mesh = bg.TriMesh2D(vertices, triangles)
    vertices[:] = 99
    triangles[:] = 0
    assert mesh.neighbors.tolist() == [[-1, 1, -1], [-1, 0, -1]]
    assert mesh.neighbors.dtype == np.int64
    for array in (mesh.vertices, mesh.triangles, mesh.neighbors):
        assert not array.flags.writeable
    x = 0.5
    queries = [[0, 0], [1, 1], [x, x], [x, np.nextafter(x, 1)], [x, np.nextafter(x, 0)]]
    samples = mesh.locate(queries)
    assert samples.face.tolist() == [0, 0, 0, 1, 0]
    assert samples.face.dtype == np.int64
    np.testing.assert_array_equal(samples.barycentric[2], [0.5, 0, 0.5])


def test_plane_recovery_and_batched_queries(rng):
    xy = np.vstack((rng.random((1000, 2)), [[0, 0], [0, 1], [1, 0], [1, 1]]))
    mesh = bg.TriMesh2D(xy, bg.delaunay(xy))
    points = rng.uniform(-0.2, 1.2, size=(100, 100, 2))[:, ::-1]
    samples = mesh.locate(points)
    valid = ((points >= 0) & (points <= 1)).all(axis=-1)
    np.testing.assert_array_equal(samples.valid, valid)
    assert samples.barycentric.shape == (100, 100, 3)
    assert np.all(samples.face[~valid] == -1)
    assert np.all(samples.barycentric[~valid] == 0)
    assert np.all(samples.barycentric[valid] >= 0)
    np.testing.assert_allclose(samples.barycentric[valid].sum(axis=-1), 1.0, atol=1e-14)
    z = 2 * xy[:, 0] - 3 * xy[:, 1] + 4
    expected = 2 * points[..., 0] - 3 * points[..., 1] + 4
    height = samples.interpolate(mesh.triangles, z)
    np.testing.assert_allclose(height[valid], expected[valid], rtol=0.0, atol=1e-13)
    assert np.isnan(height[~valid]).all()
    np.testing.assert_allclose(mesh.interpolate(points, xy)[valid], points[valid], atol=1e-14)


def test_holes_are_masked_and_edges_are_included():
    xy, triangles = bg.triangulate_polygon(
        [[0, 0], [6, 0], [6, 6], [0, 6]], holes=[[[2, 2], [4, 2], [4, 4], [2, 4]]]
    )
    mesh = bg.TriMesh2D(xy, triangles)
    assert np.count_nonzero(mesh.neighbors == -1) == 8
    points = [[1, 1], [2, 3], [3, 3], [6, 4], [7, 7]]
    samples = mesh.locate(points)
    assert samples.valid.tolist() == [True, True, False, True, False]
    z = mesh.interpolate(points, xy[:, 1], fill_value=-100)
    np.testing.assert_allclose(z, [1, 3, -100, 4, -100])


def test_indexed_locator_matches_exhaustive_search_at_vertices_and_edges(rng):
    xy = rng.integers(0, 20, size=(60, 2))
    triangles = bg.delaunay(xy)
    rng.shuffle(triangles)
    mesh = bg.TriMesh2D(xy, triangles)
    points = np.vstack((xy, xy[triangles[:, :2]].mean(axis=1), rng.random((300, 2)) * 20))
    a, b, c = xy[triangles].transpose(1, 0, 2)
    q = points[:, None, :]
    valid = (bg.orient2d(a, b, q) >= 0) & (bg.orient2d(b, c, q) >= 0) & (bg.orient2d(c, a, q) >= 0)
    expected = np.where(valid.any(axis=1), valid.argmax(axis=1), -1)
    np.testing.assert_array_equal(mesh.locate(points).face, expected)


def test_uv_color_and_tensor_interpolation_is_shared_with_ray_hits():
    xy = np.array([[0, 0], [2, 0], [0, 2]], dtype=float)
    faces = [[0, 1, 2]]
    mesh = bg.TriMesh2D(xy, faces)
    bvh = bg.BVH(np.column_stack((xy, np.zeros(3))), faces)
    points = np.array([[0.5, 0.5], [2, 2]])
    planar = mesh.locate(points)
    hits = bvh.ray_cast(np.column_stack((points, np.ones(2))), [0, 0, -1])
    colors = np.eye(3, dtype=np.uint8) * 200
    tensor = np.stack((colors, colors + 1), axis=1)
    for result in (planar, hits):
        np.testing.assert_allclose(result.interpolate(faces, xy / 2)[0], [0.25, 0.25])
        rgb = result.interpolate(faces, colors)
        np.testing.assert_allclose(rgb[0], [100, 50, 50])
        assert np.isnan(rgb[1]).all()
        both = result.interpolate(faces, tensor, fill_value=-1)
        assert both.shape == (2, 2, 3)
        np.testing.assert_allclose(both[0, 1], rgb[0] + 1)
        assert np.all(both[1] == -1)


def test_empty_mesh_and_single_query_shapes():
    mesh = bg.TriMesh2D(np.empty((0, 2)), [])
    assert mesh.neighbors.shape == (0, 3)
    assert mesh.locate(np.empty((2, 0, 2))).face.shape == (2, 0)
    result = mesh.locate([0, 0])
    assert result.face.shape == () and result.face == -1
    assert result.barycentric.shape == (3,) and not result.valid
    assert np.isnan(mesh.interpolate([0, 0], [])).all()


def test_pickled_mesh_restores_read_only_geometry():
    mesh = bg.TriMesh2D([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
    restored = pickle.loads(pickle.dumps(mesh))
    for array in (restored.vertices, restored.triangles, restored.neighbors):
        assert not array.flags.writeable
    assert restored.locate([[0.5, 0.5], [1, 1]]).face.tolist() == [0, -1]


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e-61, 1e61])
def test_bad_coordinates(value):
    with pytest.raises(ValueError, match=r"vertices\[1, 0\]"):
        bg.TriMesh2D([[0, 0], [value, 1]], [])
    mesh = bg.TriMesh2D(np.empty((0, 2)), [])
    with pytest.raises(ValueError, match=r"queries\[0, 1, 0\]"):
        mesh.locate([[[0, 0], [value, 1]]])


def test_invalid_mesh_and_attributes():
    xy = [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0]]
    with pytest.raises(ValueError, match="zero area"):
        bg.TriMesh2D(xy, [[0, 1, 4]])
    with pytest.raises(ValueError, match="share an edge"):
        bg.TriMesh2D(xy, [[0, 1, 2], [0, 1, 3], [0, 2, 1]])
    with pytest.raises(ValueError, match="triangles"):
        bg.TriMesh2D(xy, [[0, 1, 5]])
    mesh = bg.TriMesh2D(xy, [[0, 1, 2]])
    with pytest.raises(ValueError, match="shape"):
        mesh.locate([1, 1, 1])
    with pytest.raises(ValueError, match="values"):
        mesh.interpolate([0, 0], 5)
    with pytest.raises(ValueError, match="triangles"):
        mesh.interpolate([0, 0], [1, 2])
