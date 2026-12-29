from collections import defaultdict

import numpy as np
import pytest

import blood_geometry as bg


QUAD = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
TETRA = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


def test_open_quad_incidence_and_loop():
    t = bg.mesh_topology(QUAD, FACES)
    assert isinstance(t, bg.MeshTopology)
    assert t.edges.dtype == t.edge_faces.dtype == t.face_components.dtype == t.loop_vertices.dtype == np.uint32
    assert t.edge_flags.dtype == t.vertex_flags.dtype == np.uint8
    assert t.edge_offsets.dtype == t.loop_offsets.dtype == np.uint64
    assert t.edges.tolist() == [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]]
    assert t.edge_offsets.tolist() == [0, 1, 3, 4, 5, 6]
    assert t.edge_faces.tolist() == [0, 0, 1, 1, 0, 1]
    assert t.boundary_edges.tolist() == [[0, 1], [0, 3], [1, 2], [2, 3]]
    assert t.face_components.tolist() == [0, 0]
    assert [loop.tolist() for loop in t.boundary_loops] == [[0, 1, 2, 3]]
    assert not t.non_manifold_vertices.size and not t.winding_conflicts.size
    assert not t.non_manifold_edges.size


def test_closed_reversed_and_inconsistent_winding():
    vertices = np.vstack(([0, 0, 0], np.eye(3)))
    for faces in (TETRA, TETRA[:, ::-1]):
        t = bg.mesh_topology(vertices, faces)
        assert not t.edge_flags.any() and not t.vertex_flags.any()
        assert t.boundary_loops == ()
        assert t.face_components.tolist() == [0, 0, 0, 0]
    faces = TETRA.copy()
    faces[0] = faces[0, ::-1]
    assert bg.mesh_topology(vertices, faces).winding_conflicts.tolist() == [[0, 1], [0, 2], [1, 2]]


def test_annulus_and_disconnected_triangle():
    vertices = np.vstack([QUAD, QUAD * 0.5 + [0.25, 0.25, 0], QUAD[:3] + 4])
    faces = [[8, 9, 10]]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    t = bg.mesh_topology(vertices, faces)
    assert [loop.tolist() for loop in t.boundary_loops] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10]]
    assert t.face_components.tolist() == [0] + [1] * 8


def test_non_manifold_edges_and_disconnected_fans():
    vertices = np.vstack((QUAD, [[0, 0, 1]]))
    t = bg.mesh_topology(vertices, [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    assert t.non_manifold_edges.tolist() == [[0, 1]]
    assert t.non_manifold_vertices.tolist() == [0, 1]
    assert t.face_components.tolist() == [0, 0, 0]
    assert t.boundary_loops == () and len(t.boundary_edges) == 6
    bowtie = bg.mesh_topology(vertices, [[0, 1, 2], [0, 3, 4]])
    assert bowtie.non_manifold_vertices.tolist() == [0]
    assert bowtie.face_components.tolist() == [0, 1]
    assert not bowtie.non_manifold_edges.size and not bowtie.boundary_loops


def test_incidence_and_shading_against_direct_sums():
    rng = np.random.default_rng(42)
    vertices = rng.normal(size=(90, 3))
    faces = np.array([rng.choice(len(vertices), 3, replace=False) for _ in range(300)])
    incidence = defaultdict(list)
    for i, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, 1)):
            incidence[min(a, b), max(a, b)].append(i)
    t = bg.mesh_topology(vertices, faces)
    assert list(map(tuple, t.edges)) == sorted(incidence)
    for i, pair in enumerate(t.edges):
        assert t.edge_faces[t.edge_offsets[i] : t.edge_offsets[i + 1]].tolist() == incidence[tuple(pair)]

    a, b, c = vertices[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    sums = np.zeros_like(vertices)
    for column in faces.T:
        np.add.at(sums, column, cross)
    lengths = np.linalg.norm(sums, axis=1, keepdims=True)
    expected = sums / np.where(lengths > 0, lengths, 1)
    np.testing.assert_allclose(bg.vertex_normals(vertices, faces), expected, atol=1e-14)
    np.testing.assert_allclose(bg.vertex_normals(vertices, faces[:, ::-1]), -expected, atol=1e-14)


@pytest.mark.parametrize("scale", [1e-240, 1.0, bg.MAX_COORD])
def test_shading_at_tiny_and_large_scales(scale):
    vertices = np.vstack((QUAD * scale, np.zeros(3)))
    expected = [[0, 0, 1]] * 4 + [[0, 0, 0]]
    np.testing.assert_array_equal(bg.vertex_normals(vertices, FACES), expected)
    np.testing.assert_array_equal(bg.vertex_normals(vertices, [[0, 1, 4]]), np.zeros_like(vertices))


def test_empty_arrays():
    empty = np.empty((0, 3))
    result = bg.mesh_topology(empty, [])
    assert result.edges.shape == (0, 2)
    assert result.edge_offsets.tolist() == result.loop_offsets.tolist() == [0]
    assert not result.boundary_loops
    assert bg.vertex_normals(empty, []).shape == (0, 3)
    np.testing.assert_array_equal(bg.vertex_normals(QUAD, []), np.zeros_like(QUAD))


@pytest.mark.parametrize("operation", [bg.vertex_normals, bg.mesh_topology])
def test_bad_mesh_inputs(operation):
    with pytest.raises(ValueError, match="distinct"):
        operation(QUAD, [[0, 1, 0]])
    with pytest.raises(ValueError, match="refers to point"):
        operation(QUAD, [[0, 1, 4]])
    with pytest.raises(ValueError, match="shape"):
        operation(QUAD, [[0, 1]])
    with pytest.raises(ValueError, match="shape"):
        operation(QUAD[:, :2], FACES)
    for value in (np.nan, np.inf, 1e61):
        bad = QUAD.copy()
        bad[2, 1] = value
        with pytest.raises(ValueError, match=r"vertices\[2, 1\]"):
            operation(bad, FACES)


def test_reversed_face_copies_cancel_even_with_different_first_corners():
    vertices = [[8, 4, 5], [3, 1, 9], [7, 6, 4]]
    np.testing.assert_array_equal(bg.vertex_normals(vertices, [[0, 1, 2], [2, 1, 0]]), np.zeros((3, 3)))
