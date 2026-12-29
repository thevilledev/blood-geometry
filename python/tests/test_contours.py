import numpy as np
import pytest

import blood_geometry as bg


XY = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)


def test_unsorted_levels_and_shared_edge_interpolation():
    xy = np.asfortranarray(XY)
    xy.setflags(write=False)
    heights = np.array([0, 3, 3, 0], dtype=np.float32)
    offsets, lines = bg.contour_segments(xy, FACES, heights, [2, -1, 1, 2])
    assert offsets.dtype == np.uint64 and offsets.tolist() == [0, 2, 2, 4, 6]
    assert lines.dtype == np.float64 and lines.shape == (6, 2, 2)
    np.testing.assert_array_equal(lines[:2], lines[4:])
    for start, z in [(0, 2), (2, 1)]:
        pair = lines[start:start + 2]
        np.testing.assert_allclose(pair[..., 0], 10 * z / 3)
        assert pair[0, 1].tobytes() == pair[1, 0].tobytes()


def test_arbitrary_projected_plane_and_mixed_winding(rng):
    xy = rng.random((300, 2)) * 100 + [422_000, 6_741_000]
    tris = bg.delaunay(xy)
    tris[::2] = tris[::2, ::-1]
    slope = np.array([0.3, -0.5])
    z = (xy - xy[0]) @ slope
    levels = np.linspace(z.min() - 1, z.max() + 1, 31)[::-1]
    offsets, lines = bg.contour_segments(xy, tris, z, levels)
    assert offsets[1] == 0 and offsets[-1] == offsets[-2] == len(lines)
    assert len(lines) > 300
    for i, level in enumerate(levels):
        part = lines[offsets[i]:offsets[i + 1]]
        np.testing.assert_allclose((part - xy[0]) @ slope, level, rtol=0, atol=1e-9)
        assert np.all(np.any(part[:, 0] != part[:, 1], axis=1))


@pytest.mark.parametrize("heights", [[1, 0, 1, 2], [1, 2, 1, 2], [1, 1, 1, 2], [1, 0, 1, 1]])
def test_nonflat_faces_share_one_exact_contour_edge(heights):
    for faces in (FACES, FACES[::-1], FACES[:, ::-1]):
        offsets, lines = bg.contour_segments(XY, faces, heights, 1)
        assert offsets.tolist() == [0, 1]
        assert sorted(lines[0].tolist()) == [[0, 0], [10, 10]]


def test_vertex_touches_and_plateau_interiors_do_not_create_lines():
    for z in ([0, 1, 2, 1], [0, 0, 0, 0]):
        offsets, lines = bg.contour_segments(XY, FACES, z, [0, 2])
        assert offsets.tolist() == [0, 0, 0] and lines.shape == (0, 2, 2)
    offsets, lines = bg.contour_segments(XY[:3], FACES[:1], [-1e308, 0, 1e308], 0)
    assert sorted(lines[0].tolist()) == [[5, 5], [10, 0]]


def test_polygon_hole_splits_a_contour():
    xy, triangles = bg.triangulate_polygon(
        XY, holes=[[[3, 3], [7, 3], [7, 7], [3, 7]]]
    )
    offsets, lines = bg.contour_segments(xy, triangles, xy[:, 0], [5])
    assert offsets.tolist() == [0, len(lines)]
    np.testing.assert_allclose(lines[..., 0], 5)
    y = lines[..., 1]
    assert ((y.min(axis=1) >= 7) | (y.max(axis=1) <= 3)).all()
    assert np.abs(y[:, 1] - y[:, 0]).sum() == pytest.approx(6)


def test_empty_mesh_and_levels():
    for levels in ([], [1, 2]):
        offsets, lines = bg.contour_segments(np.empty((0, 2)), [], [], levels)
        assert offsets.tolist() == [0] * (len(levels) + 1)
        assert lines.shape == (0, 2, 2)


def test_invalid_inputs():
    heights = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="triangles"):
        bg.contour_segments(XY, [[0, 1, 4]], heights, [1])
    with pytest.raises(ValueError, match="nonzero-area"):
        bg.contour_segments(XY, [[0, 1, 1]], heights, [1])
    with pytest.raises(ValueError, match="at most two"):
        bg.contour_segments(XY, np.vstack((FACES, FACES[0])), heights, [1])
    with pytest.raises(ValueError, match="heights"):
        bg.contour_segments(XY, FACES, [0, 1], [1])
    with pytest.raises(ValueError, match="levels"):
        bg.contour_segments(XY, FACES, heights, [[1]])
    with pytest.raises(ValueError, match=r"levels\[1\]"):
        bg.contour_segments(XY, FACES, heights, [1, np.inf])
    with pytest.raises(ValueError, match=r"heights\[2\]"):
        bg.contour_segments(XY, FACES, [0, 1, np.nan, 3], [])
    bad = XY.copy()
    bad[1, 0] = 1e-70
    with pytest.raises(ValueError, match=r"vertices\[1, 0\]"):
        bg.contour_segments(bad, FACES, heights, [1])
