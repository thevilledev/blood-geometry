"""Check compact input layouts against the original packed ABI."""
import numpy as np
import pytest

import blood_geometry as bg
from blood_geometry import _batch


def test_singleton_and_zero_stride_fields(monkeypatch):
    xyz = np.arange(60.).reshape(4, 5, 3)
    origin = np.broadcast_to([0., 1., 2.], (2, 1, 1, 3))
    axes = np.ones((1, 1, 1, 3))
    matrix = np.broadcast_to(np.eye(3, 4), (1, 4, 5, 3, 4))
    expected = _batch.evaluate("geo_transform_points3d", (3,), (matrix, (3, 4)), (xyz, (3,)))
    actual = bg.transform_points3d(matrix, xyz)
    assert actual.shape == (1, 4, 5, 3)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert bg.line_of_sight(origin, xyz, axes).shape == (2, 4, 5)
    assert bg.ray_plane(origin, xyz, axes, axes).shape == (2, 4, 5)
    assert bg.line_of_sight(origin[:, :0], xyz[:1], axes).shape == (2, 0, 5)

    # A library without either optional export must still work.
    lib = _batch._native.lib

    class PackedOnly:
        def __getattr__(self, name):
            if name.endswith(("_shared", "_broadcast")):
                raise AttributeError(name)
            return getattr(lib, name)

    monkeypatch.setattr(_batch._native, "lib", PackedOnly())
    previous = bg.transform_points3d(matrix, xyz)
    np.testing.assert_array_equal(actual.view(np.uint64), previous.view(np.uint64))


def test_broadcast_shape_and_error_positions():
    with pytest.raises(ValueError):
        bg.transform_points2d(np.ones((2, 2, 3)), np.ones((3, 2)))
    with pytest.raises(ValueError, match="flat index 1$"):
        bg.transform_vectors2d(np.broadcast_to([[1, np.nan, 0], [0, 1, 0]], (5, 2, 3)),
                               np.ones((5, 2)))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("kind", ["points", "vectors"])
def test_matrix_rows_against_packed(d, kind):
    rng = np.random.default_rng(42)
    name = f"transform_{kind}{d}d"
    for a, b in [((8195,), (8195,)), ((37, 1, 3, 1), (5, 1, 17)), ((97, 109), ())]:
        m = rng.normal(size=a + (d, d+1))[..., ::-1]
        x = rng.normal(size=b + (d,)).astype(">f4")
        m.setflags(write=False)
        x.setflags(write=False)
        expected = _batch.evaluate("geo_" + name, (d,), (m, (d, d+1)), (x, (d,)))
        actual = getattr(bg, name)(m, x)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_matrix_grid_error_order():
    m = np.broadcast_to(np.eye(3, 4), (5, 1, 3, 4)).copy()
    x = np.zeros((1, 4097, 3))
    m[1, 0, 0, 0] = 2
    x[0, 15, 0] = 1e308
    m[3, 0, 2, 3] = np.inf
    with pytest.raises(ValueError, match=f"flat index {3*4097*15+11}$"):
        bg.transform_vectors3d(m, x)
    m[3, 0, 2, 3] = 0
    with pytest.raises(ValueError, match="at row 4112$"):
        bg.transform_points3d(m, x)


@pytest.mark.parametrize("mask", range(16))
def test_plane_rows_against_packed(mask):
    rng = np.random.default_rng(42)
    args = [rng.normal(size=((31, 1, 3) if mask & (1 << i) else (1, 151, 3)))
            for i in range(4)]
    args[1][0, 0] = 0
    args[2][0, 0] = args[0][0, 0]
    args[3] = args[3].astype(">f8")[..., ::-1]
    expected = _batch.evaluate("geo_ray_plane", (), *((a, (3,)) for a in args))
    actual = bg.ray_plane(*args)
    assert actual.shape == expected.shape and actual.dtype == np.float64
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_per_plane_first_error():
    rays = np.ones((3, 1, 3))
    normals = np.ones((1, 4099, 3))
    normals[0, 4097] = 0
    rays[2, 0, 0] = np.inf
    with pytest.raises(ValueError, match=f"flat index {2*4099*12}$"):
        bg.ray_plane(rays, [1, 0, 0], [1, 1, 1], normals)
    rays[2, 0, 0] = 1
    with pytest.raises(ValueError, match="at row 4097$"):
        bg.ray_plane(rays, [1, 0, 0], [1, 1, 1], normals)
