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
