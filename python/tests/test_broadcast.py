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

    # A library without optional exports must still work.
    lib = _batch._native.lib

    class PackedOnly:
        def __getattr__(self, name):
            if name.endswith(("_shared", "_broadcast", "_scratch")):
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


@pytest.mark.parametrize("d", [2, 3])
def test_vector_rows_and_older_broadcast_library(monkeypatch, d):
    lib = _batch._native.lib

    class WithoutScratch:
        def __getattr__(self, name):
            if name.endswith("_scratch"):
                raise AttributeError(name)
            return getattr(lib, name)

    fn = getattr(bg, f"transform_vectors{d}d")
    for library in (lib, WithoutScratch()):
        monkeypatch.setattr(_batch._native, "lib", library)
        m = np.full((8195, d, d+1), -1.)
        m[0, 0, -1] = -0.
        x = np.zeros((8195, d))
        assert not fn(m, x).view(np.uint64).any()
        x[4097, 0] = 1e308
        m[4097, 0, 0] = 2.
        m[-1, -1, -1] = -np.inf
        index = 8194 * (d*(d+1)+d) + d*(d+1)-1
        with pytest.raises(ValueError, match=f"flat index {index}$"):
            fn(m, x)
        m[-1, -1, -1] = -1.
        with pytest.raises(ValueError, match="at row 4097$"):
            fn(m, x)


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


def test_ray_plane_overflow_and_parallel_inputs():
    origin = np.array([[-1e308, 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    direction = np.array([[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.]])
    point = np.array([[1e308, 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    normal = np.array([1., 0., 0.])
    args = (origin, direction, point, normal)
    expected = _batch.evaluate("geo_ray_plane", (), *((a, (3,)) for a in args))
    actual = bg.ray_plane(*args)
    assert np.isposinf(actual[0]) and np.isnan(actual[1]) and np.signbit(actual[2])
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    point[1, 2] = np.inf
    with pytest.raises(ValueError, match="flat index 20$"):
        bg.ray_plane(*args)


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


@pytest.mark.parametrize("mask", range(8))
def test_observer_rows_against_packed(mask):
    rng = np.random.default_rng(42)
    a, b, axes = [rng.normal(size=((31, 1, 3) if mask & (1 << i) else (1, 151, 3)))
                  for i in range(3)]
    axes = np.abs(axes) + .1
    a[0, 0], b[0, 0], axes[0, 0] = [-2, 1, 0], [2, 1, 0], [1, 1, 1]
    expected = _batch.evaluate("geo_line_of_sight", (), (a, (3,)), (b, (3,)), (axes, (3,)))
    actual = bg.line_of_sight(a, b, axes)
    assert actual.dtype == np.bool_ and actual[0, 0]
    np.testing.assert_array_equal(actual, expected.astype(bool))


def test_observer_rows_preserve_tangency_and_errors():
    count = 8195
    axes = np.random.default_rng(42).uniform(.25, 4., size=(count, 3))
    start = axes * [-2., 1., 0.]
    end = axes * [2., 1., 0.]
    end[:, 1] *= 1 + np.arange(-4097, 4098) * np.finfo(float).eps
    expected = _batch.evaluate("geo_line_of_sight", (), (start, (3,)), (end, (3,)), (axes, (3,)))
    np.testing.assert_array_equal(bg.line_of_sight(start, end, axes), expected.astype(bool))
    axes[4100, 2] = 0
    end[-1, 0] = np.inf
    with pytest.raises(ValueError, match=f"flat index {8194*9+3}$"):
        bg.line_of_sight(start, end, axes)
    end[-1, 0] = 1
    with pytest.raises(ValueError, match="at row 4100$"):
        bg.line_of_sight(start, end, axes)


def test_mixed_broadcast_calls_across_threads():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(1, 131, 3))
    origins = rng.normal(size=(127, 1, 3))
    axes = rng.uniform(.25, 2., size=(127, 1, 3))
    matrix = rng.normal(size=(127, 1, 3, 4))
    for a in (xyz, origins, axes, matrix):
        a.setflags(write=False)
    calls = [(bg.transform_points3d, matrix, xyz),
             (bg.ray_plane, origins, origins, xyz, xyz),
             (bg.line_of_sight, origins, xyz, axes)]
    expected = [fn(*args).tobytes() for fn, *args in calls]
    barrier = Barrier(len(calls))

    def check(offset):
        barrier.wait()
        for i in range(6):
            k = (offset + i) % len(calls)
            fn, *args = calls[k]
            assert fn(*args).tobytes() == expected[k]

    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        list(pool.map(check, range(len(calls))))
