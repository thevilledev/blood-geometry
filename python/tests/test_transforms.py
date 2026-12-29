import numpy as np
import pytest

import blood_geometry as bg


@pytest.mark.parametrize("d", [2, 3])
def test_affine(d):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(8, d, d+1))
    p = rng.normal(size=(8, d))[::-1]
    inv = getattr(bg, f"inverse{d}d")(a)
    identity = getattr(bg, f"compose{d}d")(inv, a)
    points = getattr(bg, f"transform_points{d}d")
    vectors = getattr(bg, f"transform_vectors{d}d")
    np.testing.assert_allclose(points(identity, p), p, atol=1e-12)
    np.testing.assert_allclose(points(a, p), vectors(a, p) + a[..., -1])
    assert points(a[0], np.empty((0, d))).shape == (0, d)
    with pytest.raises(ValueError):
        points(a, np.nan * p)


def test_quaternions():
    q = bg.slerp([0, 0, 0, 1], [0, 0, 2, 0], [0, .5, 1])
    np.testing.assert_allclose(bg.quaternion_matrix(q[1]), [[0,-1,0],[1,0,0],[0,0,1]], atol=1e-14)
    with pytest.raises(ValueError):
        bg.quaternion_matrix([0, 0, 0, 0])


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("kind", ["points", "vectors"])
def test_shared_affine_matches_broadcast(d, kind):
    fn = getattr(bg, f"transform_{kind}{d}d")
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(d, d+1))[:, ::-1]
    src = rng.normal(size=(3, 4097, d)).astype(">f4")[:, ::-1]
    src.setflags(write=False)
    actual = fn(matrix, src)
    packed = fn(matrix[None, None], src)
    assert actual.shape == src.shape and actual.dtype == np.float64
    np.testing.assert_array_equal(actual.view(np.uint64), packed.view(np.uint64))
    assert fn(matrix, src[0, 0]).shape == (d,)
    assert fn(matrix, np.empty((2, 0, d))).shape == (2, 0, d)


def test_shared_affine_preserves_first_error():
    matrix = np.eye(3, 4) * 2
    src = np.zeros((8195, 3))
    src[4100, 0] = 1e308
    src[8194, 2] = np.inf
    with pytest.raises(ValueError, match=f"flat index {8194*15+14}$"):
        bg.transform_points3d(matrix, src)
    src[8194, 2] = 0
    with pytest.raises(ValueError, match="at row 4100$"):
        bg.transform_points3d(matrix, src)
