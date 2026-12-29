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
