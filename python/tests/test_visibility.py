import numpy as np
import pytest
import blood_geometry as bg


def test_observer():
    np.testing.assert_allclose(bg.look_angles([0,0,0],[6378237,0,0]),[0,90,100])
    np.testing.assert_array_equal(bg.line_of_sight([1,0,0],[[2,0,0],[-2,0,0]],[1,1,1]), [True,False])
    np.testing.assert_allclose(bg.visibility_windows([0,2,4], [-1,1,-1]), [[1,3]])


def test_limb_clipping_and_misses():
    origin, aim, axes = [0,0,2], [0,0,-1], [1,1,1]
    assert np.isnan(bg.ground_intercept(origin,origin,axes)).all()
    points = bg.sensor_footprint(origin, aim, axes, [.1,1.], samples=32)
    assert points.shape == (2,32,3)
    np.testing.assert_allclose(np.linalg.norm(points,axis=-1),1)
    np.testing.assert_allclose(points[1,:,2],.5,atol=1e-7)
    assert np.all(points[0,:,2] > .9)
    with pytest.raises(ValueError):
        bg.sensor_footprint(origin,origin,axes,.1)


def test_shared_visibility_matches_broadcast_at_tangency():
    start = np.array([-2., 1., 0.])
    axes = np.ones(3)
    targets = np.empty((2, 4097, 3), dtype=">f8")[:, ::-1]
    targets[:] = (2., 1., 0.)
    targets[0, :, 1] += np.arange(-2048, 2049) * np.finfo(float).eps
    targets[1] = np.random.default_rng(42).normal(size=(4097, 3))
    targets[1, :3] = [start, [1e100, 1, 0], [1e-100, 0, 0]]
    targets.setflags(write=False)
    actual = bg.line_of_sight(start, targets, axes)
    packed = bg.line_of_sight(start[None, None], targets, axes)
    assert actual.dtype == np.bool_ and actual.shape == targets.shape[:-1]
    np.testing.assert_array_equal(actual.view(np.uint8), packed.view(np.uint8))
    assert actual[0, 2048] and not actual[0, 0]
    assert bg.line_of_sight(start, start, axes).shape == ()
    assert bg.line_of_sight(start, targets[:, :0], axes).shape == (2, 0)


def test_shared_visibility_preserves_first_error():
    targets = np.zeros((8195, 3))
    start, axes = [0, 2, 0], [0.1, 1, 1]
    targets[4100, 0] = 1e308
    targets[8194, 2] = np.inf
    with pytest.raises(ValueError, match=f"flat index {8194*9+5}$"):
        bg.line_of_sight(start, targets, axes)
    targets[8194, 2] = 0
    with pytest.raises(ValueError, match="at row 4100$"):
        bg.line_of_sight(start, targets, axes)
