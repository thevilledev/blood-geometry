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
