import numpy as np
import pytest
import blood_geometry as bg


def test_roots_and_interpolation():
    np.testing.assert_allclose(bg.polynomial_root([1,0,-2], [[-2,0],[0,2]]), np.sqrt(2)*np.array([-1,1]))
    assert bg.lerp(1,3,.25) == 1.5
    assert bg.hermite(0,1,0,3,.5) == .125
    with pytest.raises(ValueError):
        bg.polynomial_root([1,0,1], [-1,1])
    with pytest.raises(ValueError):
        bg.cubic_spline([0,1], [1,2], [-1])


def test_scipy_spline():
    spline = pytest.importorskip("scipy.interpolate").CubicSpline
    x = np.array([0., .1, 1, 4, 5, 6])
    y = np.sin(x)
    q = np.linspace(0,6,40).reshape(4,10)[:,::-1]
    np.testing.assert_allclose(bg.cubic_spline(x,y,q), spline(x,y,bc_type="natural")(q), atol=1e-14)
