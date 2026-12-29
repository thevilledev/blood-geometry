import numpy as np
import pytest
import blood_geometry as bg


def test_crossing_between_samples():
    t = [0,4]
    p = [[-2,0],[2,0]]
    s = [0,1.5,4]
    q = np.zeros((3,2))
    assert bg.closest_approach(t,p,s,q) == (2,0)
    np.testing.assert_allclose(bg.encounter_intervals(t,p,s,q,1), [[1,3]])
    np.testing.assert_allclose(bg.encounter_intervals(t,p,s,q,0), [[2,2]])
    assert bg.encounter_intervals(t,p,s,q+8,1).shape == (0,2)
    with pytest.raises(ValueError):
        bg.closest_approach(t,p,[5,6],p)


def test_quadratic_motion():
    t = np.array([0., .5, 2., 4.])
    p = np.column_stack((t,t*t,t*0))
    v, a = bg.track_derivatives(t, p)
    np.testing.assert_allclose(v[:,1], 2*t)
    np.testing.assert_allclose(a[:,1], 2)
    np.testing.assert_allclose(bg.resample_track(t,p,.25), [.25,.125,0])
    with pytest.raises(ValueError):
        bg.resample_track(t[::-1],p,.25)
