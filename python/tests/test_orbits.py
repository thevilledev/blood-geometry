import numpy as np
import pytest
import blood_geometry as bg


def test_circular_and_frames():
    rv = [1,0,0,0,1,0]
    t = np.linspace(-4*np.pi,4*np.pi,201)
    states = bg.propagate_two_body(rv,t,1)
    np.testing.assert_allclose(states[:,0],np.cos(t),atol=2e-14)
    np.testing.assert_allclose(states[:,1],np.sin(t),atol=2e-14)
    fixed = bg.inertial_to_fixed(states,t,1)
    np.testing.assert_allclose(fixed[:,3:],0,atol=3e-14)
    np.testing.assert_allclose(bg.fixed_to_inertial(fixed,t,1),states,atol=1e-14)
    np.testing.assert_allclose(bg.rtn_matrix(rv),np.eye(3))
    np.testing.assert_allclose(bg.orbital_apsides(2,1),[1,np.inf])
    with pytest.raises(ValueError):
        bg.propagate_two_body(rv,1,0)


@pytest.mark.parametrize("e", [0.0, .8, 1, 1.4])
def test_conics_against_integration(e):
    integrate = pytest.importorskip("scipy.integrate")
    mu = 398600.4418
    rv = bg.elements_to_state([12000,e,1.3,1,.2,.3],mu)
    rebuilt = bg.elements_to_state(bg.state_to_elements(rv,mu),mu)
    np.testing.assert_allclose(rebuilt,rv,rtol=1e-12,atol=1e-10)
    times = np.linspace(0,2000,11)
    def rhs(t,state):
        r = state[:3]
        return np.r_[state[3:],-mu*r/np.linalg.norm(r)**3]
    ref = integrate.solve_ivp(rhs,(0,2000),rv,method="DOP853",t_eval=times,rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(bg.propagate_two_body(rv,times,mu),ref.y.T,rtol=1e-10,atol=1e-8)


@pytest.mark.parametrize("e", [0.0, 0.08, 0.99, 1.0, 1.2])
def test_shared_state_matches_packed_rows(e):
    mu = 398600.4418
    state = bg.elements_to_state([12000, e, 1.3, 1, .2, .3], mu)
    t = np.linspace(-5000, 5000, 2050, dtype=">f8").reshape(41, 50).T[::-1]
    t.setflags(write=False)
    state.setflags(write=False)
    actual = bg.propagate_two_body(state, t, mu)
    expected = bg.propagate_two_body(state[None, None, :], t, np.full(t.shape, mu))
    assert actual.shape == t.shape + (6,)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert bg.propagate_two_body(state, np.empty((0, 2)), mu).shape == (0, 2, 6)
    np.testing.assert_array_equal(bg.propagate_two_body(state, 0, mu), state)


def test_orbit_batch_preserves_error_positions():
    state = [1, 0, 0, 0, 2, 0]
    with pytest.raises(ValueError, match="flat index 6$"):
        bg.propagate_two_body(state, [np.inf, 1.0], np.nan)
    with pytest.raises(ValueError, match="flat index 7$"):
        bg.propagate_two_body(state, [0.0, np.inf], np.nan)
    with pytest.raises(ValueError, match="flat index 22$"):
        bg.propagate_two_body(state, [[1.0, 2.0], [np.nan, 3.0]], -1)
    times = np.arange(850, dtype=float)
    times[[640, 301]] = 1e308
    with pytest.raises(ValueError, match="at row 301$"):
        bg.propagate_two_body(state, times, 4)
    with pytest.raises(ValueError, match="at row 301$"):
        bg.propagate_two_body(state, times, np.full(len(times), 4))
