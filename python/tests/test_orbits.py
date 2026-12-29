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
