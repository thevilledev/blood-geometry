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


@pytest.mark.parametrize("rotate", [bg.inertial_to_fixed, bg.fixed_to_inertial])
def test_paired_frames_match_packed(rotate):
    rng = np.random.default_rng(42)
    state = rng.normal(size=(8195, 6)).astype(">f8")[:, ::-1]
    angles = rng.uniform(-0.78, 0.78, size=len(state))
    angles[-3:] = [np.pi/4, -1e90, -0.0]
    state[0] = -0.0
    angles[0] = 0.0
    for a in (state, angles):
        a.setflags(write=False)
    for rate in (0., -.012):
        expected = rotate(state, angles, np.full(len(angles), rate))
        actual = rotate(state, angles, rate)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert rotate(state[:0], angles[:0], 1.).shape == (0, 6)
    assert rotate(state[0], 0., 1.).shape == (6,)


def test_paired_frame_error_order():
    state = np.ones((8195, 6))
    state[4097, 0] = 1e308
    angles = np.zeros(len(state))
    angles[8192] = np.inf
    with pytest.raises(ValueError, match="flat index 7$"):
        bg.inertial_to_fixed(state, angles, np.nan)
    with pytest.raises(ValueError, match=f"flat index {8192*8+6}$"):
        bg.inertial_to_fixed(state, angles, 2.)
    angles[8192] = 0.
    with pytest.raises(ValueError, match="at row 4097$"):
        bg.inertial_to_fixed(state, angles, 2.)


def test_dense_samples_preserve_epoch_and_invariants():
    rv = np.array([7000., -550., 1100., .5, 7.7, 1.2])
    mu = 398600.4418
    t = np.linspace(-12., 12., 4097, dtype=">f8")[::-1]
    t[41] = t[40]
    t.setflags(write=False)
    reference = bg.propagate_two_body(rv, t, mu, dense=False)
    states = bg.propagate_two_body(rv, t, mu, dense=True)
    assert states.shape == (4097, 6) and states.dtype == np.float64
    np.testing.assert_array_equal(states[2048], rv)
    np.testing.assert_array_equal(states[41], states[40])
    np.testing.assert_allclose(states, reference, rtol=0., atol=1e-9)
    p, v = states[:, :3], states[:, 3:]
    energy = .5 * np.sum(v*v, axis=1) - mu/np.linalg.norm(p, axis=1)
    np.testing.assert_allclose(energy, energy[2048], rtol=1e-13)
    momentum = np.cross(p, v)
    np.testing.assert_allclose(momentum, np.broadcast_to(momentum[2048], momentum.shape),
                               rtol=1e-13)


@pytest.mark.parametrize("speed", [1., 1.3, 2.])
def test_dense_fallback_and_errors(speed):
    state = [1., 0., 0., 0., speed, 0.]
    times = np.arange(4099, dtype=float)
    expected = bg.propagate_two_body(state, times, 1., dense=False)
    actual = bg.propagate_two_body(state, times, 1., dense=True)
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    assert bg.propagate_two_body(state, times[:0], 1., dense=True).shape == (0, 6)
    times[3100] = np.nan
    with pytest.raises(ValueError, match=f"flat index {3100*8+6}$"):
        bg.propagate_two_body(state, times, -1., dense=True)
    with pytest.raises(ValueError, match="at row 0$"):
        bg.propagate_two_body(state, times[:40], 0., dense=True)


def test_dense_retries_smaller_blocks_and_preserves_input_order():
    rv = np.array([1., 0., 0., 0., 1., 0.])
    times = np.linspace(-.08, .08, 4191).reshape(3, -1)[:, ::-1]
    expected = bg.propagate_two_body(rv, times, 1., dense=False)
    actual = bg.propagate_two_body(rv, times, 1., dense=True)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=5e-14)


def test_repeated_angles_follow_mutation_and_new_states():
    angles = np.linspace(-0.2, 0.7, 8195)
    states = np.arange(6. * angles.size).reshape(-1, 6)
    for i, rotate in enumerate((bg.inertial_to_fixed, bg.fixed_to_inertial) * 2):
        states[:, 2] *= -1
        if i == 2:
            angles[[1, 8194]] = [-0., 2.]
        rate = 0.05 * i
        expected = rotate(states, angles, np.full(len(angles), rate))
        actual = rotate(states, angles, rate)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        actual.fill(np.nan)
    angles[4099] = np.inf
    with pytest.raises(ValueError, match=f"flat index {4099*8+6}$"):
        bg.fixed_to_inertial(states, angles, 1.)


def test_rotation_factors_are_readonly_and_release_with_angles():
    import gc
    import weakref
    from blood_geometry import _native, _orbits

    if not hasattr(_native.lib, "geo_rotation_grid_scratch"):
        pytest.skip("older native library")
    angles = np.arange(512, dtype=float)
    owner = weakref.ref(angles)
    bg.inertial_to_fixed(np.ones((512, 6)), angles, 0.)
    factors = _orbits._angles.lookup(angles, 3)
    assert factors is not None and not factors.flags.writeable
    grid = weakref.ref(factors)
    del factors, angles
    gc.collect()
    assert owner() is None and grid() is None


@pytest.mark.parametrize("speed", [1., 1.05, np.sqrt(2.), 1.7])
def test_repeated_epochs_recompute_states_and_reject_changed_keys(speed):
    times = np.linspace(-4, 4, 4101)[::-1]
    times[:3] = [-0., np.pi, 2*np.pi]
    rv = np.array([1., -0., 0., 0., speed, 0.])

    def check(mu):
        expected = bg.propagate_two_body(rv, times, np.full(times.shape, mu))
        actual = bg.propagate_two_body(rv, times, mu, dense=False)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        actual.fill(np.inf)

    check(1.)
    rv *= -1
    check(1.)
    times[[2, 4100]] = [0.1, -0.5]
    check(1.)
    check(1.)
    rv[4] = np.nextafter(rv[4], -np.inf)
    check(1.)
    check(1.)
    check(1.2)
    check(1.2)
    times[3073] = np.inf
    with pytest.raises(ValueError, match=f"flat index {3073*8+6}$"):
        bg.propagate_two_body(rv, times, -1.)


def test_phase_grid_does_not_keep_times_alive_or_serve_dense_queries():
    import gc
    import weakref
    from blood_geometry import _native, _orbits

    if not hasattr(_native.lib, "geo_orbit_grid_scratch"):
        pytest.skip("older native library")
    times = np.linspace(-0.02, 0.02, 4097)
    state = [1., 0., 0., 0., 1., 0.]
    bg.propagate_two_body(state, times, 1., dense=True)
    assert _orbits._epochs.lookup(times, 4, 2) is None
    bg.propagate_two_body(state, times, 1., dense=False)
    terms = _orbits._epochs.lookup(times, 4, 2)
    assert terms is not None and not terms.flags.writeable
    grid, owner = weakref.ref(terms), weakref.ref(times)
    del terms, times
    gc.collect()
    assert owner() is None and grid() is None


@pytest.mark.parametrize("length,speed", [(1., 1.), (7000., 7.5), (1e-50, 1e30), (1e50, 1e-30)])
def test_automatic_sampling_matches_scaled_independent_solves(length, speed):
    rng = np.random.default_rng(22)
    mu = length * speed**2
    for radial, alpha in [(-.124, .876), (0., 1.), (.124, 1.124)]:
        axes = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        v = radial * axes[0] + np.sqrt(2. - alpha - radial**2) * axes[1]
        state = np.r_[length * axes[0], speed * v]
        period = 2*np.pi / alpha**1.5
        for center in (0., -period, period/2, period - .011):
            offsets = np.linspace(.0078125, -.0078125, 1025)
            rng.shuffle(offsets)
            times = (center + offsets) * (length / speed)
            times[10] = times[9]
            expected = bg.propagate_two_body(state, times, np.full_like(times, mu))
            exact = bg.propagate_two_body(state, times, mu, dense=False)
            np.testing.assert_array_equal(exact.view(np.uint64), expected.view(np.uint64))
            actual = bg.propagate_two_body(state, times, mu)
            error = np.abs(actual - expected).reshape(-1, 2, 3).max(axis=(0, 2))
            assert np.all(error / [length, speed] < 5e-14)
            if center == 0.:
                np.testing.assert_array_equal(actual[times == 0.][0], state)


def test_automatic_sampling_rechecks_unsampled_times_and_preserves_errors():
    state = [1., -0., 0., 0., 1., 0.]
    times = np.linspace(-2., 2., 16385)
    times[500] = 2*np.pi
    y = bg.propagate_two_body(state, times, 1.)
    np.testing.assert_allclose(y[:, 0], np.cos(times), rtol=0., atol=5e-14)
    np.testing.assert_allclose(y[:, 1], np.sin(times), rtol=0., atol=5e-14)
    np.testing.assert_array_equal(y[8192].view(np.uint64), np.asarray(state).view(np.uint64))
    times[123] = np.nan
    with pytest.raises(ValueError, match=f"flat index {123*8+6}$"):
        bg.propagate_two_body(state, times, 1.)


@pytest.mark.parametrize("reverse", [False, True])
def test_wide_arc_sampling_matches_independent_states(reverse):
    rv = np.array([7000., -550., 1100., .5, 7.7, 1.2])
    mu = 398600.4418
    t = np.linspace(0, 5400, 10000)
    if reverse:
        t = -t[::-1]
    ref = bg.propagate_two_body(rv, t, mu, dense=False)
    actual = bg.propagate_two_body(rv, t.view(), mu)
    radius = np.linalg.norm(rv[:3])
    units = np.repeat([radius, np.sqrt(mu/radius)], 3)
    assert np.max(np.abs(actual - ref)/units) < 5e-14
    assert actual[t == 0].tobytes() == rv.tobytes()
    # An outlier outside the sampled windows must still trigger a retry.
    t[3999] = 3e6
    mixed = bg.propagate_two_body(rv, t.view(), mu)
    exact = bg.propagate_two_body(rv, t.view(), mu, dense=False)
    assert np.max(np.abs(mixed - exact)/units) < 5e-14
    assert mixed[3999].tobytes() == exact[3999].tobytes()
