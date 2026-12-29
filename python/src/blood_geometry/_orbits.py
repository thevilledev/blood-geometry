from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._batch import check_result, evaluate
from ._grid import Grid

_angles = Grid()
_epochs = Grid()


def elements_to_state(elements: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Convert p, e, inclination, node, periapsis argument and true anomaly to Cartesian state."""
    return evaluate("geo_elements_to_state", (6,), (elements, (6,)), (mu, ()))


def state_to_elements(state: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Return semi-latus rectum, eccentricity and four angles in radians."""
    return evaluate("geo_state_to_elements", (6,), (state, (6,)), (mu, ()))


def propagate_two_body(
    state: ArrayLike, elapsed: ArrayLike, mu: ArrayLike, *, dense: bool | None = None,
) -> NDArray[np.float64]:
    """Sample a nonradial orbit at signed times relative to the input state epoch.

    By default, closely spaced times on mild ellipses may use local
    Taylor expansions. Set dense=False for bitwise agreement with
    independent solves, or dense=True to try local blocks on mixed grids.
    """
    state, elapsed, mu = np.asarray(state), np.asarray(elapsed), np.asarray(mu)
    # Older ABI 1 libraries selected with BLOOD_GEOMETRY_LIB only support
    # the packed export. Keep the general broadcasting path for them.
    if (
        state.shape == (6,)
        and mu.ndim == 0
        and all(a.dtype.kind in "fiu" for a in (state, elapsed, mu))
        and hasattr(_native.lib, "geo_propagate_two_body_series")
    ):
        out = np.empty(elapsed.shape + (6,), dtype=np.float64)
        symbol = "geo_propagate_two_body_series"
        args = (
            np.require(state, dtype=np.float64, requirements=["C", "A"]),
            np.require(elapsed, dtype=np.float64, requirements=["C", "A"]),
            float(mu),
        )
        if dense is None and elapsed.size >= 32 and hasattr(_native.lib, "geo_orbit_dense_candidate"):
            status, hint = _native.call("geo_orbit_dense_candidate", *args)
            dense = status == _native.OK and bool(hint[0])
        if dense and hasattr(_native.lib, "geo_propagate_two_body_dense_scratch"):
            symbol = "geo_propagate_two_body_dense_scratch"
        grid = None
        if (not dense and hasattr(_native.lib, "geo_orbit_grid_scratch")
                and hasattr(_native.lib, "geo_propagate_two_body_grid_scratch")):
            grid = _epochs.get(elapsed, 4, "geo_orbit_grid_scratch", *args, extra=2)
        if grid is None:
            code, info = _native.call(symbol, *args, out)
        else:
            code, info = _native.call("geo_propagate_two_body_grid_scratch", *args, grid, out)
            if info[1]:
                _epochs.invalidate(grid)
        check_result("geo_propagate_two_body", code, info)
        return out
    return evaluate("geo_propagate_two_body", (6,), (state, (6,)), (elapsed, ()), (mu, ()))


def orbital_apsides(p: ArrayLike, eccentricity: ArrayLike) -> NDArray[np.float64]:
    """Return periapsis and apoapsis distances, with infinity for open orbits."""
    return evaluate("geo_orbital_apsides", (2,), (p, ()), (eccentricity, ()))


def rtn_matrix(state: ArrayLike) -> NDArray[np.float64]:
    """Return the inertial to radial, transverse, normal rotation."""
    return evaluate("geo_rtn_matrix", (3, 3), (state, (6,)))


def _rotate(state, angle, rate, inverse):
    symbol = "geo_fixed_to_inertial" if inverse else "geo_inertial_to_fixed"
    state, angle, rate = np.asarray(state), np.asarray(angle), np.asarray(rate)
    if (
        state.shape == angle.shape + (6,)
        and rate.ndim == 0
        and all(a.dtype.kind in "fiu" for a in (state, angle, rate))
        and hasattr(_native.lib, "geo_rotating_scratch")
    ):
        out = np.empty(state.shape, dtype=np.float64)
        rv = np.require(state, dtype=np.float64, requirements=["C", "A"])
        a = np.require(angle, dtype=np.float64, requirements=["C", "A"])
        args = (int(inverse), rv, a, float(rate))
        grid = None
        if (hasattr(_native.lib, "geo_rotating_grid_scratch")
                and hasattr(_native.lib, "geo_rotation_grid_scratch")):
            grid = _angles.get(angle, 3, "geo_rotation_grid_scratch", a)
        if grid is None:
            code, info = _native.call("geo_rotating_scratch", *args, out)
        else:
            code, info = _native.call("geo_rotating_grid_scratch", *args, grid, out)
            if info[1]:
                _angles.invalidate(grid)
        check_result(symbol, code, info)
        return out
    return evaluate(symbol, (6,), (state, (6,)), (angle, ()), (rate, ()))


def inertial_to_fixed(state: ArrayLike, angle: ArrayLike, rate: ArrayLike) -> NDArray[np.float64]:
    """Transform states for rotation around +Z at the supplied angle and rate in radians."""
    return _rotate(state, angle, rate, False)


def fixed_to_inertial(state: ArrayLike, angle: ArrayLike, rate: ArrayLike) -> NDArray[np.float64]:
    """Transform states for rotation around +Z at the supplied angle and rate in radians."""
    return _rotate(state, angle, rate, True)
