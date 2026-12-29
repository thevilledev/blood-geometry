from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._batch import check_result, evaluate


def elements_to_state(elements: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Convert p, e, inclination, node, periapsis argument and true anomaly to Cartesian state."""
    return evaluate("geo_elements_to_state", (6,), (elements, (6,)), (mu, ()))


def state_to_elements(state: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Return semi-latus rectum, eccentricity and four angles in radians."""
    return evaluate("geo_state_to_elements", (6,), (state, (6,)), (mu, ()))


def propagate_two_body(state: ArrayLike, elapsed: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Sample a nonradial orbit at signed times relative to the input state epoch."""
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
        code, info = _native.call(
            "geo_propagate_two_body_series",
            np.require(state, dtype=np.float64, requirements=["C", "A"]),
            np.require(elapsed, dtype=np.float64, requirements=["C", "A"]),
            float(mu),
            out,
        )
        check_result("geo_propagate_two_body", code, info)
        return out
    return evaluate("geo_propagate_two_body", (6,), (state, (6,)), (elapsed, ()), (mu, ()))


def orbital_apsides(p: ArrayLike, eccentricity: ArrayLike) -> NDArray[np.float64]:
    """Return periapsis and apoapsis distances, with infinity for open orbits."""
    return evaluate("geo_orbital_apsides", (2,), (p, ()), (eccentricity, ()))


def rtn_matrix(state: ArrayLike) -> NDArray[np.float64]:
    """Return the inertial to radial, transverse, normal rotation."""
    return evaluate("geo_rtn_matrix", (3, 3), (state, (6,)))


def inertial_to_fixed(state: ArrayLike, angle: ArrayLike, rate: ArrayLike) -> NDArray[np.float64]:
    """Transform states for rotation around +Z at the supplied angle and rate in radians."""
    return evaluate("geo_inertial_to_fixed", (6,), (state, (6,)), (angle, ()), (rate, ()))


def fixed_to_inertial(state: ArrayLike, angle: ArrayLike, rate: ArrayLike) -> NDArray[np.float64]:
    """Transform states for rotation around +Z at the supplied angle and rate in radians."""
    return evaluate("geo_fixed_to_inertial", (6,), (state, (6,)), (angle, ()), (rate, ()))
