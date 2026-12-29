from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._batch import evaluate


def elements_to_state(elements: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Convert p, e, inclination, node, periapsis argument and true anomaly to Cartesian state."""
    return evaluate("geo_elements_to_state", (6,), (elements, (6,)), (mu, ()))


def state_to_elements(state: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Return semi-latus rectum, eccentricity and four angles in radians."""
    return evaluate("geo_state_to_elements", (6,), (state, (6,)), (mu, ()))


def propagate_two_body(state: ArrayLike, elapsed: ArrayLike, mu: ArrayLike) -> NDArray[np.float64]:
    """Sample a nonradial orbit at signed times relative to the input state epoch."""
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
