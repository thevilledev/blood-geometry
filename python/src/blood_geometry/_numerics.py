from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._batch import evaluate

from . import _native


def lerp(start: ArrayLike, end: ArrayLike, fraction: ArrayLike) -> NDArray[np.float64]:
    """Linearly interpolate scalar fields."""
    return evaluate("geo_lerp", (), (start, ()), (end, ()), (fraction, ()))


def hermite(start: ArrayLike, end: ArrayLike, slope0: ArrayLike, slope1: ArrayLike, fraction: ArrayLike) -> NDArray[np.float64]:
    """Evaluate a cubic using slopes with respect to the unit interval."""
    return evaluate("geo_hermite", (), (start, ()), (end, ()), (slope0, ()), (slope1, ()), (fraction, ()))


def _series(value, name):
    data = _native.as_f64(value, name)
    if data.ndim != 1 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a finite vector with at least two entries")
    return np.require(data, requirements=["A"])


def cubic_spline(knots: ArrayLike, values: ArrayLike, queries: ArrayLike) -> NDArray[np.float64]:
    """Evaluate the natural cubic spline at in-range queries of any shape."""
    x = _series(knots, "knots")
    y = _series(values, "values")
    q = np.require(_native.as_f64(queries, "queries"), requirements=["A"])
    out = np.empty_like(q)
    code, _ = _native.call("geo_cubic_spline", x, y, q, out)
    if code in (_native.ERR_RANGE, _native.ERR_SHAPE):
        raise ValueError("expected increasing knots, matching values and in-range queries")
    if code != _native.OK:
        raise _native.unexpected("geo_cubic_spline", code)
    return out.reshape(np.shape(queries))


def polynomial_root(coefficients: ArrayLike, brackets: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Find one real root per bracket, highest power coefficient first."""
    c = _series(coefficients, "coefficients")
    b = np.require(_native.as_f64(brackets, "brackets"), requirements=["A"])
    if b.shape[-1:] != (2,):
        raise ValueError("brackets must end in pairs")
    out = np.empty(b.shape[:-1])
    code, info = _native.call("geo_polynomial_root", c, b, float(tol), out)
    if code in (_native.ERR_RANGE, _native.ERR_NOT_FINITE):
        raise ValueError(f"invalid tolerance or root bracket at {info[0]}")
    if code != _native.OK:
        raise _native.unexpected("geo_polynomial_root", code)
    return out
