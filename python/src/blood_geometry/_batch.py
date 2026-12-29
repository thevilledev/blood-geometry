"""Broadcast fixed-size fields and enter the native batch once."""
from __future__ import annotations

import numpy as np

from . import _native


def evaluate(symbol, result, *fields):
    shapes, arrays = [], []
    for value, tail in fields:
        a = np.asarray(value)
        rank = a.ndim - len(tail)
        if rank < 0 or a.shape[rank:] != tail or a.dtype.kind not in "fiu":
            raise ValueError(f"{symbol} expects real values with trailing shape {tail}")
        shapes.append(a.shape[:rank])
        arrays.append(a.reshape(a.shape[:rank] + (int(np.prod(tail)),)))
    batch = np.broadcast_shapes(*shapes)
    if len(arrays) == 1:
        rows = np.require(arrays[0], dtype=np.float64, requirements=["C", "A"])
    else:
        rows = np.concatenate([np.broadcast_to(a, batch + a.shape[-1:]) for a in arrays],
                              axis=-1, dtype=np.float64)
        rows = np.ascontiguousarray(rows)
    out = np.empty(batch + result, dtype=np.float64)
    code, info = _native.call(symbol, rows, out)
    check_result(symbol, code, info)
    return out


def check_result(symbol, code, info):
    if code == _native.ERR_NOT_FINITE:
        raise ValueError(f"{symbol} requires finite input at flat index {info[0]}")
    if code == _native.ERR_RANGE:
        raise ValueError(f"{symbol} domain or convergence error at row {info[0]}")
    if code != _native.OK:
        raise _native.unexpected(symbol, code)
