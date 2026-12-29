"""Broadcast fixed-size fields and enter the native batch once."""
from __future__ import annotations

import numpy as np

from . import _native


def evaluate(symbol, result, *fields, shared=None, shared_dtype=np.float64,
             broadcast=None, prefix=(), scratch=None):
    shapes, arrays = [], []
    for value, tail in fields:
        a = np.asarray(value)
        rank = a.ndim - len(tail)
        if rank < 0 or a.shape[rank:] != tail or a.dtype.kind not in "fiu":
            raise ValueError(f"{symbol} expects real values with trailing shape {tail}")
        shapes.append(a.shape[:rank])
        arrays.append(a.reshape(a.shape[:rank] + (int(np.prod(tail)),)))
    if shared and not shapes[0] and not any(shapes[2:]) and hasattr(_native.lib, shared):
        return _run(symbol, shared, arrays, shapes[1] + result, shared_dtype)
    batch = np.broadcast_shapes(*shapes)
    if shared and hasattr(_native.lib, shared):
        if 0 in batch:
            return np.empty(batch + result, dtype=shared_dtype)
        # Singleton axes and explicit broadcast views need no repeated storage.
        compact = [_compact(a) for a in arrays]
        if (all(a.size == a.shape[-1] for i, a in enumerate(compact) if i != 1)
                and arrays[1].size // arrays[1].shape[-1] == np.prod(batch)):
            compact[1] = arrays[1]
            return _run(symbol, shared, compact, batch + result, shared_dtype)
        # _run allocates a fresh result and only exposes it on success.
        if scratch and hasattr(_native.lib, scratch):
            broadcast = scratch
        if broadcast and hasattr(_native.lib, broadcast):
            # Keep the logical extent if every input repeats on the same axis.
            if np.broadcast_shapes(*(a.shape[:-1] for a in compact)) != batch:
                compact = arrays
            table = np.array([(1,) * (len(batch) + 1 - a.ndim) + a.shape[:-1]
                              for a in compact], dtype=np.uint64)
            return _run(symbol, broadcast, compact, batch + result, shared_dtype, prefix, (table,))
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


def _compact(a):
    if 0 not in a.strides[:-1]:
        return a
    return a[tuple(slice(1) if stride == 0 else slice(None) for stride in a.strides[:-1])]


def _run(symbol, native, arrays, shape, dtype, prefix=(), suffix=()):
    inputs = [np.require(a, dtype=np.float64, requirements=["C", "A"]) for a in arrays]
    out = np.empty(shape, dtype=dtype)
    check_result(symbol, *_native.call(native, *prefix, *inputs, *suffix, out))
    return out


def check_result(symbol, code, info):
    if code == _native.ERR_NOT_FINITE:
        raise ValueError(f"{symbol} requires finite input at flat index {info[0]}")
    if code == _native.ERR_RANGE:
        raise ValueError(f"{symbol} domain or convergence error at row {info[0]}")
    if code != _native.OK:
        raise _native.unexpected(symbol, code)
