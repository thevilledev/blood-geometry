"""Loads the Blood shared library and turns its return codes into Python exceptions.

Nothing here is public API. The C ABI rules are in `docs/c-abi.md`.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os
import sys
from pathlib import Path

import numpy as np

#: The ABI this package was written against. The library must report the same number.
ABI_VERSION = 1

INFO_LEN = 8

OK = 1
TRAPPED = 0
ERR_SHAPE = -1
ERR_NOT_FINITE = -2
ERR_RANGE = -3
ERR_INDEX = -4
ERR_CROSSING = -5
ERR_OUTPUT = -6
ERR_TOO_MANY = -7
ERR_BAD_BVH = -8
ERR_BAD_BOX = -9
ERR_BOUNDS = -10
ERR_BAD_POLYGON = -11

#: The exact predicates accept zero and magnitudes in this closed range.
MIN_COORD = 1e-60
MAX_COORD = 1e60


class GeometryError(Exception):
    """The input is well-formed, but no valid result exists for it.

    For example, two constraint segments cross, or a signed distance was asked of a mesh that
    isn't closed.
    """


class BloodTrapError(RuntimeError):
    """The native library hit an internal fault. This is a bug in blood-geometry.

    The message carries the trap that Blood reported. The call returned no result; memory that
    call had allocated is not reclaimed.
    """


def _library_path() -> Path:
    override = os.environ.get("BLOOD_GEOMETRY_LIB")
    if override:
        return Path(override)
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    return Path(__file__).parent / "_lib" / f"libblood_geometry{suffix}"


def _load() -> ctypes.CDLL:
    path = _library_path()
    if not path.exists():
        raise ImportError(
            f"blood-geometry's native library is missing at {path}. "
            "Install a wheel for your platform, or build the library with `make lib` and set "
            "BLOOD_GEOMETRY_LIB to its path."
        )
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise ImportError(f"could not load blood-geometry's native library at {path}: {exc}") from exc
    lib.geo_abi_version.restype = ctypes.c_uint32
    lib.geo_abi_version.argtypes = []
    found = lib.geo_abi_version()
    if found != ABI_VERSION:
        raise ImportError(
            f"blood-geometry's native library at {path} has ABI version {found}, "
            f"but this Python package needs {ABI_VERSION}. Reinstall the package."
        )
    lib.geo_last_trap_code.restype = ctypes.c_int32
    lib.geo_last_trap_code.argtypes = []
    lib.geo_last_trap_msg.restype = ctypes.c_char_p
    lib.geo_last_trap_msg.argtypes = []
    return lib


lib = _load()

_F64 = np.dtype(np.float64)
_U32 = np.dtype(np.uint32)


def _address(array: np.ndarray) -> int:
    # from_buffer borrows writable contiguous storage without constructing
    # NumPy's ctypes proxy. The caller keeps each array alive through the call.
    if array.flags.writeable and array.size and array.flags.c_contiguous:
        return ctypes.addressof(ctypes.c_char.from_buffer(array))
    return array.ctypes.data


@lru_cache(maxsize=32)
def _slices(library, name, count):
    # Indexing obtains a separate ctypes function, so configuring this
    # signature cannot race calls through the untyped attribute.
    fn = library[name]
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * count
    fn.restype = ctypes.c_int32
    return fn


def _slice_args(array: np.ndarray) -> tuple[ctypes.c_void_p, ctypes.c_size_t]:
    """A Blood slice argument is a pointer and an element count."""
    return ctypes.c_void_p(_address(array)), ctypes.c_size_t(array.size)


def call(name: str, *args) -> tuple[int, np.ndarray]:
    """Calls export `name` with NumPy arrays as slices, ints as `uint32` and floats as `double`.

    Pass an explicit `np.uint64` for a 64-bit unsigned scalar.
    Appends the `info` array. Returns the return code and `info`. Raises `BloodTrapError` if the
    call trapped; other codes are the caller's to interpret.
    """
    info = np.zeros(INFO_LEN, dtype=np.uint64)
    if (len(args) == 2 and isinstance(lib, ctypes.CDLL)
            and isinstance(args[0], np.ndarray) and isinstance(args[1], np.ndarray)):
        a, b = args
        code = _slices(lib, name, 3)(_address(a), a.size, _address(b), b.size, _address(info), INFO_LEN)
    else:
        raw: list = []
        for arg in (*args, info):
            if isinstance(arg, np.ndarray):
                raw.extend(_slice_args(arg))
            elif isinstance(arg, float):
                raw.append(ctypes.c_double(arg))
            else:
                raw.append(ctypes.c_uint64(arg) if isinstance(arg, np.uint64) else ctypes.c_uint32(arg))
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int32
        code = fn(*raw)
    if code == TRAPPED:
        _trap(name)
    return code, info


def _trap(name):
    message = lib.geo_last_trap_msg()
    text = message.decode("utf-8", "replace") if message else "no trap message"
    raise BloodTrapError(f"{name} trapped: {text}")


_Info = ctypes.c_uint64 * INFO_LEN


def orient_rows(a, b, c):
    """Fast path for aligned, writable float64 (n, 2) arrays of equal size."""
    n = a.size
    out = np.empty(n // 2, dtype=np.int8)
    info = _Info()
    addr = ctypes.addressof
    borrow = ctypes.c_char.from_buffer
    fn = _slices(lib, "geo_orient2d", 5)
    code = fn(addr(borrow(a)), n, addr(borrow(b)), n, addr(borrow(c)), n,
              addr(borrow(out)), out.size, info, INFO_LEN)
    if code == OK:
        return out
    if code == TRAPPED:
        _trap("geo_orient2d")
    raise_for_coords(code, np.ctypeslib.as_array(info), [("a", a), ("b", b), ("c", c)])
    raise unexpected("geo_orient2d", code)


def match_offsets(counts: np.ndarray) -> np.ndarray:
    offsets = np.empty(len(counts) + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    # NumPy's unsigned cumsum wraps silently. The byte size must also fit in np.intp.
    if np.any(offsets[1:] < offsets[:-1]) or int(offsets[-1]) > np.iinfo(np.intp).max // offsets.itemsize:
        raise OverflowError("too many matches for one array")
    return offsets


def as_f64(value, name: str) -> np.ndarray:
    """`value` as a C-contiguous float64 array, without copying if it already is one."""
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "fiub":
            raise TypeError(f"dtype {array.dtype} is not real numbers")
        return np.ascontiguousarray(array, dtype=_F64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an array of real numbers: {exc}") from None


def as_points(value, name: str, dim: int) -> np.ndarray:
    """`value` as a contiguous float64 array of shape (n, dim)."""
    array = as_f64(value, name)
    if array.ndim != 2 or array.shape[1] != dim:
        raise ValueError(f"{name} must have shape (n, {dim}), not {array.shape}")
    return array


def as_indices(value, name: str, width: int, limit: int) -> np.ndarray:
    """`value` as a contiguous uint32 array of shape (n, width) with every entry below `limit`."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an array of integers: {exc}") from None
    if array.size == 0:
        array = array.reshape(0, width).astype(_U32)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an array of integers, not {array.dtype}")
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} must have shape (n, {width}), not {array.shape}")
    if array.size:
        low, high = int(array.min()), int(array.max())
        if low < 0 or high >= limit:
            bad = low if low < 0 else high
            raise ValueError(f"{name} refers to point {bad}, but there are only {limit} points")
    return np.ascontiguousarray(array, dtype=_U32)


def as_u32(value, name: str) -> np.ndarray:
    """`value` as a contiguous uint32 array. Refuses anything but integers that fit."""
    array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an array of integers, not {array.dtype}")
    if array.size and (int(array.min()) < 0 or int(array.max()) > 0xFFFFFFFF):
        raise ValueError(f"{name} holds values that are not 32-bit unsigned integers")
    return np.ascontiguousarray(array, dtype=_U32)


def coord_error(code: int, name: str, array: np.ndarray, flat: int) -> ValueError | None:
    """The error for element `flat` of `array`, or None if that element is acceptable."""
    if flat >= array.size:
        return None
    value = float(array.reshape(-1)[flat])
    index = ", ".join(str(int(i)) for i in np.unravel_index(flat, array.shape))
    if code == ERR_NOT_FINITE:
        if np.isfinite(value):
            return None
        return ValueError(f"{name}[{index}] is {value}: coordinates must be finite")
    if _in_range(value):
        return None
    return ValueError(
        f"{name}[{index}] is {value!r}: nonzero coordinates must have a magnitude "
        f"from {MIN_COORD:g} to {MAX_COORD:g}"
    )


def raise_for_coords(code: int, info: np.ndarray, arrays: list[tuple[str, np.ndarray]]) -> None:
    """Raises `ValueError` for a bad-coordinate code. `arrays` are checked in call order."""
    if code not in (ERR_NOT_FINITE, ERR_RANGE):
        return
    # The library reports only the position, so find which array it was.
    for name, array in arrays:
        error = coord_error(code, name, array, int(info[0]))
        if error is not None:
            raise error
    raise ValueError("a coordinate is not finite or is outside the supported range")


def _in_range(value: float) -> bool:
    magnitude = abs(float(value))
    return magnitude == 0.0 or MIN_COORD <= magnitude <= MAX_COORD


def unexpected(name: str, code: int) -> BloodTrapError:
    """The error for a return code the wrapper should have made impossible."""
    return BloodTrapError(f"{name} returned unexpected code {code}; please report this")
