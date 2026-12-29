"""Optional Apple GPU path for the planet and flight backdrops."""

import ctypes as ct
import sys
import weakref
from pathlib import Path

HERE = Path(__file__).resolve().parent


class Metal:
    def __init__(self, full, distant):
        if sys.platform != "darwin":
            raise OSError("Metal requires macOS")
        path = HERE.parents[1] / "build" / "orbit_metal.dylib"
        if not path.exists():
            raise OSError("build the Metal backend with make orbit")
        lib = ct.CDLL(str(path))
        buf, size = ct.c_void_p, ct.c_size_t
        lib.orbit_create.argtypes = [ct.c_char_p, buf, size, buf, size, buf, size]
        lib.orbit_create.restype = buf
        lib.orbit_draw.argtypes = [buf, buf, size, size, buf, ct.c_int]
        lib.orbit_draw.restype = ct.c_int
        lib.orbit_release.argtypes = [buf]
        lib.orbit_release.restype = None
        shader = (HERE / "globe.metal").read_bytes()
        error = ct.create_string_buffer(4096)
        self.handle = lib.orbit_create(
            shader, full.ctypes.data, full.nbytes, distant.ctypes.data, distant.nbytes, error, len(error)
        )
        if not self.handle:
            raise OSError(error.value.decode(errors="replace"))
        self.draw = lib.orbit_draw
        weakref.finalize(self, lib.orbit_release, self.handle)

    def planet(self, pixels, scale, dx, dy, lon, lat, spacing, brightness, texture, distant):
        h, w, _ = pixels.shape
        params = (ct.c_float * 8)(scale, dx, dy, lon, lat, spacing, brightness, texture.shape[1])
        if not self.draw(self.handle, pixels.ctypes.data, w, h, params, distant):
            raise OSError("Metal dispatch failed")
