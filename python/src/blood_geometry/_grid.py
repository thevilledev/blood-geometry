"""One bounded, immutable set of numerical factors per operation."""
from threading import Lock
from weakref import ref

import numpy as np

from . import _native


class Grid:
    def __init__(self):
        self._entry = None
        self._lock = Lock()

    def lookup(self, source, width, extra=0):
        # The owner and length select a candidate. The native kernel checks
        # input bits before accepting the result, including after mutation.
        with self._lock:
            entry = self._entry
        if entry is not None and entry[0]() is source:
            if entry[1].size == source.size * width + extra:
                return entry[1]
        return None

    def get(self, source, width, prepare, *args, extra=0):
        count = source.size * width + extra
        if source.size < 256 or count * 8 > 32 << 20:
            return None
        grid = self.lookup(source, width, extra)
        if grid is not None:
            return grid
        try:
            factors = np.empty(count, dtype=np.float64)
        except MemoryError:
            return None
        # Both preparation and application release the GIL. Each call
        # owns a strong reference to its factors even during replacement.
        code, _ = _native.call(prepare, *args, factors)
        if code != _native.OK:
            return None

        factors.setflags(write=False)
        owner = ref(source, self._discard)
        with self._lock:
            self._entry = (owner, factors)
        return factors

    def _discard(self, owner):
        with self._lock:
            if self._entry is not None and self._entry[0] is owner:
                self._entry = None

    def invalidate(self, factors):
        with self._lock:
            if self._entry is not None and self._entry[1] is factors:
                self._entry = None
