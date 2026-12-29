"""Time one call per batch. Run with PYTHONPATH=python/src after make lib."""

from statistics import median
from timeit import repeat

import numpy as np

import blood_geometry as bg


def measure(ring, queries, case):
    labels = bg.locate_ring(ring, queries)
    if case == "vertex":
        assert np.all(labels == bg.BOUNDARY)
    times = repeat(lambda: bg.locate_ring(ring, queries), number=1, repeat=5)
    print(f"{case:8} {len(ring):5} {len(queries):8} {labels.nbytes:8} {1e3 * median(times):9.2f}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    print("case     edges  queries    bytes median_ms")
    # The first edge contains vertex zero. A scalar locator must still validate
    # every vertex before this immediate hit, so increasing n isolates that scan.
    for n in (4, 64, 1024):
        angle = np.arange(n) * (2 * np.pi / n)
        ring = np.column_stack((np.cos(angle), np.sin(angle)))
        measure(ring, np.tile(ring[0], (10_000, 1)), "vertex")
        if n == 64:
            for count in (10_000, 100_000, 1_000_000):
                measure(ring, rng.uniform(-1.5, 1.5, (count, 2)), "uniform")
