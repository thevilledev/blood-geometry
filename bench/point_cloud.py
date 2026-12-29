"""Measure build time, repeated queries and memory for uniform 3D point clouds."""

import multiprocessing
import resource
import sys
from statistics import median
from timeit import repeat

import numpy as np

import blood_geometry as bg


def time_ms(operation, runs=5):
    return median(repeat(operation, number=1, repeat=runs)) * 1000


def measure(n):
    rng = np.random.default_rng(42)
    points = rng.random((n, 3))
    queries = rng.random((10_000, 3))
    build = time_ms(lambda: bg.KDTree(points), 3)
    tree = bg.KDTree(points)
    index_bytes = sum(array.nbytes for array in tree.to_arrays().values())
    nearest = tree.nearest(queries, 10)
    radius = tree.within(queries, 0.02)
    assert np.array_equal(np.diff(radius[0]), tree.count(queries, 0.02))
    nearest_bytes = sum(a.nbytes for a in nearest)
    hits = len(radius[1])
    radius_bytes = sum(a.nbytes for a in radius)
    del nearest, radius
    knn = time_ms(lambda: tree.nearest(queries, 10))
    count = time_ms(lambda: tree.count(queries, 0.02))
    within = time_ms(lambda: tree.within(queries, 0.02))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss / (2**20 if sys.platform == "darwin" else 2**10)
    print(
        f"{n:8} {build:9.2f} {knn:9.2f} {count:9.2f} {within:9.2f} {peak:9.1f} "
        f"{index_bytes:11} {nearest_bytes:10} {hits:9} {radius_bytes:12}"
    )


if __name__ == "__main__":
    print("  points  build_ms    knn_ms  count_ms within_ms  peak_MiB index_bytes  knn_bytes      hits radius_bytes")
    context = multiprocessing.get_context("spawn")
    for size in (10_000, 100_000, 1_000_000):
        worker = context.Process(target=measure, args=(size,))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(worker.exitcode)
