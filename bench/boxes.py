"""Time a BoxIndex build and repeated batches of rectangle queries."""

import multiprocessing
import resource
import sys
from statistics import median
from time import perf_counter
from timeit import repeat

import numpy as np

import blood_geometry as bg


def squares(n, side, seed):
    boxes = np.empty((n, 4))
    boxes[:, :2] = np.random.default_rng(seed).uniform(0, 1 - side, (n, 2))
    boxes[:, 2:] = boxes[:, :2] + side
    return boxes


def measure(n):
    items = squares(n, 0.001, seed=42)
    queries = squares(10_000, 0.003, seed=43)
    start = perf_counter()
    index = bg.BoxIndex(items)
    build = perf_counter() - start
    index_bytes = sum(array.nbytes for array in index.to_arrays().values())

    # Warm up both operations and release the outputs before timing more batches.
    counts = index.count(queries)
    offsets, ids = index.query(queries)
    assert np.array_equal(np.diff(offsets), counts)
    assert offsets[0] == 0 and offsets[-1] == len(ids)
    candidates = len(ids)
    output_bytes = offsets.nbytes + ids.nbytes
    del counts, offsets, ids
    count = median(repeat(lambda: index.count(queries), number=1, repeat=5))
    query = median(repeat(lambda: index.query(queries), number=1, repeat=5))

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = rss / (2**20 if sys.platform == "darwin" else 2**10)
    print(
        f"{n:8} {len(queries):7} {build * 1e3:9.2f} {count * 1e3:9.2f} "
        f"{query * 1e3:9.2f} {peak_mib:9.1f} {index_bytes:11} {candidates:10} {output_bytes:12}"
    )


if __name__ == "__main__":
    print("   boxes queries  build_ms  count_ms  query_ms  peak_MiB index_bytes candidates output_bytes", flush=True)
    # ru_maxrss records the process lifetime high-water mark.
    context = multiprocessing.get_context("spawn")
    for size in (10_000, 100_000, 1_000_000):
        worker = context.Process(target=measure, args=(size,))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(worker.exitcode)
