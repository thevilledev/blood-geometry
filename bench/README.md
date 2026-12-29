# Benchmarks

`run.py` times blood-geometry against SciPy (Qhull), Triangle, Shapely (GEOS), trimesh and
Embree on the same seeded inputs at 1k, 100k and 1M, and writes
[docs/benchmarks.md](../docs/benchmarks.md) and `bench/results.json`.

Run from the repository root with the [development environment](../docs/development.md#set-up) active.

```sh
make lib
uv pip install scipy shapely trimesh rtree embreex triangle
python bench/run.py            # everything; roughly half an hour
python bench/run.py --quick    # without the 1M size
python bench/run.py -k delaunay
```

Run it on a quiet machine. Each library runs in its own process; blood-geometry is run with
`BLOOD_THREADS=1` and with every core. A library that is not installed shows as `failed` in
the report rather than being left out.

The `triangle` package wraps Shewchuk's Triangle, whose licence forbids commercial use
without permission. It is used here only as a yardstick and is not a dependency.

## Ring location

Run `PYTHONPATH=python/src python bench/rings.py` after `make lib`. Each row
reports the median of five batched calls after warm-up and the output size.
The vertex case hits the first edge, so it measures the cost of checking the
whole ring even when the point can be classified immediately. The uniform
case includes the even-odd traversal for a mix of inside and outside points.

## Spatial batch timings

Run `PYTHONPATH=python/src python bench/spatial.py` from the repository root.
It reports the median of five warm runs, including array preparation.
The join measurements use the same 10,000 points and 2,500 squares, with
index construction timed separately for the reusable path.

On an Apple M1 Pro with Blood 0.0.25 and Python 3.12, constructing
the index took 2.62 ms. A query batch took 2.74 ms with the index and
10.97 ms with the one-shot join. These times depend on how many polygons
each point touches.

## Rectangle candidates

Run `PYTHONPATH=python/src python bench/boxes.py` after `make lib`. Each size
starts a fresh process, builds one `BoxIndex` and reuses it for batches of
10,000 queries. The unit square contains uniformly placed squares of side
0.001 for indexed rows and 0.003 for queries. Both inputs use fixed seeds.

`build_ms` excludes input generation. `count_ms` and `query_ms` are independent
medians of five calls after warm-up, each timing a full batch. `query_ms`
includes counting, allocating and filling the results. `peak_MiB` covers the
whole worker process, including Python, inputs and temporary storage.
`index_bytes` sums the packed arrays returned by `to_arrays()`. `candidates`
counts all intersecting pairs in a batch, and `output_bytes` includes both
offsets and IDs.

One run on an Apple M1 Pro with Blood 0.0.25, Python 3.12 and NumPy 2.6
gave these results for batches of 10,000 windows. Times are in milliseconds.

| Rows | Build | Count | Query | Peak MiB | Index bytes | Candidates | Output bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1.66 | 0.75 | 2.58 | 36.0 | 437,472 | 1,614 | 92,920 |
| 100,000 | 17.25 | 1.37 | 10.85 | 45.6 | 4,373,472 | 16,029 | 208,240 |
| 1,000,000 | 221.41 | 2.29 | 26.18 | 138.7 | 43,733,472 | 160,318 | 1,362,552 |
