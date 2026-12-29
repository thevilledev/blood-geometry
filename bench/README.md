# Benchmarks

For the [million-row comparison](../docs/bench.md), run `bench/compare.py`.
It checks complete results against NumPy, SciPy, pyproj and Shapely, then
times the same inputs. An optional PyO3 adapter calls the same C export
as ctypes. The report includes [reproduction steps](../docs/bench.md#reproduce)
and [raw samples](compare.json).

Use [spatial_batches.py](spatial_batches.py) for the [paired release
measurements](../docs/bench.md#shared-spatial-inputs). It compares every
output byte with a separate baseline build after each timed call.
Run `bench/compare.py --shared-only` for the [NumPy comparison](../docs/bench.md#shared-inputs-compared-with-numpy)
on the same affine, ray-plane and visibility inputs.

For [broadcast batches](../docs/bench.md#broadcasting-and-per-row-inputs)
use the cases `broadcast`, `row-affine`, `row-plane` and `row-visibility`
in `spatial_batches.py`. Use `compare.py --broadcast-only` for the
corresponding NumPy rows and grids. Choose a square total row count so
the grid and paired batches contain the same number of results.

## Triangulation and meshes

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

## Native NumPy batches

Run the same script against a release library and its matching Python source.
Set the worker count before import.

```sh
BLOOD_THREADS=1 PYTHONPATH=python/src python bench/native_batches.py
BLOOD_THREADS=4 PYTHONPATH=python/src python bench/native_batches.py
```

The timings cover the entire NumPy call, including allocation of its result.
The default run takes the median of nine repetitions after one warm-up per
operation. It uses 250,000 rows and a fixed seed. A single triangle gives
125,475 hits and keeps the cost of assembling the result visible. Complex
meshes spend a larger share of the time in traversal. The interpolation
case reuses hits. Projection inputs are contiguous doubles.

One run on an Apple M1 Pro, macOS arm64, Blood 0.0.25, Python 3.12.16 and
NumPy 2.6.0 produced the following times in milliseconds. The baseline was
`ac89e96`. The two worker counts are separate processes.

| Operation | Baseline, 1 | Native batches, 1 | Baseline, 4 | Native batches, 4 |
|---|---:|---:|---:|---:|
| Ray cast with one direction | 25.78 | 10.05 | 19.94 | 4.04 |
| Ray cast with dense directions | 24.61 | 10.54 | 18.78 | 4.54 |
| Occlusion with shared direction and bounds | 18.17 | 9.04 | 4.46 | 2.62 |
| Interpolate XYZ | 10.85 | 2.41 | 10.80 | 1.28 |
| Forward Mercator | 11.20 | 11.14 | 11.11 | 3.16 |
| Inverse Mercator | 12.61 | 12.86 | 12.58 | 3.55 |
| Geodetic to ECEF | 6.82 | 6.74 | 6.86 | 2.18 |
| ECEF to ENU | 0.73 | 0.74 | 0.72 | 0.42 |
