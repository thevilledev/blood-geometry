# Reproduce the benchmarks

## Propagation and first hits

Use Blood 0.0.25 and the [development environment](../docs/development.md#set-up).
Build the [measured revision](https://github.com/thevilledev/blood-geometry/commit/6ffaf3366dddd5c41f6bd88a89ca85a8bef22602),
its previous main and the revision before the dense regression. Use a
separate Incantation worktree at the same pin for the standalone executable.

```sh
make deps lib
git worktree add --detach ../geo-original 9ccabaf3d926f5d4ec82cb4801b85ed0ac216c3d
git worktree add --detach ../geo-before f63ab45dc7e8fe848083d03a2a9040dbca20e09a
make -C ../geo-original deps lib
make -C ../geo-before deps lib
uv pip install numpy scipy shapely pyproj trimesh rtree embreex triangle
export PYTHONPATH=python/src BLOOD_THREADS=1
python bench/dense.py --original ../geo-original --baseline ../geo-before --json build/dense_releases.json
python bench/compare.py --orbit-only --size 10000 --repeat 9 --json build/sparse_frameworks.json
python bench/compare.py --orbit-only --size 1000000 --repeat 9 --json build/orbit_current.json
python bench/kernels.py --baseline ../geo-before --rays-only --repeat 9 --json build/first_hits.json
git -C ../blood-incantation worktree add --detach ../inc-timing cb1a497b345d5eebd4e56f03c93e96560e15daf3
cp -R bench/native ../inc-timing/apps/timing
(cd ../inc-timing && blood pkg fetch && blood build timing.main --release -o timing)
python bench/native.py ../inc-timing/timing --json build/native.json
for margin in 1e-6 1e-4; do
    python bench/native.py ../inc-timing/timing --margin "$margin" --json "build/motion-$margin.json"
done
```

[Dense comparison](dense.py) rotates all three builds on fresh views of the
same million-row time grid. Every state must match the original bitwise.
[Framework comparison](compare.py) times SciPy DOP853 and checks the states
within an absolute tolerance of 1e-6. Both grids cover 5,400 seconds.

[The driver](native.py) passes the same little-endian arrays to a
[standalone Blood process](native/main.blood). The executable times its
own kernels, prepares the orbit each call and uses the binding's 2,048-row
chunks. It checks every state, ray parameter, two independent weights and
face ID bitwise against Python outside timing.

Each prebuilt tree gets the [original rays](run.py) and ten different
frames. Frame zero warms all methods. Each component of both vectors gets
an independent uniform offset from its initial value, bounded by the
margin (default 1e-5, seed 42). The driver rotates Python call order and
checks all prepared hit fields against ordinary traversal. Embree uses
trimesh's `RayMeshIntersector.intersects_first`. The two indexes, plan
preparation and casts are timed separately or excluded as indicated in
the [results](../docs/bench.md). Break-even is the first whole number of
frames for which setup plus prepared casts costs less than Embree.

## Previous full suite

For the earlier million-row results, build [this revision](https://github.com/thevilledev/blood-geometry/commit/765db31ac75f81050adf1c52513fb899d82f46c7)
and its previous main in separate checkouts. From the repository root
with the [development environment](../docs/development.md#set-up) active, run

```sh
make deps lib
git worktree add --detach ../geo-base a792276
make -C ../geo-base deps lib
uv pip install numpy scipy shapely pyproj trimesh rtree embreex triangle
export PYTHONPATH=python/src
python bench/kernels.py --baseline ../geo-base --repeat 9 --json build/kernels.json
python bench/propagation.py --baseline ../geo-base --repeat 9 --threads 1 8 --json build/orbit_grid_releases.json
python bench/compare.py --orbit-only --size 10000 --repeat 9 --json build/orbit_sparse.json
python bench/compare.py --broadcast-only --repeat 9 --json build/broadcast_numpy.json
python bench/compare.py --shared-only --repeat 9 --json build/shared_numpy.json
sh bench/pyo3/build.sh
PYTHONPATH=python/src:build python bench/compare.py --pyo3 --repeat 9 --json build/frameworks.json
```

The last comparison includes an optional Rust adapter. To skip it, omit
the Cargo build and run the final command without `--pyo3`. Both bindings
call the same projection kernel on preallocated arrays. This diagnostic
isolates call overhead. The public framework comparisons include allocation.

## Small batches

On these [projection calls](frameworks.json), the ctypes adapter took
184.64 ms for one million points in batches of 16, down from
[273.29 ms](compare.json) in an earlier run. The PyO3 adapter took
64.02 ms. One large call took 44.40 and 44.45 ms respectively. For
100,000 quadrilaterals, packing a NumPy stack took 0.23 ms compared
with 40.73 ms for a list of exterior and hole pairs.

Orientation improved from 23.21 to 6.67 microseconds for [1,000 triples](kernels.json).
The approximate NumPy expression took 6.58 microseconds. The difference
at that size is small relative to the spread of the samples.

## Reading the results

[compare.py](compare.py) sets Blood and BLAS limits to one before imports.
It warms each method, compares complete outputs, then rotates call order.
IDs, masks and NaN positions must match. Floating tolerances, versions,
maximum errors and every timing are in the JSON files.

[kernels.py](kernels.py) reuses the full suite's seeded datasets. It times
the previous release in a separate process and alternates the current build
and competing method. Before timing, it checks the previous release's exact
signs, ordered triangle indices and all ray fields byte for byte. It checks
NumPy signs on these inputs, and checks triangle counts and area because
either diagonal can be valid. The build check uses 512 rays. The first-hit
test uses 100,000. The [samples](kernels.json) include actual mesh sizes
and disagreements with Embree on hit masks and face IDs. Embree uses its
own execution settings through trimesh.

[Propagation](propagation.py) checks every call against the previous
release. Frame rotation and `dense=False` must match bitwise. The default
has absolute limits of 1e-9 km and 1e-12 km/s on this trajectory.
The SciPy comparison uses DOP853 with relative tolerance 1e-12 and
absolute tolerance 1e-13. A fresh call includes setup. Reuse keeps
SciPy's interpolant, NumPy's rotation factors or the exact solver's
Kepler terms. The default dense path rebuilds each local expansion.
All calls produce contiguous arrays of six components per state.

## Kernel choices

- [LLVM's vectorization guide](https://llvm.org/docs/Vectorizers.html)
  describes combining independent operations. Explicit pairs keep
  two determinants together. Uncertain signs use the existing
  [adaptive predicate](https://www.cs.cmu.edu/~quake/robust.html).
- Triangulation groups four levels of the Hilbert walk in one lookup,
  reuses point-location tests and defers constraint storage until the
  initial mesh is built. Exact rectangular ties skip an expansion.
- [Embree's traversal design](https://embree.github.io/papers/2014-Siggraph-Embree.pdf)
  motivates testing sibling boxes together. The
  [watertight intersection test](https://jcgt.org/published/0002/01/05/)
  keeps double precision and shared-edge handling.
- [Taylor methods in astrodynamics](https://arxiv.org/abs/2105.00800)
  motivate reusing local coefficients across dense samples. See the
  [numerical guards](../docs/orbits.md#dense-sampling).

## Earlier spatial revisions

Build the original and preceding releases in separate checkouts. The
[runner](spatial_batches.py) uses a fresh process per build and worker
count. Every timed call is checked against the original output byte for
byte outside the timed interval. All runs use float64 inputs and seed 42.

```sh
git worktree add --detach ../geo-original 2e1bc37
git worktree add --detach ../geo-previous e7bb2a1
for root in ../geo-original ../geo-previous; do
    make -C "$root" deps lib
done
for group in broadcast row-affine row-plane row-visibility; do
    python bench/spatial_batches.py "$group" --repeat 9 --threads 1 8 \
        --baseline ../geo-original --previous ../geo-previous --json "build/$group.json"
done
```

See the samples for [singleton broadcasts](broadcast.json), [matrices](row_affine.json),
[planes](row_plane.json) and [observers](row_visibility.json). Grids need a
square number of results. For quick checks use `--size 10000 --repeat 3`.

The framework runs reuse built indexes and compare the returned IDs.
Nearest queries search one million points. The coverage test queries
100,000 disjoint squares and times Shapely with and without prebuilt
points. Spline construction is timed. The orbit test samples one initial
state over 5,400 seconds. Floating tolerances are specific to each case.

Earlier release comparisons are available for [shared transforms](affine.json),
[shared planes](ray_plane.json), [shared observers](visibility.json)
and [two-body propagation](propagation.json).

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
