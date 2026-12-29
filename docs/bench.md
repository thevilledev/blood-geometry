# Geometry performance on one million rows

**Batch first.** Projecting a million points through the current binding took
273 ms in groups of 16 and 44 ms in one call. With the same native function,
PyO3 brought the small batches down to 64 ms. For one large batch, the
difference between the two bindings was under 0.1%.

**Broadcast inputs.** All 15 [broadcast benchmarks](#broadcasting-and-per-row-inputs)
exceeded 10× on eight workers. On one worker, distinct affine matrices
and the two ray-plane cases remained below that target.

**Shared spatial inputs.** On a million rows, [affine transforms,
ray-plane intersections and line of sight](#shared-spatial-inputs)
ran 10.11–20.69× faster on one worker and 18.02–100.10× faster on eight
than the previous Geometry build. Every output byte matched.

**One orbit, many times.** The optimized propagation path evaluates a
million states in 195.95 ms on eight workers. Each state matches the
original output bit for bit in this workload.

[Benchmark code](../bench/compare.py) · [Raw samples and errors](../bench/compare.json) ·
[Reproduce](#reproduce) · [Triangulation and mesh benchmarks](benchmarks.md)

## Broadcasting and per-row inputs

The baseline is [Geometry 2e1bc37](https://github.com/thevilledev/blood-geometry/commit/2e1bc370e8a20e1945a2ee6b2d45ad48510a25ba),
which already optimized single matrices, planes and observers. Both builds
use the same seeded float64 operands and worker count. Each table entry
gives median milliseconds before and after the change, then the speedup.
The packed baseline runs serially at either setting.

| One million results | 1 worker, before → after | Speedup | 8 workers, before → after | Speedup |
|---|---:|---:|---:|---:|
| [Singleton matrix](../bench/broadcast.json) | 34.407 → 3.352 | 10.26× | 34.477 → 1.918 | 17.97× |
| Repeated origin and plane | 38.925 → 1.997 | 19.49× | 38.749 → 0.900 | 43.04× |
| Repeated observer and axes | 83.724 → 4.736 | 17.68× | 83.770 → 0.949 | 88.30× |
| [2D points, rows](../bench/row_affine.json) | 23.881 → 3.490 | 6.84× | 23.807 → 1.669 | 14.27× |
| 2D vectors, rows | 23.629 → 3.650 | 6.47× | 23.607 → 1.671 | 14.12× |
| 3D points, rows | 34.858 → 5.559 | 6.27× | 34.728 → 2.505 | 13.86× |
| 3D vectors, rows | 34.227 → 5.959 | 5.74× | 34.226 → 2.419 | 14.15× |
| 2D points, grid | 24.068 → 1.979 | 12.16× | 24.022 → 1.213 | 19.81× |
| 2D vectors, grid | 23.693 → 1.975 | 12.00× | 23.631 → 1.226 | 19.27× |
| 3D points, grid | 34.410 → 3.372 | 10.21× | 34.346 → 1.801 | 19.07× |
| 3D vectors, grid | 33.955 → 3.364 | 10.09× | 33.947 → 1.796 | 18.90× |
| [Ray-plane, rows](../bench/row_plane.json) | 38.920 → 5.039 | 7.72× | 38.883 → 1.558 | 24.95× |
| Ray-plane, grid | 39.062 → 4.974 | 7.85× | 38.897 → 1.318 | 29.50× |
| [Line of sight, rows](../bench/row_visibility.json) | 82.565 → 7.155 | 11.54× | 82.409 → 1.383 | 59.59× |
| Line of sight, grid | 82.301 → 4.712 | 17.47× | 82.681 → 0.936 | 88.35× |

The first three cases use a 3D matrix with a leading singleton axis,
rays with a repeated origin and singleton plane point, and a repeated
observer with singleton axes. The repeated fields are zero-stride NumPy
views. Geometry can read each constant item once per chunk.

**Rows** pair one million independently generated items in order.
**Grids** combine batches of shape `(1000, 1)` and `(1, 1000)` to
produce one million results without constructing expanded operands.
Affine grids vary matrices down rows and points or vectors across columns.
Ray grids pair 1,000 rays with 1,000 planes. In the row case all four
fields vary independently. Visibility grids pair 1,000 observers and
their respective ellipsoids with 1,000 targets. All three fields vary
in the row case.

The [runner](../bench/spatial_batches.py) uses the [same machine and
software](#reproduce) as the shared-input study. It starts fresh processes
for each build and worker count, warms once and times seven complete calls
including input conversion and output allocation. Every call matched the
first baseline in shape, dtype and every output byte. The comparisons
run outside the timer. Results vary with shape, strides, CPU and cache.

To reproduce, build the release libraries in two worktrees.

```sh
git worktree add --detach ../geometry-broadcast-base 2e1bc37
make -C ../geometry-broadcast-base deps lib
make deps lib
python bench/spatial_batches.py broadcast --baseline ../geometry-broadcast-base --json build/broadcast.json
python bench/spatial_batches.py row-affine --baseline ../geometry-broadcast-base --json build/row_affine.json
python bench/spatial_batches.py row-plane --baseline ../geometry-broadcast-base --json build/row_plane.json
python bench/spatial_batches.py row-visibility --baseline ../geometry-broadcast-base --json build/row_visibility.json
```

### Broadcast inputs compared with NumPy

This [separate comparison](../bench/broadcast_numpy.json) alternates
Geometry and NumPy on the same buffers with one worker each. Timings
are medians in milliseconds. NumPy uses `einsum` for paired transforms
and dot products, batched matrix multiplication for affine grids,
masked division for forward hits and closest points for visibility.
The revision in the raw report records the ray-plane merge with local
visibility changes included in the same commit as the report.

| Operation | Geometry rows | NumPy rows | Geometry grid | NumPy grid |
|---|---:|---:|---:|---:|
| 2D points | 3.433 | 8.113 | 1.955 | 6.873 |
| 2D vectors | 3.621 | 6.591 | 1.951 | 5.198 |
| 3D points | 5.491 | 13.091 | 3.361 | 8.985 |
| 3D vectors | 5.969 | 10.363 | 3.340 | 6.755 |
| Ray-plane | 5.050 | 12.782 | 5.000 | 14.236 |
| Line of sight | 7.144 | 17.774 | 4.763 | 23.035 |

The masks agree exactly. Transform and ray comparisons allow absolute
error of 1e-10, with relative tolerances of 1e-12 and 1e-9 respectively.
Nearly parallel rays magnify differences in the order of dot products.
The before-and-after Geometry checks above require every bit to agree.

```sh
PYTHONPATH=python/src python bench/compare.py --broadcast-only --json build/broadcast_numpy.json
```

## Shared spatial inputs

A single matrix can now transform a million points without packing a
copy next to each point. For 3D that saves 96 MB of repeated matrix
values. [Points and vectors](transforms.md#one-matrix-for-many-points-or-vectors)
use the same input layouts as before.
[Ray-plane queries](primitives.md#many-rays-from-one-origin-against-one-plane)
reuse the origin and plane while only directions vary.
[Visibility queries](visibility.md#one-observer-and-many-targets) reuse
the observer and ellipsoid and write one byte per target. Near tangency,
the kernel uses the original closest-point calculation.

Each entry shows median milliseconds for [Geometry 93bc2ea](https://github.com/thevilledev/blood-geometry/commit/93bc2ea9c6af1d5dc29a9f3b4fa2404ee3dd4fa3)
and the optimized code at the same worker count, followed by their ratio.

| One million rows | 1 worker, before → after | Speedup | 8 workers, before → after | Speedup |
|---|---:|---:|---:|---:|
| [2D points](../bench/affine.json) | 23.903 → 2.021 | 11.83× | 24.051 → 1.238 | 19.43× |
| 2D vectors | 23.515 → 2.114 | 11.13× | 23.791 → 1.231 | 19.32× |
| 3D points | 35.096 → 3.405 | 10.31× | 34.390 → 1.909 | 18.02× |
| 3D vectors | 33.982 → 3.362 | 10.11× | 34.923 → 1.892 | 18.46× |
| [Ray-plane](../bench/ray_plane.json) | 39.465 → 2.101 | 18.78× | 39.408 → 0.817 | 48.21× |
| [Line of sight](../bench/visibility.json) | 83.168 → 4.020 | 20.69× | 83.390 → 0.833 | 100.10× |

The [runner](../bench/spatial_batches.py) uses the seeded float64 inputs
from the framework comparison on the same M1 Pro and software versions
[listed below](#reproduce). Vectors reuse the point coordinates. Each
build and worker count runs in a fresh process with one warm-up and seven
timed calls. Output allocation is included. After each call the runner
checks shape, dtype and every output byte against the first baseline
result outside the timer. All matched. These measurements cover shared
operands. See [broadcasting](#broadcasting-and-per-row-inputs) for varying inputs.
The old kernels processed rows serially at either worker count.
Performance depends on the CPU and data, especially the fraction of
visibility queries close to tangency.

Build both release libraries before running the comparisons.

```sh
git worktree add --detach ../geometry-spatial-base 93bc2ea
make -C ../geometry-spatial-base deps lib
make deps lib
python bench/spatial_batches.py affine --baseline ../geometry-spatial-base --json build/affine.json
python bench/spatial_batches.py ray-plane --baseline ../geometry-spatial-base --json build/ray_plane.json
python bench/spatial_batches.py visibility --baseline ../geometry-spatial-base --json build/visibility.json
```

### Shared inputs compared with NumPy

This separate run alternates Geometry and NumPy on the same million
rows with one worker requested for each. The [raw samples and errors](../bench/shared_numpy.json)
include seven calls per method. The comparison checks the full mask
exactly and the floating results with absolute tolerance 1e-10 and
relative tolerance 1e-12, including the locations of NaNs. NumPy uses
matrix multiplication for vectors, adds translation for points, and
uses the formulas described [below](#where-the-work-differs). The
largest absolute difference from NumPy was 1.78e-15 for transforms.
Ray parameters and visibility masks agreed. The recorded revision ends
in `-dirty` because this run used the ray-plane merge plus the visibility
changes committed with these samples.

| Workload | Geometry (ms) | NumPy (ms) | Faster here |
|---|---:|---:|---|
| 2D affine | 2.010 | 7.859 | Geometry 3.91× |
| 2D vectors | 2.000 | 7.413 | Geometry 3.71× |
| 3D affine | 3.301 | 8.315 | Geometry 2.52× |
| 3D vectors | 3.300 | 7.640 | Geometry 2.31× |
| Ray-plane | 2.027 | 5.600 | Geometry 2.76× |
| Ellipsoid visibility | 4.011 | 13.985 | Geometry 3.49× |

To repeat with the [framework dependencies](#reproduce) installed, run

```sh
PYTHONPATH=python/src python bench/compare.py --shared-only --json build/shared_numpy.json
```

## Two-body propagation before and after

These are paired release builds using the same machine and initial state
as the framework comparison. Both builds receive the same worker setting.
The old path ran serially at either setting. The new one reuses the initial
state, avoids materializing a 64 MB packed input and schedules independent
times across workers. The [Incantation solver](https://github.com/thevilledev/blood-incantation/blob/b2cba8a6822cf97cebb650eb081d1a575f376d23/docs/orbits.md#reusing-an-initial-state)
skips redundant equation evaluations while preserving rounded midpoints.

| BLOOD_THREADS | Original median | Optimized median | Speedup |
|---:|---:|---:|---:|
| 1 | 2,765.62 ms | 1,279.55 ms | 2.16× |
| 8 | 2,768.40 ms | 195.95 ms | 14.13× |

The [runner](../bench/propagation.py) starts a separate Python process per
build and worker count. It compares all 6,000,000 double bit patterns to
one saved baseline after each timed call. [Seven samples per configuration](../bench/propagation.json)
exclude verification. Results depend on the orbit, CPU and worker count.
High eccentricities and open conics retain the general root solver.

Run from the repository root after building the current library. Choose
an unused path for the reference checkout.

```sh
git worktree add --detach ../geometry-baseline e3d6406
make -C ../geometry-baseline deps lib
python bench/propagation.py --baseline ../geometry-baseline --json build/propagation.json
```

## Same inputs across frameworks at the original revision

Median wall time in **milliseconds**, seven runs after warm-up, one worker
requested per library. Lower is better. Each row uses the same in-memory
inputs for both calls. Timings include result allocation and conversion to
the same output layout. Inputs have 1,000,000 rows unless stated otherwise.
The ratio divides the slower median by the faster one.

| Workload | Geometry | Other framework | Other time | Faster here |
|---|---:|---|---:|---|
| Web Mercator | 44.25 | pyproj | 71.73 | Geometry 1.62× |
| WGS84 to Earth-centred XYZ | 27.58 | pyproj | 63.57 | Geometry 2.31× |
| Natural cubic spline | 61.00 | SciPy | 134.46 | Geometry 2.20× |
| Linear resampling of a 3D track | 66.22 | NumPy | 393.60 | Geometry 5.94× |
| Nearest neighbour, 100,000 queries on 1M points | 109.48 | SciPy | 143.39 | Geometry 1.31× |
| Indexed coverage, 1M points against 100,000 squares | 474.32 | Shapely | 969.32 | Geometry 2.04× |
| 2D affine transform | 23.67 | NumPy | 7.82 | NumPy 3.03× |
| 3D affine transform | 34.35 | NumPy | 8.29 | NumPy 4.14× |
| Forward ray against a plane | 38.82 | NumPy | 5.67 | NumPy 6.85× |
| Line of sight through a triaxial ellipsoid | 83.13 | NumPy | 14.04 | NumPy 5.92× |
| Inertial to rotating frame, position and velocity | 24.38 | NumPy | 24.21 | Within 1% |
| One orbit, 1M requested times | 2,772.96 | SciPy | 43.13 | SciPy 64.30× |

### Where the work differs

- **Coordinates.** Both start with dense longitude/latitude pairs or triples
  with height. pyproj reuses its transformers and stacks output columns.
  The inputs span ±180° longitude, ±85° latitude and −100 to 10,000 m height.
- **Interpolation.** Both use 100,000 evenly spaced knots and the same
  unsorted queries. Timings include constructing the natural spline.
  Geometry resamples all three track coordinates together. NumPy runs
  `interp` once per coordinate and stacks them.
- **Indexes.** Both sides reuse built trees. Nearest compares IDs and distances
  from `KDTree.nearest` and `cKDTree.query`. Coverage compares every matched
  point and polygon ID. Geometry also produces boundary labels. Shapely
  creates points from XY and queries an STRtree with `covered_by`. Starting
  with prebuilt Shapely points took **836.96 ms**. Disjoint squares give at
  most one match per point. Overlapping polygons may behave differently.
- **Array arithmetic.** NumPy uses matrix multiplication plus translation,
  dot products for ray parameters, and closest points on normalized segments
  for visibility. These references assume valid inputs. Geometry checks
  finite values and domains and stages results to preserve output on error.
- **Orbit.** Both return all six Cartesian components for one initial state
  sampled over 5,400 seconds. [Incantation](https://github.com/thevilledev/blood-incantation/blob/3dccaaf186d913faf782ae6b2ca86e456f7c06b5/pkg/orbit/universal.blood)
  solves the universal Kepler equation independently for each time.
  [SciPy DOP853](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)
  integrates once and interpolates its adaptive steps. This advantage applies
  to dense samples of one trajectory. A million independent initial states
  would require a separate comparison.

## What PyO3 changes

The [optional adapter](../bench/pyo3/lib.rs) borrows contiguous arrays via
[rust-numpy](https://docs.rs/numpy/latest/numpy/borrow/struct.PyReadonlyArray.html)
and [detaches from Python](https://pyo3.rs/main/parallelism.html) around
`geo_lonlat_to_mercator`. All three paths call the same compiled Blood
function on the same million coordinates. They use preallocated output
arrays, pre-sliced batches, and check each return code. This isolates the
binding from public API coercion and output allocation.

| Rows per call | Calls | Current ctypes (ms) | Typed ctypes (ms) | PyO3 (ms) |
|---:|---:|---:|---:|---:|
| 16 | 62,500 | 273.29 | 168.88 | 64.09 |
| 1,024 | 977 | 48.34 | 46.50 | 44.71 |
| 1,000,000 | 1 | 44.27 | 44.27 | 44.23 |

The typed prototype binds one signature up front, passes array addresses and
lengths directly, and reuses an eight-slot status buffer for sequential
calls. Each concurrent caller would need its own buffer. PyO3 has the largest
benefit when small calls are unavoidable. For a single batch the full ranges
overlap, 44.15–44.33 ms for current ctypes and 44.17–44.30 ms for PyO3.

**Concurrency.** The current [ctypes.CDLL](https://docs.python.org/3/library/ctypes.html#ctypes.CDLL)
binding releases the GIL during native execution. Four equal 250,000-row
calls through the public Python API took **44.57 ms serially** and
**11.72 ms on four Python threads** (3.80×). Both runs kept
`BLOOD_THREADS=1` and returned four arrays. The thread pool was already
running. Python still handles arguments and results under the GIL.
Keep input memory stable and avoid oversubscribing [native workers](c-abi.md#threads).

## Strings and array packing

These are isolated experiments. The package and release wheels are unchanged.

| Experiment | Current | Alternative | What the alternative assumes |
|---|---:|---:|---|
| Validate 100,000 exterior rings | 32.81 ms | 25.87 ms | Format the indexed error label only on failure |
| Pack 100,000 quadrilaterals | 60.01 ms | 0.23 ms | Already have a dense, valid (100000, 4, 2) array |
| Transform 1M 3D points in a separate packing trial | 34.50 ms | 24.78 ms | Reuse the full prepacked input buffer |

1. **Defer diagnostics.** [Polygon packing](../python/src/blood_geometry/_polygons.py)
   constructs strings such as `polygons[431].exterior` on successful inputs.
   Deferring that work saved 21% of ring validation time. Both loops use
   the same `as_points` check. This saving concerns validation alone.
   [Native trap text](../python/src/blood_geometry/_native.py) is already
   decoded only after a trap. The numeric ABI has no per-point text payload
   for [UTF-8 borrowing](https://pyo3.rs/main/doc/pyo3/types/trait.pystringmethods)
   to accelerate.
2. **Offer packed polygon inputs.** Dense packing copies the coordinates
   once for ownership and generates offsets arithmetically. It skips nested
   Python objects and assumes fixed ring sizes. A general API would need to
   validate explicit vertex and ring offsets, including holes. Neither time
   includes building or querying the index.
3. **Pass shared operands separately.** The original packed trial used
   120 MB of input for one million 3D points. Even prepacking the input
   left 24.78 ms of work. The [shared path](#shared-spatial-inputs)
   now reads coordinates directly. Running the packing trial on current
   code compares this path with the prepacked C export.

## Reproduce

Measured 2026-12-29 on an 8-core Apple M1 Pro, 16 GiB, macOS 27.3.1 arm64.
Geometry [e3d6406](https://github.com/thevilledev/blood-geometry/commit/e3d64068f9d99dc8cb63a05a2d96b5083d54ad4d)
used Blood 0.0.25 with the default release CPU target. Python 3.12.16,
NumPy 2.6.0 (Accelerate), SciPy 1.18.1, pyproj 3.8.0 (PROJ 9.8.1),
Shapely 2.2.0 (GEOS 3.14.1), Rust 1.100.1, PyO3 0.30.1 and rust-numpy 0.30.0.

From the repository root with the [development environment](development.md#set-up) active:

```sh
make deps
make lib
uv pip install numpy scipy shapely pyproj
# Optional, requires Cargo. Omit this step and --pyo3 to run without Rust.
sh bench/pyo3/build.sh
PYTHONPATH=python/src:build python bench/compare.py --pyo3 --json build/compare.json
```

The runner uses seeded float64 arrays (seed 42), rotates method order,
and records seven wall-clock samples with `perf_counter_ns`. Change
`--size` and `--repeat` for shorter checks. It requests one Blood and
BLAS worker before import. Input generation, correctness checks and tree
construction are outside the timed regions. All timings cover the entire
listed workload. The raw file includes every sample and the maximum
absolute discrepancy for each case.

Every comparison checks full outputs before timing. Integer IDs, masks and
miss positions must match exactly. Floating-point comparisons use relative
tolerance 1e-12 and absolute tolerance 1e-10, relaxed to 1e-7 m for
geodesy. The orbit check uses absolute tolerance 1e-6 in km or km/s and
zero relative tolerance. Its largest component difference was 4.97e-8.
The binding, packing and thread comparisons require exact agreement.
