# Single-worker benchmarks

Medians in milliseconds over nine calls after warmup on an Apple M1 Pro.
Lower is faster. [Pure Blood](../bench/native.json) reuses output buffers.
Python allocates results. Both use the same inputs.

## First hits on 100,000 rays

With a [prepared batch](rays.md#repeated-first-hits), this library's Python
call beat Embree via trimesh by **3.36–7.12×** on all three meshes after
setup. Ordinary casts still trailed on the smaller two. All indexes were
prebuilt. Each frame changed every ray's origin and direction by up to
1e-5 per component from the initial batch, on a roughly unit-radius mesh.

| Triangles | Blood | Python | Blood prepared | Python prepared | Embree |
|---|---:|---:|---:|---:|---:|
| 960 | 24.75 | 25.60 | **3.60** | 4.80 | 16.11 |
| 99,224 | 38.77 | 43.67 | **4.40** | 5.54 | 31.35 |
| 998,000 | 52.61 | 57.52 | **6.99** | 8.40 | 59.81 |

Plans used 24.8 MB per batch. Setup took 218, 375 and 613 ms in Blood
or 212, 381 and 626 ms in Python. Including setup, Python overtook Embree
after an estimated **19, 15 and 13 frames**, respectively.
Motion matters. On 998,000 triangles, Python gained
[13.94× at 1e-6](../bench/motion-1e-6.json) and
[1.12× at 1e-4](../bench/motion-1e-4.json) after setup. Wider regions
admit more triangles and can force a full traversal.

On the [original one-off workload](../bench/first_hits.json), Python took
25.77, 44.24 and 59.78 ms versus Embree's 16.22, 31.83 and 62.86 ms.
All Python hit fields matched the previous build bitwise. Prepared results
also matched ordinary casts bitwise. Embree returned face IDs only. Across
nine changing frames, hit masks agreed and 1, 14 and 48 IDs differed.

## Two-body propagation

| Fresh grid over 5,400 s | Pure Blood | Python | SciPy DOP853 | Python speedup |
|---|---:|---:|---:|---:|
| [10,000 states](../bench/sparse_frameworks.json) | **0.208** | 0.236 | 4.535 | 19.2× |
| [1,000,000 states](../bench/orbit_current.json) | **4.189** | 4.916 | 49.348 | 10.0× |

The dense regression is fixed. In a separate [alternating comparison](../bench/dense_releases.json)
of three Python builds, the million-row grid took **5.11 ms** versus 6.11 ms
on the previous main and 5.66 ms before the regression. Every bit matched.
The [default](orbits.md#dense-sampling) and independent solves still differ
slightly. On the 10,000-row grid, the maximum difference was below
5.83e-11 km and 5.76e-14 km/s. Use `dense=False` for independent solves.

## Other million-row Python results

| Workload | This library | Comparison | Time |
|---|---:|---|---:|
| Inertial to fixed, fresh angles | **3.60** | NumPy | 25.73 |
| Inertial to fixed, reused angles | **1.92** | NumPy, factors ready | 20.93 |
| Orientation | **2.97** | NumPy, approximate sign | 7.91 |
| Delaunay, uniform points | **373.65** | Triangle | 528.41 |
| Delaunay, square grid | **487.92** | Triangle | 544.62 |
| Build index, 998k triangles | **404.09** | Embree via trimesh | 476.29 |
| Web Mercator | **44.43** | pyproj | 71.98 |
| WGS84 to ECEF | **26.72** | pyproj | 63.61 |
| 3D nearest, 100k queries | **109.39** | SciPy | 143.80 |
| Natural cubic spline | **60.78** | SciPy | 134.15 |
| 3D linear track | **67.35** | NumPy | 393.19 |
| Indexed polygon join | **470.62** | Shapely, points ready | 838.84 |

Results from orientation onward use [earlier timings](../bench/frameworks.json)
and [spatial comparisons](../bench/kernels.json). This library led NumPy
in all 18 [shared](../bench/shared_numpy.json) and
[broadcast](../bench/broadcast_numpy.json) cases by 2.32–5.28×.
[Reproduce the benchmarks](../bench/README.md).
