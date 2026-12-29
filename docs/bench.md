# Single-worker benchmarks

For 10,000 states over 5,400 seconds, this library's Python call was
**18.9× faster than SciPy**. For 100,000 first hits on 998,000 triangles,
it was **1.91× faster than the previous build** and **1.06× faster than
Embree via trimesh**. Ray timings overlapped. Embree won both smaller meshes.

Medians in milliseconds over nine warm calls on an Apple M1 Pro. Lower is
faster. [Pure Blood](../bench/native.json) reuses output buffers. Python
allocates results. Both use identical inputs and include ray scheduling.

| Workload | Pure Blood | Python | Previous Python | Comparison |
|---|---:|---:|---:|---:|
| Fresh two-body, 10,000 states | **0.198** | 0.223 | 10.19 | SciPy 4.211 |
| First hit, 960 triangles | 22.24 | 24.35 | 28.72 | **Embree 15.32** |
| First hit, 99,224 triangles | 35.80 | 39.01 | 52.66 | **Embree 26.34** |
| First hit, 998,000 triangles | **51.92** | 53.07 | 101.44 | Embree 56.12 |

**Orbit accuracy.** The [default](orbits.md#dense-sampling) differed from
[previous results](../bench/sparse_releases.json) by at most 5.83e-11 km
and 5.76e-14 km/s. Independent solves (`dense=False`) matched bitwise and
took 10.62 ms in Blood and 10.20 ms in [Python](../bench/sparse_frameworks.json).
Reusing the grid took 0.211 ms by default versus 1.489 ms for SciPy.

**Ray accuracy.** All [Python hit fields](../bench/first_hits.json) matched
the previous build bitwise. Both indexes were prebuilt. Embree returned
face IDs only. Hit masks agreed, with 0, 2 and 6 differing IDs respectively.
This library also returns ray parameters, positions and barycentric weights.

## Million-row Python results

[Fresh propagation](../bench/orbit_current.json) took 5.63 ms versus
44.46 ms for SciPy. A separate alternating check against the previous
build showed a 6% slowdown on this dense grid (5.39 to 5.70 ms), with
identical bits. Reuse took 5.50 ms versus 93.66 ms for SciPy.

| Workload | This library | Comparison | Time |
|---|---:|---|---:|
| Inertial to fixed, fresh angles | **3.40** | NumPy | 23.75 |
| Inertial to fixed, reused angles | **1.76** | NumPy, factors ready | 19.41 |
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

The unchanged kernels use [earlier timings](../bench/frameworks.json)
and [spatial comparisons](../bench/kernels.json). This library led NumPy
in all 18 [shared](../bench/shared_numpy.json) and
[broadcast](../bench/broadcast_numpy.json) cases by 2.32–5.28×.
[Reproduce the benchmarks](../bench/README.md).
