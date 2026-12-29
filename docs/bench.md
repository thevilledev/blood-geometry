# Single-worker benchmarks

On one million inputs, this library was **8.36× faster than SciPy** for
fresh two-body propagation and **2.66× faster than NumPy** for orientation.
It led NumPy in all 18 [shared](../bench/shared_numpy.json) and
[broadcast](../bench/broadcast_numpy.json) spatial cases by **2.32–5.28×**.

Median milliseconds over nine calls on an Apple M1 Pro. Lower is faster.
Inputs are identical float64 arrays. Each method allocates its output.

| Workload | This library | Comparison | Time |
|---|---:|---|---:|
| Two-body, fresh grid | **5.27** | SciPy DOP853 | 44.02 |
| Two-body, reused grid | **5.22** | SciPy interpolant | 93.50 |
| Inertial to fixed, fresh angles | **3.39** | NumPy | 23.65 |
| Inertial to fixed, reused angles | **1.76** | NumPy, factors ready | 19.47 |
| Orientation | **2.97** | NumPy, approximate sign | 7.91 |
| Delaunay, uniform points | **373.65** | Triangle | 528.41 |
| Delaunay, square grid | **487.92** | Triangle | 544.62 |
| Build index, 998k triangles | **404.09** | Embree via trimesh | 476.29 |
| First hit, 100k rays on that mesh | 105.69 | Embree via trimesh | **49.74** |
| Web Mercator | **44.43** | pyproj | 71.98 |
| WGS84 to ECEF | **26.72** | pyproj | 63.61 |
| 3D nearest, 100k queries | **109.39** | SciPy | 143.80 |
| Natural cubic spline | **60.78** | SciPy | 134.15 |
| 3D linear track | **67.35** | NumPy | 393.19 |
| Indexed polygon join | **470.62** | Shapely, points ready | 838.84 |

**Orbit accuracy and spacing.** The default uses [guarded Taylor sampling](orbits.md#dense-sampling)
on this 5,400-second arc. Maximum differences from the previous release
were 7.30e-11 km and 6.75e-14 km/s. For bitwise agreement use
`dense=False` (1,000.66 ms fresh, 21.15 ms reused). With [10,000 times](../bench/orbit_sparse.json)
over the same arc the independent solver runs instead. SciPy wins fresh
(4.03 vs 10.07 ms), and this library wins on reuse (0.22 vs 1.44 ms).

**Ray queries.** First hits fell from 152.47 to 105.69 ms. Embree returns
face IDs only. This library also returns distances, positions and barycentric
weights. Hit masks agreed and six face IDs differed. The previous release
matched every field bitwise. Both indexes were prebuilt.

[Reproduce](../bench/README.md) · [Framework timings](../bench/frameworks.json) ·
[Spatial sizes and previous build](../bench/kernels.json) · [Orbit checks](../bench/orbit_grid_releases.json)
