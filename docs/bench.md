# Geometry benchmarks

**Geometry was 2.32–5.27× faster than NumPy across all 18 affine,
ray–plane and visibility cases.**
All [15 broadcast cases](../bench/README.md#geometry-revisions) ran over 10× faster
than the original Geometry build with byte-identical results.

One worker, one million results unless noted, identical float64 inputs.
Times are median milliseconds over nine calls on an Apple M1 Pro.

## Orbits and frames

| Workload | Grid | Geometry | Reference | Fastest |
|---|---|---:|---:|---|
| Two-body, default | Fresh | 1,001.39 | SciPy **43.25** | SciPy 23.16× |
| Two-body, default | Reused | **21.09** | SciPy solution 93.23 | Geometry 4.42× |
| Inertial to fixed | Fresh | **3.380** | NumPy 23.663 | Geometry 7.00× |
| Inertial to fixed | Reused | **1.756** | NumPy factors 19.371 | Geometry 11.03× |

[Fresh calls](../bench/orbit_grid_frameworks.json) include setup. Reuse
keeps Kepler terms or rotation factors, SciPy's interpolant or NumPy's
sines and cosines. All calls produce new states. Repeated propagation
also beats SciPy's faster fresh solve by **2.05×**. Including setup, that
advantage starts around call 45 on this 5,400-second trajectory.

Default results [matched every bit of the previous release](../bench/orbit_grid_releases.json)
with one and eight workers. Opt-in [dense sampling](orbits.md#dense-sampling)
took 3.652 ms with up to 7.3e-11 km and 6.8e-14 km/s error on this input.

## Per-row transforms and ray–plane intersections

| Workload | Geometry | NumPy | vs NumPy | vs original | vs previous |
|---|---:|---:|---:|---:|---:|
| 2D points | **1.517** | 8.001 | 5.27× | 15.18× | 2.19× |
| 2D vectors | **1.675** | 7.522 | 4.49× | 13.94× | 2.15× |
| 3D points | **2.956** | 13.130 | 4.44× | 11.79× | 1.86× |
| 3D vectors | **2.954** | 10.765 | 3.64× | 11.47× | 1.99× |
| Ray–plane pairs | **3.499** | 12.776 | 3.65× | 11.38× | 1.47× |
| Ray–plane grid | **3.407** | 14.191 | 4.16× | 11.34× | 1.45× |

Each transform uses a different matrix per row. The grid crosses 1,000 rays
with 1,000 planes. The last two columns come from separate runs against
the [original packed build](https://github.com/thevilledev/blood-geometry/commit/2e1bc370e8a20e1945a2ee6b2d45ad48510a25ba)
and [previous main](https://github.com/thevilledev/blood-geometry/commit/e7bb2a15cc465b911e7c1f42cae6e4b162fe6061).

## Other one-worker comparisons

| Workload | Geometry | Other library | Other time | Fastest |
|---|---:|---|---:|---|
| Web Mercator | 44.62 | pyproj | 72.04 | **Geometry** 1.61× |
| WGS84 to ECEF | 26.67 | pyproj | 63.39 | **Geometry** 2.38× |
| 3D nearest, 100k queries | 109.14 | SciPy | 143.96 | **Geometry** 1.32× |
| Natural cubic spline | 60.48 | SciPy | 134.10 | **Geometry** 2.22× |
| 3D linear track | 67.06 | NumPy | 393.05 | **Geometry** 5.86× |
| Point-in-polygon join | 473.58 | Shapely, prebuilt points | 828.81 | **Geometry** 1.75× |

Indexes are prebuilt.

[Reproduce](../bench/README.md) · [Paired rows and grids](../bench/broadcast_numpy.json) ·
[Shared inputs](../bench/shared_numpy.json) · [Other frameworks](../bench/frameworks.json) ·
[Meshes](benchmarks.md)
