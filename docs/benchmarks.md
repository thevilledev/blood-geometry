# Benchmarks

Produced by `python bench/run.py`; do not edit by hand. Times are the best of several runs,
wall clock, for the call alone (inputs already in NumPy arrays). Lower is better.

- Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores, Linux x86_64
- Python 3.13.18; blood-geometry 0.2.0, NumPy 2.5.3, SciPy 1.18.1, Shapely 2.2.0, triangle 20250106, trimesh 5.2.6, embreex 4.4.0.post1, rtree 1.4.1, GEOS 3.14.1
- Date: 2026-12-26

blood-geometry is listed with one thread and with every core (`BLOOD_THREADS`). The other
libraries are run as they come. **Bold** marks the fastest time in a row, leaving aside the
column that is not exact. Every case where another library beats blood-geometry on one
thread is listed under [Where blood-geometry loses](#where-blood-geometry-loses). Where the
note says a case is single-threaded, the two blood-geometry columns measure the same thing.

## Orientation of n point triples

blood-geometry splits the batch across threads.

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | NumPy, not exact |
|---|---|---|---|
| 1k | 0.0334 ms | **0.033 ms** | 0.00831 ms |
| 100k | 2.5 ms | **1.32 ms** | 1.1 ms |
| 1M | 26.2 ms | **12.5 ms** | 10.1 ms |

## Convex hull of n uniform points

Single-threaded in every library, blood-geometry included.

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | SciPy (Qhull) | Shapely (GEOS) |
|---|---|---|---|---|
| 1k | 0.0596 ms | **0.036 ms** | 0.142 ms | 0.344 ms |
| 100k | 4.28 ms | **4.21 ms** | 10.6 ms | 40.4 ms |
| 1M | **38.8 ms** | 39.5 ms | 103 ms | 610 ms |

## Delaunay triangulation of n uniform points

Single-threaded in every library, blood-geometry included.

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | SciPy (Qhull) | Triangle | Shapely (GEOS) |
|---|---|---|---|---|---|
| 1k | 0.756 ms | **0.494 ms** | 2.57 ms | 0.634 ms | 2.19 ms |
| 100k | **64.3 ms** | 65.8 ms | 480 ms | 85.6 ms | 416 ms |
| 1M | 807 ms | **806 ms** | 7.13 s | 1.13 s | 5.01 s |

## Delaunay triangulation of n points on a square grid

Every four neighbours share a circle, so every in-circle test is a tie: the worst case for exact arithmetic. Single-threaded.

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | SciPy (Qhull) | Triangle | Shapely (GEOS) |
|---|---|---|---|---|---|
| 1k | 0.738 ms | 0.736 ms | 6.01 ms | **0.62 ms** | 2.5 ms |
| 100k | 107 ms | 109 ms | 1.2 s | **82.1 ms** | 1.43 s |
| 1M | 1.14 s | 1.16 s | 15 s | **937 ms** | 41.1 s |

## Constrained Delaunay triangulation of a polygon with n vertices

Triangle triangulates the whole convex hull here; the others keep only the inside. Single-threaded.

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | Triangle | Shapely (GEOS) |
|---|---|---|---|---|
| 1k | **1.18 ms** | 1.19 ms | 1.38 ms | 2.05 ms |
| 100k | 317 ms | **316 ms** | 526 ms | 3.53 s |
| 1M | 4.8 s | **4.78 s** | 21.8 s | 356 s |

## Building the hierarchy over a mesh of n triangles

blood-geometry builds on one thread. The Embree time includes trimesh's own set-up.

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | Embree (via trimesh) | trimesh (rtree) |
|---|---|---|---|---|
| 1k | **0.314 ms** | 0.328 ms | 0.841 ms | 3.25 ms |
| 100k | **45.7 ms** | 47.6 ms | 61.2 ms | 354 ms |
| 1M | 540 ms | **540 ms** | 629 ms | 3.64 s |

## 100,000 rays against a mesh of n triangles

First hit per ray. As trimesh calls it, Embree traces on one thread, so compare it with the one-thread column.

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | Embree (via trimesh) | trimesh (rtree) |
|---|---|---|---|---|
| 1k | 73.6 ms | 23.2 ms | **21.7 ms** | 16.8 s |
| 100k | 137 ms | 36.8 ms | **35.7 ms** | ≈1178 s* |
| 1M | 214 ms | **49.1 ms** | 57.7 ms | failed |

- trimesh (rtree) failed: `killed by the system, most likely for running out of memory`

## 100,000 closest-point queries against a mesh of n triangles

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | trimesh (rtree) |
|---|---|---|---|
| 1k | 207 ms | **54.3 ms** | 3.03 s |
| 100k | 1.17 s | **293 ms** | ≈83.4 s* |
| 1M | 3.69 s | **837 ms** | ≈869 s* |

## 100,000 signed distances to a mesh of n triangles

| n | blood-geometry, 1 thread | blood-geometry, 4 threads | trimesh (rtree + Embree) |
|---|---|---|---|
| 1k | 207 ms | **52.6 ms** | 3.08 s |
| 100k | 1.19 s | **313 ms** | ≈84.3 s* |
| 1M | 3.78 s | **864 ms** | ≈914 s* |

## Where blood-geometry loses

- Delaunay triangulation of 1k points on a square grid: Triangle is 1.2x faster
- Delaunay triangulation of 100k points on a square grid: Triangle is 1.3x faster
- Delaunay triangulation of 1M points on a square grid: Triangle is 1.2x faster
- 100,000 rays against a mesh of 1k triangles: Embree (via trimesh) is 3.4x faster than blood-geometry on one thread; with 4 threads blood-geometry is still 1.1x slower
- 100,000 rays against a mesh of 100k triangles: Embree (via trimesh) is 3.8x faster than blood-geometry on one thread; with 4 threads blood-geometry draws level
- 100,000 rays against a mesh of 1M triangles: Embree (via trimesh) is 3.7x faster than blood-geometry on one thread; with 4 threads blood-geometry is 1.2x faster

## What the portable build costs

Release wheels are built with `BLOOD_CPU=generic` so that they run on any 64-bit CPU of
the platform. The tables above use a build for this machine's CPU family. One thread,
largest size:

| Case | This CPU family | Generic | Generic is slower by |
|---|---|---|---|
| Orientation of 1M point triples | 26.2 ms | 25.9 ms | -1% |
| Convex hull of 1M uniform points | 38.8 ms | 37.9 ms | -2% |
| Delaunay triangulation of 1M uniform points | 807 ms | 826 ms | +2% |
| Delaunay triangulation of 1M points on a square grid | 1.14 s | 1.19 s | +4% |
| Constrained Delaunay triangulation of a polygon with 1M vertices | 4.8 s | 4.78 s | -1% |
| Building the hierarchy over a mesh of 1M triangles | 540 ms | 553 ms | +2% |
| 100,000 rays against a mesh of 1M triangles | 214 ms | 212 ms | -1% |
| 100,000 closest-point queries against a mesh of 1M triangles | 3.69 s | 3.86 s | +5% |
| 100,000 signed distances to a mesh of 1M triangles | 3.78 s | 3.88 s | +3% |

## Notes

- `*` marks a time measured on 1,000 queries and multiplied by 100, because the full run
  would have taken more than 60 s.
- "NumPy, not exact" is the plain floating-point determinant. It is there to show what
  exactness costs; it gives wrong signs on near-degenerate input.
- Embree computes in single precision and is built for rendering, which is a large part
  of why it is faster per thread. blood-geometry casts in double precision. Measured here,
  Embree's tracing through trimesh used one core (CPU time equal to wall time).
- trimesh's signed distance uses Embree for the inside test when it is installed.
- blood-geometry was built with `make lib`, which targets Blood's default CPU for the
  machine (x86-64-v3 on x86-64).
- The polygon is a jagged star whose every edge cuts through many triangles of the
  unconstrained triangulation: close to a worst case for inserting segments.
- Closest-point and signed-distance queries are spread through the box around the mesh,
  so many are far from the surface, which is the slow case for a hierarchy.
- Mesh queries use a closed bumpy sphere; the 2D cases use seeded uniform points, a square
  grid and a jagged star polygon. See `bench/run.py` for the exact inputs.
