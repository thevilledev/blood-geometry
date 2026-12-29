# blood-geometry

NumPy and C bindings for the geometry algorithms in [blood-incantation](https://github.com/thevilledev/blood-incantation).

- **Right answers on degenerate input.** Orientation and in-circle tests decide their sign
  exactly, so grids, collinear points, points on one circle and duplicates give correct
  results instead of crashes, loops or inverted triangles.
- **One small wheel.** No compiled Python extension: a 600 kB shared library loaded with
  `ctypes`, with NumPy as the only dependency. One wheel per platform serves every Python 3.
- **Batch calls use every core** where the work divides: predicates and mesh queries.

```python
import numpy as np
import blood_geometry as bg

pts = np.random.default_rng(0).random((100_000, 2))

bg.orient2d(pts[:-2], pts[1:-1], pts[2:])   # (n,) int8: 1 left turn, -1 right turn, 0 straight
hull = bg.convex_hull(pts)                  # (h,) uint32 indices, counter-clockwise
tris = bg.delaunay(pts)                     # (m, 3) uint32

segments = np.array([[0, 1], [1, 2]])
bg.constrained_delaunay(pts, segments)      # keeps each segment as edges
verts, tris = bg.triangulate_polygon(exterior, holes=[hole])

bvh = bg.BVH(vertices, faces)               # triangle mesh, (n, 3) float and (m, 3) int
hits = bvh.ray_cast(origins, directions)    # .t, .face, .barycentric, .position, .hit
near = bvh.closest_point(queries)           # .point, .distance, .face
dist = bvh.signed_distance(queries)         # negative inside; needs a closed mesh
```

## Status

Alpha. Blood itself is pre-alpha, and this library pins one compiler version (0.0.25).

| | |
|---|---|
| v0.1: predicates, convex hull, Delaunay, constrained Delaunay | implemented and tested |
| v0.2: BVH ray casts, closest point, signed distance | implemented and tested |
| Linux x86-64, Linux arm64, macOS arm64 | built and tested in CI, wheels included |
| PyPI | not published yet; build from source as below |
| Windows | not supported: Blood's Windows support is experimental |

## Install

Wheels are not on PyPI yet. To build one you need the Blood toolchain (Linux or macOS 15+,
with Clang 16 or newer) and Python 3.9 or newer:

```sh
git clone https://github.com/thevilledev/blood-geometry && cd blood-geometry
tools/install-blood.sh                 # installs the pinned Blood into ~/.blood
export PATH="$HOME/.blood/bin:$PATH"
make deps                              # fetches both pinned Incantation packages
python -m pip install build
make wheel                             # writes python/dist/blood_geometry-*.whl
python -m pip install python/dist/blood_geometry-*.whl
```

`make wheel` targets your own CPU family (on x86-64 it needs AVX2). Set `BLOOD_CPU=generic`
for a wheel that runs on any 64-bit CPU of the platform, as the release workflow does.

## What you get

| Function | Result |
|---|---|
| `orient2d(a, b, c)` | Sign of the turn `a → b → c`, exact. Broadcasts. |
| `incircle(a, b, c, d)` | Whether `d` is inside the circle through `a`, `b`, `c`, exact. Broadcasts. |
| `convex_hull(points)` | Corner indices, counter-clockwise, no collinear points. |
| `delaunay(points)` | Triangles, counter-clockwise, covering the hull exactly. |
| `constrained_delaunay(points, segments, region=...)` | Delaunay as far as the segments allow. Crossing segments raise `GeometryError`. |
| `triangulate_polygon(exterior, holes)` | Triangles of a polygon with holes, adding no points. |
| `BVH(vertices, faces)` | Bounding volume hierarchy over a triangle mesh; picklable, plain arrays. |
| `BVH.ray_cast(origins, directions)` | First hit per ray, watertight: no ray slips between triangles. |
| `BVH.closest_point(queries)` | Nearest point on the mesh, its distance and triangle. |
| `BVH.signed_distance(queries)` | Distance, negative inside. Sign from angle-weighted pseudonormals. |
| `merge_vertices(vertices, faces)` | Welds identical vertices, turning a triangle soup into a connected mesh. |

Every function has a docstring with shapes, dtypes and errors, and the package ships type hints.

### Errors

- `ValueError`: the input is unusable: wrong shape, NaN, an index out of range. The message
  names the array and the position.
- `bg.GeometryError`: the input is well-formed but the geometry has no answer: segments that
  cross, signed distance to an open mesh.
- `bg.BloodTrapError`: a bug in the library. It carries Blood's trap message; please report it.
  The library stays usable afterwards.

### Guarantees and limits

- Coordinates in 2D must be zero or have a magnitude from `1e-60` to `1e60`. Inside that
  range the predicates are exact; outside it you get a `ValueError`, never a wrong sign.
- Duplicate points are merged by default: only the lowest index of each position appears in
  the output. Pass `duplicates="raise"` to be told instead.
- No points are ever added, so indices always refer to your own array.
- Results are deterministic: the same input gives the same output on every run, every
  thread count and every platform.
- The library holds no state and no handles. Results are ordinary NumPy arrays you own.
- Calls release the GIL, so Python threads run in parallel, and the batch functions use a
  thread pool of their own (`BLOOD_THREADS` sets its size).

More detail: [what has been verified](docs/status.md),
[robustness and degenerate input](docs/robustness.md),
[the C ABI](docs/c-abi.md), [benchmarks](docs/benchmarks.md),
[development](docs/development.md).

## Performance

Measured, not promised: see [docs/benchmarks.md](docs/benchmarks.md), which lists every
comparison with SciPy, Triangle, GEOS, trimesh and Embree, including the ones this library
loses.

## Using it from Blood

Blood programs can depend directly on `incantation.triangulation` for 2D geometry
and `incantation.bvh` for triangle meshes. Both use `caps: []`. The [CLI example](examples/cli)
shows how to use the indexed hull and Delaunay APIs.

```blood
let xy: Vec<f64> = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
let hull: Vec<u32> = incantation.triangulation.convex_hull(xy)
let t: incantation.triangulation.Triangulation = incantation.triangulation.delaunay(xy)
```

## Licence

MIT. The shared library contains Blood's runtime, also MIT; its licence and third-party
notices are in [licenses/blood](licenses/blood) and are included in every wheel. The
algorithms come from published papers, listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md);
no code was ported from Triangle or any other library.
