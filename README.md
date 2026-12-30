# blood-geometry

Triangulate 2D points, cast rays at a 3D mesh, or find the nearest point on its
surface. The NumPy and C bindings use the geometry algorithms in
[blood-incantation](https://github.com/thevilledev/blood-incantation).

## Install from source

You'll need [uv](https://docs.astral.sh/uv/getting-started/installation/), Make
and Clang 16+ on Linux (x86-64 with AVX2 or arm64) or macOS 15+ (Apple silicon).
The examples use Python 3.12. The bindings support Python 3.9+.
The setup script installs the pinned Blood 0.0.28 toolchain.

```sh
git clone --branch main https://github.com/thevilledev/blood-geometry.git
cd blood-geometry
uv venv --python 3.12
source .venv/bin/activate
uv pip install build

tools/install-blood.sh
export PATH="$HOME/.blood/bin:$PATH"
make deps
make wheel
uv pip install python/dist/blood_geometry-*.whl
```

The wheel includes the native library. NumPy is the only Python runtime dependency.
If you have several Clang versions installed, set `BLOOD_CC` to the compiler path
before running `make wheel`.

## Explore Earth in the terminal

Run `make orbit` in a true-color terminal. Drag the globe, scroll to zoom,
or press Tab to fly to a region. Press 2, 3 or 4 to inspect the rocket, ship
or satellite. Press 5 for a terrain mesh and Q to quit.
[Orbit](examples/orbit) also opens your own triangle meshes and includes
a frame-time benchmark.

## Fit a surface to XYZ samples

For an unconnected point cloud, call `bg.fit_plane(points)` to recover a
centroid, unit normal and RMS error. Use `bg.point_normals(points, k=12)`
for local estimates. The [plane fitting guide](docs/planes.md) explains
how to identify neighborhoods without a unique normal.

## Triangulate a set of points

Start with a square and a point in the middle. The hull contains the four corners.
The triangulation uses the middle point to form four triangles.

```python
import numpy as np
import blood_geometry as bg

points = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1]])
hull = bg.convex_hull(points)
triangles = bg.delaunay(points)

print(hull.tolist())            # [0, 1, 2, 3]
print(triangles.shape)          # (4, 3)
print(points[triangles].shape)  # (4, 3, 2)
```

Both functions return indices into `points`. Use `points[triangles]` to get the
coordinates, or index a matching array of colours or elevations the same way.

Build `bg.TriMesh2D(vertices, triangles)` and call `mesh.locate(queries)`
to get face IDs, barycentric weights and a validity mask. Use the same
weights to [interpolate elevations, colors or UVs](docs/sampling.md).
The interpolation method also works on 3D BVH ray hits.

For boundaries and holes, see the [triangulation notebook](examples/notebooks/02_triangulation.ipynb).
Use [contour segments](docs/contours.md) to trace elevations across indexed
triangles or [clipped Voronoi cells](docs/voronoi.md) to measure the area
closest to each station in a rectangular window.

## Project, split and clip a track

Use [Web Mercator and XYZ tiles](docs/maps.md) to draw projected segments.
The [date-line example](examples/date_line.py) splits a Pacific crossing
between two adjacent map tiles. WGS84 Earth-centred and local east, north,
up coordinates are available for 3D scenes.

## Measure a parcel and classify samples

Use projected x, y coordinates in the same units for both arrays. A ring
closes automatically. Repeating its first vertex at the end also works.

```python
import blood_geometry as bg

parcel = [[0, 0], [20, 0], [20, 10], [0, 10]]
samples = [[-1, 5], [0, 5], [10, 5]]
print(bg.signed_area(parcel))  # 200.0 square metres for inputs in metres
labels = bg.locate_ring(parcel, samples)
assert labels.tolist() == [bg.OUTSIDE, bg.BOUNDARY, bg.INSIDE]
covered = labels != bg.OUTSIDE  # include the boundary
```

Counter-clockwise rings have positive signed area. Reversing the vertices
changes the sign and leaves the labels unchanged.

## Simplify a projected GPS track

Classify the original samples before simplifying the path. Use the retained
row indices to keep timestamps and elevations aligned, even when two GPS
samples have identical coordinates.

```python
import numpy as np
import blood_geometry as bg

points = np.array([[0, 0], [1, 1], [1, 1], [2, 0]])
times = np.array([0, 5, 10, 15])
elevations = np.array([8.1, 8.3, 8.4, 8.9])
kept = bg.simplify_indices(points, tolerance=0.5)
print(kept.tolist())  # [0, 1, 3]
print(points[kept], times[kept], elevations[kept])
```

The tolerance uses the same units as the points. Douglas–Peucker simplifies
lines and can create self-intersections. Use a topology-preserving algorithm
for polygons.

Run [the track example](examples/projected_track.py) with the installed wheel.
The optional plot shows the simplified track over the parcel triangulation.

```sh
python examples/projected_track.py
uv pip install matplotlib
python examples/projected_track.py --plot track.png
```

## Cast rays at a mesh

Build a bounding volume hierarchy (`BVH`) once and reuse it for batches of queries.
Use `mesh.occluded` to test visibility over a bounded ray and `mesh.refit`
to update vertex positions without rebuilding the tree. See the [moving mesh guide](docs/rays.md).

Here two rays point down at a single triangle.

```python
import blood_geometry as bg

vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
mesh = bg.BVH(vertices, faces=[[0, 1, 2]])
origins = [[0.25, 0.25, 1], [2, 2, 1]]
hits = mesh.ray_cast(origins, directions=[0, 0, -1])

print(hits.hit.tolist())            # [True, False]
print(hits.position[hits.hit])      # [[0.25 0.25 0.  ]]
```

For picking, inspect [mesh topology and shading normals](docs/mesh.md).
The [roof example](examples/pick_mesh.py) uses the hit weights to interpolate
a surface normal at the selected point.

Use `mesh.closest_point(origins)` to find the nearest surface points.
For a closed mesh with consistent winding, `mesh.signed_distance(origins)`
returns negative distances inside. [Explore mesh queries](examples/notebooks/03_mesh_queries.ipynb).

## Join points to polygons

Use `locate_polygon(exterior, samples, holes=[yard])` for one parcel or
`spatial_join(samples, parcels)` for a collection. The [polygon guide](docs/polygons.md)
shows how to keep all matches for overlapping parcels and shared edges.

## Find intersecting rectangles

Build a `BoxIndex` once for a set of projected rectangles. Each row is
`[xmin, ymin, xmax, ymax]`. Touching a corner or an edge counts as a match.
Use the same x, y twice for a point query.

```python
import blood_geometry as bg

index = bg.BoxIndex([[0, 0, 2, 2], [2, 0, 4, 2]])
queries = [[2, 1, 2, 1], [6, 6, 7, 7]]
print(index.count(queries).tolist())  # [2, 0]
offsets, ids = index.query(queries)
for i in range(len(queries)):
    print(ids[offsets[i]:offsets[i + 1]].tolist())  # [0, 1] then []
```

Each group contains original row IDs in ascending order. Save the packed
index with `np.savez("parcels.npz", **index.to_arrays())` and reload it
with `bg.BoxIndex.from_arrays(**arrays)` inside a `with np.load("parcels.npz") as arrays` block.

To find [the nearest rectangles](docs/box-nearest.md), call
`ids, distances = index.nearest([[1, 0]], k=2)`. Distances measure the
gap to each rectangle and are zero inside it.

For polygon searches, use bounding boxes to narrow the candidates and
check each ring to decide containment. The [parcel example](examples/box_candidates.py)
shows overlaps, a shared edge and a point inside a triangle's box but
outside its boundary.

## Search a point cloud

Build `tree = bg.KDTree(points)` and call `tree.nearest(queries, k=3)` for
original row IDs and distances. Use `tree.within(queries, radius)` to return
all neighbors or `tree.dbscan(radius, min_points=5)` to cluster the indexed
points. See the [point-cloud guide](docs/point-cloud.md).

## Transform points and directions

Apply, compose and invert 2D and 3D affine matrices, or interpolate rotations with `slerp`. [API and array layouts](docs/transforms.md)

## Intersect rays with analytic surfaces

Query rays against spheres, ellipsoids, boxes, capsules or planes and measure point-to-segment distances. [API and array layouts](docs/primitives.md)

## Convert local frames and measure geodesics

Use `ecef_to_geodetic`, `enu_to_ecef`, NED conversions and direct or inverse surface geodesics. [API and array layouts](docs/ellipsoid.md)

## Interpolate data and find roots

Use linear or Hermite interpolation, fit a natural cubic spline or find a bracketed polynomial root. [API and array layouts](docs/numerics.md)

## Compare moving objects

[Sample tracks and find encounters](docs/tracks.md) between recorded timestamps, even on different time grids.

## Propagate two-body states

Use `propagate_two_body(state, elapsed, mu)` with a vector of time offsets.
The default can use short Taylor expansions on dense grids. Pass
`dense=False` for the previous bitwise results from independent solves.
See [sampling modes and array layouts](docs/orbits.md#dense-sampling).

## Measure visibility and coverage

Use `sensor_footprint` for circular sensors and `visibility_windows` for sampled elevation thresholds. [API and array layouts](docs/visibility.md)

## Combine polygon areas and reuse indexes

Use [polygon overlay and prepared queries](docs/overlay.md) to dissolve overlaps, subtract exclusions and classify repeated batches.

## Working on the bindings

Run `uv pip install pytest hypothesis`, then `make check test pytest`.
The [development guide](docs/development.md) covers the project layout, optional
cross-checks and wheel builds.

- **C** — `make lib` builds the shared library and generates `build/geo.h`. [C ABI](docs/c-abi.md)
- **Blood** — Use `incantation.geometry`, `incantation.rtree`, `incantation.triangulation` and `incantation.bvh` directly. [CLI example](examples/cli)
- **Performance** — [Single-worker benchmarks](docs/bench.md) · [Triangulation and mesh benchmarks](docs/benchmarks.md)
- **Numerics** — `orient2d` and `incircle` return exact signs within the supported range.
  Mesh queries use double precision. [Limits and degenerate inputs](docs/robustness.md)

The [bindings](LICENSE) and Blood runtime use MIT. Incantation uses Apache-2.0.
[Licences](licenses) · [Algorithm references](THIRD-PARTY-NOTICES.md)
