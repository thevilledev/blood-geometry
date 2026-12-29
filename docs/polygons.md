# Classify points and join them to parcels

Use projected x, y coordinates in a common coordinate system for all inputs.
For longitude and latitude, project both the points and parcels first. The
[worked example](../examples/spatial_join.py) uses metres and runs with NumPy
and blood-geometry.

## One polygon with holes

Pass a simple exterior ring and an optional sequence of holes. Each ring
is an `(n, 2)` array. The closing vertex can be present or omitted. Winding
order has no effect on the result.

```python
import numpy as np
import blood_geometry as bg

west = np.array([[0, 0], [60, 0], [60, 60], [0, 60]])
yard = np.array([[10, 10], [30, 10], [30, 30], [10, 30]])
samples = np.array([[20, 20], [30, 20], [40, 40], [60, 30], [110, 40]])

labels = bg.locate_polygon(west, samples, holes=[yard])
assert labels.tolist() == [bg.OUTSIDE, bg.BOUNDARY, bg.INSIDE, bg.BOUNDARY, bg.OUTSIDE]
```

The `int8` result has one entry per sample. Hole interiors are outside.
Both shell and hole edges are boundaries. Select `labels == bg.INSIDE`
for strict containment or `labels != bg.OUTSIDE` for coverage.

Use simple rings with disjoint holes strictly inside the shell. The library
checks coordinate limits and requires three non-collinear vertices per ring.
It does not check for self-intersections, crossing holes or invalid nesting.
Use `locate_ring` for the even-odd rule on a single degenerate ring.

## Every matching polygon

Represent each parcel as an `(exterior, holes)` pair. Use an empty list of
holes for a parcel without holes. Separate parcels can touch, overlap or have
identical outlines.

For equal-length exteriors without holes, pass a NumPy array of shape
`(parcel_count, vertex_count, 2)` directly to `spatial_join` or
`PolygonIndex`. This builds the offsets in one pass. The index keeps
a private snapshot even if you later change the input.

```python
east = np.array([[60, 0], [120, 0], [60, 60]])
garden = np.array([[10, 10], [50, 10], [50, 50], [10, 50]])
parcels = [(west, [yard]), (east, []), (garden, [])]
offsets, ids, locations = bg.spatial_join(samples, parcels)

# Sample 3 lies on the shared edge of west and east.
span = slice(offsets[3], offsets[4])
assert ids[span].tolist() == [0, 1]
assert locations[span].tolist() == [bg.BOUNDARY, bg.BOUNDARY]
```

Each query gets a slice of the `uint64` polygon IDs and matching `int8`
locations. IDs are sorted by input order within each slice. The `uint64`
offsets start at zero and end at the total number of matches. Equal
consecutive offsets indicate a sample with no matches. An empty parcel
list produces all-zero offsets. No samples gives a single zero offset.

The join uses a temporary packed R-tree to narrow candidates by shell
bounds, then checks each candidate against the actual polygon. The final
sample above falls inside the triangular parcel's box but outside its
shell. Its result slice is empty. For repeated searches over rectangles
alone, build a `BoxIndex` once and reuse it.

## C interface

All arguments use the [standard slice ABI](c-abi.md). Coordinates are flat
double x, y pairs. Both offset arrays start at zero. `rings` counts vertices
and ends at the total vertex count. `polygons` counts rings and ends at the
total ring count. The first ring of each polygon is its shell. All counts,
offsets and IDs use `uint64_t`. Locations are `int8_t`.

- `geo_locate_polygon(vertices, rings, queries, out, info)` writes one
  location per point for a single shell and its holes.
- `geo_spatial_join_count(vertices, rings, polygons, queries, counts, info)`
  writes one count per point. Form offsets with a checked prefix sum.
- `geo_spatial_join_fill(vertices, rings, polygons, queries, offsets, ids, labels, info)`
  verifies every span against the same queries and writes sorted IDs
  and locations. Use equal capacities for the two output arrays.

On success or `ERR_OUTPUT`, `info[0]` reports the number of points for
location and count, or matches for fill. Invalid partitions and degenerate
rings give `ERR_BAD_POLYGON` (−11). A mismatched offset returns `ERR_SHAPE`.
On coordinate errors `info[1]` distinguishes vertices (0) and queries (1).
