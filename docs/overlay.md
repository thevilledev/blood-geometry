# Polygon overlay and repeated joins

Supply a sequence of (shell, holes) pairs, as for [spatial joins](polygons.md).
For equal-length exteriors without holes you can also supply a NumPy
array of shape `(polygon_count, vertex_count, 2)`.
Use projected coordinates, simple rings and disjoint holes strictly
inside their shell. Repeated closing vertices are optional.

| Operation | Area returned |
|---|---|
| `polygon_union(a, b)` | Either collection. Omit b to dissolve one collection. |
| `polygon_intersection(a, b)` | Both collections |
| `polygon_difference(a, b)` | The part of a outside b |

The output is a list of (shell, holes) pairs. Shells are counterclockwise,
holes clockwise, and rings omit the repeated closing vertex. A single
point or edge has no area. An empty result gives an empty list.

The kernel uses exact rational intersections and rounds output to doubles.
It can reject an overlay when rounding merges vertices, creates a crossing
or changes orientation. Pinched rings that repeat a vertex can also raise
`GeometryError`. Classification can take quadratic time on large arrangements.

## Repeated joins

Construct `index = PolygonIndex(polygons)` once. Each `index.query(points)`
returns the same offsets, polygon IDs and labels as `spatial_join(points,
polygons)`. The index owns an immutable snapshot. The query checks
candidate rings without rebuilding the tree. Overlapping polygons may
require a second call when matches outnumber queries.

## C buffers

Use [the standard slice convention](c-abi.md). Each polygon collection has
three arrays of XY doubles, uint64 vertex offsets per ring and uint64 ring
offsets per polygon. Both offset arrays include a trailing total.

- `geo_polygon_overlay(ax,ar,ap,bx,br,bp,operation,xy,rings,polygons,info)`
  uses uint32 operation 0 for union, 1 for intersection and 2 for difference.
  Probe with empty output arrays. ERR_OUTPUT reports the required numbers
  of doubles, ring offsets and polygon offsets in info[0..2]. Repeat with
  the same inputs and those capacities.
- `geo_polygon_index_build(xy,rings,polygons,boxes,links,info)` uses the
  capacities from `geo_box_size` for the polygon count. Retain all five
  buffers unchanged.
- `geo_polygon_index_query(xy,rings,polygons,boxes,links,points,offsets,ids,labels,info)`
  writes uint64 offsets, uint64 IDs and int8 labels. On success or short
  output, info[0] counts hits and info[1] counts offsets. Invalid input or
  insufficient capacity leaves the output arrays unchanged.
