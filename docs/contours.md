# Terrain contours

`contour_segments(vertices, triangles, heights, levels)` cuts an indexed
terrain at one or more elevations. Each triangle has a linear height field.
Pass projected x, y coordinates and the original triangle indices. To keep
holes empty, pass only the interior triangles from `triangulate_polygon`.

```python
import blood_geometry as bg

xy = [[0, 0], [2, 0], [2, 2], [0, 2]]
faces = [[0, 1, 2], [0, 2, 3]]
offsets, segments = bg.contour_segments(xy, faces, [0, 2, 2, 0], [1, 3])
print(offsets.tolist())    # [0, 2, 2]
print(segments.shape)      # (2, 2, 2)
```

For level `i`, use `segments[offsets[i]:offsets[i + 1]]`. Offsets are
`uint64` and count segments. Each segment has two x, y endpoints in
`float64`. Levels retain their input order, including duplicates. An empty
level list gives offsets `[0]` and an empty array of shape `(0, 2, 2)`.

The segments are undirected and listed in input face order within each
level. A shared edge is interpolated from the same endpoint in both faces,
so adjoining segments meet at identical coordinates. Segments remain
separate. The [terrain example](../examples/terrain_contours.py) measures
their total length while excluding a survey gap.

## Exact heights and plateaus

- An isolated vertex at the level produces no segment. If the opposite
  edge crosses the level, the segment ends at the exact vertex.
- A whole edge on the level appears once if at least one incident face is
  non-flat. The first such face owns it.
- A completely flat face produces no segments. Adjacent flat faces never
  add an internal diagonal. A fully flat mesh gives an empty result.
- Endpoints that round to the same position produce no segment.

Vertices obey the [planar coordinate limits](robustness.md). Heights and
levels must be finite and in the same units. Both triangle windings work.
Zero-area faces and edges incident to more than two faces are invalid.
Shared vertices must use the same indices.

## C ABI

The [standard slice and status rules](c-abi.md) apply. Use the same
inputs for both calls. `vertices` contains double x, y pairs, `faces`
contains triples of uint32 vertex IDs, `heights` contains one double per
vertex and `levels` contains one double per requested height.

1. `geo_contour_offsets(vertices, faces, heights, levels, offsets, info)`
   writes one uint64 offset per level plus a final total. On success
   `info[0]` is the total segment count.
2. `geo_contour_fill(vertices, faces, heights, levels, offsets, segments, info)`
   checks every span and fills four doubles per segment in x0, y0, x1, y1
   order. Pass exactly the offsets written in step 1. On success
   `info[0]` is the number of doubles written.

For a short buffer, `ERR_OUTPUT` gives the required element count in
`info[0]`. For a non-finite value, `info[0]` gives its flat index and
`info[1]` identifies vertices (0), heights (1) or levels (2).
`ERR_CONTOUR` (-16) indicates an invalid mesh, an unrepresentable result
size or a mismatch between the offset spans and the actual contours.
A malformed offsets array can also return `ERR_SHAPE`. Errors leave
the output buffers unchanged.
