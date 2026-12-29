# Nearest rectangles

Use `BoxIndex.nearest(points, k=1)` to find nearby closed boxes in projected
coordinates. The distance is the Euclidean gap from a point to the closest
position in the rectangle. A point on an edge, at a corner or inside a box
has distance zero. The same rule works for boxes with zero width or height.

```python
from blood_geometry import BoxIndex

index = BoxIndex([[0, 0, 10, 4], [10, 0, 12, 4], [20, 0, 25, 4]])
ids, distances = index.nearest([[10, 2], [15, 8]], k=2)
print(ids)        # [[0, 1], [1, 0]]
print(distances)  # [[0, 0], [5, sqrt(41)]]
```

For `m` query points of shape `(m, 2)` and `n` indexed rectangles, both
outputs have shape `(m, min(k, n))`. The ID array contains original
`uint64` row indices. Distances are `float64`, measured in the coordinate
units. Equal distances favor smaller row IDs. A zero k or an empty tree
returns zero columns. A single neighbor keeps its column dimension.
Coordinates must be zero or have magnitude from `1e-60` through `1e60`.

For polygon envelopes the distance to the rectangle is a lower bound on
the distance to the enclosed polygon. Check the actual polygon geometry
when ranking by distance to polygon boundaries.

## C interface

Use `geo_box_nearest(count, boxes, links, points, k, ids, distances, info)`
with the same [packed rectangle index](c-abi.md#packed-rectangle-index)
as the intersection queries. Use a built or validated index and keep its
buffers unchanged. Pass `count` and `k` as `uint64_t` and points as flat
pairs of doubles. Reserve `m * min(k, count)` slots in each output.
The C function writes row IDs as `uint64_t` and **squared** distances as
doubles in row-major order. Python takes their square roots.

On success or `ERR_OUTPUT`, `info[0]` gives the required number of slots
per output and `info[1]` gives the number of columns. A rejected batch
leaves both outputs unchanged. Large batches run on the query thread pool.
