# Sampling an indexed triangle mesh

Build a `TriMesh2D` once from projected x, y coordinates and triangle indices.
The triangles determine the domain. A polygon's holes and gaps between disjoint
components stay empty. A point on a boundary edge belongs to its triangle.
If several faces contain a point, including on a shared edge or vertex, the
lowest input face ID wins.

```python
import numpy as np
import blood_geometry as bg

xy = np.array([[0, 0], [2, 0], [2, 2], [0, 2]])
mesh = bg.TriMesh2D(xy, [[0, 1, 2], [0, 2, 3]])
samples = mesh.locate([[1, 1], [0, 1], [3, 1]])
print(samples.face)   # [ 0  1 -1]
print(samples.valid)  # [ True  True False]

heights = [10, 12, 16, 14]
print(samples.interpolate(mesh.triangles, heights))  # [13. 12. nan]
```

## Triangles and boundaries

The mesh copies `vertices` of shape `(n, 2)` and `triangles` of shape `(m, 3)`.
The coordinates follow the [planar limits](robustness.md). Either winding works.
Zero-area faces, invalid indices and edges incident to more than two faces raise
`ValueError`. Construction does not check for intersections between faces.

Read `mesh.neighbors[i, j]` for the face across the edge opposite corner `j`
of face `i`. For example, corner 0 is opposite the edge between corners 1 and 2.
A value of `-1` marks a boundary, including the edge of a hole. Faces must share
vertex indices to count as neighbors. All three mesh arrays are read-only.

## Sample once and reuse the weights

`mesh.locate(queries)` accepts shape `(..., 2)`. A packed R-tree finds candidate
triangles, then orientation tests decide which contain the point. The result
has the following arrays.

| Field | Shape | Outside the domain |
|---|---|---|
| `face` | `(...,)` | `-1` |
| `valid` | `(...,)` | `False` |
| `barycentric` | `(..., 3)` | Three zeros |

Weights follow the input vertex order and sum to one up to rounding on a hit.
For a single attribute array, `mesh.interpolate(queries, values)` performs both
steps. For several attributes, keep the samples and call
`samples.interpolate(mesh.triangles, values)` repeatedly. Heights of shape
`(n,)`, colors of shape `(n, 3)`, UVs of shape `(n, 2)` and higher-dimensional
per-vertex arrays all work. The result uses float64 and preserves the query
shape followed by the trailing dimensions of the attribute array. Set
`fill_value` to replace the default NaN for misses.

Use the same operation on a BVH ray result with
`hits.interpolate(bvh.faces, values)`. The hit mask is `hits.hit`. Always supply
the same triangle rows and vertex order that produced the weights.

Run the [terrain and ray example](../examples/triangle_sampling.py) with
`python examples/triangle_sampling.py` after installing the wheel.

## C interface

Use the [standard slice ABI](c-abi.md). Vertices are flat double x, y pairs
and triangles are uint32 triples. Keep the vertex order and face rows fixed.

- `geo_trimesh_build(vertices, triangles, neighbors, boxes, links, info)`
  produces three int64 neighbors per face, with −1 for boundary edges. Obtain
  the required double box and uint64 link capacities with `geo_box_size` on
  the face count. Success and `ERR_OUTPUT` report the three required scalar
  lengths in `info[0..3]`. `ERR_BAD_MESH` (−13) identifies a degenerate face
  by row in `info[0]`, or reports the number of faces for non-manifold edges.
- `geo_trimesh_locate(vertices, triangles, boxes, links, queries, out, info)`
  uses those unchanged buffers. Reserve four doubles per x, y query. A hit
  returns the face ID followed by three barycentric weights. A miss returns
  (−1, 0, 0, 0). `info[0]` gives the required output length in doubles.
- `geo_interpolate(faces, ids, weights, values, width, fill, out, info)`
  gathers vertex attributes for a batch of hits. Supply uint32 triangle
  triples, one signed 64-bit face ID and three double weights per query.
  Each vertex has `width` consecutive doubles, with `width` a positive
  uint64. Each result has the same width. Negative face IDs write the
  scalar double `fill` to each component. The function validates every
  index before writing. For `ERR_INDEX`, `info[0]` gives the flat index
  in `faces` when `info[1]` is 0 or in `ids` when it is 1. Success and
  `ERR_OUTPUT` report the required number of doubles in `info[0]`.

NumPy uses this export directly for aligned, contiguous float64 attributes
with positive width and scalar fill. For other standard numeric dtypes
it converts the table when there are at least as many queries as vertices.
For sparse sampling of a table that would require conversion, extended
precision, zero-width attributes or array fills, it uses NumPy indexing
and contraction.
