# Rectangle-clipped Voronoi cells

A Voronoi cell contains the positions nearest to one site. Use
`voronoi_cells(points, bounds)` to clip all cells to a survey area,
including unbounded cells at the edge of a point cloud.

```python
import numpy as np
import blood_geometry as bg

sites = np.array([[1, 1], [3, 1], [1, 1]])
offsets, vertices = bg.voronoi_cells(sites, [0, 0, 4, 2])
assert offsets.tolist() == [0, 4, 8, 8]
first = vertices[offsets[0]:offsets[1]]
assert bg.signed_area(first) == 4.0
```

The [station example](../examples/voronoi_cells.py) measures each region
in square metres and checks their total against the survey area.

## Coordinate and row conventions

- Pass an `(n, 2)` array of projected x, y sites and bounds in the same
  units, ordered `(xmin, ymin, xmax, ymax)`. Both dimensions must be
  positive. Each input coordinate must be zero or have magnitude from
  1e-60 to 1e60. Sites outside the rectangle can still own part of it.
- `offsets` is a `uint64` array with one more entry than the site count.
  Slice the `(k, 2)` array of `float64` vertices from `offsets[i]` up to
  `offsets[i + 1]` to get the region for input row `i`.
- Each nonempty slice is a counter-clockwise ring with an implicit
  closing edge. Equal consecutive offsets indicate an empty cell, a
  point or edge contact, or a duplicate after its first occurrence.
  A single distinct site owns the entire rectangle. With no sites,
  offsets contain just zero and the vertex array is empty.
- A bisector belongs to both neighboring closed cells. Intersections
  are rounded to binary64, so independently computed corners can differ
  slightly. Roundoff can collapse extremely thin cells. When passing
  results into other exact predicates, their input coordinate limits
  still apply.

The kernel walks each site's Delaunay edges to find the neighboring
sites whose perpendicular bisectors can cut its cell. Collinear sites
use their immediate neighbors along the line. In either case it clips
the rectangle against those half-planes.

## C buffers

The generated [C header](c-abi.md) declares the following entry points.

```c
extern int32_t geo_voronoi_size(
    const double *points_ptr, size_t points_len,
    const double *bounds_ptr, size_t bounds_len,
    uint64_t *info_ptr, size_t info_len);

extern int32_t geo_voronoi_cells(
    const double *points_ptr, size_t points_len,
    const double *bounds_ptr, size_t bounds_len,
    uint64_t *offsets_ptr, size_t offsets_len,
    double *vertices_ptr, size_t vertices_len,
    uint64_t *info_ptr, size_t info_len);
```

Use interleaved x, y pairs, four bounds values and at least eight
`uint64_t` slots for `info`. First call `geo_voronoi_size`. On success,
allocate `info[0]` unsigned 64-bit offsets and `info[1]` doubles for
vertices. Call `geo_voronoi_cells` with unchanged inputs and separate
output buffers. Both calls compute the cells and return the same sizes.
Offsets count vertex rows, while the length of the vertex buffer counts
individual coordinate scalars.

If either buffer is too short, the fill call returns `ERR_OUTPUT` with
both required lengths and leaves both outputs untouched. Empty or
inverted bounds return `ERR_BOUNDS`. For coordinate errors, `info[0]`
holds the flat position and `info[1]` is 0 for points or 1 for bounds.
