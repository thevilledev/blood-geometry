# The C ABI

`pkg/geo_cabi` exports the library to C. The Python package is one caller; anything that can
load a shared library and pass pointers can be another. `make lib` also writes the header to
`build/geo.h`.

```sh
blood build geo_cabi --release --emit cdylib --rt-prefix geo \
    --emit-header build/geo.h -o libblood_geometry.so
```

See [geographic conversions and line clipping](maps.md#c-interface) for map exports.

## Rules

1. **Every symbol starts with `geo_`.** The runtime is built with `--rt-prefix geo`, so the
   library can be loaded beside other Blood libraries without clashing.
2. **Success is `1`.** A Blood trap makes an export return zero, so `0` always means "the
   library hit a bug" and can never be mistaken for success.
3. **Expected failures are negative codes** (below). On failure, discard the output
   of any `_scratch` export.
4. **Everything is validated before anything is allocated.** A trap skips cleanup and leaks
   that call's heap memory, so bad input must be turned away first.
5. **Input and output buffers must not overlap.** Blood checks this on entry and traps.
6. **`geo_abi_version()` identifies the ABI.** It is `1`. Callers should check it once after
   loading; the Python package refuses to import on a mismatch.
7. **The library holds no state.** There are no handles, nothing to free, no initialisation.
   Every export may be called from any thread at any time.

## Slices

A Blood slice parameter becomes a pointer and a length (in elements, not bytes):

| Blood | C |
|---|---|
| `xs: [f64]` | `const double *xs_ptr, size_t xs_len` |
| `mut out: [u32]` | `uint32_t *out_ptr, size_t out_len` |

A pointer may be null only when its length is 0.

Every export ends with `mut info: [u64]`, which needs at least 8 slots. It carries counts on
success and the position of the problem on failure.

## Return codes

| Code | Name | Meaning | `info` |
|---|---|---|---|
| 1 | `OK` | Success | per function |
| 0 | | The library trapped: a bug. Read `geo_last_trap_msg` on the same thread. | |
| -1 | `ERR_SHAPE` | Array lengths do not fit together | |
| -2 | `ERR_NOT_FINITE` | A coordinate is NaN or infinite | `[0]` position in the flat array |
| -3 | `ERR_RANGE` | A coordinate is outside the supported range | `[0]` position |
| -4 | `ERR_INDEX` | An index refers to a point that does not exist | `[0]` position in the index array |
| -5 | `ERR_CROSSING` | Two constraint segments cross | `[0]` segment being inserted, `[1]`, `[2]` ends of the edge in its way |
| -6 | `ERR_OUTPUT` | An output array is too small | `[0]` the length needed |
| -7 | `ERR_TOO_MANY` | Too many points for 32-bit indices or a packed tree too large to address | |
| -8 | `ERR_BAD_BVH` | The arrays are not a hierarchy for this mesh | |
| -9 | `ERR_BAD_BOX` | Invalid packed rectangle index | |
| -10 | `ERR_BOUNDS` | Rectangle minimum exceeds its maximum | `[0]` row number |

For ray casts, `info[1]` is 1 when the offending number was in the directions rather than
the origins.
For `geo_locate_ring` coordinate errors, `info[1]` is 0 for the ring and 1 for the queries.
For `geo_simplify_indices`, `info[1]` is 0 for an invalid coordinate and 1 for an invalid
tolerance. A negative tolerance returns `ERR_RANGE` and a nonfinite one returns `ERR_NOT_FINITE`.

## Output sizes

Most results fit in a buffer sized from the input. Rectangle intersections use a count and fill pass.

| Result | Slots needed |
|---|---|
| Signed area | 1 double |
| Locations of `m` points | `m` signed bytes |
| Simplification of an `n`-point line | `n` unsigned 64-bit indices |
| Hull of `n` points | `n` |
| Triangles of `n` points (Delaunay or constrained) | `6n` (fewer than `2n` triangles) |
| Hierarchy over `n` triangles, `m = max(2n - 1, 0)` nodes | `boxes` `6m`, `links` `2m`, `order` `n` |

The count actually written comes back in `info[0]`.

See [triangle sampling](sampling.md#c-interface) for face neighbors and batched barycentric queries.

## Functions

2D points are `x, y` pairs in one flat array; 3D points are `x, y, z` triples.

| Export | Does |
|---|---|
| `geo_abi_version()` | Returns 1 |
| `geo_orient2d(a, b, c, out, info)` | One sign per row into `out` (`int8`) |
| `geo_incircle(a, b, c, d, out, info)` | One sign per row |
| `geo_convex_hull(pts, out, info)` | Hull indices; `info[0]` = count |
| `geo_signed_area(ring, out, info)` | Signed area, positive for counter-clockwise input. `info[0]` = 1 |
| `geo_locate_ring(ring, queries, out, info)` | One `int8_t` per point, 0 outside, 1 boundary, 2 inside. `info[0]` = query count |
| `geo_simplify_indices(pts, tolerance, out, info)` | Increasing `uint64_t` row indices. `info[0]` = number retained. `tolerance` is a finite nonnegative double in coordinate units |
| `geo_delaunay2d(pts, tris, info)` | `info[0]` = triangles, `info[1]` = duplicates merged |
| `geo_cdt2d(pts, segs, interior, tris, info)` | As above with segments; `interior` 1 keeps only enclosed triangles |
| [`geo_contour_offsets` and `geo_contour_fill`](contours.md#c-abi) | One range of segments per requested terrain height |
| [`geo_voronoi_size` and `geo_voronoi_cells`](voronoi.md#c-buffers) | One range of clipped vertices per input site |
| `geo_bvh_build(verts, faces, boxes, links, order, info)` | `info[0]` = nodes used |
| `geo_bvh_check(verts, faces, boxes, links, order, info)` | Fully validates a hierarchy that came from elsewhere |
| `geo_mesh_normals(verts, faces, edge_n, vert_n, info)` | Pseudonormals for signed distance; `info[0]` = closed, `info[1]` = inward |
| `geo_bvh_ray_cast(verts, faces, boxes, links, order, origins, dirs, out, info)` | 4 doubles per ray: `t`, `w1`, `w2`, face or -1 |
| `geo_bvh_closest(verts, faces, boxes, links, order, queries, out, info)` | 5 doubles per query: point, distance, face |
| `geo_bvh_signed_distance(..., edge_n, vert_n, inward, queries, out, info)` | As above, distance negative inside |
| [`geo_fit_plane` and `geo_point_normals`](planes.md#c-interface) | Fit a plane to XYZ rows or estimate unit normals with a validity mask |
| `geo_selftest_trap(xs)` | Traps on purpose and returns 0, to test trap reporting |

Both ring operations accept open or explicitly closed rings of projected x, y pairs.
Coordinates must be zero or have magnitude in `[1e-60, 1e60]`.
Area is in squared coordinate units. Location uses the even-odd rule.

See [polygon location and joins](polygons.md#c-interface) for ring and polygon offsets.

### The hierarchy layout

A hierarchy is three flat arrays that the caller owns, so it can be saved, memory-mapped or
sent to another process as it is:

- `boxes`: 6 doubles per node: low corner, then high corner.
- `links`: 2 `uint32` per node. `(0, child)` is an inner node whose children are nodes
  `child` and `child + 1`. `(n, start)` with `n > 0` is a leaf holding triangles
  `order[start .. start + n]`.
- `order`: a permutation of the triangle indices.

See [triangle connectivity and rendering normals](mesh.md#c-buffers) for separate shading buffers.

Node 0 is the root. Queries check only that the array lengths fit, and trap rather than read
out of bounds if the contents are damaged; run `geo_bvh_check` once on arrays from an
untrusted source.

See [bounded rays and refitting](rays.md#c-interface) for visibility and vertex motion.
[Prepared first hits](rays.md#prepared-first-hits) describes the two exports
for repeated queries, `geo_bvh_prepare_rays` and `geo_bvh_ray_hits_prepared`.

### Packed rectangle index

Each input or query rectangle is four doubles in `xmin, ymin, xmax, ymax`
order. Use projected coordinates within the planar limits. Zero width and
height are valid. Edges and corners are inclusive. Counts, offsets, links
and row IDs are `uint64_t`. The library uses a fanout of 16.
For nearest neighbors, [`geo_box_nearest`](box-nearest.md#c-interface)
reuses the same arrays and returns squared point-to-box distances.

1. Call `geo_box_size(count, info)` with the number of input rows. Allocate
   `info[0]` doubles for `boxes` and `info[1]` integers for `links`.
2. Call `geo_box_build(items, boxes, links, info)`. It reports both required
   lengths on success or `ERR_OUTPUT`. Keep only these prefixes. The input
   can be released after construction.
3. When restoring buffers, call `geo_box_check(count, boxes, links, info)`
   once. This validates the leaf ID permutation, child ranges and parent
   bounds. Leaves store the indexed data. Keep both buffers unchanged.
   Queries check lengths and rely on prior construction or validation.
4. Call `geo_box_count(count, boxes, links, queries, out, info)`. For `m`
   queries, reserve `m` counts. `info[0]` returns `m` on success or `ERR_OUTPUT`.
   Form `m + 1` offsets starting at zero by adding the counts. Check for
   overflow on each addition and before converting the total to bytes.
5. Call `geo_box_fill(count, boxes, links, queries, offsets, ids, info)`
   with the same queries. Each span must exactly match its count. The call
   checks every span before writing. A mismatch returns `ERR_SHAPE` and a
   short buffer returns `ERR_OUTPUT`. On success or `ERR_OUTPUT`, `info[0]`
   is the required number of IDs. Each span contains sorted original row IDs.
   Empty batches use one zero offset and no IDs.

See [KD-tree queries and clustering](point-cloud.md#c-interface) for point-cloud buffers.

## Traps

When an export returns 0, these give the reason. Call them on the same thread, right after
the failed call, because the next call overwrites the record:

```c
int32_t     geo_last_trap_code(void);
const char *geo_last_trap_msg(void);
```

The library stays usable. A trap leaks whatever that one call had allocated, which is why
rule 4 exists. `geo_selftest_trap` traps on purpose so a caller can test this path.

## Threads

The Python bindings use `ctypes.CDLL`, which releases the GIL for the
duration of each native call. Python argument handling and result object
creation still use the GIL on standard CPython. Keep input arrays unchanged
until the call finishes, including when several threads share a mesh.

Large batches of predicates, BVH queries, triangle location and
[attribute interpolation](sampling.md#c-interface) use the native worker
pool. So do rectangle counts and nearest queries, KD-tree neighborhood
searches, the four [coordinate transforms](maps.md#c-interface),
[paired frame rotations](orbits.md#paired-frame-rotations) and
[two-body propagation](orbits.md#sampling-one-orbit).
The pool defaults to the CPU count. Set `BLOOD_THREADS` before importing
the library to choose a different size. See the [batch benchmarks](../bench/README.md#native-numpy-batches)
for measurements with one and four workers.

Any thread may call the library without registering first. Blood keeps a little memory for
each calling thread and frees it when the thread ends; `geo_thread_leave()` frees it earlier.

## Broadcast batches

For spatial exports that take a `shapes` slice, store each input separately
in row-major order. Pass pointer and element-count pairs. Supply a flat
`uint64_t` shape table containing the batch dimensions of each input in
argument order. Pad shorter shapes on the left with ones. Exclude the
dimensions of each item. For example, two matrices and three points can
form a grid with `[2, 1, 1, 3]`. An empty table denotes scalar operands.

The table must describe each buffer exactly. Matching axes must be equal
or one. The output follows the broadcast shape in row-major order.
The eight-slot info buffer reports the item count on success, the required
output length in elements for a short buffer, or the first failing row for
a domain error. Nonfinite values take precedence over domain errors and
use the flat index in the equivalent packed input. Errors leave the output
untouched for the packed, shared and broadcast exports.

The [transform scratch variants](transforms.md#per-row-and-crossed-transforms)
accept disposable output storage. On failure it may be partially written.
