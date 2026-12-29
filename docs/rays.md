# Visibility and moving meshes

`BVH.occluded` asks whether a ray reaches any triangle in a chosen interval.
It stops at the first qualifying intersection. Use `BVH.ray_cast` when you
need a hit position, face ID or barycentric weights.

```python
import numpy as np
from blood_geometry import BVH

vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
tree = BVH(vertices, [[0, 1, 2]])
samples = np.array([[0.2, 0.2, 1], [1.5, 0.2, 1]])
light = np.array([0.2, 0.2, -1])

blocked = tree.occluded(samples, light - samples, t_max=1)
assert blocked.tolist() == [True, False]
```

The position along a ray is `origin + t * direction`. The closed interval
`[t_min, t_max]` defaults to `[0, +inf]`. In the example the direction
vector runs all the way to the light, so 1 is the endpoint. With a unit
direction, both bounds are distances. Set a small positive `t_min` to skip
a surface at the origin. A farther surface can still block the ray.

The origins and directions have shape `(..., 3)`. Their leading dimensions
broadcast with the lower and upper bounds. The result is a Boolean array
of that broadcast shape. A zero direction always misses. A lower bound
must be finite and nonnegative. An upper bound may be infinite and must
be at least as large as the lower bound.

## Repeated first hits

For many batches of slightly changing rays on one mesh, use
`plan = tree.prepare_rays(origins, directions, origin_margin=dr, direction_margin=ds)`.
Then call `plan.ray_cast(new_origins, new_directions)` with the same broadcast
shape. The result has the same fields and bits as `tree.ray_cast` on those
new inputs. The plan retains the original tree and candidate triangles.
It recomputes intersections on every call.

Each margin is a finite nonnegative limit on the change in each component
from the **initial** ray, in the vector's own units. Both default to zero.
Use small margins that cover typical motion. Rays outside the region,
ambiguous ties and candidate overflows automatically use ordinary traversal.
Wide margins can eliminate the speedup.

`plan.nbytes` is 248 bytes per ray, excluding the tree. Preparing a batch
costs several casts. See the [measured break-even points](bench.md).
After a refit, prepare a new plan for the returned tree. The old plan
continues to query the original mesh.

## Moving vertices

Use `refit` when the vertex positions change between frames but the triangle
connectivity stays the same.

```python
moved = tree.refit(vertices + [0, 0, -2])
assert not moved.occluded(samples, light - samples, t_max=1).any()
assert tree.occluded(samples, light - samples, t_max=1).any()
```

The returned hierarchy copies the new vertices, recomputes all node bounds
and shares the read-only faces, child links and triangle order. The original
tree stays usable. The new hierarchy computes signed-distance pseudonormals
on demand. A large deformation can make the node boxes overlap heavily,
which can slow queries. Rebuild the tree if that happens or if the faces
change.

## C interface

Use the usual [C array and status conventions](c-abi.md). Keep the original
vertex indices, faces, links and triangle order. Validate a hierarchy loaded
from storage with `geo_bvh_check` before querying it.

- `geo_bvh_occluded(verts, faces, boxes, links, order, origins, dirs, t_min, t_max, out, info)`
  takes one origin and direction triple and two double bounds per ray.
  Supply one `uint8_t` output slot per ray. A hit writes 1 and a miss writes
  0. On success or `ERR_OUTPUT`, `info[0]` gives the number of rays. Invalid
  intervals return `ERR_BAD_INTERVAL` (-15) with the offending row in
  `info[0]`. The call checks every ray before writing and splits large
  batches across the thread pool.
- `geo_bvh_refit(verts, faces, links, order, boxes, info)` takes the new
  coordinates and writes six doubles per node. The box buffer may be new
  or reused. On success or `ERR_OUTPUT`, `info[0]` is the node count.
  Invalid hierarchy topology returns `ERR_BAD_BVH`. Rejecting the mesh,
  topology or output capacity leaves the output untouched. Recompute the
  pseudonormals with `geo_mesh_normals` before querying signed distances
  against the new mesh.

### Shared inputs and separate hit arrays

`geo_bvh_ray_hits(verts, faces, boxes, links, order, origins, dirs, t, ids, bary, xyz, info)`
accepts a single origin or direction triple for the batch. Supply one double
`t`, one signed 64-bit face ID, three barycentric weights and three XYZ doubles
per ray in four separate output buffers. A miss writes positive infinity,
−1, three zeros and three NaNs. The binding stages one Incantation hit per
ray while workers traverse the hierarchy, then fills the arrays in one pass.

`geo_bvh_occluded_broadcast` uses the arguments and results of
`geo_bvh_occluded`. It accepts a shared origin, direction, lower bound or
upper bound independently.

For either export, the largest input row count among ray vectors and any
bounds gives the batch size. Each of these inputs must have one row or the
batch size. For an empty batch, supply empty ray and bound slices.
`info[0]` gives the batch size on success or `ERR_OUTPUT`. Python handles
partial broadcasts across multiple axes before calling these exports.

### Prepared first hits

`geo_bvh_prepare_rays(verts, faces, boxes, links, order, origins, dirs, radius, spread, plan, info)`
takes the same vector layouts as `geo_bvh_ray_hits`. The two scalar doubles
are the origin and direction margins. Negative or nonfinite margins return
`ERR_RANGE`. On success or `ERR_OUTPUT`, `info[0]` gives the required number
of doubles, currently 31 per ray. Extra output capacity is untouched.

`geo_bvh_ray_hits_prepared(verts, faces, boxes, links, order, origins, dirs, plan, t, ids, bary, xyz, info)`
takes the exact plan prefix written above and returns the same fields as
`geo_bvh_ray_hits`. Use the same ray count. Only the length of the opaque
buffer is checked. Keep it unchanged and use it only with the same library,
mesh and hierarchy. A refit or rebuild invalidates it.
