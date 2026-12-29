# Analytic intersections and distances

Use one Cartesian frame. Line intersections use origin + t * direction.
A zero direction misses. For solids the two parameters describe the
closed interval inside the solid. Clip against [0, infinity) for a ray
and [0, 1] for a segment whose direction equals end minus start.
The ray bindings return the clipped pair or two NaNs for a miss.
Planes return a single t or NaN, including coplanar rays. Radii and
semi-axes must be positive. Box bounds are inclusive. These calculations
use double precision. Grazing and nearly parallel lines can be sensitive
to rounding. Use comparable length scales.

The planar segment binding returns two points. They coincide for a
single contact, delimit an overlap in lexicographic order, and are all
NaN for disjoint segments. Classification uses exact orientation signs.
Constructed intersection coordinates are rounded.

## Array interface

The last axes below describe one item. Leading axes broadcast. Each C
function accepts packed input rows in the listed order, output rows and
the usual eight-slot info buffer. All components are doubles in row-major
order. See [the batch conventions](transforms.md#batch-conventions).

| Python function | Input fields | Result shape | C export |
|---|---|---|---|
| `ray_sphere` | origin 3, direction 3, center 3, radius scalar | 2 | `geo_ray_sphere` |
| `ray_ellipsoid` | origin 3, direction 3, center 3, axes 3 | 2 | `geo_ray_ellipsoid` |
| `ray_plane` | origin 3, direction 3, point 3, normal 3 | scalar | `geo_ray_plane` |
| `ray_box` | origin 3, direction 3, lower 3, upper 3 | 2 | `geo_ray_box` |
| `ray_capsule` | origin 3, direction 3, a 3, b 3, radius scalar | 2 | `geo_ray_capsule` |
| `closest_segment3d` | point 3, a 3, b 3 | 3 | `geo_closest_segment3d` |
| `segment_distance3d` | point 3, a 3, b 3 | scalar | `geo_segment_distance3d` |
| `box_distance3d` | point 3, lower 3, upper 3 | scalar | `geo_box_distance3d` |
| `segment_intersection` | first 2x2, second 2x2 | 2x2 | `geo_segment_intersection` |

## Many rays from one origin against one plane

With a single origin, plane point and normal of shape `(3,)`,
`ray_plane` accepts directions of shape `(..., 3)` and returns one
float64 parameter per direction. A parallel ray or a hit behind the
origin yields NaN. Older libraries use the packed path.

The C export `geo_ray_plane_shared(origin, dirs, point, normal, out, info)`
takes pointer and element-count pairs. Supply three doubles each for
the origin, point and normal, interleaved triples for directions and one
double per ray for output. The [batch conventions](transforms.md#batch-conventions)
apply. Nonfinite positions refer to the equivalent packed rows. A zero
normal fails at row zero for a nonempty batch. Errors leave output intact.

## Per-row and crossed rays and planes

Each input to `ray_plane` may vary independently along the leading
axes. To intersect every ray with every plane, supply origins and
directions of shape `(m, 1, 3)` and points and normals of shape
`(1, n, 3)`. The result has shape `(m, n)`.

The C export `geo_ray_plane_broadcast` accepts origins, directions, points,
normals, shapes, out and info in that order. Supply one double per result
and follow the [broadcast conventions](c-abi.md#broadcast-batches).
