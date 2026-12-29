# Fitting planes and estimating normals

Use Cartesian coordinates of shape `(n, 3)` with a common unit on all
axes. For a survey, project longitude and latitude before adding elevations
in meters. The [survey example](../examples/planes.py) fits a sloping patch
of ground and estimates its local surface normals.

```python
import numpy as np
import blood_geometry as bg

points = np.array([[0, 0, 1], [1, 0, 1.2], [0, 1, 1.1], [1, 1, 1.3]])
plane = bg.fit_plane(points)
signed_offsets = (points - plane.centroid) @ plane.normal
normals, valid = bg.point_normals(points, k=3)
print(plane.rms, signed_offsets)
print(normals[valid])
```

## One plane

`fit_plane(points)` returns a `PlaneFit` containing a centroid, a unit
normal and the root mean squared perpendicular residual. Both vectors are
`float64` arrays of shape `(3,)`. The centroid and RMS have the input
coordinate units. The fitted plane passes through the centroid.

The fit translates and scales the cloud, then uses centered principal
component analysis to find the axis with the least variance. This works
for vertical planes too. The largest absolute normal component is positive,
favoring x, then y, then z for ties within roundoff. This rule fixes a sign
independently for each estimate. To orient normals toward a viewpoint,
flip those facing away.

The cloud needs at least three points and a distinct least-variance axis.
The gap between its smallest two principal standard deviations must exceed
64 binary64 machine epsilons times the largest standard deviation. A
nonunique fit, such as a line or an isotropic point set, raises
`GeometryError`.

## Local normals

`point_normals(points, k=16)` returns a `float64` array of normals with
shape `(n, 3)` and a Boolean validity mask with shape `(n,)`. Use an integer
`k >= 3`. Each fit uses the nearest `min(k, n)` rows, including the query
position. Repeated positions count separately. Equal distances favor the
lower original row ID. A degenerate neighborhood produces a zero vector
and a false mask entry. An empty cloud produces two empty arrays.

Both operations accept zero or coordinates with magnitude from `1e-60`
through `1e60`. Invalid values, shapes or neighborhood sizes raise
`ValueError`.

## C interface

Use the [C array and status conventions](c-abi.md). Pass flat triples of
doubles. The calls check input lengths, coordinate limits and output
capacities before writing. A short buffer returns `ERR_OUTPUT`.

| Export | Outputs |
| --- | --- |
| `geo_fit_plane(points, out, info)` | Reserve seven doubles for three centroid coordinates, three normal components and the RMS residual. `info[0]` gives 7. A failed fit returns `ERR_NO_PLANE` (-18). |
| `geo_point_normals(points, k, normals, valid, info)` | Pass `k` as `uint64_t`. Reserve three doubles and one `uint8_t` per row. A validity byte of 1 means a usable normal. `info[0]` gives the number of input rows on success or `ERR_OUTPUT`. |
