# Affine transforms and rotations

Use row-major affine matrices of shape (2, 3) or (3, 4), with translation
in the last column. A rigid transform uses an orthonormal rotation for
the linear part. Matrices act on column vectors. Composition applies the
right operand first. Only points receive translation. The inverse rejects
zero pivots and nonfinite results. Near-singular matrices may lose accuracy.

Quaternions use (x, y, z, w), right-handed active rotation and nonzero
norm. Both signs represent the same rotation. Interpolation follows the
shorter arc, with a normalized linear limit for nearly equal rotations.

## Batch conventions

For the fixed-width functions below, and others using this convention,
pack each input item consecutively into one row. Pass (rows, out, info)
as the usual pointer and element-count pairs, with 8 unsigned 64-bit info slots.
Inputs must be finite. Success (1) sets info[0] to the row count.
A short output (-6) reports the required number of doubles. A malformed
input (-1), nonfinite input (-2, flat position), or domain failure
(-3, row number) leaves output untouched. Python raises ValueError.

## Array interface

The last axes below describe one item. Leading axes broadcast. Each C
function accepts packed input rows in the listed order, output rows and
the usual eight-slot info buffer. All components are doubles in row-major
order. See [the batch conventions](transforms.md#batch-conventions).

| Python function | Input fields | Result shape | C export |
|---|---|---|---|
| `transform_points2d` | matrix 2x3, points 2 | 2 | `geo_transform_points2d` |
| `transform_vectors2d` | matrix 2x3, vectors 2 | 2 | `geo_transform_vectors2d` |
| `compose2d` | left 2x3, right 2x3 | 2x3 | `geo_compose2d` |
| `inverse2d` | matrix 2x3 | 2x3 | `geo_inverse2d` |
| `transform_points3d` | matrix 3x4, points 3 | 3 | `geo_transform_points3d` |
| `transform_vectors3d` | matrix 3x4, vectors 3 | 3 | `geo_transform_vectors3d` |
| `compose3d` | left 3x4, right 3x4 | 3x4 | `geo_compose3d` |
| `inverse3d` | matrix 3x4 | 3x4 | `geo_inverse3d` |
| `quaternion_matrix` | quaternion 4 | 3x3 | `geo_quaternion_matrix` |
| `slerp` | start 4, end 4, fraction scalar | 4 | `geo_slerp` |

## One matrix for many points or vectors

Pass a single matrix of shape `(2, 3)` or `(3, 4)` to use the shared
path. Python preserves the leading axes of the points or vectors.
Older native libraries use the packed exports above.

C callers can use `geo_transform_points_shared(matrix, src, out, info)`
and `geo_transform_vectors_shared(matrix, src, out, info)`. Pass each
buffer as a pointer and element count. A row-major matrix of 6 or 12
doubles selects pairs or triples in `src` and `out`. Vectors ignore the
translation. The same [batch conventions](#batch-conventions) apply,
including validation of the translation. A nonfinite index refers to
the equivalent packed rows. The caller's output is untouched on error.

## Per-row and crossed transforms

All four point and vector functions accept arbitrary broadcast-compatible
leading axes. For example, 3D matrices of shape `(m, 1, 3, 4)` and points
of shape `(1, n, 3)` produce `(m, n, 3)`. Two batches with the same
leading shape are paired item by item.

C callers can use `geo_transform_points_broadcast` and
`geo_transform_vectors_broadcast`. Supply a `uint32_t` dimension of 2 or 3,
then the matrix, coordinate, shape, output and info slices. Matrix and
coordinate widths are unchanged. Output holds one pair or triple per
result. The [broadcast conventions](c-abi.md#broadcast-batches) apply.

When the destination is disposable, `geo_transform_points_scratch` and
`geo_transform_vectors_scratch` take the same arguments and write directly
to that buffer. **Discard the entire buffer on any error.** Use the
`_broadcast` exports if you need to preserve its contents on failure.
NumPy uses a fresh array and returns it only on success. Older libraries
fall back to the broadcast or packed exports.
