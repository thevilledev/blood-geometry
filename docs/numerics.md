# Interpolation and scalar roots

Linear and cubic Hermite interpolation accept a unit-interval parameter
and allow extrapolation. For Hermite, scale physical derivatives by the
interval length. The natural cubic spline sets both end curvatures to zero
and requires strictly increasing finite knots. Queries must lie in bounds.

Use `incantation.roots.bisect` with a continuous function, or `solve`
with a value and derivative. A Newton step that leaves the guarded
bracket falls back to bisection. Endpoints are included. The absolute
tolerance applies to x and the maximum iteration count is 192.

## Array interface

The last axes below describe one item. Leading axes broadcast. Each C
function accepts packed input rows in the listed order, output rows and
the usual eight-slot info buffer. All components are doubles in row-major
order. See [the batch conventions](transforms.md#batch-conventions).

| Python function | Input fields | Result shape | C export |
|---|---|---|---|
| `lerp` | start scalar, end scalar, fraction scalar | scalar | `geo_lerp` |
| `hermite` | start scalar, end scalar, slope0 scalar, slope1 scalar, fraction scalar | scalar | `geo_hermite` |

Use `geo_cubic_spline(knots, values, queries, out, info)` for one series
and `geo_polynomial_root(coefficients, brackets, tol, out, info)` for one
polynomial in descending powers. Each bracket is a (lower, upper) pair.
Pass tol as a positive double. Each output holds one double per query or
bracket. Python uses the corresponding names without the geo_ prefix.
