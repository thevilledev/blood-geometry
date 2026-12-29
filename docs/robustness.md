# Robustness and degenerate input

This page says exactly what the library does with awkward input. Each statement is checked
by a test.

## Exact predicates

`orient2d` and `incircle` return the true sign of their determinant for the given `float64`
coordinates, as if computed with unlimited precision.

They work in three stages, after Shewchuk (1997):

1. Ordinary floating-point arithmetic, with a bound on its rounding error. If the result is
   larger than the bound, its sign is right. Almost every call ends here.
2. The coordinate differences are checked for rounding. If they were exact, an exact
   expansion of the determinant is evaluated.
3. Otherwise the determinant is expanded in full from the original coordinates.

Stages 2 and 3 use floating-point expansions: sums of doubles that represent a number
exactly. They rely on round-to-nearest arithmetic without fused multiply-add, which is how
Blood compiles by default. The test suite compares all stages with exact rational arithmetic
on every toolchain upgrade, so a change in Blood's float settings cannot pass unnoticed.

### Supported range

Expansions stop being exact when an intermediate product overflows or underflows. So every
2D coordinate must be **zero, or have a magnitude from `1e-60` to `1e60`**
(`bg.MIN_COORD`, `bg.MAX_COORD`). In-circle multiplies four coordinates together; this range
keeps every such product a normal double with room to spare.

Outside the range, and for NaN or infinity, every function raises `ValueError` naming the
array and position. Nothing is clamped or rounded.

## 2D functions

| Input | Result |
|---|---|
| No points | Empty hull; no triangles |
| One point, or all points equal | Hull of one index; no triangles |
| All points on one line | Hull of the two end points; no triangles |
| Collinear points on the hull boundary | Left out of the hull; they are still vertices of the triangulation |
| Four or more points on one circle | A valid Delaunay triangulation. Which diagonal is used is deterministic but unspecified |
| Duplicate points | Merged: see below |
| Grids, huge or tiny coordinates | No special treatment needed; exactness covers them |

### Single rings

`signed_area` sums oriented edge contributions, including the closing edge.
It returns zero for fewer than three vertices. For a self-intersecting ring
oppositely wound regions can cancel. `locate_ring` uses even-odd crossings
and checks boundary points separately. An empty ring has only outside points.
A single vertex or a segment still has a boundary. Neither operation merges
vertices or checks whether the ring forms a simple polygon.

### Line simplification

`simplify_indices` measures approximate distances to line segments. It splits
only when the largest distance exceeds the tolerance. If several samples tie,
the first wins. A zero tolerance can still remove collinear samples. An empty
line returns no indices, a single point returns `[0]`, and longer lines always
retain the first and last rows even if the two positions coincide.

Douglas–Peucker can create self-intersections and remove boundary crossings.
Classify the original samples when the distinction matters. Polygon simplification
requires an algorithm that preserves topology.

### Duplicate points in hulls and triangulations

Two points are duplicates when both coordinates are equal as doubles (`-0.0` equals `0.0`).

- **By default they are merged.** Only the lowest index of each position appears in the
  output. The other indices appear in no triangle and no hull.
- A constraint segment that names a duplicate is treated as naming the point it equals.
- `duplicates="raise"` makes `delaunay` and `constrained_delaunay` raise `GeometryError`
  if any exist.

Merging was chosen as the default because real data has duplicates and the result is still
a correct triangulation of the distinct positions. The option exists because for some
callers a duplicate means the data is wrong.

### Constrained Delaunay

- Every segment appears in the output as one or more edges. A segment that passes exactly
  through other points is split at them.
- Segments may share end points, repeat, or overlap along a line.
- Two segments that cross where there is no input point raise `GeometryError`, which names
  the segment and the edge in its way. No points are added, ever, so the output always
  indexes the input array and its size is bounded in advance. Add the crossing point
  yourself if you want it.
- Edges that are not part of a segment satisfy the Delaunay condition with respect to the
  two triangles beside them.
- `region="interior"` keeps triangles by the even-odd rule: crossing a segment from outside
  the hull flips between outside and inside. An open chain of segments encloses nothing.

## Mesh queries

Mesh queries work in ordinary double precision; they are careful rather than exact.

- **Coordinates** must be finite and at most `1e60` in magnitude, so that squared distances
  cannot overflow. A ray direction is judged by its largest component, which must be zero
  (the ray then misses) or from `1e-60` to `1e60`.
- **Ray casts are watertight** (Woop, Benthin and Wald, 2013). A ray through a shared edge or
  vertex hits one of the triangles there; it cannot pass between them. When an edge test
  comes out exactly zero it is recomputed with an exact sign. So a ray that enters a closed
  mesh is always caught.
- **Grazing rays are not decided exactly.** A ray that only skims the surface, within rounding
  error of its outline, may be reported as a hit or a miss. Unlike the 2D predicates, the ray
  test is consistent rather than exact: it never contradicts itself between neighbouring
  triangles, but it does not evaluate the true sign for the given doubles.
- **Both sides** of a triangle can be hit. `t` is in multiples of the direction's length.
- **Triangles with no area** are allowed. Closest-point queries treat them as segments
  or points. For thin triangles with nonzero area, the query checks whether the projection
  onto the face lies inside its three edges.
- **Signed distance** takes its sign from the angle-weighted pseudonormal at the nearest
  point (Bærentzen and Aanæs, 2005), which is right at edges and vertices where face normals
  alone are not. It needs a closed mesh with consistent winding: every edge shared by exactly
  two triangles that run along it in opposite directions. `BVH.is_closed` reports this, and
  an open mesh raises `GeometryError`. The winding direction itself does not matter.
- **Unreferenced vertices** and repeated triangles are harmless.
- **An empty mesh** misses every ray; closest-point queries raise `ValueError`.
- **Saved hierarchies** (`BVH.from_arrays`, unpickling) are checked in full against the mesh
  before use: structure, and that every box contains what it should.

## What is not guaranteed

- The choice among equally valid answers: which Delaunay diagonal on a circle, which of two
  equally near triangles. It is deterministic, but may change between versions.
- Bit-identical distances across platforms for mesh queries. The 2D results are identical
  everywhere, since they depend only on exact signs.
- Any behaviour with a Blood compiler other than the pinned one.

## References

- J. R. Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric
  Predicates", Discrete & Computational Geometry 18, 1997.
- S. W. Sloan, "A fast algorithm for generating constrained Delaunay triangulations",
  Computers & Structures 47, 1993.
- S. Woop, C. Benthin, I. Wald, "Watertight Ray/Triangle Intersection", Journal of Computer
  Graphics Techniques 2, 2013.
- J. A. Bærentzen, H. Aanæs, "Signed Distance Computation Using the Angle Weighted
  Pseudonormal", IEEE TVCG 11, 2005.
- C. Ericson, "Real-Time Collision Detection", 2005, section 5.1.5.
