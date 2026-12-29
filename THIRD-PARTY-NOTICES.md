# Third-party notices

blood-geometry is released under the MIT License (see [LICENSE](LICENSE)).

## Blood

The shared library in each wheel is compiled by the [Blood](https://github.com/anomalyco/blood)
compiler and contains Blood's runtime and the parts of its standard library that blood-geometry
uses. Blood is Copyright (c) 2026 Anomaly and released under the MIT License. Its licence and its
own third-party notices are reproduced in [`licenses/blood/`](licenses/blood/), and are included
in every wheel.

## Incantation

The wheel links the MIT-licensed `incantation.triangulation` and `incantation.bvh`
packages from [blood-incantation](https://github.com/thevilledev/blood-incantation).
Both carry the same copyright and MIT terms as the bundled [LICENSE](LICENSE).

## Algorithms

The code is written from published descriptions, not ported from other implementations:

- Exact predicates: J. R. Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust
  Geometric Predicates", Discrete & Computational Geometry 18(3), 1997.
- Convex hull: A. M. Andrew, "Another efficient algorithm for convex hulls in two dimensions",
  Information Processing Letters 9(5), 1979; with the filter of S. G. Akl and G. T. Toussaint,
  "A fast convex hull algorithm", Information Processing Letters 7(5), 1978.
- Constrained Delaunay triangulation: S. W. Sloan, "A fast algorithm for generating constrained
  Delaunay triangulations", Computers & Structures 47(3), 1993.
- Ray-triangle intersection: S. Woop, C. Benthin and I. Wald, "Watertight Ray/Triangle
  Intersection", Journal of Computer Graphics Techniques 2(1), 2013.
- Signed distance: J. A. Bærentzen and H. Aanæs, "Signed distance computation using the angle
  weighted pseudonormal", IEEE Transactions on Visualization and Computer Graphics 11(3), 2005.
- Closest point on a triangle: C. Ericson, "Real-Time Collision Detection", 2005, section 5.1.5.
