# Examples

## Terminal viewer

Run `make orbit` from the repository root for an interactive Earth, rocket,
spacecraft, satellite and terrain viewer. See [Orbit](orbit) for keyboard
and mouse controls, custom meshes and benchmarks.

## Notebooks

Three Jupyter notebooks, stored with their output so they can be read on GitHub:

| Notebook | Shows |
|---|---|
| [01_exact_predicates](notebooks/01_exact_predicates.ipynb) | Where plain floating point gets orientation wrong, and what exactness costs |
| [02_triangulation](notebooks/02_triangulation.ipynb) | Hulls, Delaunay on degenerate input, constrained Delaunay, polygons with holes |
| [03_mesh_queries](notebooks/03_mesh_queries.ipynb) | Ray casting an image, signed distance fields, saving a BVH |

In the active environment from the [quickstart](../README.md), run these commands
from the repository root.

```sh
uv pip install matplotlib jupyterlab
jupyter lab examples/notebooks
```

## From Blood

[cli](cli) is a small command-line program that uses the `incantation.triangulation` package directly, without the
C layer or Python.
