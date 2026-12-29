# Benchmarks

`run.py` times blood-geometry against SciPy (Qhull), Triangle, Shapely (GEOS), trimesh and
Embree on the same seeded inputs at 1k, 100k and 1M, and writes
[docs/benchmarks.md](../docs/benchmarks.md) and `bench/results.json`.

Run from the repository root with the [development environment](../docs/development.md#set-up) active.

```sh
make lib
uv pip install scipy shapely trimesh rtree embreex triangle
python bench/run.py            # everything; roughly half an hour
python bench/run.py --quick    # without the 1M size
python bench/run.py -k delaunay
```

Run it on a quiet machine. Each library runs in its own process; blood-geometry is run with
`BLOOD_THREADS=1` and with every core. A library that is not installed shows as `failed` in
the report rather than being left out.

The `triangle` package wraps Shewchuk's Triangle, whose licence forbids commercial use
without permission. It is used here only as a yardstick and is not a dependency.

## Ring location

Run `PYTHONPATH=python/src python bench/rings.py` after `make lib`. Each row
reports the median of five batched calls after warm-up and the output size.
The vertex case hits the first edge, so it measures the cost of checking the
whole ring even when the point can be classified immediately. The uniform
case includes the even-odd traversal for a mix of inside and outside points.
