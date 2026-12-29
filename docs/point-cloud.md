# Neighbors and clusters in a point cloud

Build a `KDTree` once for a set of Cartesian points. Use a consistent unit
along every axis. Project longitude and latitude before including them
alongside elevations in meters. See the [survey example](../examples/point_cloud.py).

```python
import numpy as np
from blood_geometry import KDTree

cloud = np.array([[0, 0, 0], [3, 4, 0], [3, 4, 0], [40, 0, 0]])
times = np.array([3, 5, 6, 42])
tree = KDTree(cloud)
queries = [[0, 0, 0], [3, 4, 0]]
ids, distances = tree.nearest(queries, k=2)
print(times[ids])  # [[3, 5], [5, 6]]

offsets, ids, distances = tree.within(queries, radius=5)
for i in range(len(queries)):
    span = slice(offsets[i], offsets[i + 1])
    print(ids[span], distances[span])
print(tree.dbscan(radius=5, min_points=3))  # [0, 0, 0, -1]
```

The input has shape `(n, d)` with positive dimension. Queries have shape
`(m, d)`. Coordinates must be zero or have magnitude in `[1e-60, 1e60]`.
IDs are original `uint64` row numbers. Distances are Euclidean, recorded
in `float64`. Results are sorted by distance, then row ID. Duplicate
positions keep separate IDs.

- `nearest(queries, k=1)` returns IDs and distances, each with shape
  `(m, min(k, n))`. The two-dimensional shape also applies for one
  neighbor, zero neighbors or an empty tree.
- `count(queries, radius)` returns the number of hits per query without
  materializing neighbors. The radius is inclusive and must be finite
  and nonnegative. Zero selects coincident points.
- `within(queries, radius)` returns `uint64` offsets and two flat vectors
  of IDs and distances. A query with no matches repeats the offset.
  An empty batch gives offsets `[0]`.
- `dbscan(radius, min_points=5)` clusters the indexed points. The minimum
  count includes the seed. Labels are signed 64-bit integers in input
  order. Noise receives -1. Clusters start at zero in seed order.
  A shared border point belongs to the first cluster that reaches it.

The index owns its data. To save and reopen the same partitions,

```python
np.savez("tree.npz", **tree.to_arrays())
with np.load("tree.npz") as saved:
    restored = KDTree.from_arrays(**saved)
```

The two arrays hold partitioned points and links. Reopening checks the
ID permutation, every split and all coordinates. Writable inputs are
copied. Compatible read-only arrays, including memory maps, may be shared.
Keep their storage unchanged.

## Measurements

Run `PYTHONPATH=python/src python bench/point_cloud.py` after building the
library. Each row uses a fresh process with uniform random 3D points in
the unit cube and 10,000 queries. Build is the median of three runs.
Batch times are medians of five runs with ten nearest neighbors or a
radius of 0.02. The radius search includes both count and fill. Peak RSS
includes Python, NumPy, inputs and temporary results. These measurements
used macOS arm64, Apple M1 Pro, Blood 0.0.25 and Python 3.12.

| Rows | Build ms | Nearest ms | Count ms | Within ms | Peak MiB | Index bytes | Radius hits | Radius output bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.94 | 4.31 | 0.88 | 3.14 | 40.5 | 400,000 | 3,251 | 132,024 |
| 100,000 | 25.42 | 4.98 | 1.91 | 12.19 | 46.8 | 4,000,000 | 32,819 | 605,112 |
| 1,000,000 | 382.71 | 6.87 | 7.94 | 62.68 | 105.8 | 40,000,000 | 327,790 | 5,324,648 |

Nearest-neighbor output used 1,600,000 bytes for every batch.
