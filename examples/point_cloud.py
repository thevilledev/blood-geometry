"""Match survey samples to nearby measurements in a projected 3D point cloud."""

import numpy as np

from blood_geometry import KDTree


def main():
    # Coordinates are east, north and elevation in meters. Two survey
    # stations have repeated measurements, plus one isolated sample.
    cloud = np.array([
        [1.0, 0.0, 4.0], [1.0, 0.1, 4.0], [1.1, 0.0, 4.1],
        [9.0, 3.0, 5.0], [9.1, 3.0, 5.0], [9.0, 3.0, 5.0],
        [4.0, 8.0, 3.0],
    ])
    timestamps = np.array([3, 5, 6, 21, 22, 24, 42])
    samples = [[1.0, 0.0, 4.0], [9.0, 3.0, 5.0]]
    tree = KDTree(cloud)
    ids, distances = tree.nearest(samples, k=2)
    print("Nearest timestamps (s)", timestamps[ids])
    print("Distances (m)", distances)

    offsets, ids, distances = tree.within(samples, radius=0.2)
    for i in range(len(samples)):
        span = slice(offsets[i], offsets[i + 1])
        print(f"Sample {i} has nearby rows", ids[span], "at distances", distances[span])
    labels = tree.dbscan(radius=0.2, min_points=3)
    print("Cluster labels", labels)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1, -1]


if __name__ == "__main__":
    main()
