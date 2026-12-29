"""Filter projected parcel candidates with an exact single-ring test."""

import numpy as np

import blood_geometry as bg


def main():
    # Local offsets in metres from a projected easting and northing.
    origin = np.array([500_000.0, 6_670_000.0])
    parcels = [
        origin + [[0, 0], [4, 0], [4, 4], [0, 4]],
        origin + [[4, 0], [8, 0], [4, 4]],
        origin + [[1, 1], [3, 1], [3, 3], [1, 3]],
    ]
    samples = origin + [[2, 2], [4, 2], [7, 3], [5, 1], [9, 0]]
    boxes = np.array([np.r_[ring.min(axis=0), ring.max(axis=0)] for ring in parcels])
    index = bg.BoxIndex(boxes)

    # A point is a zero-area query box. Touching boxes count as candidates.
    offsets, ids = index.query(np.column_stack((samples, samples)))
    matches = []
    for i, point in enumerate(samples):
        candidates = ids[offsets[i] : offsets[i + 1]].tolist()
        covered = {}
        for parcel_id in candidates:
            label = bg.locate_ring(parcels[parcel_id], point[None, :])[0]
            if label != bg.OUTSIDE:
                covered[parcel_id] = "inside" if label == bg.INSIDE else "boundary"
        matches.append(covered)
        print(f"sample {i}  candidates {candidates}  matches {covered}")

    assert matches == [
        {0: "inside", 2: "inside"},      # Overlapping parcels.
        {0: "boundary", 1: "boundary"},  # Both sides of a shared edge.
        {},                              # Inside the triangle's box, outside its ring.
        {1: "inside"},
        {},                              # Outside every box.
    ]


if __name__ == "__main__":
    main()
