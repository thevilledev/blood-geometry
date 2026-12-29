"""Match projected samples to every covering parcel, preserving boundaries."""

import numpy as np

import blood_geometry as bg


def main():
    # Coordinates are metre offsets from a projected easting and northing.
    origin = np.array([500_000.0, 6_670_000.0])
    west = origin + [[0, 0], [60, 0], [60, 60], [0, 60]]
    courtyard = origin + [[10, 10], [30, 10], [30, 30], [10, 30]]
    east = origin + [[60, 0], [120, 0], [60, 60]]
    garden = origin + [[10, 10], [50, 10], [50, 50], [10, 50]]
    parcels = [(west, [courtyard]), (east, []), (garden, [])]
    names = np.array(["west", "east", "garden"])
    samples = origin + [[20, 20], [30, 20], [40, 40], [60, 30], [110, 40]]

    # The first sample is in the courtyard. The next is on its edge.
    labels = bg.locate_polygon(west, samples, holes=[courtyard])
    assert labels.tolist() == [bg.OUTSIDE, bg.BOUNDARY, bg.INSIDE, bg.BOUNDARY, bg.OUTSIDE]

    offsets, ids, locations = bg.spatial_join(samples, parcels)
    for i in range(len(samples)):
        span = slice(offsets[i], offsets[i + 1])
        covering = names[ids[span]]
        inside = covering[locations[span] == bg.INSIDE]
        print(f"sample {i}  covered by {covering.tolist()}  strictly inside {inside.tolist()}")

    # The garden overlaps west. West and east share a boundary.
    assert ids[offsets[2] : offsets[3]].tolist() == [0, 2]
    assert ids[offsets[3] : offsets[4]].tolist() == [0, 1]
    assert offsets[4] == offsets[5]


if __name__ == "__main__":
    main()
