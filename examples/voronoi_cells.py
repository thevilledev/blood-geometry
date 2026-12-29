"""Measure nearest-station regions inside a projected survey rectangle."""

import numpy as np

import blood_geometry as bg


def main():
    # Projected metre coordinates. The last station repeats the first position.
    origin = np.array([500_000.0, 6_670_000.0])
    stations = origin + [[100, 100], [500, 100], [300, 300], [100, 100]]
    bounds = np.r_[origin, origin + [600, 400]]
    offsets, vertices = bg.voronoi_cells(stations, bounds)

    areas = []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        polygon = vertices[start:end]
        areas.append(bg.signed_area(polygon))
        print(f"station {i}  vertices {len(polygon)}  area {areas[-1]:.1f} m²")
    assert areas[-1] == 0.0
    np.testing.assert_allclose(sum(areas), 600 * 400)


if __name__ == "__main__":
    main()
