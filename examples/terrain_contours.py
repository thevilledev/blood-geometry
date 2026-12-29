"""Extract and measure terrain contours without spanning an unsurveyed area."""

import numpy as np

import blood_geometry as bg


def main():
    # Projected metre offsets. The height rises one metre every ten metres east.
    survey = [[0, 0], [100, 0], [100, 100], [0, 100]]
    gap = [[30, 30], [70, 30], [70, 70], [30, 70]]
    vertices, triangles = bg.triangulate_polygon(survey, holes=[gap])
    heights = 100 + vertices[:, 0] / 10
    levels = [102, 105, 108]
    offsets, segments = bg.contour_segments(vertices, triangles, heights, levels)

    lengths = []
    for i, level in enumerate(levels):
        lines = segments[offsets[i]:offsets[i + 1]]
        length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1).sum()
        print(f"Elevation {level} m covers {length:g} m of the survey")
        lengths.append(length)
    # Only the middle contour crosses the 40 m gap.
    np.testing.assert_allclose(lengths, [100, 60, 100])


if __name__ == "__main__":
    main()
