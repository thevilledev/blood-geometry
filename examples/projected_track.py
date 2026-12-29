"""Classify a projected GPS track and keep timestamps and elevations when simplifying it.

Run ``python examples/projected_track.py`` with the installed wheel. To draw the track
over the parcel triangulation, install matplotlib and add ``--plot track.png``.
"""

import argparse

import numpy as np

import blood_geometry as bg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="FILE", help="save a plot with matplotlib")
    args = parser.parse_args()

    # Synthetic eastings and northings in metres. Project real GPS longitude and latitude
    # into the same local coordinate system as the parcel before using these functions.
    origin = np.array([385_000, 6_670_000])
    parcel = origin + [[0, 0], [60, 0], [60, 24], [42, 36], [0, 36]]
    points = origin + [
        [-12, 4], [0, 12], [9, 18.2], [21, 26], [21, 26],
        [32, 18.6], [45, 10], [52, 12.6], [60, 16], [72, 21],
    ]
    times = np.datetime64("2026-06-01T10:00:00") + np.arange(len(points)) * np.timedelta64(5, "s")
    elevations = np.array([10.0, 11.5, 12.7, 13.2, 13.4, 13.1, 12.5, 11.3, 10.1, 9.5])

    locations = bg.locate_ring(parcel, points)
    names = {bg.OUTSIDE: "outside", bg.BOUNDARY: "boundary", bg.INSIDE: "inside"}
    print(f"Parcel area: {bg.signed_area(parcel):g} m²")
    for time, location in zip(times, locations):
        print(time, names[location])

    # Douglas–Peucker simplifies lines and can create self-intersections. Use a
    # topology-preserving algorithm to simplify a polygon.
    kept = bg.simplify_indices(points, tolerance=0.5)
    print("Retained sample indices", kept)
    # Rows 3 and 4 coincide. A lookup by position would lose the distinction.
    for point, time, height in zip(points[kept], times[kept], elevations[kept]):
        print(time, point, f"{height:.1f} m")

    if args.plot:
        import matplotlib.pyplot as plt

        vertices, triangles = bg.triangulate_polygon(parcel)
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        x, y = (vertices - origin).T
        ax.fill(x, y, color="#e0ecdf")
        ax.triplot(x, y, triangles, color="#83a184", linewidth=1)
        track = points - origin
        ax.plot(*track[kept].T, "-o", color="#243249", markerfacecolor="white",
                markersize=12, label="Simplified track")
        markers = {bg.OUTSIDE: "s", bg.BOUNDARY: "D", bg.INSIDE: "o"}
        for location, name in names.items():
            ax.scatter(*track[locations == location].T, marker=markers[location],
                       label=name.capitalize(), zorder=3)
        ax.set(aspect="equal", xlabel="Metres east of origin", ylabel="Metres north of origin")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4)
        fig.savefig(args.plot, dpi=150)


if __name__ == "__main__":
    main()
