"""Split a Pacific track into adjacent XYZ tiles. Add --plot tiles.png to draw it."""

import argparse

import numpy as np

import blood_geometry as bg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="FILE", help="save a plot with matplotlib")
    args = parser.parse_args()
    track = np.array([[165, 12], [173, 15], [179, 14], [-177, 16], [-173, 15], [-169, 19]])
    segments = np.stack((track[:-1], track[1:]), axis=1)
    offsets, parts = bg.split_antimeridian(segments)
    xy = bg.lonlat_to_mercator(parts)
    assert offsets.tolist() == [0, 1, 2, 4, 5, 6]
    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained")
    for col, x in enumerate((15, 0)):
        bounds = bg.tile_bounds(4, x, 7)
        clipped, hit = bg.clip_lines(xy, bounds)
        assert hit.sum() == 3
        print(f"Tile 4/{x}/7 contains {hit.sum()} segments")
        if args.plot:
            ax = axes[col]
            west, south, east, north = bounds
            ax.set_facecolor("#e6f4f6")
            for segment in clipped[hit]:
                ax.plot(*segment.T, "-o", color="#046376", markersize=5, linewidth=2.5)
            seam = east if col == 0 else west
            ax.axvline(seam, ls="--", color="#d26037", linewidth=3)
            ax.set(xlim=(west, east), ylim=(south, north), aspect="equal", title=f"XYZ 4/{x}/7")
            ax.set_xticks([west, east], ["157.5° E", "180°"] if col == 0 else ["−180°", "157.5° W"])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    if args.plot:
        fig.suptitle("A Pacific track across the date line", fontsize=16)
        fig.savefig(args.plot, dpi=150)


if __name__ == "__main__":
    main()
