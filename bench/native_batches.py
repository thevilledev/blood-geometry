"""Time complete NumPy calls for rays, vertex attributes and projections."""

from __future__ import annotations

import argparse
import os
from statistics import median
from time import perf_counter

import numpy as np

import blood_geometry as bg


def measure(fn, repetitions):
    fn()
    samples = []
    for _ in range(repetitions):
        start = perf_counter()
        fn()
        samples.append(1000 * (perf_counter() - start))
    return median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=250_000)
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()
    mesh = bg.BVH([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    origins = np.random.default_rng(42).random((args.size, 3))
    direction = np.array([0.0, 0.0, -1.0])
    directions = np.broadcast_to(direction, origins.shape).copy()
    hits = mesh.ray_cast(origins, direction)
    llh = (origins - [0.5, 0.5, 0.0]) * [360.0, 170.0, 1000.0]
    lonlat = llh[:, :2].copy()
    xy = bg.lonlat_to_mercator(lonlat)
    xyz = bg.geodetic_to_ecef(llh)
    print(f"{args.size} rays, {hits.hit.sum()} hits, BLOOD_THREADS={os.getenv('BLOOD_THREADS', 'default')}")
    for name, run in [
        ("ray_cast (shared direction)", lambda: mesh.ray_cast(origins, direction)),
        ("ray_cast (dense directions)", lambda: mesh.ray_cast(origins, directions)),
        ("occluded (shared direction, bounds)", lambda: mesh.occluded(origins, direction, 1)),
        ("interpolate (xyz)", lambda: hits.interpolate(mesh.faces, mesh.vertices)),
        ("lonlat_to_mercator", lambda: bg.lonlat_to_mercator(lonlat)),
        ("mercator_to_lonlat", lambda: bg.mercator_to_lonlat(xy)),
        ("geodetic_to_ecef", lambda: bg.geodetic_to_ecef(llh)),
        ("ecef_to_enu", lambda: bg.ecef_to_enu(xyz, llh[0])),
    ]:
        print(f"{name:<38} {measure(run, args.repeat):.3f} ms")


if __name__ == "__main__":
    main()
