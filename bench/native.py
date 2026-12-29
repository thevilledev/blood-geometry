"""Feed the standalone Blood executable the Python benchmark arrays and check shared fields."""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from statistics import median
import subprocess
import tempfile

os.environ["BLOOD_THREADS"] = "1"

import numpy as np

import blood_geometry as bg
import run


def prepare(root):
    initial = np.array([7000., -550., 1100., 0.5, 7.7, 1.2])
    t = np.linspace(0, 5400, 10_000)
    states = bg.propagate_two_body(initial, t.view(), 398600.4418)
    exact = bg.propagate_two_body(initial, t.view(), 398600.4418, dense=False)
    error = np.max(np.abs(states - exact), axis=0)
    if not (np.all(error[:3] <= 1e-9) and np.all(error[3:] <= 1e-12)):
        raise ValueError(f"unexpected propagation error {error}")
    for key, values in (("times", t), ("states", states), ("exact", exact)):
        values.astype("<f8", copy=False).tofile(root / key)

    origins, directions = run.rays(run.QUERIES)
    origins.astype("<f8", copy=False).tofile(root / "origins")
    directions.astype("<f8", copy=False).tofile(root / "dirs")
    for label, size in run.SIZES.items():
        vertices, faces = run.sphere_mesh(size)
        hits = bg.BVH(vertices, faces).ray_cast(origins, directions)
        # Native batch columns are t, the last two weights and face ID.
        expected = np.column_stack([hits.t, hits.barycentric[:, 1:], hits.face])
        for key, values in (("verts", vertices), ("faces", faces), ("expected", expected)):
            values.astype("<f8", copy=False).tofile(root / f"{label}-{key}")
    return error.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        error = prepare(Path(tmp))
        output = subprocess.check_output([args.executable.resolve()], cwd=tmp, text=True)
    samples = {key: [] for key in ("sparse", "exact", *run.SIZES)}
    for line in output.splitlines():
        key, ns = line.split()
        samples[key].append(int(ns) / 1e6)
    for key, times in samples.items():
        if len(times) != 9:
            raise ValueError(f"expected nine measurements for {key}")
        print(key, f"{median(times):.5f} ms")
    if args.json:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True)
        report = dict(platform=platform.platform(), revision=revision.strip(), workers=1,
                      states=10000, max_abs_error=error, rays=run.QUERIES, ms=samples)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
