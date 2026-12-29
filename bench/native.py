"""Feed the standalone Blood executable the Python benchmark arrays and check shared fields."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns

for key in ("BLOOD_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import blood_geometry as bg
import run


def packed(hits):
    return np.column_stack([hits.t, hits.barycentric[:, 1:], hits.face]).astype("<f8", copy=False)


def measure_frames(tree, scene, o, d, frames, margin, output):
    ms = {name: [] for name in ("setup", "direct", "prepared", "embree")}
    for k in range(10):
        start = perf_counter_ns()
        plan = tree.prepare_rays(o, d, origin_margin=margin, direction_margin=margin)
        elapsed = (perf_counter_ns() - start) / 1e6
        if k:
            ms["setup"].append(elapsed)
        if k < 9:
            del plan

    methods = [("direct", tree.ray_cast), ("prepared", plan.ray_cast),
               ("embree", scene.intersects_first)]
    masks = ids = 0
    for k, (origins, directions) in enumerate(frames):
        results = {}
        # Rotate the first method each frame. Frame zero warms all three.
        offset = k % len(methods)
        for name, query in methods[offset:] + methods[:offset]:
            start = perf_counter_ns()
            hits = query(origins, directions)
            elapsed = (perf_counter_ns() - start) / 1e6
            if k:
                ms[name].append(elapsed)
            results[name] = hits
            del hits
        ref = results["direct"]
        for field in ("face", "t", "position", "barycentric"):
            if getattr(ref, field).tobytes() != getattr(results["prepared"], field).tobytes():
                raise ValueError(f"prepared rays changed {field} in frame {k}")
        packed(ref).tofile(output)
        if k:
            ids += int(np.count_nonzero(ref.face != results["embree"]))
            masks += int(np.count_nonzero((ref.face < 0) != (results["embree"] < 0)))
        del results, ref
    return dict(ms=ms, plan_bytes=plan.nbytes, mask_differences=masks, face_differences=ids)


def prepare(root, margin):
    initial = np.array([7000., -550., 1100., 0.5, 7.7, 1.2])
    t = np.linspace(0, 5400, 10_000)
    states = bg.propagate_two_body(initial, t.view(), 398600.4418)
    exact = bg.propagate_two_body(initial, t.view(), 398600.4418, dense=False)
    error = np.max(np.abs(states - exact), axis=0)
    if not (np.all(error[:3] <= 1e-9) and np.all(error[3:] <= 1e-12)):
        raise ValueError(f"unexpected propagation error {error}")
    for key, values in (("sparse-times", t), ("sparse-states", states), ("exact", exact)):
        values.astype("<f8", copy=False).tofile(root / key)
    dense = np.linspace(0, 5400, 1_000_000)
    dense.astype("<f8", copy=False).tofile(root / "dense-times")
    bg.propagate_two_body(initial, dense.view(), 398600.4418).astype("<f8", copy=False).tofile(root / "dense-states")

    origins, directions = run.rays(run.QUERIES)
    origins.astype("<f8", copy=False).tofile(root / "origins")
    directions.astype("<f8", copy=False).tofile(root / "dirs")
    np.array([margin], dtype="<f8").tofile(root / "margin")
    rng = np.random.default_rng(42)
    frames = [(origins + rng.uniform(-margin, margin, origins.shape),
               directions + rng.uniform(-margin, margin, directions.shape)) for _ in range(10)]
    for i, key in enumerate(("moving-origins", "moving-dirs")):
        np.asarray([frame[i] for frame in frames], dtype="<f8").tofile(root / key)
    python = {}
    for label, size in run.SIZES.items():
        vertices, faces = run.sphere_mesh(size)
        tree = bg.BVH(vertices, faces)
        expected = packed(tree.ray_cast(origins, directions))
        for key, values in (("verts", vertices), ("faces", faces), ("expected", expected)):
            values.astype("<f8", copy=False).tofile(root / f"{label}-{key}")
        scene, _, _ = run.case_ray_cast()["Embree (via trimesh)"][0](size)
        with (root / f"{label}-moving").open("wb") as output:
            result = measure_frames(tree, scene, origins, directions, frames, margin, output)
        python[label] = dict(triangles=len(faces), **result)
        print(label, {k: round(median(v), 4) for k, v in result["ms"].items()}, flush=True)
        del tree, scene
    return error.tolist(), python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--margin", type=float, default=1e-5)
    args = parser.parse_args()
    if not (0 < args.margin < np.inf):
        parser.error("margin must be positive and finite")
    with tempfile.TemporaryDirectory() as tmp:
        error, python = prepare(Path(tmp), args.margin)
        output = subprocess.check_output([args.executable.resolve()], cwd=tmp, text=True)
    samples = {key: [] for key in ("sparse", "exact", "dense", *run.SIZES)}
    for label in run.SIZES:
        for name in ("setup", "direct", "prepared"):
            samples[f"{label}-{name}"] = []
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
                      versions={k: version(k) for k in ("numpy", "trimesh", "embreex")},
                      sparse_states=10000, dense_states=1000000, sparse_max_abs_error=error,
                      rays=run.QUERIES, frames=9, seed=42, margin=args.margin, python=python, ms=samples)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
