"""Measure equal spatial workloads in separate builds and check every output bit."""
from __future__ import annotations

import argparse
import json
from math import isqrt
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np


def affine(bg, n):
    rng = np.random.default_rng(42)
    for d in (2, 3):
        matrix = rng.normal(size=(d, d + 1))
        points = rng.normal(size=(n, d))
        for kind in ("points", "vectors"):
            label = f"transform_{kind}{d}d"
            yield label, getattr(bg, label), (matrix, points)


def ray_plane(bg, n):
    directions = np.random.default_rng(42).normal(size=(n, 3))
    origin, point = np.array([3., 1., 2.]), np.zeros(3)
    normal = np.array([1., -2., 4.])
    yield "ray_plane", bg.ray_plane, (origin, directions, point, normal)


def visibility(bg, n):
    targets = np.random.default_rng(42).normal(size=(n, 3))
    start, axes = np.array([3., 1., 2.]), np.array([1.2, 1., 0.9])
    yield "line_of_sight", bg.line_of_sight, (start, targets, axes)


def singleton(bg, n):
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(n, 3))
    matrix = rng.normal(size=(1, 3, 4))
    observer = np.broadcast_to([3., 1., 2.], (n, 3))
    yield "singleton_matrix", bg.transform_points3d, (matrix, xyz)
    yield "singleton_plane", bg.ray_plane, (observer, xyz, np.zeros((1, 3)), np.ones(3))
    yield "singleton_observer", bg.line_of_sight, (observer, xyz, np.ones((1, 3)))


def layouts(n):
    side = isqrt(n)
    if side * side != n:
        raise ValueError("use a square row count for crossed grids")
    yield "rows", (n,), (n,)
    yield "grid", (side, 1), (1, side)


def row_affine(bg, n):
    rng = np.random.default_rng(42)
    for layout, a, b in layouts(n):
        for d in (2, 3):
            matrices = rng.normal(size=a + (d, d + 1))
            points = rng.normal(size=b + (d,))
            for kind in ("points", "vectors"):
                op = f"transform_{kind}{d}d"
                yield f"{op}_{layout}", getattr(bg, op), (matrices, points)


def row_plane(bg, n):
    rng = np.random.default_rng(42)
    for layout, a, b in layouts(n):
        rays = tuple(rng.normal(size=shape + (3,)) for shape in (a, a, b, b))
        yield f"ray_plane_{layout}", bg.ray_plane, rays


def row_visibility(bg, n):
    rng = np.random.default_rng(42)
    for layout, a, b in layouts(n):
        start = rng.normal(size=a + (3,)) * 2
        targets = rng.normal(size=b + (3,))
        axes = rng.uniform(.7, 1.3, size=a + (3,))
        yield f"line_of_sight_{layout}", bg.line_of_sight, (start, targets, axes)


CASES = {"affine": affine, "ray-plane": ray_plane, "visibility": visibility,
         "broadcast": singleton,
         "row-affine": row_affine,
         "row-plane": row_plane,
         "row-visibility": row_visibility}


def worker(case, size, repeat, folder):
    import blood_geometry as bg

    timings = {}
    for name, fn, args in CASES[case](bg, size):
        first = fn(*args)
        path = folder / (name + ".npy")
        if not path.exists():
            np.save(path, first)
        expected = np.load(path, mmap_mode="r")

        def verify(result):
            if result.dtype != expected.dtype or result.shape != expected.shape:
                raise ValueError(f"{name} returned a different dtype or shape")
            np.testing.assert_array_equal(result.view(np.uint8), expected.view(np.uint8))

        verify(first)
        del first
        samples = []
        for _ in range(repeat):
            start = perf_counter_ns()
            result = fn(*args)
            samples.append((perf_counter_ns() - start) / 1e6)
            verify(result)
            del result
        timings[name] = samples
    print(json.dumps(timings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--baseline", type=Path, help="checkout of the original release build")
    parser.add_argument("--previous", type=Path, help="also measure an intermediate release build")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--size", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.case, args.size, args.repeat, args.worker)
        return
    if not args.baseline or min(args.size, args.repeat, *args.threads) < 1:
        parser.error("provide a baseline checkout and positive sizes, repetitions and threads")

    script = Path(__file__).resolve()
    builds = {"baseline": args.baseline.resolve()}
    if args.previous:
        builds["previous"] = args.previous.resolve()
    builds["optimized"] = script.parents[1]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for count in args.threads:
            times = {}
            for name, root in builds.items():
                source = root / "python/src"
                if not (source / "blood_geometry" / "_lib").is_dir():
                    parser.error(f"build the native library with make lib in {root}")
                env = dict(os.environ, PYTHONPATH=str(source), BLOOD_THREADS=str(count))
                env.pop("BLOOD_GEOMETRY_LIB", None)
                raw = subprocess.check_output([
                    sys.executable, str(script), args.case, "--worker", tmp,
                    "--size", str(args.size), "--repeat", str(args.repeat),
                ], env=env, text=True, cwd=root)
                times[name] = json.loads(raw)
            for op, samples in times["baseline"].items():
                old, new = median(samples), median(times["optimized"][op])
                extra = ""
                if args.previous:
                    prev = median(times["previous"][op])
                    extra = f", {prev/new:.2f}x vs previous ({prev:.3f} ms)"
                print(f"{op} BLOOD_THREADS={count}, {old:.3f} -> {new:.3f} ms, "
                      f"{old/new:.2f}x{extra}, bitwise identical", flush=True)
            results.append({"threads": count, "ms": times})
    if args.json:
        revisions = {
            name: subprocess.check_output(
                ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
                cwd=root, text=True).strip()
            for name, root in builds.items()
        }
        report = dict(rows=args.size, seed=42, revisions=revisions, runs=results)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
