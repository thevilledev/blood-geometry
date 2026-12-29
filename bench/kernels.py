"""Recheck the spatial kernels against the previous build and the fastest prior competitors."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

for key in ("BLOOD_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import run


def cases():
    yield "Orientation", run.case_orient2d(), "NumPy, not exact"
    yield "Uniform", run.case_delaunay(run.uniform_points), "Triangle"
    yield "Grid", run.case_delaunay(run.grid_points), "Triangle"
    yield "BVH build", run.case_bvh_build(), "Embree (via trimesh)"
    yield "First hit", run.case_ray_cast(), "Embree (via trimesh)"


def fields(case, result):
    if case == "BVH build":
        result = result.ray_cast(*run.rays(512))
    if case in ("First hit", "BVH build"):
        return result.face, result.t, result.position, result.barycentric
    return (result,)


def validate(case, args, current, other):
    if case == "Orientation":
        np.testing.assert_array_equal(current, other)
    elif case in ("Uniform", "Grid"):
        # Grid squares admit either diagonal. Check the triangulated
        # area as well as the number of faces on these unique inputs.
        assert current.shape == other.shape

        def area(faces):
            a, b, c = args[0][faces].transpose(1, 0, 2)
            u, v = b - a, c - a
            return np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]).sum()

        np.testing.assert_allclose(area(current), area(other), rtol=1e-12)
    else:
        if case == "BVH build":
            rays = run.rays(512)
            current = current.ray_cast(*rays)
            other = other.intersects_first(*rays)
        # Embree returns face IDs only and uses single precision.
        return dict(face_disagreements=int(np.count_nonzero(current.face != other)),
                    hit_disagreements=int(np.count_nonzero(current.hit != (other >= 0))))
    return {}


def measure(case, methods, reference, n, args):
    setup, fn = methods["blood-geometry"]
    inputs = setup(n)
    current = fn(*inputs)
    label = "Previous" if args.previous else "This library"
    calls = {label: (fn, inputs)}
    details = {}
    for i, field in enumerate(fields(case, current)):
        path = args.worker / f"{case}-{n}-{i}.npy"
        if args.previous:
            np.save(path, field)
        else:
            expected = np.load(path, mmap_mode="r")
            assert expected.dtype == field.dtype and expected.shape == field.shape
            np.testing.assert_array_equal(expected.view(np.uint8), field.view(np.uint8))
    if not args.previous:
        setup, fn = methods[reference]
        theirs = setup(n)
        details = validate(case, inputs, current, fn(*theirs))
        calls[reference] = fn, theirs
    del current
    # Validation touches large arrays and imports optional dependencies.
    # Warm each method again before taking the first sample.
    for fn, data in calls.values():
        fn(*data)
    samples = {key: [] for key in calls}
    order = list(calls)
    for _ in range(args.repeat):
        for key in order:
            fn, data = calls[key]
            start = perf_counter_ns()
            result = fn(*data)
            samples[key].append((perf_counter_ns() - start) / 1e6)
            del result
        order.reverse()
    if case == "First hit":
        details.update(queries=run.QUERIES, rows=len(inputs[0].faces))
    else:
        details["rows"] = len(inputs[1] if case == "BVH build" else inputs[0])
    return dict(case=case, size=n, ms=samples, **details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="previous checkout built with make lib")
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--rays-only", action="store_true", help="measure only first hits")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--previous", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps([measure(case, methods, ref, n, args)
                          for case, methods, ref in cases()
                          if not args.rays_only or case == "First hit"
                          for n in run.SIZES.values()]))
        return
    if not args.baseline or args.repeat < 1:
        parser.error("provide a baseline and positive repeat count")
    revisions = {}
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, root in (("previous", args.baseline.resolve()), ("current", run.ROOT)):
            source = root / "python/src"
            if not (source / "blood_geometry" / "_lib").is_dir():
                parser.error(f"build the native library with make lib in {root}")
            paths = [str(source), os.getenv("PYTHONPATH", "")]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
            env.pop("BLOOD_GEOMETRY_LIB", None)
            revisions[name] = subprocess.check_output(
                ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
                text=True, cwd=root).strip()
            raw = subprocess.check_output([
                sys.executable, str(Path(__file__).resolve()), "--worker", tmp,
                *(["--rays-only"] if args.rays_only else []),
                "--repeat", str(args.repeat), *(["--previous"] if name == "previous" else []),
            ], text=True, cwd=root, env=env)
            results.append(json.loads(raw))
    for before, row in zip(*results):
        row["ms"].update(before["ms"])
        print(row["case"], row["rows"], *(f"{k} {median(v):.5f} ms" for k, v in row["ms"].items()))
    if args.json:
        report = dict(platform=platform.platform(), python=platform.python_version(),
                      versions={k: version(k) for k in ("numpy", "triangle", "trimesh", "embreex")},
                      revisions=revisions, repetitions=args.repeat, cases=results[1])
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
