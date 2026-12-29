"""Compare orbital release builds, checking exact paths and dense sampling separately."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np


def worker(size, repeat, reference, optimized):
    import blood_geometry as bg

    state = np.array([7000., -550., 1100., 0.5, 7.7, 1.2])
    times = np.linspace(0, 5400, size)
    rate = 7.292115e-5
    angles = rate * times
    result = {"ms": {}}

    def measure(name, fn, *, approximate=False):
        key = "propagate" if name.startswith("propagate") else "inertial_to_fixed"
        path = reference / (key + ".npy")
        warm = fn()
        if warm.shape != (size, 6) or warm.dtype != np.float64 or not np.isfinite(warm).all():
            raise ValueError(f"{name} returned invalid states")
        if not path.exists():
            np.save(path, warm)
        expected = np.load(path, mmap_mode="r")

        def verify(actual):
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise ValueError(f"{name} changed the shape or dtype")
            if approximate:
                error = np.max(np.abs(actual - expected), axis=0)
                if not (np.all(error[:3] <= 1e-9) and np.all(error[3:] <= 1e-12)):
                    raise ValueError(f"dense state error {error}")
                result["dense_max_abs_error"] = np.maximum(
                    error, result.get("dense_max_abs_error", 0.)).tolist()
            else:
                np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

        verify(warm)
        del warm
        samples = []
        for _ in range(repeat):
            start = perf_counter_ns()
            states = fn()
            samples.append((perf_counter_ns() - start) / 1e6)
            verify(states)
            del states
        result["ms"][name] = samples

    # A new view forces setup even on a previously sampled time grid.
    # Both builds rotate the same independently solved states.
    def propagate(fresh, **options):
        return bg.propagate_two_body(state, times.view() if fresh else times, 398600.4418, **options)

    measure("propagate", lambda: propagate(False), approximate=optimized)
    measure("propagate_fresh", lambda: propagate(True), approximate=optimized)
    states = np.load(reference / "propagate.npy")
    measure("inertial_to_fixed", lambda: bg.inertial_to_fixed(states, angles, rate))
    measure("inertial_to_fixed_fresh", lambda: bg.inertial_to_fixed(states, angles.view(), rate))
    if optimized:
        measure("propagate_exact", lambda: propagate(False, dense=False))
        measure("propagate_exact_fresh", lambda: propagate(True, dense=False))
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="checkout of the original release build")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--size", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--optimized", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.size, args.repeat, args.worker, args.optimized)
        return
    if not args.baseline or min(args.size, args.repeat, *args.threads) < 1:
        parser.error("provide a baseline checkout and positive sizes, repetitions and threads")

    script = Path(__file__).resolve()
    builds = {"baseline": args.baseline.resolve(), "optimized": script.parents[1]}
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for count in args.threads:
            times = {}
            for name, root in builds.items():
                source = root / "python/src"
                if not (source / "blood_geometry" / "_lib").is_dir():
                    parser.error(f"build the native library with make lib in {root}")
                # Each child imports the matching wrapper and initializes a fresh pool.
                env = dict(os.environ, PYTHONPATH=str(source), BLOOD_THREADS=str(count))
                env.pop("BLOOD_GEOMETRY_LIB", None)
                raw = subprocess.check_output([
                    sys.executable, str(script), "--worker", tmp,
                    "--size", str(args.size), "--repeat", str(args.repeat),
                    *(["--optimized"] if name == "optimized" else []),
                ], env=env, text=True, cwd=root)
                times[name] = json.loads(raw)
            for mode in ("propagate_fresh", "propagate", "inertial_to_fixed_fresh",
                         "inertial_to_fixed", "propagate_exact_fresh", "propagate_exact"):
                original = mode.replace("_exact", "")
                old = median(times["baseline"]["ms"][original])
                new = median(times["optimized"]["ms"][mode])
                check = "bitwise identical"
                if mode in ("propagate", "propagate_fresh"):
                    check = f"max error {max(times['optimized']['dense_max_abs_error']):.3g}"
                print(f"{mode} BLOOD_THREADS={count}, {old:.3f} -> {new:.3f} ms, "
                      f"{old/new:.2f}x, {check}", flush=True)
            results.append({"threads": count, "builds": times})
    if args.json:
        revisions = {
            name: subprocess.check_output(
                ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
                cwd=root, text=True).strip()
            for name, root in builds.items()
        }
        report = dict(states=args.size, revisions=revisions, runs=results)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
