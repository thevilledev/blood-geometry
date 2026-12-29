"""Time the same two-body samples in two release builds and compare every bit."""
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


def worker(size, repeat, reference):
    import blood_geometry as bg

    state = np.array([7000., -550., 1100., 0.5, 7.7, 1.2])
    times = np.linspace(0, 5400, size)
    warm = bg.propagate_two_body(state, times, 398600.4418)
    if warm.shape != (size, 6) or warm.dtype != np.float64 or not np.isfinite(warm).all():
        raise ValueError("invalid state array")
    if not reference.exists():
        np.save(reference, warm)
    expected = np.load(reference, mmap_mode="r").view(np.uint64)
    np.testing.assert_array_equal(warm.view(np.uint64), expected)
    del warm
    samples = []
    for _ in range(repeat):
        start = perf_counter_ns()
        result = bg.propagate_two_body(state, times, 398600.4418)
        samples.append((perf_counter_ns() - start) / 1e6)
        np.testing.assert_array_equal(result.view(np.uint64), expected)
        del result
    print(json.dumps(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="checkout of the original release build")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--size", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.size, args.repeat, args.worker)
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
                    sys.executable, str(script), "--worker", str(Path(tmp) / "baseline.npy"),
                    "--size", str(args.size), "--repeat", str(args.repeat),
                ], env=env, text=True, cwd=root)
                times[name] = json.loads(raw)
            old, new = median(times["baseline"]), median(times["optimized"])
            print(f"BLOOD_THREADS={count}, {args.size:,} states, {old:.2f} -> {new:.2f} ms, "
                  f"{old/new:.2f}x, bitwise identical", flush=True)
            results.append({"threads": count, "ms": times})
    if args.json:
        args.json.write_text(json.dumps({"states": args.size, "runs": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
