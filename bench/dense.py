"""Interleave three release builds on fresh million-row grids and compare every bit."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np


def load_build(label, root):
    # Load each checkout's Python wrapper and its own native library together.
    path = root / "python/src/blood_geometry/__init__.py"
    spec = importlib.util.spec_from_file_location(f"bg_{label}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.propagate_two_body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    os.environ["BLOOD_THREADS"] = "1"
    os.environ.pop("BLOOD_GEOMETRY_LIB", None)
    roots = dict(original=args.original, baseline=args.baseline, current=Path(__file__).resolve().parents[1])
    revisions = {k: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=v, text=True).strip()
                 for k, v in roots.items()}
    methods = [(k, load_build(k, v)) for k, v in roots.items()]
    state = np.array([7000., -550., 1100., 0.5, 7.7, 1.2])
    grid = np.linspace(0, 5400, 1_000_000)
    times = {key: [] for key in roots}
    expected = None
    for k in range(10):
        first = k % len(methods)
        for label, fn in methods[first:] + methods[:first]:
            start = perf_counter_ns()
            states = fn(state, grid.view(), 398600.4418)
            elapsed = (perf_counter_ns() - start) / 1e6
            if k:
                times[label].append(elapsed)
            if expected is None:
                if states.shape != (len(grid), 6) or not np.isfinite(states).all():
                    raise ValueError("invalid reference")
                expected = states.copy()
            if states.dtype != np.float64 or not np.array_equal(states.view(np.uint64), expected.view(np.uint64)):
                raise ValueError(f"{label} changed the state bits")
            del states
    print({k: median(v) for k, v in times.items()})
    if args.json:
        report = dict(revisions=revisions, workers=1, states=len(grid), bitwise_equal=True, ms=times)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
