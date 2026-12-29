"""Matched-input comparisons for NumPy callers. See docs/bench.md for the protocol."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns

# Set the worker limits before importing any numeric library.
for key in ("BLOOD_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pyproj
import scipy
import shapely
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

import blood_geometry as bg
from blood_geometry import _native, _polygons

SEED = 42


def check(left, right, atol, rtol):
    """Check all components and keep the worst absolute discrepancy."""
    if isinstance(left, tuple):
        if not isinstance(right, tuple) or len(left) != len(right):
            raise AssertionError("different result structures")
        return max(check(a, b, atol, rtol) for a, b in zip(left, right))
    if left.shape != right.shape:
        raise AssertionError((left.shape, right.shape))
    if left.dtype.kind in "bui":
        np.testing.assert_array_equal(left, right)
        return 0
    np.testing.assert_allclose(left, right, atol=atol, rtol=rtol, equal_nan=True)
    return float(np.nanmax(np.abs(left - right)))


class Run:
    def __init__(self, repeat):
        self.repeat = repeat
        self.results = []

    def compare(self, name, n, methods, *, atol=1e-10, rtol=1e-12, expected=None):
        # Warm each path once, comparing complete outputs outside the timed region.
        first, *rest = methods
        if expected is None:
            ref = methods[first]()
        else:
            ref = expected
            rest = list(methods)
        error = max(check(ref, methods[key](), atol, rtol) for key in rest)
        del ref
        samples = {key: [] for key in methods}
        order = list(methods)
        for _ in range(self.repeat):
            for key in order:
                fn = methods[key]
                start = perf_counter_ns()
                result = fn()
                elapsed = perf_counter_ns() - start
                del result
                samples[key].append(elapsed / 1e6)
            order = order[1:] + order[:1]
        self.results.append(dict(case=name, n=n, max_abs_error=error, atol=atol,
                                 rtol=rtol, ms=samples))
        print(f"{name} ({n:,})", *(f"{k} {statistics.median(v):.3f} ms"
                                   for k, v in samples.items()), flush=True)


def affine(matrix, points):
    result = points @ matrix[:, :-1].T
    result += matrix[:, -1]
    return result


def transforms(run, n, *, shared_only=False):
    rng = np.random.default_rng(SEED)
    for d, transform in [(2, bg.transform_points2d), (3, bg.transform_points3d)]:
        matrix = rng.normal(size=(d, d + 1))
        points = rng.normal(size=(n, d))
        run.compare(f"{d}D affine", n, {
            "Geometry": lambda: transform(matrix, points),
            "NumPy": lambda: affine(matrix, points),
        })
        if shared_only:
            vectors = getattr(bg, f"transform_vectors{d}d")
            run.compare(f"{d}D vectors", n, {
                "Geometry": lambda: vectors(matrix, points),
                "NumPy": lambda: points @ matrix[:, :-1].T,
            })
    if shared_only:
        return
    # Compare shared input with the original prepacked call on the same 3D case.
    # This alternative only works if *both* the points and matrix are reused.
    packed = np.concatenate((np.broadcast_to(matrix.ravel(), (n, 12)), points), axis=1)

    def prepacked():
        out = np.empty_like(points)
        code, _ = _native.call("geo_transform_points3d", packed, out)
        if code != _native.OK:
            raise RuntimeError(code)
        return out

    run.compare("3D packing", n, {"Shared matrix": lambda: bg.transform_points3d(matrix, points),
                                 "Prepacked": prepacked}, atol=0, rtol=0)


def spatial(run, n, *, shared_only=False):
    rng = np.random.default_rng(SEED)
    origin = np.array([3., 1., 2.])
    directions = rng.normal(size=(n, 3))
    plane, normal = np.zeros(3), np.array([1., -2., 4.])

    def plane_hit():
        den = directions @ normal
        t = np.divide((plane - origin) @ normal, den, out=np.full(n, np.nan), where=den != 0)
        t[t < 0] = np.nan
        return t

    run.compare("Ray-plane", n, {
        "Geometry": lambda: bg.ray_plane(origin, directions, plane, normal),
        "NumPy": plane_hit,
    })
    axes = np.array([1.2, 1., 0.9])

    def visible():
        a = origin / axes
        delta = directions / axes - a
        t = np.clip(-(delta @ a) / np.einsum("ij,ij->i", delta, delta), 0, 1)
        nearest = a + t[:, None] * delta
        return np.einsum("ij,ij->i", nearest, nearest) >= (1 - 2e-15)**2

    run.compare("Ellipsoid visibility", n, {
        "Geometry": lambda: bg.line_of_sight(origin, directions, axes),
        "NumPy": visible,
    })
    if shared_only:
        return
    points = rng.random((n, 3))
    queries = rng.random((n // 10, 3))
    ours, theirs = bg.KDTree(points), cKDTree(points)
    run.compare("3D nearest", len(queries), {
        "Geometry": lambda: ours.nearest(queries),
        "SciPy": lambda: theirs.query(queries, k=[1], workers=1)[::-1],
    })


def geodesy(run, n):
    rng = np.random.default_rng(SEED)
    llh = rng.uniform([-180., -85., -100.], [180., 85., 10000.], (n, 3))
    ll = llh[:, :2].copy()
    for name, points, project, source, dest in [
        ("Web Mercator", ll, bg.lonlat_to_mercator, 4326, 3857),
        ("WGS84 to ECEF", llh, bg.geodetic_to_ecef, 4979, 4978),
    ]:
        other = pyproj.Transformer.from_crs(source, dest, always_xy=True)
        run.compare(name, n, {
            "Geometry": lambda: project(points),
            "pyproj": lambda: np.column_stack(other.transform(*points.T, errcheck=True)),
        }, atol=1e-7)
    parts = np.array_split(ll, 4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        run.compare("Four Web Mercator chunks", n, {
            "Serial": lambda: tuple(map(bg.lonlat_to_mercator, parts)),
            "Python threads": lambda: tuple(pool.map(bg.lonlat_to_mercator, parts)),
        }, atol=0, rtol=0)
    return ll


def tracks(run, n):
    rng = np.random.default_rng(SEED)
    knots = np.linspace(0, 100, n // 10)
    path = np.column_stack((np.sin(knots), np.cos(knots), np.sin(knots / 5)))
    values = path[:, 0].copy()
    q = rng.uniform(0, 100, n)
    run.compare("Natural cubic", n, {
        "Geometry": lambda: bg.cubic_spline(knots, values, q),
        "SciPy": lambda: CubicSpline(knots, values, bc_type="natural")(q),
    })
    run.compare("3D linear track", n, {
        "Geometry": lambda: bg.resample_track(knots, path, q),
        "NumPy": lambda: np.column_stack([np.interp(q, knots, col) for col in path.T]),
    })


def orbit(run, n):
    mu = 398600.4418
    initial = np.array([7000., -550., 1100., 0.5, 7.7, 1.2])
    t = np.linspace(0, 5400, n)

    def rhs(_, state):
        r = state[:3]
        return np.concatenate((state[3:], (-mu / np.linalg.norm(r)**3) * r))

    def integrate(**kwargs):
        sol = solve_ivp(rhs, (t[0], t[-1]), initial, method="DOP853",
                        rtol=1e-12, atol=1e-13, **kwargs)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    # A new view has the same data but cannot inherit a prepared grid.
    # Measure fresh calls separately to avoid evicting the reused grid.
    run.compare("Two-body, fresh", n, {
        "SciPy": lambda: np.ascontiguousarray(integrate(t_eval=t).y.T),
        "Geometry": lambda: bg.propagate_two_body(initial, t.view(), mu),
        "Geometry dense": lambda: bg.propagate_two_body(initial, t, mu, dense=True),
    }, atol=1e-6, rtol=0)
    solution = integrate(dense_output=True).sol
    run.compare("Two-body, reused", n, {
        "SciPy solution": lambda: np.ascontiguousarray(solution(t).T),
        "Geometry": lambda: bg.propagate_two_body(initial, t, mu),
    }, atol=1e-6, rtol=0)
    states = bg.propagate_two_body(initial, t, mu)
    rate = 7.292115e-5
    angle = t * rate

    def fixed(c, s):
        x, y, z, vx, vy, vz = states.T
        out = np.empty_like(states)
        out[:, 0] = c*x + s*y
        out[:, 1] = -s*x + c*y
        out[:, 2] = z
        out[:, 3] = c*vx + s*vy + rate*out[:, 1]
        out[:, 4] = -s*vx + c*vy - rate*out[:, 0]
        out[:, 5] = vz
        return out

    run.compare("Inertial to fixed, fresh", n, {
        "Geometry": lambda: bg.inertial_to_fixed(states, angle.view(), rate),
        "NumPy": lambda: fixed(np.cos(angle), np.sin(angle)),
    })
    c, s = np.cos(angle), np.sin(angle)
    run.compare("Inertial to fixed, reused", n, {
        "Geometry": lambda: bg.inertial_to_fixed(states, angle, rate),
        "NumPy factors": lambda: fixed(c, s),
    })


def polygons(run, n):
    count = n // 10
    width = int(np.ceil(np.sqrt(count)))
    ids = np.arange(count)
    base = np.column_stack((ids % width, ids // width))
    squares = base[:, None, :] + np.array([[0., 0.], [0.8, 0.], [0.8, 0.8], [0., 0.8]])
    parcels = [(shell, ()) for shell in squares]
    xy = np.random.default_rng(SEED).uniform(0, width, (n, 2))
    index = bg.PolygonIndex(parcels)
    tree = shapely.STRtree(shapely.polygons(squares))
    # Disjoint squares give at most one match per point. Compare the full set
    # of (point, polygon) pairs in point order, including unmatched gaps.
    def join():
        offsets, matches, _ = index.query(xy)
        return np.flatnonzero(np.diff(offsets)), matches

    def covered_by(points):
        i, j = tree.query(points, predicate="covered_by")
        return i, j

    points = shapely.points(xy)
    run.compare("Indexed coverage", n, {
        "Geometry": join,
        "Shapely from XY": lambda: covered_by(shapely.points(xy)),
        "Shapely points ready": lambda: covered_by(points),
    })

    # Isolate eager success-path labels from the rest of _pack. These two
    # variants measure only validation and return the same total vertex count.
    def eager():
        total = 0
        for i, (shell, _) in enumerate(parcels):
            total += len(_native.as_points(shell, f"polygons[{i}].exterior", 2))
        return np.int64(total)

    def deferred():
        total = 0
        for i, (shell, _) in enumerate(parcels):
            try:
                total += len(_native.as_points(shell, "exterior", 2))
            except ValueError as exc:
                raise ValueError(f"polygons[{i}].{exc}") from None
        return np.int64(total)

    run.compare("Ring validation", count, {"Eager": eager, "Deferred": deferred})

    # Valid uniform quadrilaterals only. Copy the coordinates to retain the
    # index's snapshot ownership. Arbitrary rings would need explicit offsets.
    def dense():
        offsets = np.arange(count + 1, dtype=np.uint64)
        return squares.reshape(-1, 2).copy(), offsets * 4, offsets

    run.compare("Pack quadrilaterals", count, {
        "Current": lambda: _polygons._pack(parcels), "Dense": dense,
    }, atol=0, rtol=0)


def bindings(run, ll, pyo3):
    if pyo3:
        import bench_pyo3

    # Independent ctypes function object, so no change to the library used
    # by the normal wrapper. Reuse an info buffer across sequential calls.
    fn = _native.lib["geo_lonlat_to_mercator"]
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 3
    fn.restype = ctypes.c_int32
    info = np.zeros(8, np.uint64)
    address = info.ctypes.data

    def typed(a, b):
        return fn(a.ctypes.data, a.size, b.ctypes.data, b.size, address, 8)

    def current(a, b):
        return _native.call("geo_lonlat_to_mercator", a, b)[0]

    expected = bg.lonlat_to_mercator(ll)
    for size in (16, 1024, len(ll)):
        def bind(project):
            # Separate, preallocated buffers make partially unwritten rows visible.
            out = np.full_like(ll, np.nan)
            batches = [(ll[i:i+size], out[i:i+size]) for i in range(0, len(ll), size)]

            def call_all():
                for src, dst in batches:
                    if project(src, dst) != _native.OK:
                        raise RuntimeError("projection failed")
                return out
            return call_all

        methods = {"ctypes": bind(current), "Typed": bind(typed)}
        if pyo3:
            methods["PyO3"] = bind(bench_pyo3.project)
        run.compare(f"Binding batch {size}", len(ll), methods, atol=0, rtol=0, expected=expected)


def broadcast_cases(run, n):
    from spatial_batches import row_affine, row_plane, row_visibility

    def transform(matrix, points, vector):
        linear = matrix[..., :-1]
        if matrix.ndim == 4:
            # One matrix per grid row, all points shared across rows.
            result = points[0] @ linear[:, 0].swapaxes(-1, -2)
        else:
            result = np.einsum("...ij,...j->...i", linear, points)
        if not vector:
            result += matrix[..., -1]
        return result

    def dot(a, b):
        return np.einsum("...i,...i->...", a, b)

    def hits(origin, direction, point, normal):
        den = dot(direction, normal)
        num = dot(point - origin, normal)
        t = np.divide(num, den, out=np.full_like(den, np.nan), where=den != 0)
        t[t < 0] = np.nan
        return t

    def visible(start, targets, axes):
        p = start / axes
        d = targets / axes - p
        t = np.clip(-dot(p, d) / dot(d, d), 0, 1)
        nearest = p + t[..., None] * d
        return dot(nearest, nearest) >= (1 - 2e-15)**2

    for name, fn, args in row_affine(bg, n):
        run.compare(name, n, {
            "Geometry": lambda: fn(*args),
            "NumPy": lambda: transform(*args, vector="vectors" in name),
        })
    for cases, reference in [(row_plane, hits), (row_visibility, visible)]:
        for name, fn, args in cases(bg, n):
            run.compare(name, n, {
                "Geometry": lambda: fn(*args),
                "NumPy": lambda: reference(*args),
            }, rtol=1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=7)
    focus = parser.add_mutually_exclusive_group()
    focus.add_argument("--orbit-only", action="store_true",
                       help="compare two-body propagation and frame rotation with SciPy and NumPy")
    focus.add_argument("--broadcast-only", action="store_true",
                       help="compare paired rows and crossed grids with NumPy (square size)")
    focus.add_argument("--shared-only", action="store_true",
                       help="compare only shared affine, ray-plane and visibility batches with NumPy")
    parser.add_argument("--pyo3", action="store_true", help="include the optional Rust adapter")
    parser.add_argument("--json", type=Path, help="write the per-call samples here")
    args = parser.parse_args()
    if args.size < 1025 or args.repeat < 1:
        parser.error("use at least 1025 rows and one repetition")
    if args.pyo3 and os.getenv("BLOOD_GEOMETRY_LIB"):
        parser.error("unset BLOOD_GEOMETRY_LIB to use the same local build in both adapters")
    run = Run(args.repeat)
    if args.orbit_only:
        orbit(run, args.size)
    elif args.broadcast_only:
        broadcast_cases(run, args.size)
    elif args.shared_only:
        transforms(run, args.size, shared_only=True)
        spatial(run, args.size, shared_only=True)
    else:
        ll = geodesy(run, args.size)
        bindings(run, ll, args.pyo3)
        transforms(run, args.size)
        spatial(run, args.size)
        tracks(run, args.size)
        polygons(run, args.size)
        orbit(run, args.size)
    if args.json:
        report = dict(platform=platform.platform(), python=platform.python_version(),
                      revision=subprocess.check_output(
                          ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
                          text=True).strip(),
                      versions={m.__name__: m.__version__ for m in (bg, np, scipy, shapely, pyproj)},
                      seed=SEED, n=args.size, repetitions=args.repeat, cases=run.results)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
