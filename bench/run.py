#!/usr/bin/env python3
"""Benchmarks blood-geometry against the usual tools and writes docs/benchmarks.md.

    python bench/run.py            # every case; roughly half an hour
    python bench/run.py --quick    # the 1k and 100k sizes only
    python bench/run.py -k hull    # only these cases; other results are kept from the last run

Each library runs in its own worker process, so thread settings apply cleanly and one
library's memory does not disturb the next. blood-geometry is run twice, with one thread and
with every core. Times are the best of several runs. Every result is reported, including
those where blood-geometry is slower.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIZES = {"1k": 1_000, "100k": 100_000, "1M": 1_000_000}
QUERIES = 100_000
#: A competitor that would need longer than this for one run is measured on a hundredth of the
#: queries and marked as extrapolated.
BUDGET_SECONDS = 60.0
#: A worker that has not finished by then is stopped and reported as such.
LIMIT_SECONDS = 600


# -- inputs: the same seeded data for every library --------------------------------------------

def uniform_points(n: int) -> np.ndarray:
    return np.random.default_rng(n).random((n, 2))


def grid_points(n: int) -> np.ndarray:
    side = int(round(n**0.5))
    xs = np.arange(side, dtype=float)
    return np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)


def star_polygon(n: int) -> np.ndarray:
    """A simple polygon with `n` vertices and a jagged outline."""
    rng = np.random.default_rng(n + 1)
    theta = np.sort(rng.random(n)) * 2 * np.pi
    radius = 1.0 + 0.5 * rng.random(n)
    return np.stack([radius * np.cos(theta), radius * np.sin(theta)], 1)


def sphere_mesh(n: int) -> tuple[np.ndarray, np.ndarray]:
    """A closed bumpy sphere with about `n` triangles."""
    rows = max(int(round((n / 2) ** 0.5 / 2**0.5)), 3)
    cols = 2 * rows
    phi = np.linspace(0, np.pi, rows + 1)[1:-1]
    theta = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    pp, tt = np.meshgrid(phi, theta, indexing="ij")
    r = 1.0 + 0.1 * np.sin(5 * pp) * np.cos(7 * tt)
    ring = np.stack([r * np.sin(pp) * np.cos(tt), r * np.sin(pp) * np.sin(tt), r * np.cos(pp)], -1).reshape(-1, 3)
    verts = np.concatenate([ring, [[0, 0, 1.0], [0, 0, -1.0]]])
    top, bottom = len(ring), len(ring) + 1
    i, j = np.meshgrid(np.arange(rows - 2), np.arange(cols), indexing="ij")
    a = i * cols + j
    b = i * cols + (j + 1) % cols
    c = (i + 1) * cols + j
    d = (i + 1) * cols + (j + 1) % cols
    quads = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    j = np.arange(cols)
    cap_top = np.stack([np.full(cols, top), j, (j + 1) % cols], 1)
    last = (rows - 2) * cols
    cap_bottom = np.stack([np.full(cols, bottom), last + (j + 1) % cols, last + j], 1)
    return verts, np.concatenate([quads, cap_top, cap_bottom]).astype(np.int64)


def rays(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    origins = rng.normal(size=(n, 3))
    origins *= 3.0 / np.linalg.norm(origins, axis=1, keepdims=True)
    directions = rng.normal(size=(n, 3)) * 0.4 - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return origins, directions


def query_points(n: int) -> np.ndarray:
    return np.random.default_rng(8).uniform(-1.5, 1.5, size=(n, 3))


# -- cases: name -> {library: (setup, run)} ----------------------------------------------------
# `setup(size)` builds the input and returns the arguments for `run`, which is what is timed.
# A `run` that takes a `queries` keyword can be measured on fewer queries when it is slow.

def lib_bg():
    import blood_geometry as bg
    return bg


def case_orient2d():
    def setup(n):
        rng = np.random.default_rng(n)
        return tuple(rng.random((3, n, 2)))

    def blood(a, b, c):
        return lib_bg().orient2d(a, b, c)

    def naive(a, b, c):
        return np.sign((a[:, 0] - c[:, 0]) * (b[:, 1] - c[:, 1]) - (a[:, 1] - c[:, 1]) * (b[:, 0] - c[:, 0]))

    return {"blood-geometry": (setup, blood), "NumPy, not exact": (setup, naive)}


def case_hull():
    def setup(n):
        return (uniform_points(n),)

    def blood(p):
        return lib_bg().convex_hull(p)

    def scipy(p):
        from scipy.spatial import ConvexHull
        return ConvexHull(p).vertices

    def shapely(p):
        import shapely as sh
        return sh.convex_hull(sh.multipoints(p))

    return {"blood-geometry": (setup, blood), "SciPy (Qhull)": (setup, scipy), "Shapely (GEOS)": (setup, shapely)}


def case_delaunay(points):
    def setup(n):
        return (points(n),)

    def blood(p):
        return lib_bg().delaunay(p)

    def scipy(p):
        from scipy.spatial import Delaunay
        return Delaunay(p).simplices

    def triangle(p):
        import triangle as tr
        return tr.triangulate({"vertices": p})["triangles"]

    def shapely(p):
        import shapely as sh
        return sh.delaunay_triangles(sh.multipoints(p))

    return {
        "blood-geometry": (setup, blood),
        "SciPy (Qhull)": (setup, scipy),
        "Triangle": (setup, triangle),
        "Shapely (GEOS)": (setup, shapely),
    }


def case_polygon():
    def setup(n):
        return (star_polygon(n),)

    def blood(ring):
        return lib_bg().triangulate_polygon(ring)[1]

    def triangle(ring):
        import triangle as tr
        index = np.arange(len(ring))
        segments = np.stack([index, np.roll(index, -1)], 1)
        return tr.triangulate({"vertices": ring, "segments": segments}, "p")["triangles"]

    def shapely(ring):
        import shapely as sh
        return sh.constrained_delaunay_triangles(sh.polygons(ring))

    return {"blood-geometry": (setup, blood), "Triangle": (setup, triangle), "Shapely (GEOS)": (setup, shapely)}


def case_bvh_build():
    def setup(n):
        return sphere_mesh(n)

    def blood(v, f):
        return lib_bg().BVH(v, f)

    def embree(v, f):
        import trimesh
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        scene = RayMeshIntersector(trimesh.Trimesh(v, f, process=False))
        scene.intersects_first(np.array([[0.0, 0, 3]]), np.array([[0.0, 0, -1]]))  # forces the build
        return scene

    def rtree(v, f):
        import trimesh
        return trimesh.Trimesh(v, f, process=False).triangles_tree

    return {"blood-geometry": (setup, blood), "Embree (via trimesh)": (setup, embree), "trimesh (rtree)": (setup, rtree)}


def case_ray_cast():
    def setup_blood(n):
        return (lib_bg().BVH(*sphere_mesh(n)), *rays(QUERIES))

    def blood(bvh, o, d, queries=QUERIES):
        return bvh.ray_cast(o[:queries], d[:queries])

    def setup_embree(n):
        import trimesh
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        scene = RayMeshIntersector(trimesh.Trimesh(*sphere_mesh(n), process=False))
        o, d = rays(QUERIES)
        scene.intersects_first(o[:1], d[:1])
        return scene, o, d

    def embree(scene, o, d, queries=QUERIES):
        return scene.intersects_first(o[:queries], d[:queries])

    def setup_trimesh(n):
        import trimesh
        from trimesh.ray.ray_triangle import RayMeshIntersector
        mesh = trimesh.Trimesh(*sphere_mesh(n), process=False)
        mesh.triangles_tree
        return RayMeshIntersector(mesh), *rays(QUERIES)

    def trimesh_(scene, o, d, queries=QUERIES):
        return scene.intersects_first(o[:queries], d[:queries])

    return {
        "blood-geometry": (setup_blood, blood),
        "Embree (via trimesh)": (setup_embree, embree),
        "trimesh (rtree)": (setup_trimesh, trimesh_),
    }


def case_closest():
    def setup_blood(n):
        return lib_bg().BVH(*sphere_mesh(n)), query_points(QUERIES)

    def blood(bvh, q, queries=QUERIES):
        return bvh.closest_point(q[:queries])

    def setup_trimesh(n):
        import trimesh
        mesh = trimesh.Trimesh(*sphere_mesh(n), process=False)
        mesh.triangles_tree
        return mesh, query_points(QUERIES)

    def trimesh_(mesh, q, queries=QUERIES):
        import trimesh
        return trimesh.proximity.closest_point(mesh, q[:queries])

    return {"blood-geometry": (setup_blood, blood), "trimesh (rtree)": (setup_trimesh, trimesh_)}


def case_signed_distance():
    def setup_blood(n):
        bvh = lib_bg().BVH(*sphere_mesh(n))
        bvh.is_closed  # computes the normals, as a first call would
        return bvh, query_points(QUERIES)

    def blood(bvh, q, queries=QUERIES):
        return bvh.signed_distance(q[:queries])

    def setup_trimesh(n):
        import trimesh
        mesh = trimesh.Trimesh(*sphere_mesh(n), process=False)
        mesh.triangles_tree
        return mesh, query_points(QUERIES)

    def trimesh_(mesh, q, queries=QUERIES):
        import trimesh
        return trimesh.proximity.signed_distance(mesh, q[:queries])

    return {"blood-geometry": (setup_blood, blood), "trimesh (rtree + Embree)": (setup_trimesh, trimesh_)}


#: The cases in which blood-geometry divides the work among threads. In the others its two
#: columns are two measurements of the same single-threaded run.
PARALLEL = {"orient2d", "ray_cast", "closest_point", "signed_distance"}

CASES = {
    "orient2d": ("Orientation of n point triples", case_orient2d(), "blood-geometry splits the batch across threads."),
    "convex_hull": ("Convex hull of n uniform points", case_hull(), "Single-threaded in every library, blood-geometry included."),
    "delaunay": ("Delaunay triangulation of n uniform points", case_delaunay(uniform_points), "Single-threaded in every library, blood-geometry included."),
    "delaunay_grid": (
        "Delaunay triangulation of n points on a square grid",
        case_delaunay(grid_points),
        "Every four neighbours share a circle, so every in-circle test is a tie: the worst case for exact arithmetic. Single-threaded.",
    ),
    "polygon": (
        "Constrained Delaunay triangulation of a polygon with n vertices",
        case_polygon(),
        "Triangle triangulates the whole convex hull here; the others keep only the inside. Single-threaded.",
    ),
    "bvh_build": ("Building the hierarchy over a mesh of n triangles", case_bvh_build(), "blood-geometry builds on one thread. The Embree time includes trimesh's own set-up."),
    "ray_cast": (
        f"{QUERIES:,} rays against a mesh of n triangles",
        case_ray_cast(),
        "First hit per ray. As trimesh calls it, Embree traces on one thread, so compare it with the one-thread column.",
    ),
    "closest_point": (f"{QUERIES:,} closest-point queries against a mesh of n triangles", case_closest(), ""),
    "signed_distance": (f"{QUERIES:,} signed distances to a mesh of n triangles", case_signed_distance(), ""),
}


# -- worker ------------------------------------------------------------------------------------

def measure(run, args, queries=None) -> float:
    """Best wall time of `run(*args)` over a few runs."""
    kwargs = {} if queries is None else {"queries": queries}
    best = float("inf")
    spent = 0.0
    runs = 0
    while runs < 3 or (spent < 1.0 and runs < 30):
        start = time.perf_counter()
        run(*args, **kwargs)
        took = time.perf_counter() - start
        best = min(best, took)
        spent += took
        runs += 1
        if took > 20 or (took > 5 and runs >= 2):
            break
    return best


def worker(case: str, library: str, size: str) -> None:
    setup, run = CASES[case][1][library]
    result = {"case": case, "library": library, "size": size}
    try:
        args = setup(SIZES[size])
        takes_queries = "queries" in run.__code__.co_varnames
        if takes_queries and library != "blood-geometry":
            probe_n = QUERIES // 100
            start = time.perf_counter()
            run(*args, queries=probe_n)
            probe = time.perf_counter() - start
            if probe * 100 > BUDGET_SECONDS:
                result.update(seconds=measure(run, args, probe_n) * 100, extrapolated=True)
                print(json.dumps(result))
                return
        result["seconds"] = measure(run, args)
    except Exception as exc:  # a library that cannot do the case is reported, not hidden
        result["error"] = f"{type(exc).__name__}: {exc}"[:200]
    print(json.dumps(result))


# -- driver ------------------------------------------------------------------------------------

def run_worker(case: str, library: str, size: str, threads: int, lib_path: str | None = None) -> dict:
    env = dict(os.environ)
    env["BLOOD_THREADS"] = str(threads)
    env["PYTHONPATH"] = str(ROOT / "python" / "src") + os.pathsep + env.get("PYTHONPATH", "")
    if lib_path:
        env["BLOOD_GEOMETRY_LIB"] = lib_path
    if threads == 1:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[name] = "1"
    command = [sys.executable, __file__, "--worker", case, library, size]
    result = {"case": case, "library": library, "size": size}
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=LIMIT_SECONDS)
    except subprocess.TimeoutExpired:
        return dict(result, error=f"no result within {LIMIT_SECONDS // 60} minutes")
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    if lines:
        return json.loads(lines[-1])
    if done.returncode == -9:
        return dict(result, error="killed by the system, most likely for running out of memory")
    tail = (done.stderr.strip().splitlines() or [f"exit status {done.returncode}"])[-1]
    return dict(result, error=tail[:200])


def versions() -> dict:
    sys.path.insert(0, str(ROOT / "python" / "src"))
    found = {}
    for module, label in (
        ("blood_geometry", "blood-geometry"), ("numpy", "NumPy"), ("scipy", "SciPy"), ("shapely", "Shapely"),
        ("triangle", "triangle"), ("trimesh", "trimesh"), ("embreex", "embreex"), ("rtree", "rtree"),
    ):
        try:
            imported = __import__(module)
            found[label] = str(getattr(imported, "__version__", "installed"))
        except Exception:
            found[label] = "not installed"
    try:
        import shapely
        found["GEOS"] = shapely.geos_version_string
    except Exception:
        pass
    return found


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def fmt(entry: dict | None) -> str:
    if entry is None:
        return "–"
    if "error" in entry:
        return "failed"
    seconds = entry["seconds"]
    if seconds < 1:
        text = f"{seconds * 1e3:.3g} ms"
    elif seconds < 100:
        text = f"{seconds:.3g} s"
    else:
        text = f"{seconds:.0f} s"
    return f"≈{text}*" if entry.get("extrapolated") else text


def report(results: list[dict], cores: int, generic: list[dict]) -> str:
    table = {}
    for r in results:
        table[(r["case"], r["column"], r["size"])] = r
    sizes = [s for s in SIZES if any(r["size"] == s for r in results)]
    out = [
        "# Triangulation and mesh benchmarks",
        "",
        "See the [current single-worker comparisons](bench.md) for updated orientation,",
        "triangulation and ray results. This full suite reports a separate machine and run.",
        "",
        "Generated by `python bench/run.py`. Times are the best of several runs,",
        "wall clock, for the call alone (inputs already in NumPy arrays). Lower is better.",
        "",
        f"- Machine: {cpu_name()}, {cores} cores, {platform.system()} {platform.machine()}",
        f"- Python {platform.python_version()}; " + ", ".join(f"{k} {v}" for k, v in versions().items()),
        f"- Date: {time.strftime('%Y-%m-%d')}",
        "",
        "blood-geometry is listed with one thread and with every core (`BLOOD_THREADS`). The other",
        "libraries are run as they come. **Bold** marks the fastest time in a row, leaving aside the",
        "column that is not exact. Every case where another library beats blood-geometry on one",
        "thread is listed under [Where blood-geometry loses](#where-blood-geometry-loses). Where the",
        "note says a case is single-threaded, the two blood-geometry columns measure the same thing.",
        "",
    ]
    losses = []
    for case, (title, libraries, note) in CASES.items():
        columns = ["blood-geometry, 1 thread", f"blood-geometry, {cores} threads"] + [l for l in libraries if l != "blood-geometry"]
        rows = []
        for size in sizes:
            entries = [table.get((case, column, size)) for column in columns]
            if all(e is None for e in entries):
                continue
            timed = [
                (e["seconds"], i) for i, e in enumerate(entries)
                if e and "seconds" in e and "not exact" not in columns[i]
            ]
            best = min(timed)[1] if timed else -1
            cells = [f"**{fmt(e)}**" if i == best else fmt(e) for i, e in enumerate(entries)]
            rows.append(f"| {size} | " + " | ".join(cells) + " |")
            one, many = entries[0], entries[1]
            if case not in PARALLEL:
                # Two measurements of the same thing: take the better.
                both = [e for e in (one, many) if e and "seconds" in e]
                one, many = (min(both, key=lambda e: e["seconds"]) if both else None), None
            if one and "seconds" in one:
                for i, e in enumerate(entries[2:], start=2):
                    if not e or "seconds" not in e or "not exact" in columns[i] or e["seconds"] >= one["seconds"]:
                        continue
                    line = f"{title.replace(' n ', f' {size} ')}: {columns[i]} is {one['seconds'] / e['seconds']:.1f}x faster"
                    if many and "seconds" in many:
                        ratio = many["seconds"] / e["seconds"]
                        line += f" than blood-geometry on one thread; with {cores} threads blood-geometry " + (
                            f"is still {ratio:.1f}x slower" if ratio > 1.05 else "draws level" if ratio > 0.95 else f"is {1 / ratio:.1f}x faster"
                        )
                    losses.append(line)
        if not rows:
            continue
        out += [f"## {title}", ""]
        if note:
            out += [note, ""]
        out += ["| n | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)] + rows + [""]
        failed = sorted({(r["column"], r["error"]) for r in results if r["case"] == case and "error" in r})
        for column, error in failed:
            out.append(f"- {column} failed: `{error}`")
        if failed:
            out.append("")
    out += ["## Where blood-geometry loses", ""]
    out += [f"- {line}" for line in losses] or ["- Nowhere in this run."]
    if generic:
        out += [
            "",
            "## What the portable build costs",
            "",
            "Release wheels are built with `BLOOD_CPU=generic` so that they run on any 64-bit CPU of",
            "the platform. The tables above use a build for this machine's CPU family. One thread,",
            "largest size:",
            "",
            "| Case | This CPU family | Generic | Generic is slower by |",
            "|---|---|---|---|",
        ]
        for g in generic:
            native = table.get((g["case"], "blood-geometry, 1 thread", g["size"]))
            if native and "seconds" in native and "seconds" in g:
                ratio = g["seconds"] / native["seconds"]
                out.append(f"| {CASES[g['case']][0].replace(' n ', ' ' + g['size'] + ' ')} | {fmt(native)} | {fmt(g)} | {(ratio - 1) * 100:+.0f}% |")
    out += [
        "",
        "## Notes",
        "",
        f"- `*` marks a time measured on {QUERIES // 100:,} queries and multiplied by 100, because the full run",
        f"  would have taken more than {BUDGET_SECONDS:.0f} s.",
        "- \"NumPy, not exact\" is the plain floating-point determinant. It is there to show what",
        "  exactness costs; it gives wrong signs on near-degenerate input.",
        "- Embree computes in single precision and is built for rendering, which is a large part",
        "  of why it is faster per thread. blood-geometry casts in double precision. Measured here,",
        "  Embree's tracing through trimesh used one core (CPU time equal to wall time).",
        "- trimesh's signed distance uses Embree for the inside test when it is installed.",
        "- blood-geometry was built with `make lib`, which targets Blood's default CPU for the",
        "  machine (x86-64-v3 on x86-64).",
        "- The polygon is a jagged star whose every edge cuts through many triangles of the",
        "  unconstrained triangulation: close to a worst case for inserting segments.",
        "- Closest-point and signed-distance queries are spread through the box around the mesh,",
        "  so many are far from the surface, which is the slow case for a hierarchy.",
        "- Mesh queries use a closed bumpy sphere; the 2D cases use seeded uniform points, a square",
        "  grid and a jagged star polygon. See `bench/run.py` for the exact inputs.",
        "",
    ]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", nargs=3, metavar=("CASE", "LIBRARY", "SIZE"), help=argparse.SUPPRESS)
    parser.add_argument("--quick", action="store_true", help="skip the 1M size")
    parser.add_argument("-k", dest="only", default="", help="run only cases whose name contains this; keep the rest from the last run")
    parser.add_argument("--sizes", default="", help="comma-separated sizes to run, such as 100k,1M; keep the rest from the last run")
    parser.add_argument("--generic-lib", help="a library built with BLOOD_CPU=generic, to measure what that costs")
    parser.add_argument("--generic-only", action="store_true", help="with --generic-lib: measure only that, keeping all other results")
    parser.add_argument("--report-only", action="store_true", help="rewrite the report from the saved results without measuring")
    parser.add_argument("--output", default=str(ROOT / "docs" / "benchmarks.md"))
    parser.add_argument("--json", default=str(ROOT / "bench" / "results.json"))
    options = parser.parse_args()
    if options.worker:
        worker(*options.worker)
        return

    if options.report_only:
        saved = json.loads(Path(options.json).read_text())
        Path(options.output).write_text(report(saved["results"], saved["cores"], saved.get("generic", [])))
        print(f"wrote {options.output}")
        return

    cores = os.cpu_count() or 1
    sizes = [s for s in SIZES if not (options.quick and s == "1M")]
    if options.sizes:
        sizes = [s for s in SIZES if s in options.sizes.split(",")]
    selected = [case for case in CASES if options.only in case]
    partial = bool(options.only or options.sizes or options.generic_only)
    results, generic = [], []
    previous = Path(options.json)
    if partial and previous.exists():
        saved = json.loads(previous.read_text())
        rerun = lambda r: r["case"] in selected and r["size"] in sizes and not options.generic_only
        results = [r for r in saved["results"] if not rerun(r)]
        generic = [r for r in saved.get("generic", []) if not (r["case"] in selected and options.generic_lib)]
    for case in selected:
        libraries = {} if options.generic_only else CASES[case][1]
        for size in sizes:
            for library in libraries:
                runs = [(1, "blood-geometry, 1 thread"), (cores, f"blood-geometry, {cores} threads")] if library == "blood-geometry" else [(cores, library)]
                for threads, column in runs:
                    entry = run_worker(case, library, size, threads)
                    entry["column"] = column
                    results.append(entry)
                    print(f"{case:16} {size:5} {column:28} {fmt(entry)}", flush=True)
        if options.generic_lib:
            largest = [s for s in SIZES if any(r["case"] == case and r["size"] == s for r in results)][-1]
            entry = run_worker(case, "blood-geometry", largest, 1, options.generic_lib)
            generic.append(entry)
            print(f"{case:16} {largest:5} {'generic build, 1 thread':28} {fmt(entry)}", flush=True)
    results.sort(key=lambda r: (list(CASES).index(r["case"]), list(SIZES).index(r["size"])))
    generic.sort(key=lambda r: list(CASES).index(r["case"]))
    previous.write_text(json.dumps({"cores": cores, "cpu": cpu_name(), "results": results, "generic": generic}, indent=1) + "\n")
    Path(options.output).parent.mkdir(parents=True, exist_ok=True)
    Path(options.output).write_text(report(results, cores, generic))
    print(f"wrote {options.output}")


if __name__ == "__main__":
    main()
