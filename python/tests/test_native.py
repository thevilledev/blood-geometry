"""The boundary with the native library: loading, traps, threads, memory."""

import ctypes
import gc
import os
import resource
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import blood_geometry as bg
from blood_geometry import _native
from helpers import cube, torus, triangle_set


def test_abi_version_matches():
    lib = _native.lib
    lib.geo_abi_version.restype = ctypes.c_uint32
    assert lib.geo_abi_version() == _native.ABI_VERSION


def test_version_and_exports():
    assert bg.__version__.count(".") == 2
    for name in bg.__all__:
        assert hasattr(bg, name)


def test_a_trap_becomes_an_exception_with_the_message():
    xs = np.zeros(4)
    with pytest.raises(bg.BloodTrapError, match=r"geo_selftest_trap trapped: .*index 4 out of bounds for len 4"):
        _native.call("geo_selftest_trap", xs)
    assert issubclass(bg.BloodTrapError, RuntimeError)
    assert not issubclass(bg.BloodTrapError, bg.GeometryError)


def test_the_library_works_after_a_trap():
    for _ in range(50):
        with pytest.raises(bg.BloodTrapError):
            _native.call("geo_selftest_trap", np.zeros(3))
        assert bg.orient2d([0, 0], [1, 0], [0, 1]) == 1
    assert len(bg.delaunay(np.random.default_rng(0).random((100, 2)))) > 150


def test_overlapping_input_and_output_trap_cleanly():
    # The wrapper never does this; the library must refuse rather than corrupt memory.
    pts = np.zeros(8)
    out = pts.view(np.uint32)[:4]
    lib = _native.lib
    info = np.zeros(8, dtype=np.uint64)
    lib.geo_convex_hull.restype = ctypes.c_int32
    code = lib.geo_convex_hull(
        ctypes.c_void_p(pts.ctypes.data), ctypes.c_size_t(8),
        ctypes.c_void_p(out.ctypes.data), ctypes.c_size_t(4),
        ctypes.c_void_p(info.ctypes.data), ctypes.c_size_t(8),
    )
    assert code == 0
    assert bg.convex_hull([[0, 0], [1, 0], [0, 1]]).tolist() == [0, 1, 2]


def test_traps_are_per_thread():
    barrier = threading.Barrier(4)

    def work(i):
        barrier.wait()
        for _ in range(100):
            if i % 2:
                try:
                    _native.call("geo_selftest_trap", np.zeros(i + 1))
                except bg.BloodTrapError as exc:
                    assert f"len {i + 1}" in str(exc)
                else:
                    raise AssertionError("no trap")
            else:
                assert bg.orient2d([0, 0], [1, 0], [0, 1]) == 1
        return True

    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(work, range(4)))


def test_many_threads_get_the_same_answers(rng):
    pts = rng.random((20_000, 2))
    want = triangle_set(bg.delaunay(pts))
    v, f = torus(64, 32)
    bvh = bg.BVH(v, f)
    queries = rng.normal(size=(5000, 3)) * 2
    want_sd = bvh.signed_distance(queries)

    def work(i):
        if i % 2:
            return triangle_set(bg.delaunay(pts)) == want
        return np.array_equal(bvh.signed_distance(queries), want_sd)

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(32)))


def test_results_do_not_depend_on_the_thread_count(rng, tmp_path):
    a, b, c = rng.integers(0, 3, size=(3, 50_000, 2)).astype(float)
    np.save(tmp_path / "abc.npy", np.stack([a, b, c]))
    script = textwrap.dedent(
        """
        import sys, numpy as np, blood_geometry as bg
        a, b, c = np.load(sys.argv[1])
        sys.stdout.buffer.write(bg.orient2d(a, b, c).tobytes())
        """
    )
    outputs = []
    for threads in ("1", "3"):
        env = dict(os.environ, BLOOD_THREADS=threads)
        done = subprocess.run([sys.executable, "-c", script, str(tmp_path / "abc.npy")], env=env, capture_output=True, check=True)
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1] == bg.orient2d(a, b, c).tobytes()


def peak_rss_kb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def current_rss_kb() -> int:
    if sys.platform != "linux":
        return peak_rss_kb() // (1024 if sys.platform == "darwin" else 1)
    with open("/proc/self/statm") as handle:
        return int(handle.read().split()[1]) * (resource.getpagesize() // 1024)


def test_memory_does_not_grow_over_many_calls(rng):
    pts = rng.random((5000, 2))
    segs = np.stack([np.arange(0, 40, 2), np.arange(1, 40, 2)], 1)
    ring = np.stack([np.cos(np.linspace(0, 6.28, 50, endpoint=False)), np.sin(np.linspace(0, 6.28, 50, endpoint=False))], 1)
    v, f = cube()
    queries = rng.normal(size=(2000, 3))
    crossing = np.array([[0, 0], [2, 2], [0, 2], [2, 0]], float)

    def cycle():
        bg.delaunay(pts)
        bg.convex_hull(pts)
        bg.orient2d(pts[:-2], pts[1:-1], pts[2:])
        bg.triangulate_polygon(ring)
        try:
            bg.constrained_delaunay(pts, segs)
        except bg.GeometryError:
            pass
        try:
            bg.constrained_delaunay(crossing, [[0, 1], [2, 3]])
        except bg.GeometryError:
            pass
        try:
            _native.call("geo_selftest_trap", np.zeros(3))
        except bg.BloodTrapError:
            pass
        bvh = bg.BVH(v, f)
        bvh.signed_distance(queries)
        bvh.ray_cast(queries, -queries)

    for _ in range(30):
        cycle()
    gc.collect()
    before = current_rss_kb()
    for _ in range(300):
        cycle()
    gc.collect()
    grown = current_rss_kb() - before
    # 300 cycles each allocate several megabytes; a leak of any one buffer would show as
    # hundreds of megabytes.
    assert grown < 20_000, f"resident memory grew by {grown} kB"


def test_missing_library_gives_a_clear_import_error(tmp_path):
    env = dict(os.environ, BLOOD_GEOMETRY_LIB=str(tmp_path / "nope.so"))
    done = subprocess.run([sys.executable, "-c", "import blood_geometry"], env=env, capture_output=True, text=True)
    assert done.returncode != 0
    assert "ImportError" in done.stderr and "nope.so" in done.stderr
