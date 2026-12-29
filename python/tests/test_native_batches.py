"""Parity, shape and concurrent use of the native batch adapters."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import blood_geometry as bg
from blood_geometry import _native
from helpers import cube, torus


@pytest.mark.parametrize("shared", ["origin", "direction", "both_partial", "neither"])
def test_broadcast_matches_dense_c_exports(shared, rng):
    mesh = bg.BVH(*torus(24, 16))
    origins = rng.normal(size=(19, 53, 3))[:, ::-1] * 2
    directions = rng.normal(size=(19, 53, 3))[::-1]
    if shared == "origin":
        origins = origins[:1, :1]
    elif shared == "direction":
        directions = directions[0, 0]
    elif shared == "both_partial":
        origins = origins[:, :1]
        directions = directions[0]
    origins.flags.writeable = False
    directions.flags.writeable = False
    dense = [np.ascontiguousarray(a) for a in np.broadcast_arrays(origins, directions)]
    packed = np.empty((19, 53, 4))
    code, _ = _native.call("geo_bvh_ray_cast", *mesh._mesh(), *dense, packed)
    assert code == _native.OK
    hits = mesh.ray_cast(origins, directions)
    valid = packed[..., 3] >= 0
    np.testing.assert_array_equal(hits.face, packed[..., 3])
    np.testing.assert_array_equal(hits.t, packed[..., 0])
    np.testing.assert_array_equal(hits.barycentric[..., 1:], packed[..., 1:3])
    np.testing.assert_array_equal(hits.barycentric[~valid], 0)
    np.testing.assert_array_equal(hits.barycentric[..., 0][valid], (1 - packed[..., 1] - packed[..., 2])[valid])
    np.testing.assert_array_equal(hits.position[valid], dense[0][valid] + hits.t[valid, None] * dense[1][valid])
    assert np.isnan(hits.position[~valid]).all()
    for field in hits.face, hits.t, hits.position, hits.barycentric:
        assert field.flags.c_contiguous
    lo = np.zeros_like(hits.t)
    hi = np.full_like(hits.t, 2.0)
    flags = np.empty(hits.t.shape, dtype=np.uint8)
    code, _ = _native.call("geo_bvh_occluded", *mesh._mesh(), *dense, lo, hi, flags)
    assert code == _native.OK
    np.testing.assert_array_equal(mesh.occluded(origins, directions, 2), flags)
    np.testing.assert_array_equal(mesh.occluded(origins, directions, hi[0], t_min=lo[:, :1]), flags)


def test_empty_broadcast_and_unaligned_vectors():
    mesh = bg.BVH(*cube())
    direction = np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1)
    direction[:] = [0, 0, -1]
    assert mesh.ray_cast(np.empty((7, 0, 3)), direction).position.shape == (7, 0, 3)
    assert mesh.occluded([0, 0, 2], direction, np.empty((0, 2))).shape == (0, 2)
    assert mesh.ray_cast([[0, 0, 2], [0, 0, 4]], direction).t.tolist() == [1, 3]
    assert mesh.occluded([0, 0, 2], direction, [[1], [3]], t_min=[0, 0.1]).all()


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32, np.uint8])
def test_interpolate_native_matches_gather_for_tensor_and_missing_faces(dtype, rng):
    faces = rng.integers(0, 30, (20, 3), dtype=np.uint32)
    values = rng.integers(0, 200, (30, 2, 4)).astype(dtype)[:, ::-1]
    ids = rng.integers(-1, 20, (2, 4099), dtype=np.int64)[:, ::-1]
    weights = rng.random((*ids.shape, 3))[:, ::-1]
    samples = bg.TriangleSamples(face=ids, barycentric=weights)
    out = samples.interpolate(faces, values, fill_value=-100)
    expected = np.einsum("...i,...ijk->...jk", weights, values[faces[ids]])
    expected[ids < 0] = -100
    np.testing.assert_allclose(out, expected, rtol=1e-14)
    ids[1, 4098] = len(faces)
    with pytest.raises(ValueError, match="outside triangles"):
        samples.interpolate(faces, values)


def test_zero_width_and_array_fills_keep_numpy_semantics():
    mesh = bg.TriMesh2D([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
    result = mesh.locate([[0, 0], [2, 2]])
    assert result.interpolate(mesh.triangles, np.empty((3, 0, 2))).shape == (2, 0, 2)
    np.testing.assert_array_equal(
        result.interpolate(mesh.triangles, mesh.vertices, fill_value=[10, 11]), [[0, 0], [10, 11]]
    )


def test_native_batches_across_python_threads(rng):
    # Compare multiple full worker chunks and an odd tail with smaller independent calls.
    mesh = bg.BVH(*cube())
    llh = rng.uniform([-180, -85, -200], [180, 85, 1000], size=(8193, 3))
    anchor = llh[0]
    origins = rng.uniform([-2, -2, 1], [2, 2, 4], size=llh.shape)
    direction = [0, 0, -1]

    def compute(rows):
        xyz = bg.geodetic_to_ecef(llh[rows])
        xy = bg.lonlat_to_mercator(llh[rows, :2])
        hits = mesh.ray_cast(origins[rows], direction)
        return (
            xyz,
            xy,
            bg.ecef_to_enu(xyz, anchor),
            bg.mercator_to_lonlat(xy),
            hits.t,
            hits.face,
            hits.position,
            hits.interpolate(mesh.faces, mesh.vertices),
            mesh.occluded(origins[rows], direction, 2),
        )

    chunks = [compute(slice(i, i + 193)) for i in range(0, len(llh), 193)]
    expected = tuple(np.concatenate(parts) for parts in zip(*chunks))
    start = Barrier(4)

    def check_results():
        start.wait()
        for _ in range(4):
            for got, want in zip(compute(slice(None)), expected):
                np.testing.assert_array_equal(got, want)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(check_results) for _ in range(4)]
        for future in futures:
            future.result()


def test_shared_spatial_calls_across_python_threads(rng):
    xyz = rng.normal(size=(8195, 3))
    xy = xyz[:, :2].copy()
    xyz.setflags(write=False)
    xy.setflags(write=False)
    origin = np.array([3., 1., 2.])
    calls = [
        (bg.transform_points2d, rng.normal(size=(2, 3)), xy),
        (bg.transform_vectors3d, rng.normal(size=(3, 4)), xyz),
        (bg.ray_plane, origin, xyz, [0, 0, 0], [1, -2, 4]),
        (bg.line_of_sight, origin, xyz, [1.2, 1, .9]),
    ]
    expected = [fn(first[None], *rest).tobytes() for fn, first, *rest in calls]
    start = Barrier(len(calls))

    def check_results(offset):
        start.wait()
        for i in range(2 * len(calls)):
            k = (offset + i) % len(calls)
            fn, *args = calls[k]
            assert fn(*args).tobytes() == expected[k]

    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        list(pool.map(check_results, range(len(calls))))
