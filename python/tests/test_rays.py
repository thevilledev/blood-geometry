import pickle

import numpy as np
import pytest

import blood_geometry as bg
from helpers import cube, torus


def test_occlusion_matches_bounded_first_hits(rng):
    tree = bg.BVH(*torus(48, 24))
    origins = rng.normal(size=(4097, 3)) * 3
    directions = rng.normal(size=(4097, 3))
    first = tree.ray_cast(origins, directions)
    limits = rng.uniform(0, 5, size=len(origins))
    blocked = tree.occluded(origins, directions, limits)
    assert blocked.dtype == np.bool_
    np.testing.assert_array_equal(blocked, first.t <= limits)
    np.testing.assert_array_equal(tree.occluded(origins, directions), first.hit)
    np.testing.assert_array_equal(tree.occluded(origins, directions, first.t), first.hit)


def test_tmin_can_ignore_the_first_surface_and_find_a_later_hit():
    tree = bg.BVH(*cube())
    origin, direction = [0, 0, 3], [0, 0, -2]
    single = tree.occluded(origin, direction, 1)
    assert single.shape == () and bool(single)
    assert not tree.occluded(origin, direction, np.nextafter(1.0, 0.0))
    assert tree.occluded(origin, direction, 1, t_min=1)
    assert not tree.occluded(origin, direction, 1.99, t_min=1.01)
    assert tree.occluded(origin, direction, 2, t_min=1.01)
    assert not tree.occluded(origin, direction, t_min=2.1)
    assert not tree.occluded(origin, [0, 0, 0])
    assert tree.occluded([0, 0, 1], [0, 0, 1], 0)
    assert not tree.occluded([0, 0, 1], [0, 0, 1], t_min=1e-8)


def test_ray_and_limit_broadcasting():
    tree = bg.BVH(*cube())
    origins = np.array([[[0, 0, 3]], [[0, 0, 5]]])
    limits = [1, 2, 4]
    blocked = tree.occluded(origins, [0, 0, -1], limits)
    assert blocked.tolist() == [[False, True, True], [False, False, True]]
    assert tree.occluded([1, 1, 3], [0, 0, -1], limits).tolist() == [False, True, True]
    empty = tree.occluded(np.empty((0, 3)), [0, 0, -1])
    assert empty.shape == (0,)


@pytest.mark.parametrize("lo,hi", [(-1, 1), (2, 1), (np.inf, np.inf), (np.nan, 1), (1, np.nan)])
def test_bad_intervals(lo, hi):
    tree = bg.BVH(*cube())
    with pytest.raises(ValueError, match="ray 1"):
        tree.occluded([0, 0, 0], [1, 0, 0], [1, hi], t_min=[0, lo])


def test_invalid_ray_inputs():
    tree = bg.BVH(*cube())
    with pytest.raises(ValueError, match="directions"):
        tree.occluded([0, 0, 1], [0, 0, np.nan])
    with pytest.raises(ValueError, match="origins"):
        tree.occluded([0, np.inf, 1], [0, 0, 1])
    with pytest.raises(ValueError, match="directions"):
        tree.occluded([0, 0, 1], [0, 1])
    with pytest.raises(ValueError, match="t_max"):
        tree.occluded([0, 0, 1], [0, 0, 1], "1")
    with pytest.raises(ValueError, match="broadcast"):
        tree.occluded(np.ones((3, 3)), [0, 0, 1], [1, 2])


def test_refit_matches_fresh_build_and_keeps_source_usable(rng):
    vertices, faces = torus(32, 24)
    tree = bg.BVH(vertices, faces)
    queries = rng.normal(size=(700, 3))
    previous = tree.signed_distance(queries)
    moved = vertices * [1.1, 1.4, 0.8] + [1, 0, 0]
    updated = tree.refit(moved)
    fresh = bg.BVH(moved, faces)
    moved.fill(0)
    assert updated.node_count == tree.node_count
    for name in ("faces", "links", "order"):
        assert np.shares_memory(updated.to_arrays()[name], tree.to_arrays()[name])
    for name in ("vertices", "boxes"):
        assert not np.shares_memory(updated.to_arrays()[name], tree.to_arrays()[name])
    np.testing.assert_array_equal(updated.bounds, fresh.bounds)
    np.testing.assert_array_equal(tree.signed_distance(queries), previous)
    directions = rng.normal(size=queries.shape)
    for loaded in (updated, bg.BVH.from_arrays(**updated.to_arrays()), pickle.loads(pickle.dumps(updated))):
        np.testing.assert_allclose(loaded.closest_point(queries).distance, fresh.closest_point(queries).distance)
        np.testing.assert_allclose(loaded.signed_distance(queries), fresh.signed_distance(queries))
        np.testing.assert_allclose(loaded.ray_cast(queries, directions).t, fresh.ray_cast(queries, directions).t)
        np.testing.assert_array_equal(loaded.occluded(queries, directions, 1), fresh.occluded(queries, directions, 1))


def test_refit_recomputes_signed_distance_normals_for_reversed_winding():
    vertices, faces = cube()
    tree = bg.BVH(vertices, faces)
    assert tree.signed_distance([0, 0, 0]) == -1
    reflected = tree.refit(vertices * [-1, 1, 1])
    assert reflected.signed_distance([0, 0, 0]) == -1


def test_refit_empty_and_invalid_vertices():
    empty = bg.BVH(np.empty((0, 3)), []).refit(np.empty((0, 3)))
    assert not empty.occluded([0, 0, 0], [0, 0, 1])
    vertices, faces = cube()
    tree = bg.BVH(vertices, faces)
    with pytest.raises(ValueError, match="shape"):
        tree.refit(vertices[:-1])
    vertices[0, 1] = np.inf
    with pytest.raises(ValueError, match="vertices"):
        tree.refit(vertices)
