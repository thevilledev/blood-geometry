import pickle

import numpy as np
import pytest

import blood_geometry as bg


@pytest.mark.parametrize("dim", [1, 2, 3, 8])
def test_matches_brute_force_with_ties_and_duplicates(dim, rng):
    points = rng.integers(-4, 5, size=(137, dim))
    points = np.vstack((points, points[:20]))
    queries = rng.integers(-5, 6, size=(521, dim))[::-1]
    tree = bg.KDTree(np.asfortranarray(points))
    d2 = ((queries[:, None, :] - points) ** 2).sum(axis=2)
    order = np.argsort(d2, axis=1, kind="stable")
    expected = np.sqrt(np.take_along_axis(d2, order, axis=1))
    for k in (0, 1, 10, 2**64 - 1):
        ids, distances = tree.nearest(queries, k)
        assert ids.dtype == np.uint64 and distances.dtype == np.float64
        np.testing.assert_array_equal(ids, order[:, :k])
        np.testing.assert_array_equal(distances, expected[:, :k])
    for radius in (0, 2.5, 5):
        offsets, ids, distances = tree.within(queries, radius)
        counts = tree.count(queries, radius)
        assert offsets.dtype == counts.dtype == ids.dtype == np.uint64
        assert offsets[0] == 0
        np.testing.assert_array_equal(np.diff(offsets), counts)
        mask = expected <= radius
        np.testing.assert_array_equal(counts, mask.sum(axis=1))
        np.testing.assert_array_equal(ids, order[mask])
        np.testing.assert_array_equal(distances, expected[mask])


def test_scipy_queries(rng):
    spatial = pytest.importorskip("scipy.spatial")
    points = rng.normal(size=(1_000, 3))
    queries = rng.normal(size=(300, 3))
    tree, reference = bg.KDTree(points), spatial.cKDTree(points)
    ids, distances = tree.nearest(queries, 7)
    expected_d, expected_ids = reference.query(queries, k=7)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(distances, expected_d)
    offsets, ids, distances = tree.within(queries, 0.6)
    for i, neighbors in enumerate(reference.query_ball_point(queries, r=0.6)):
        span = slice(offsets[i], offsets[i + 1])
        np.testing.assert_array_equal(np.sort(ids[span]), sorted(neighbors))
        np.testing.assert_allclose(distances[span], np.linalg.norm(points[ids[span]] - queries[i], axis=1))


def test_empty_index_and_empty_queries():
    empty = np.empty((0, 3))
    for points, queries in ((empty, np.ones((5, 3))), (np.ones((7, 3)), empty)):
        tree = bg.KDTree.from_arrays(**bg.KDTree(points).to_arrays())
        ids, d = tree.nearest(queries)
        assert ids.shape == d.shape == (len(queries), min(len(points), 1))
        offsets, ids, d = tree.within(queries, 0)
        np.testing.assert_array_equal(offsets, np.zeros(len(queries) + 1))
        assert not len(ids) and not len(d)
        assert len(tree.dbscan(0, 1)) == len(points)


def test_dbscan_duplicates_border_assignment_and_noise():
    points = [[0], [1], [-1], [-2], [-2], [-2], [2], [2], [2], [10]]
    tree = bg.KDTree(points)
    labels = tree.dbscan(1, min_points=4)
    assert labels.dtype == np.int64
    assert labels.tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0, -1]
    assert tree.dbscan(0, 3).tolist() == [-1, -1, -1, 0, 0, 0, 1, 1, 1, -1]
    assert tree.dbscan(20, len(points) + 1).tolist() == [-1] * len(points)


def test_array_roundtrip_and_pickle(tmp_path, rng):
    points = rng.random((300, 3))
    tree = bg.KDTree(points)
    queries = points[:7].copy()
    points.fill(0)
    arrays = tree.to_arrays()
    assert len(tree) == 300
    assert arrays["links"].dtype == np.uint64
    assert arrays["points"].shape == points.shape
    assert all(not a.flags.writeable for a in arrays.values())
    reused = bg.KDTree.from_arrays(**arrays)
    for key in arrays:
        assert np.shares_memory(reused.to_arrays()[key], arrays[key])
    mutable = {k: a.copy() for k, a in arrays.items()}
    copy = bg.KDTree.from_arrays(**mutable)
    for a in mutable.values():
        a.fill(0)
    np.savez(tmp_path / "cloud.npz", **arrays)
    with np.load(tmp_path / "cloud.npz") as saved:
        loaded = bg.KDTree.from_arrays(**saved)
    for index in (tree, copy, reused, loaded, pickle.loads(pickle.dumps(tree))):
        ids, distances = index.nearest(queries)
        np.testing.assert_array_equal(ids[:, 0], np.arange(len(queries)))
        np.testing.assert_array_equal(distances[:, 0], np.zeros(len(queries)))


def test_reject_damaged_storage():
    arrays = bg.KDTree(np.arange(33)[:, None]).to_arrays()
    for key, index, value in [
        ("points", 0, np.inf), ("points", 0, 1000), ("links", 1, arrays["links"][0]),
        ("links", 33 + 16, 5), ("links", 0, 100),
    ]:
        bad = {k: a.copy() for k, a in arrays.items()}
        bad[key][index] = value
        with pytest.raises(ValueError):
            bg.KDTree.from_arrays(**bad)
    for links in (arrays["links"][:-1], [-1], [1.5], [[1]]):
        with pytest.raises(ValueError):
            bg.KDTree.from_arrays(arrays["points"], links)


def test_shape_and_range_checks():
    tree = bg.KDTree([[bg.MAX_COORD, -bg.MIN_COORD]])
    for points in ([], [0, 1], np.empty((2, 0)), np.ones((1, 1, 2))):
        with pytest.raises(ValueError):
            bg.KDTree(points)
    for queries in ([], [0, 1], [[0]], np.ones((3, 3))):
        with pytest.raises(ValueError):
            tree.nearest(queries)
    for bad in (np.nan, np.inf, -np.inf, 1e61, -1e-61):
        with pytest.raises(ValueError, match=r"points\[0, 1\]"):
            bg.KDTree([[0, bad]])
        with pytest.raises(ValueError, match=r"queries\[0, 1\]"):
            tree.within([[0, bad]], 1)


def test_integer_and_radius_checks():
    tree = bg.KDTree([[1]])
    for bad in (np.nan, np.inf, -1, [1.0], "1.0", True):
        with pytest.raises(ValueError, match="radius"):
            tree.within([[0]], bad)
        with pytest.raises(ValueError, match="radius"):
            tree.dbscan(bad)
    for bad in (-1, 2**64, 1.5, True):
        with pytest.raises(ValueError, match="k"):
            tree.nearest([[0]], bad)
        with pytest.raises(ValueError, match="min_points"):
            tree.dbscan(1, bad)
    with pytest.raises(ValueError, match="min_points"):
        tree.dbscan(1, 0)
