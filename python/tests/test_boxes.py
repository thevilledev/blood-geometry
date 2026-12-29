import pickle

import numpy as np
import pytest

import blood_geometry as bg
from blood_geometry import _boxes, _native


ITEMS = np.array([[1, 0, 3, 2], [0, 0, 1, 1], [1, 0, 3, 2], [3, 2, 3, 2]], dtype=float)
QUERIES = np.array([[1, 0, 1, 1], [5, 5, 7, 7], [3, 2, 5, 5], [0, 0, 0, 0]], dtype=float)


def check_matches(index, queries, items):
    counts = index.count(queries)
    offsets, ids = index.query(queries)
    assert counts.dtype == offsets.dtype == ids.dtype == np.uint64
    assert counts.shape == (len(queries),)
    assert offsets.shape == (len(queries) + 1,)
    assert offsets[0] == 0 and offsets[-1] == len(ids)
    np.testing.assert_array_equal(np.diff(offsets), counts)
    for i, (x0, y0, x1, y1) in enumerate(queries):
        hits = ((items[:, 0] <= x1) & (items[:, 1] <= y1)
                & (items[:, 2] >= x0) & (items[:, 3] >= y0))
        np.testing.assert_array_equal(ids[offsets[i]:offsets[i + 1]], np.flatnonzero(hits))


def test_duplicate_boxes_shared_edges_corners_and_points():
    items = ITEMS.copy()
    index = bg.BoxIndex(items)
    items[:] = 99
    assert len(index) == len(ITEMS)
    assert index.count(QUERIES).tolist() == [3, 0, 3, 1]
    offsets, ids = index.query(QUERIES)
    assert offsets.tolist() == [0, 3, 3, 6, 7]
    assert ids.tolist() == [0, 1, 2, 0, 2, 3, 1]


def test_empty_index_and_empty_queries():
    empty = np.empty((0, 4))
    for items in (empty, ITEMS):
        index = bg.BoxIndex(items)
        check_matches(index, empty, items)
        check_matches(bg.BoxIndex.from_arrays(**index.to_arrays()), QUERIES, items)


@pytest.mark.parametrize("n", [1, 16, 17, 256, 257, 2048])
def test_matches_exhaustive_scan_on_strided_inputs(n, rng):
    xy = rng.integers(-20, 20, size=(n + 300, 2))
    high = xy + rng.integers(0, 6, size=xy.shape)
    rows = np.asfortranarray(np.column_stack((xy, high)), dtype=np.float32)
    rows.setflags(write=False)
    items, queries = rows[:n], rows[n:][::-1]
    index = bg.BoxIndex(items)
    check_matches(index, queries, items)
    check_matches(index, np.array([[-50, -50, 50, 50]]), items)


def test_fully_overlapping_rectangles():
    items = np.tile([0, 0, 1, 1], (1000, 1))
    check_matches(bg.BoxIndex(items), items[:30], items)


def test_numpy_storage_and_pickle(tmp_path):
    index = bg.BoxIndex(ITEMS)
    arrays = index.to_arrays()
    assert arrays["size"].shape == () and arrays["size"] == len(index)
    assert arrays["boxes"].dtype == np.float64 and arrays["boxes"].shape[1] == 4
    assert arrays["links"].dtype == np.uint64 and arrays["links"].ndim == 1
    assert all(not a.flags.writeable for a in arrays.values())
    path = tmp_path / "boxes.npz"
    np.savez(path, **arrays)
    with np.load(path) as saved:
        restored = bg.BoxIndex.from_arrays(**saved)
    check_matches(restored, QUERIES, ITEMS)
    check_matches(pickle.loads(pickle.dumps(index)), QUERIES, ITEMS)


def test_mutable_arrays_are_copied_and_read_only_arrays_can_be_shared():
    arrays = bg.BoxIndex(ITEMS).to_arrays()
    reused = bg.BoxIndex.from_arrays(**arrays)
    for key in ("boxes", "links"):
        assert np.shares_memory(reused.to_arrays()[key], arrays[key])
    mutable = {k: v.copy() for k, v in arrays.items()}
    index = bg.BoxIndex.from_arrays(**mutable)
    mutable["boxes"][:] = 123
    mutable["links"][:] = 0
    check_matches(index, QUERIES, ITEMS)


def test_damaged_storage_is_rejected():
    arrays = bg.BoxIndex(ITEMS).to_arrays()
    for key, index, value in [
        ("boxes", (-1, 0), -10),  # incorrect root bounds
        ("boxes", (0, 1), np.nan),
        ("boxes", (0, 3), 1e-70),
        ("links", -1, 0),  # bad child offset
        ("links", 1, arrays["links"][0]),  # duplicate leaf ID
    ]:
        bad = {k: v.copy() for k, v in arrays.items()}
        bad[key][index] = value
        with pytest.raises(ValueError):
            bg.BoxIndex.from_arrays(**bad)
    for replacement in [
        {"size": -1}, {"size": 1.5}, {"size": [4]}, {"size": 3},
        {"boxes": arrays["boxes"].ravel()}, {"links": arrays["links"][1:]},
        {"links": arrays["links"].astype(float)}, {"links": [-1]}, {"links": [[1]]},
    ]:
        with pytest.raises(ValueError):
            bg.BoxIndex.from_arrays(**{**arrays, **replacement})


def test_supported_coordinate_limits():
    row = [[-bg.MAX_COORD, -bg.MIN_COORD, bg.MAX_COORD, bg.MIN_COORD]]
    assert bg.BoxIndex(row).count(row).tolist() == [1]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1e-61, 1e61])
def test_invalid_coordinates_in_inputs_and_queries(value):
    bad = ITEMS.copy()
    bad[2, 1] = value
    with pytest.raises(ValueError, match=r"items\[2, 1\]"):
        bg.BoxIndex(bad)
    index = bg.BoxIndex(np.empty((0, 4)))
    for method in (index.count, index.query):
        with pytest.raises(ValueError, match=r"queries\[2, 1\]"):
            method(bad)


def test_invalid_bounds_and_shapes():
    index = bg.BoxIndex(ITEMS)
    for method in (bg.BoxIndex, index.count, index.query):
        for row in ([2, 0, 1, 1], [0, 2, 1, 1]):
            with pytest.raises(ValueError, match=r"\[1\].*xmin"):
                method([[0, 0, 0, 0], row])
        for value in ([0, 0, 1, 1], np.ones((1, 3)), np.ones((1, 2, 2))):
            with pytest.raises(ValueError, match="shape"):
                method(value)


def test_sizes_and_offsets_do_not_wrap():
    code, info = _native.call("geo_box_size", np.uint64(2**32))
    assert code == _native.OK and int(info[0]) > 4 * 2**32
    for counts in ([2**64 - 1, 1], [np.iinfo(np.intp).max // 8 + 1]):
        with pytest.raises(OverflowError):
            _boxes._offsets(np.array(counts, dtype=np.uint64))
