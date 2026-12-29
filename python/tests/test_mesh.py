import pickle

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import blood_geometry as bg
from helpers import brute_closest_distance, brute_ray_t, cube, torus


@pytest.fixture(scope="module")
def donut():
    v, f = torus(48, 24)
    return v, f, bg.BVH(v, f)


def torus_sdf(p, major=2.0, minor=0.7):
    return np.hypot(np.hypot(p[:, 0], p[:, 1]) - major, p[:, 2]) - minor


def test_properties_and_repr():
    v, f = cube()
    bvh = bg.BVH(v, f)
    assert bvh.vertices.shape == (8, 3) and bvh.vertices.dtype == np.float64
    assert bvh.faces.shape == (12, 3) and bvh.faces.dtype == np.uint32
    assert not bvh.vertices.flags.writeable and not bvh.faces.flags.writeable
    assert bvh.bounds.tolist() == [[-1, -1, -1], [1, 1, 1]]
    assert bvh.node_count >= 1
    assert repr(bvh) == f"BVH(vertices=8, faces=12, nodes={bvh.node_count})"
    assert bvh.is_closed


def test_the_mesh_is_copied():
    v, f = cube()
    bvh = bg.BVH(v, f)
    v[:] = 100.0
    assert bvh.closest_point([0, 0, 5]).distance == pytest.approx(4.0)


def test_ray_cast_on_a_cube():
    v, f = cube()
    bvh = bg.BVH(v, f)
    hits = bvh.ray_cast([[0.25, 0.5, 5.0], [5, 5, 5], [0, 0, 0]], [[0, 0, -1], [0, 0, -1], [2, 0, 0]])
    assert hits.t.tolist() == [4.0, np.inf, 0.5]
    assert hits.hit.tolist() == [True, False, True]
    assert hits.face[1] == -1 and hits.face.dtype == np.int64
    assert np.allclose(hits.position[0], [0.25, 0.5, 1.0])
    assert np.isnan(hits.position[1]).all()
    assert np.allclose(hits.barycentric[hits.hit].sum(1), 1.0)
    tri = v[f[hits.face[0]]]
    assert np.allclose(hits.barycentric[0] @ tri, hits.position[0])


def test_single_ray_gives_scalars():
    v, f = cube()
    hits = bg.BVH(v, f).ray_cast([0, 0, 3], [0, 0, -1])
    assert hits.t.shape == () and float(hits.t) == 2.0
    assert hits.position.shape == (3,) and hits.barycentric.shape == (3,)
    assert bool(hits.hit)


def test_rays_broadcast():
    v, f = cube()
    bvh = bg.BVH(v, f)
    origins = np.zeros((4, 5, 3))
    origins[..., 2] = 7.0
    hits = bvh.ray_cast(origins, [0, 0, -1])
    assert hits.t.shape == (4, 5) and (hits.t == 6.0).all()
    assert hits.position.shape == (4, 5, 3)


def test_rays_through_shared_edges_and_vertices_never_leak():
    v, f = cube()
    bvh = bg.BVH(v, f)
    # Straight at the face diagonals, the edges and the corners of the top face.
    s = np.linspace(-1, 1, 41)
    targets = np.concatenate([
        np.stack([s, s, np.ones_like(s)], 1),
        np.stack([s, np.ones_like(s), np.ones_like(s)], 1),
        np.stack([np.ones_like(s), s, np.ones_like(s)], 1),
    ])
    origins = targets + [0, 0, 3.0]
    hits = bvh.ray_cast(origins, [0, 0, -1])
    assert hits.hit.all()
    assert np.allclose(hits.t, 3.0, rtol=1e-15, atol=0)


def test_rays_aimed_exactly_at_every_vertex_hit(donut):
    v, f, bvh = donut
    for axis in range(3):
        origins = v.copy()
        origins[:, axis] = 5.0  # the other two coordinates equal the vertex's: an exact aim
        direction = np.zeros(3)
        direction[axis] = -1.0
        hits = bvh.ray_cast(origins, direction)
        assert hits.hit.all(), f"{(~hits.hit).sum()} rays along axis {axis} slipped through"
        # Nothing is hit behind the vertex that was aimed at.
        assert (hits.t <= 5.0 - v[:, axis] + 1e-12).all()


def test_ray_cast_matches_brute_force(donut, rng):
    v, f, bvh = donut
    origins = rng.normal(size=(3000, 3)) * 3
    # Aimed roughly at the mesh, so that most rays hit and some miss.
    directions = v[rng.integers(0, len(v), 3000)] - origins + rng.normal(size=(3000, 3)) * 0.5
    hits = bvh.ray_cast(origins, directions)
    want = brute_ray_t(v, f, origins, directions)
    assert np.array_equal(np.isfinite(hits.t), np.isfinite(want))
    ok = hits.hit
    assert 1500 < ok.sum() < 2950
    assert np.allclose(hits.t[ok], want[ok], rtol=1e-9, atol=1e-9)
    # Each reported hit is on its triangle.
    tri = v[f[hits.face[ok]]]
    rebuilt = np.einsum("ni,nij->nj", hits.barycentric[ok], tri)
    assert np.allclose(rebuilt, hits.position[ok], atol=1e-9)
    assert (hits.barycentric[ok] >= 0).all()


def test_ray_cast_matches_trimesh(donut, rng):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    v, f, bvh = donut
    mesh = trimesh.Trimesh(v, f, process=False)
    origins = rng.normal(size=(500, 3)) * 3
    directions = v[rng.integers(0, len(v), 500)] - origins + rng.normal(size=(500, 3)) * 0.5
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    hits = bvh.ray_cast(origins, directions)
    locations, ray_index, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=True)
    nearest = np.full(len(origins), np.inf)
    np.minimum.at(nearest, ray_index, np.linalg.norm(locations - origins[ray_index], axis=1))
    both = np.isfinite(nearest) & hits.hit
    assert both.sum() > 100
    assert np.allclose(hits.t[both], nearest[both], atol=1e-7)
    # trimesh's default ray engine is not watertight, so it may miss hits; we must not.
    assert not (np.isfinite(nearest) & ~hits.hit).any()


def test_zero_direction_misses():
    v, f = cube()
    hits = bg.BVH(v, f).ray_cast([0, 0, 0], [0, 0, 0])
    assert not hits.hit and hits.t == np.inf


def test_closest_point_on_a_cube():
    v, f = cube()
    bvh = bg.BVH(v, f)
    got = bvh.closest_point([[0.2, 0.3, 4.0], [3, 3, 3], [0, 0, 0.75], [2, 0, 2]])
    assert np.allclose(got.point, [[0.2, 0.3, 1], [1, 1, 1], [0, 0, 1], [1, 0, 1]])
    assert np.allclose(got.distance, [3, np.sqrt(12), 0.25, np.sqrt(2)])
    assert got.face.dtype == np.int64 and (got.face >= 0).all()
    single = bvh.closest_point([0, 0, 9])
    assert single.distance.shape == () and single.point.shape == (3,)


def test_closest_point_matches_brute_force(donut, rng):
    v, f, bvh = donut
    queries = rng.normal(size=(2000, 3)) * 2.5
    got = bvh.closest_point(queries)
    want = brute_closest_distance(v, f, queries)
    assert np.allclose(got.distance, want, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.linalg.norm(got.point - queries, axis=1), got.distance)


def test_closest_point_matches_trimesh(donut, rng):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    v, f, bvh = donut
    queries = rng.normal(size=(500, 3)) * 2.5
    _, distance, _ = trimesh.Trimesh(v, f, process=False).nearest.on_surface(queries)
    assert np.allclose(bvh.closest_point(queries).distance, distance, atol=1e-9)


def test_signed_distance_on_a_cube():
    v, f = cube()
    bvh = bg.BVH(v, f)
    queries = np.array([[0, 0, 0], [0.5, 0, 0], [3, 0, 0], [2, 2, 2], [1, 1, 1], [0, 0, 1], [0.9, 0.9, 0.9], [1.5, 1.5, 0]])
    want = [-1, -0.5, 2, np.sqrt(3), 0, 0, -0.1, np.sqrt(0.5)]
    assert np.allclose(bvh.signed_distance(queries), want)
    # Winding the other way round gives the same answer.
    assert np.allclose(bg.BVH(v, f[:, ::-1]).signed_distance(queries), want)
    assert bvh.signed_distance([0, 0, 0]).shape == ()
    assert bvh.signed_distance(np.zeros((2, 3, 3))).shape == (2, 3)


def test_signed_distance_matches_the_analytic_torus(rng):
    v, f = torus(192, 96)
    bvh = bg.BVH(v, f)
    queries = rng.uniform(-3, 3, size=(20_000, 3)) * [1, 1, 0.4]
    got = bvh.signed_distance(queries)
    want = torus_sdf(queries)
    # The mesh is inscribed in the torus, so it differs by the faceting error.
    assert np.abs(got - want).max() < 2e-3
    clear = np.abs(want) > 2e-3
    assert np.array_equal(np.sign(got[clear]), np.sign(want[clear]))
    assert (got < 0).sum() > 1000


def test_signed_distance_sign_near_edges_and_vertices():
    v, f = cube()
    bvh = bg.BVH(v, f)
    corners = v
    out = bvh.signed_distance(corners * 1.001)
    assert (out > 0).all()
    assert (bvh.signed_distance(corners * 0.999) < 0).all()
    mids = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [-1, 1, 0], [1, -1, 0]], float)
    assert (bvh.signed_distance(mids * 1.001) > 0).all()
    assert (bvh.signed_distance(mids * 0.999) < 0).all()


def test_signed_distance_matches_trimesh_sign(donut, rng):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    v, f, bvh = donut
    queries = rng.uniform(-3, 3, size=(2000, 3)) * [1, 1, 0.4]
    inside = trimesh.Trimesh(v, f, process=False).contains(queries)
    got = bvh.signed_distance(queries)
    clear = np.abs(got) > 1e-6
    assert np.array_equal(got[clear] < 0, inside[clear])


def test_open_mesh_has_no_signed_distance():
    v, f = cube()
    bvh = bg.BVH(v, f[:-1])
    assert not bvh.is_closed
    with pytest.raises(bg.GeometryError, match="closed mesh"):
        bvh.signed_distance([0, 0, 0])
    assert bvh.closest_point([0, 0, 0]).distance == pytest.approx(1.0)
    flipped = f.copy()
    flipped[0] = flipped[0, ::-1]
    assert not bg.BVH(v, flipped).is_closed


def test_merge_vertices_closes_a_triangle_soup():
    v, f = cube()
    soup = v[f].reshape(-1, 3)
    faces = np.arange(36).reshape(-1, 3)
    assert not bg.BVH(soup, faces).is_closed
    mv, mf = bg.merge_vertices(soup, faces)
    assert mv.shape == (8, 3) and mf.dtype == np.uint32
    assert np.array_equal(mv[mf], soup[faces])
    bvh = bg.BVH(mv, mf)
    assert bvh.is_closed
    assert bvh.signed_distance([0, 0, 0]) == pytest.approx(-1.0)


def test_pickle_and_arrays_round_trip(donut, rng):
    v, f, bvh = donut
    queries = rng.normal(size=(200, 3)) * 2
    want = bvh.signed_distance(queries)
    clone = pickle.loads(pickle.dumps(bvh))
    assert np.array_equal(clone.signed_distance(queries), want)
    arrays = bvh.to_arrays()
    assert set(arrays) == {"vertices", "faces", "boxes", "links", "order"}
    again = bg.BVH.from_arrays(**arrays)
    assert np.array_equal(again.signed_distance(queries), want)
    assert again.node_count == bvh.node_count


def test_from_arrays_rejects_damaged_data(donut):
    v, f, bvh = donut
    arrays = bvh.to_arrays()
    for key, change in (
        ("links", lambda a: np.full_like(a, 7)),
        ("order", lambda a: np.zeros_like(a)),
        ("boxes", lambda a: a[:-1]),
        ("boxes", lambda a: np.full_like(a, np.nan)),
        ("order", lambda a: a[:-3]),
        ("links", lambda a: a.astype(float) + 0.5),
    ):
        damaged = dict(arrays)
        damaged[key] = change(arrays[key].copy())
        with pytest.raises(ValueError, match="BVH"):
            bg.BVH.from_arrays(**damaged)
    wrong_mesh = dict(arrays)
    wrong_mesh["faces"] = arrays["faces"][:10]
    with pytest.raises(ValueError, match="BVH"):
        bg.BVH.from_arrays(**wrong_mesh)


def test_empty_mesh():
    bvh = bg.BVH(np.empty((0, 3)), np.empty((0, 3), dtype=np.int64))
    assert not bvh.ray_cast([0, 0, 0], [0, 0, 1]).hit
    with pytest.raises(ValueError, match="no triangles"):
        bvh.closest_point([0, 0, 0])
    with pytest.raises(bg.GeometryError):
        bvh.signed_distance([0, 0, 0])
    assert pickle.loads(pickle.dumps(bvh)).node_count == bvh.node_count


def test_degenerate_triangles_are_tolerated():
    v = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 0]], float)
    f = np.array([[0, 1, 2], [0, 1, 3], [4, 4, 4]])
    bvh = bg.BVH(v, f)
    assert bvh.closest_point([0.25, 0.25, 1]).distance == pytest.approx(1.0)
    assert bvh.closest_point([3, 0, 0]).distance == pytest.approx(1.0)
    hits = bvh.ray_cast([0.25, 0.25, 1], [0, 0, -1])
    assert hits.hit and hits.face == 1


@pytest.mark.parametrize(
    "vertices, faces, message",
    [
        (np.zeros((3, 2)), [[0, 1, 2]], r"vertices must have shape \(n, 3\)"),
        (np.zeros((3, 3)), [[0, 1]], r"faces must have shape \(n, 3\)"),
        (np.zeros((3, 3)), [[0, 1, 3]], "faces refers to point 3, but there are only 3 points"),
        ([[0, 0, 0], [1, 0, 0], [0, np.nan, 0]], [[0, 1, 2]], r"vertices\[2, 1\] is nan"),
        ([[0, 0, 0], [1, 0, 0], [0, 1e300, 0]], [[0, 1, 2]], r"vertices\[2, 1\] is 1e\+300: magnitudes above 1e\+60"),
    ],
)
def test_bad_mesh_raises_value_error(vertices, faces, message):
    with pytest.raises(ValueError, match=message):
        bg.BVH(vertices, faces)


def test_bad_queries_raise_value_error():
    v, f = cube()
    bvh = bg.BVH(v, f)
    with pytest.raises(ValueError, match=r"queries must have shape \(\.\.\., 3\)"):
        bvh.closest_point([0, 0])
    with pytest.raises(ValueError, match=r"queries\[1, 2\] is nan"):
        bvh.signed_distance([[0, 0, 0], [0, 0, np.nan]])
    with pytest.raises(ValueError, match=r"origins\[0, 0\] is inf"):
        bvh.ray_cast([np.inf, 0, 0], [0, 0, 1])
    with pytest.raises(ValueError, match=r"directions\[1, 1\] is nan"):
        bvh.ray_cast(np.zeros((2, 3)), [[0, 0, 1], [0, np.nan, 1]])
    with pytest.raises(ValueError, match="do not broadcast"):
        bvh.ray_cast(np.zeros((2, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError, match=r"queries\[0, 2\] is -1e\+100: magnitudes above"):
        bvh.closest_point([0, 0, -1e100])
    with pytest.raises(ValueError, match=r"directions\[0, 1\] is 1e-200: the largest component"):
        bvh.ray_cast([0, 0, 0], [0, 1e-200, 1e-250])


def test_extreme_but_supported_magnitudes():
    v, f = cube()
    for scale in (1e-40, 1e40):
        bvh = bg.BVH(v * scale, f)
        assert bvh.signed_distance([0, 0, 0]) == pytest.approx(-scale)
        assert bvh.signed_distance([3 * scale, 0, 0]) == pytest.approx(2 * scale)
        hits = bvh.ray_cast([0, 0, 5 * scale], [0, 0, -scale])
        assert hits.t == pytest.approx(4.0)
        assert bvh.ray_cast([0, 0, 5 * scale], [1e-300, 0, -1e-50]).hit


def test_from_arrays_leaves_the_callers_arrays_writeable(donut):
    v, f, bvh = donut
    arrays = {k: a.copy() for k, a in bvh.to_arrays().items()}
    again = bg.BVH.from_arrays(**arrays)
    assert all(a.flags.writeable for a in arrays.values())
    assert np.shares_memory(again.vertices, arrays["vertices"])
    assert not again.vertices.flags.writeable


def test_from_arrays_rejects_a_hierarchy_for_another_mesh(donut):
    v, f, bvh = donut
    arrays = bvh.to_arrays()
    moved = dict(arrays)
    moved["vertices"] = arrays["vertices"] + [10.0, 0, 0]
    with pytest.raises(ValueError, match="not a BVH for this mesh"):
        bg.BVH.from_arrays(**moved)
    shuffled = dict(arrays)
    shuffled["order"] = arrays["order"][::-1].copy()
    with pytest.raises(ValueError, match="not a BVH for this mesh"):
        bg.BVH.from_arrays(**shuffled)


coords = st.floats(min_value=-4, max_value=4, allow_nan=False, width=32)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.tuples(coords, coords, coords), min_size=3, max_size=30),
    st.lists(st.tuples(coords, coords, coords), min_size=1, max_size=10),
    st.randoms(use_true_random=False),
)
def test_random_soups_match_brute_force(points, queries, random):
    v = np.array(points, float)
    f = np.array([[random.randrange(len(v)) for _ in range(3)] for _ in range(random.randrange(1, 40))])
    q = np.array(queries, float)
    bvh = bg.BVH(v, f)
    assert np.allclose(bvh.closest_point(q).distance, brute_closest_distance(v, f, q), rtol=1e-9, atol=1e-9)


def test_scheduled_first_hits_match_unsorted_chunks():
    v, f = torus(96, 64)
    # Duplicate faces exercise the first-hit tie rule after a storage
    # round trip and a refit. Smaller calls bypass the spatial schedule.
    tree = bg.BVH(v, np.concatenate((f, f[:64])))
    tree = bg.BVH.from_arrays(**tree.to_arrays()).refit(v * [1.01, .99, 1.0])
    assert tree.node_count >= 4096
    rng = np.random.default_rng(42)
    origins = rng.normal(size=(10003, 3)) * 3
    targets = tree.vertices[rng.integers(len(v), size=len(origins))]
    directions = targets - origins
    directions[::3] = rng.normal(size=directions[::3].shape)
    directions[::7, 0] = -0.0
    directions[1::17, 1] = 1e-310
    directions[2::23] = 0.0
    origins[3::19] = targets[3::19]
    full = tree.ray_cast(origins, directions)
    chunks = [tree.ray_cast(origins[i:i+997], directions[i:i+997])
              for i in range(0, len(origins), 997)]
    for field in ("face", "t", "position", "barycentric"):
        expected = np.concatenate([getattr(hit, field) for hit in chunks])
        assert getattr(full, field).tobytes() == expected.tobytes()
