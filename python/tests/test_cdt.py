import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import blood_geometry as bg
from helpers import area2, check_triangulation, edge_set, exact_orient


def crosses(points, s, t) -> bool:
    """Whether two segments cross at a point that is an end of neither."""
    a, b, c, d = points[s[0]], points[s[1]], points[t[0]], points[t[1]]
    return (
        exact_orient(a, b, c) * exact_orient(a, b, d) < 0
        and exact_orient(c, d, a) * exact_orient(c, d, b) < 0
    )


def between(points, a, b, p) -> bool:
    """Whether point p is strictly inside segment ab."""
    if exact_orient(points[a], points[b], points[p]) != 0:
        return False
    lo, hi = sorted([tuple(points[a]), tuple(points[b])])
    return lo < tuple(points[p]) < hi


def pieces(points, a, b):
    """The edges segment ab must appear as, after it is split at the points it passes through.
    Each position is named by the lowest index of the points there, as duplicates are merged."""
    lowest = {}
    for p in range(len(points)):
        lowest.setdefault(tuple(points[p]), p)
    on = [p for p in range(len(points)) if between(points, a, b, p)]
    chain = sorted({tuple(points[p]) for p in [a, b] + on})
    return {frozenset((lowest[u], lowest[v])) for u, v in zip(chain, chain[1:])}


def segments_cross(points, segments) -> bool:
    """Whether any two segments cross away from an input point. Segments that cross exactly at
    an input point are both split there, so they only meet; that is allowed."""
    split = [
        [tuple(piece) for piece in pieces(points, a, b)] if tuple(points[a]) != tuple(points[b]) else []
        for a, b in segments
    ]
    return any(crosses(points, u, v) for i, s in enumerate(split) for t in split[:i] for u in s for v in t)


def test_segments_that_cross_at_an_input_point_are_split_there():
    # Found by the random test below. The diagonal and the vertical cross at (-3, 3), which is
    # point 4, so each becomes two edges that meet there.
    pts = np.array([[0, 0], [-4, 4], [-3, 0], [-3, 4], [-3, 3]], float)
    segments = [[0, 1], [2, 3]]
    assert crosses(pts, segments[0], segments[1]) and not segments_cross(pts, segments)
    tris = bg.constrained_delaunay(pts, segments)
    assert {frozenset(e) for e in ([0, 4], [4, 1], [2, 4], [4, 3])} <= edge_set(tris)
    # Without the point, the same two segments are refused.
    with pytest.raises(bg.GeometryError, match="crosses an earlier segment"):
        bg.constrained_delaunay(pts[:4], segments)


def test_forces_the_other_diagonal():
    pts = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
    plain = edge_set(bg.delaunay(pts))
    for diagonal in ([0, 2], [1, 3]):
        tris = bg.constrained_delaunay(pts, [diagonal])
        assert tris.dtype == np.uint32 and tris.shape == (2, 3)
        assert frozenset(diagonal) in edge_set(tris)
    assert len(plain) == 5


def test_long_segment_through_many_triangles(rng):
    pts = np.concatenate([[[-2.0, 0.5], [3.0, 0.5]], rng.random((500, 2))])
    plain = bg.delaunay(pts)
    assert frozenset((0, 1)) not in edge_set(plain)
    tris = bg.constrained_delaunay(pts, [[0, 1]])
    assert frozenset((0, 1)) in edge_set(tris)
    assert len(tris) == len(plain)
    check_triangulation(pts, tris, constrained={frozenset((0, 1))})


def test_no_segments_is_plain_delaunay(rng):
    pts = rng.random((200, 2))
    a = bg.constrained_delaunay(pts, np.empty((0, 2), dtype=np.int64))
    assert np.array_equal(a, bg.delaunay(pts))


def test_segment_through_a_point_is_split():
    pts = np.array([[0, 0], [4, 0], [2, 0], [2, 3], [2, -3]], float)
    tris = bg.constrained_delaunay(pts, [[0, 1]])
    edges = edge_set(tris)
    assert frozenset((0, 2)) in edges and frozenset((2, 1)) in edges


def test_crossing_segments_raise_geometry_error():
    pts = np.array([[0, 0], [2, 2], [0, 2], [2, 0]], float)
    with pytest.raises(bg.GeometryError, match=r"segment 1 \(points 2 and 3\) crosses an earlier segment") as err:
        bg.constrained_delaunay(pts, [[0, 1], [2, 3]])
    assert "between points 0 and 1" in str(err.value)
    assert not isinstance(err.value, ValueError)
    # With the crossing point present, the same segments are fine.
    pts = np.concatenate([pts, [[1.0, 1.0]]])
    tris = bg.constrained_delaunay(pts, [[0, 1], [2, 3]])
    assert len(tris) == 4


def test_overlapping_and_repeated_segments_are_fine():
    pts = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [1, 2], [2, -2]], float)
    tris = bg.constrained_delaunay(pts, [[0, 2], [1, 3], [0, 3], [3, 0], [1, 1]])
    edges = edge_set(tris)
    assert {frozenset((0, 1)), frozenset((1, 2)), frozenset((2, 3))} <= edges


def test_duplicate_points_in_segments():
    pts = np.array([[0, 0], [2, 0], [2, 1], [0, 1], [0, 0], [2, 1]], float)
    tris = bg.constrained_delaunay(pts, [[4, 5]])
    assert frozenset((0, 2)) in edge_set(tris)
    with pytest.raises(bg.GeometryError, match="coincide"):
        bg.constrained_delaunay(pts, [[4, 5]], duplicates="raise")


def test_interior_region_square_with_hole():
    outer = [[0, 0], [10, 0], [10, 10], [0, 10]]
    hole = [[4, 4], [6, 4], [6, 6], [4, 6]]
    extra = [[20, 5], [-7, 5]]  # outside: part of the hull, not of the interior
    pts = np.array(outer + hole + extra, float)
    segs = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4]]
    everything = bg.constrained_delaunay(pts, segs)
    inside = bg.constrained_delaunay(pts, segs, region="interior")
    assert area2(pts, inside) == 2 * (100 - 4)
    assert area2(pts, everything) > area2(pts, inside)
    assert len(inside) == 8
    assert set(np.unique(inside).tolist()) == set(range(8))


def test_interior_of_open_chain_is_empty():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    tris = bg.constrained_delaunay(pts, [[0, 1], [1, 2], [2, 3]], region="interior")
    assert tris.shape == (0, 3)


points_and_segments = st.integers(min_value=3, max_value=14).flatmap(
    lambda n: st.tuples(
        st.lists(st.tuples(st.integers(-5, 5), st.integers(-5, 5)), min_size=n, max_size=n),
        st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=8),
    )
)


@settings(max_examples=400, deadline=None)
@given(points_and_segments)
def test_random_segments_are_honoured_or_reported(data):
    points, segments = data
    pts = np.array(points, float)
    if segments_cross(pts, segments):
        with pytest.raises(bg.GeometryError, match="crosses an earlier segment"):
            bg.constrained_delaunay(pts, segments)
        return
    tris = bg.constrained_delaunay(pts, np.array(segments, dtype=np.int64).reshape(-1, 2))
    plain = bg.delaunay(pts)
    assert len(tris) == len(plain)
    if not len(plain):
        return
    required = set()
    for a, b in segments:
        if tuple(pts[a]) != tuple(pts[b]):
            required |= pieces(pts, a, b)
    assert required <= edge_set(tris), "every segment piece is an edge"
    check_triangulation(pts, tris, constrained=required)
    assert area2(pts, tris) == area2(pts, plain)


def test_triangulate_polygon_matches_shapely_area(rng):
    shapely = pytest.importorskip("shapely")
    theta = np.sort(rng.random(60)) * 2 * np.pi
    radius = 1 + 0.6 * rng.random(60)
    exterior = np.stack([radius * np.cos(theta), radius * np.sin(theta)], 1)
    hole = 0.3 * np.stack([np.cos(theta[::6]), np.sin(theta[::6])], 1)[::-1]
    verts, tris = bg.triangulate_polygon(exterior, [hole])
    assert verts.shape == (70, 2) and tris.dtype == np.uint32
    polygon = shapely.Polygon(exterior, [hole])
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    assert (areas > 0).all()
    assert areas.sum() == pytest.approx(polygon.area, rel=1e-12)
    centroids = (a + b + c) / 3
    assert shapely.contains_xy(polygon, centroids[:, 0], centroids[:, 1]).all()
    assert len(tris) == 70 + 2 * 1 - 2  # n + 2 * holes - 2


def test_triangulate_polygon_accepts_closed_rings_in_either_direction():
    square = [[0, 0], [4, 0], [4, 4], [0, 4]]
    for ring in (square, square[::-1], square + [square[0]]):
        verts, tris = bg.triangulate_polygon(ring)
        assert len(verts) == 4 and len(tris) == 2
    concave = [[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]]
    verts, tris = bg.triangulate_polygon(concave)
    assert len(tris) == 3
    assert area2(verts, tris) == 2 * 10


def test_self_intersecting_polygon_raises():
    with pytest.raises(bg.GeometryError, match="crosses"):
        bg.triangulate_polygon([[0, 0], [2, 2], [2, 0], [0, 2]])
    with pytest.raises(ValueError, match="at least 3"):
        bg.triangulate_polygon([[0, 0], [1, 1]])


@pytest.mark.parametrize(
    "segments, message",
    [
        ([[0, 4]], "segments refers to point 4, but there are only 4 points"),
        ([[-1, 2]], "segments refers to point -1"),
        ([[0, 1, 2]], r"segments must have shape \(n, 2\)"),
        ([[0.5, 1.0]], "segments must be an array of integers"),
    ],
)
def test_bad_segments_raise_value_error(segments, message):
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    with pytest.raises(ValueError, match=message):
        bg.constrained_delaunay(pts, segments)


def test_bad_options():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    with pytest.raises(ValueError, match="region must be"):
        bg.constrained_delaunay(pts, [[0, 2]], region="outside")
    with pytest.raises(ValueError, match="duplicates must be"):
        bg.constrained_delaunay(pts, [[0, 2]], duplicates=True)


def test_segment_index_dtypes(rng):
    pts = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
    for dtype in (np.int8, np.uint8, np.int32, np.uint32, np.int64, np.uint64):
        tris = bg.constrained_delaunay(pts, np.array([[1, 3]], dtype=dtype))
        assert frozenset((1, 3)) in edge_set(tris)
