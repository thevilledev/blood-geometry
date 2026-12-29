import numpy as np
import pytest
import blood_geometry as bg


def box(x, y, w=1, h=1):
    return np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]], dtype=float)


def area(polys):
    return sum(bg.signed_area(s) + sum(bg.signed_area(h) for h in hs) for s, hs in polys)


def test_empty_overlap_shared_contact_and_holes():
    a = [(box(0,0), [])]
    b = [(box(1,0), [])]
    assert bg.polygon_union([]) == []
    assert bg.polygon_intersection(a, b) == []
    assert bg.polygon_difference(a,a) == []
    assert area(bg.polygon_union(a,b)) == 2
    assert len(bg.polygon_union(a, [(box(1,1), [])])) == 2
    cut = bg.polygon_difference([(box(0,0,4,4),[])], [(box(1,1,2,2),[])])
    assert len(cut[0][1]) == 1 and area(cut) == 12
    island = bg.polygon_union(cut, [(box(1.5,1.5),[])])
    assert len(island) == 2 and area(island) == 13
    assert area(bg.polygon_union(a + [(box(.5,0),[])])) == 1.5
    with pytest.raises(bg.GeometryError):
        bg.polygon_union([(box(0,0),[box(10,10)])])
    with pytest.raises(bg.GeometryError):
        bg.polygon_union([([[0,0],[1,1],[0,1],[1,0]],[])])


def test_index_reuse_and_ownership():
    shell = box(0,0,4,4)
    polys = [(shell,[box(1,1)])] + [(box(0,0,3,3),[])]*4
    idx = bg.PolygonIndex(polys)
    points = [[0,0],[1.5,1.5],[1,2],[5,5]]
    ref = bg.spatial_join(points,polys)
    shell[:] = 99
    for _ in range(2):
        for result, expected in zip(idx.query(points),ref):
            np.testing.assert_array_equal(result,expected)
    assert bg.PolygonIndex([]).query(points)[0].tolist() == [0]*5
    assert idx.query(np.empty((0,2)))[0].tolist() == [0]
    with pytest.raises(ValueError):
        idx.query([[0,np.nan]])


def test_overlay_against_shapely():
    geom = pytest.importorskip("shapely.geometry")
    rng = np.random.default_rng(42)
    for _ in range(12):
        a,b = [geom.MultiPoint(rng.normal(size=(10,2))).convex_hull for _ in range(2)]
        left = [(np.array(a.exterior.coords)[::-1],[])]
        right = [(np.array(b.exterior.coords),[])]
        for op, expected in [(bg.polygon_union,a|b), (bg.polygon_intersection,a&b),
                             (bg.polygon_difference,a-b)]:
            result = op(left,right)
            assert area(result) == pytest.approx(expected.area,abs=1e-12)
            assert geom.MultiPolygon([geom.Polygon(s,h) for s,h in result]).is_valid
