import numpy as np
import pytest
import blood_geometry as bg

o = [0,0,0]
x = [1,0,0]
y = [0,1,0]


def test_intersections():
    np.testing.assert_allclose(bg.ray_sphere([[-3,0,0],o], x, o, 1), [[2,4],[0,1]])
    np.testing.assert_allclose(bg.ray_ellipsoid([-4,0,0],[2,0,0],o,[2,1,1]), [1,3])
    np.testing.assert_allclose(bg.ray_box([-4,0,0],[2,0,0],[-2,-1,-1],[2,1,1]), [1,3])
    np.testing.assert_allclose(bg.ray_capsule([-4,.5,0],x,o,y,1), [3,5])
    assert np.isnan(bg.ray_plane(o,x,y,y))
    assert np.isnan(bg.ray_sphere(x,x,o,.5)).all()
    assert bg.ray_plane(o,x,x,x) == 1
    with pytest.raises(ValueError):
        bg.ray_sphere(o,x,o,-1)


def test_distances_and_overlaps():
    assert bg.box_distance3d(o,[-1,-1,-1],[1,1,1]) == -1
    assert bg.segment_distance3d(y,x,x) == pytest.approx(np.sqrt(2))
    np.testing.assert_array_equal(bg.closest_segment3d(y,o,x), o)
    np.testing.assert_allclose(bg.segment_intersection([[0,0],[3,0]],[[2,0],[1,0]]), [[1,0],[2,0]])


@pytest.mark.parametrize("plane", [o, y])
def test_shared_plane_matches_broadcast(plane):
    origin = np.zeros(3)
    dirs = np.random.default_rng(42).normal(size=(2, 4097, 3)).astype(">f8")[:, ::-1]
    dirs[0, :4] = [x, y, [0, -1, 0], [1, 1e-300, 0]]
    dirs.setflags(write=False)
    actual = bg.ray_plane(origin, dirs, plane, y)
    packed = bg.ray_plane(origin[None, None], dirs, plane, y)
    assert actual.dtype == np.float64 and actual.shape == dirs.shape[:-1]
    np.testing.assert_array_equal(actual.view(np.uint64), packed.view(np.uint64))
    assert bg.ray_plane(origin, x, plane, y).shape == ()
    assert bg.ray_plane(origin, np.empty((2, 0, 3)), plane, o).shape == (2, 0)


def test_shared_plane_preserves_first_error():
    dirs = np.zeros((8195, 3))
    dirs[8194, 1] = np.inf
    with pytest.raises(ValueError, match=f"flat index {8194*12+4}$"):
        bg.ray_plane(o, dirs, y, o)
    with pytest.raises(ValueError, match="flat index 7$"):
        bg.ray_plane(o, dirs, [0, np.nan, 0], y)
    dirs[8194, 1] = 1
    with pytest.raises(ValueError, match="at row 0$"):
        bg.ray_plane(o, dirs, y, o)
