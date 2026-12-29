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
