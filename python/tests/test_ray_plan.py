from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import blood_geometry as bg
from helpers import cube, torus


def assert_same(actual, expected):
    for name in ("face", "t", "position", "barycentric"):
        a, b = getattr(actual, name), getattr(expected, name)
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.tobytes() == b.tobytes(), name


def test_recompute_crossings_and_fallback():
    vertices, faces = cube()
    tree = bg.BVH(vertices, faces)
    o = np.array([0., 0., 2.])
    d = np.array([[0., -0., -1.], [1., 0., -1.], [0., 0., 0.]])
    plan = tree.prepare_rays(o, d, origin_margin=.1, direction_margin=.01)
    assert isinstance(plan, bg.RayPlan)
    assert plan.nbytes == 3 * 31 * 8
    assert not plan._data.flags.writeable
    for x in (-.1, -1e-14, 0., 1e-14, .1, 1., 3.):
        o[0] = x
        d[1, 0] = 1. + x / 100
        assert_same(plan.ray_cast(o, d), tree.ray_cast(o, d))
    o[0] = 0.
    moved = tree.refit(vertices * 1.1)
    assert plan.ray_cast(o, d).t[0] != moved.ray_cast(o, d).t[0]
    assert_same(plan.ray_cast(o, d), tree.ray_cast(o, d))


@pytest.mark.parametrize("scale", [1.e-50, 1., 1.e50])
def test_multidimensional_motion_and_reuse(rng, scale):
    v, f = torus(32, 16)
    tree = bg.BVH(v * scale, f)
    origins = rng.normal(size=(129, 1, 3)) * scale
    dirs = rng.normal(size=(1, 33, 3))
    plan = tree.prepare_rays(origins, dirs, origin_margin=.001 * scale, direction_margin=.001)
    frames = [(origins + delta * scale, dirs - delta) for delta in (0., -.0002, .0007, .1)]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda frame: plan.ray_cast(*frame), frames))
    for hit, (o, d) in zip(results, frames):
        assert_same(hit, tree.ray_cast(o, d))


def test_fixed_rays_empty_and_broadcast():
    tree = bg.BVH(*cube())
    d = [0., 0., -1.]
    for o in (np.empty((0, 3)), [0., 0., 2.], [[1., 0., 2.], [0., 1., 2.]]):
        plan = tree.prepare_rays(o, d)
        assert_same(plan.ray_cast(o, d), tree.ray_cast(o, d))
        assert_same(plan.ray_cast(o, -np.array(d)), tree.ray_cast(o, -np.array(d)))


def test_validate_plan_inputs():
    tree = bg.BVH(*cube())
    o, d = [0., 0., 2.], [0., 0., -1.]
    for bad in (np.inf, np.nan, -.1):
        for margin in ("origin_margin", "direction_margin"):
            with pytest.raises(ValueError, match="margin"):
                tree.prepare_rays(o, d, **{margin: bad})
    plan = tree.prepare_rays(o, d)
    with pytest.raises(ValueError, match="broadcast shape"):
        plan.ray_cast([o], d)
    for call in (tree.prepare_rays, plan.ray_cast):
        with pytest.raises(ValueError, match="directions"):
            call(o, [0., np.nan, -1.])
        with pytest.raises(ValueError, match="origins"):
            call([np.inf, 0., 0.], d)
