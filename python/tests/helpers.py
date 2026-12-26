"""Exact oracles and invariant checks shared by the tests."""

from fractions import Fraction

import numpy as np


def exact_orient(a, b, c) -> int:
    ax, ay, bx, by, cx, cy = (Fraction(float(v)) for v in (*a, *b, *c))
    det = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)
    return (det > 0) - (det < 0)


def exact_incircle(a, b, c, d) -> int:
    ax, ay, bx, by, cx, cy, dx, dy = (Fraction(float(v)) for v in (*a, *b, *c, *d))
    adx, ady, bdx, bdy, cdx, cdy = ax - dx, ay - dy, bx - dx, by - dy, cx - dx, cy - dy
    det = (
        (adx * adx + ady * ady) * (bdx * cdy - cdx * bdy)
        + (bdx * bdx + bdy * bdy) * (cdx * ady - adx * cdy)
        + (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady)
    )
    return (det > 0) - (det < 0)


def edge_set(triangles) -> set:
    edges = set()
    for a, b, c in np.asarray(triangles).tolist():
        edges |= {frozenset((a, b)), frozenset((b, c)), frozenset((c, a))}
    return edges


def triangle_set(triangles) -> set:
    return {frozenset(t) for t in np.asarray(triangles).tolist()}


def check_triangulation(points, triangles, constrained=frozenset()) -> None:
    """Asserts the triangles are counter-clockwise, fit together, and are Delaunay away from
    the `constrained` edges. Exact, and slow: for small inputs."""
    points = np.asarray(points, dtype=float)
    tris = np.asarray(triangles).tolist()
    owner = {}
    for t in tris:
        a, b, c = t
        assert exact_orient(points[a], points[b], points[c]) == 1, f"triangle {t} is not counter-clockwise"
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            assert (u, v) not in owner, f"edge {(u, v)} is used twice in the same direction"
            owner[(u, v)] = w
    for (u, v), w in owner.items():
        if (v, u) not in owner or frozenset((u, v)) in constrained:
            continue
        x = owner[(v, u)]
        assert exact_incircle(points[u], points[v], points[w], points[x]) <= 0, (
            f"edge {(u, v)} is not Delaunay"
        )


def area2(points, triangles):
    """Twice the total area, exactly, as a Fraction."""
    total = Fraction(0)
    for a, b, c in np.asarray(triangles).tolist():
        ax, ay, bx, by, cx, cy = (Fraction(float(v)) for v in (*points[a], *points[b], *points[c]))
        total += (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return total


def cube():
    v = np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=float,
    )
    f = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7]]
    )
    return v, f


def torus(nu=32, nv=16, major=2.0, minor=0.7):
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    w = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    uu, ww = np.meshgrid(u, w, indexing="ij")
    v = np.stack([(major + minor * np.cos(ww)) * np.cos(uu), (major + minor * np.cos(ww)) * np.sin(uu), minor * np.sin(ww)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = i * nv + j
    b = ((i + 1) % nu) * nv + j
    c = ((i + 1) % nu) * nv + (j + 1) % nv
    d = i * nv + (j + 1) % nv
    f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return v, f


def _segment_distance(p, a, b):
    ab = b - a
    length2 = (ab * ab).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(length2 > 0, ((p - a) * ab).sum(-1) / length2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def brute_closest_distance(vertices, faces, queries):
    """Distance from each query to the mesh by testing every triangle: the distance to the
    triangle's plane where the query projects inside it, otherwise to the nearest edge."""
    a, b, c = (vertices[faces[:, k]][None] for k in range(3))
    p = queries[:, None, :]
    best = np.minimum(np.minimum(_segment_distance(p, a, b), _segment_distance(p, b, c)), _segment_distance(p, c, a))
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        unit = normal / length[..., None]
        height = ((p - a) * unit).sum(-1)
        foot = p - height[..., None] * unit
        inside = (
            ((np.cross(b - a, foot - a) * unit).sum(-1) >= 0)
            & ((np.cross(c - b, foot - b) * unit).sum(-1) >= 0)
            & ((np.cross(a - c, foot - c) * unit).sum(-1) >= 0)
            & (length > 0)
        )
    return np.where(inside, np.abs(height), best).min(1)


def brute_ray_t(vertices, faces, origins, directions):
    """First hit distance of each ray by Moller-Trumbore on every triangle; inf on a miss."""
    a, b, c = (vertices[faces[:, k]][None] for k in range(3))
    o, d = origins[:, None, :], directions[:, None, :]
    e1, e2 = b - a, c - a
    h = np.cross(d, e2)
    det = (e1 * h).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / det
        s = o - a
        u = (s * h).sum(-1) * inv
        q = np.cross(s, e1)
        v = (d * q).sum(-1) * inv
        t = (e2 * q).sum(-1) * inv
    ok = (np.abs(det) > 1e-14) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
    return np.where(ok, t, np.inf).min(1)
