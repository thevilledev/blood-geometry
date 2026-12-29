"""Static meshes in model space. The camera moves, so each BVH is built once."""

import blood_geometry as bg
import numpy as np

RADIUS = 6378137.0


def earth():
    # One shared vertex at each pole and wrap the last longitude onto the first.
    lon, lat = np.meshgrid(np.arange(-180, 180, 2.5), np.arange(-87.5, 90, 2.5))
    rings = np.arange(lon.size).reshape(lon.shape)
    coords = np.vstack(([0, -90], np.c_[lon.ravel(), lat.ravel()], [0, 90]))
    vertices = bg.geodetic_to_ecef(np.c_[coords, np.zeros(len(coords))]) / RADIUS
    rings = np.pad(rings + 1, ((1, 1), (0, 0)), constant_values=(0, len(vertices) - 1))
    a, b = rings[:-1], np.roll(rings[:-1], -1, axis=1)
    c, d = rings[1:], np.roll(rings[1:], -1, axis=1)
    faces = np.vstack((np.stack((a, b, d), -1)[1:], np.stack((a, d, c), -1)[:-1]))
    return bg.BVH(vertices, faces.reshape(-1, 3))


def terrain():
    """A synthetic mountain range sampled at irregularly spaced points."""
    rng = np.random.default_rng(42)
    xy = np.vstack((rng.uniform(-1, 1, (4500, 2)), [[-1, -1], [1, -1], [1, 1], [-1, 1]]))
    x, y = xy.T
    z = np.zeros_like(x)
    for u, v, h in [(-0.45, 0.2, 0.55), (0.1, 0.14, 0.82), (0.49, -0.21, 0.5), (-0.2, -0.5, 0.31)]:
        z += h * np.exp(-10 * ((x - u) ** 2 + (y - v) ** 2))
    for f in (8, 16, 32, 64):
        z += 1.1 / f * np.sin(f * x + 2 * np.cos(f * y)) * np.sin(f * (y + 0.4 * x))
    z = np.maximum(0, z * (1 - np.maximum(abs(x), abs(y)) ** 4))
    vertices = np.c_[x, y, z]
    faces = bg.delaunay(xy)
    return bg.BVH(vertices, faces), bg.vertex_normals(vertices, faces)


def load_mesh(path):
    """Load a NumPy triangle mesh and fit it inside the unit sphere."""
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise TypeError("expected an .npz archive with vertices and faces")
    with data:
        tree = bg.BVH(data["vertices"], data["faces"])
    if not len(tree.faces):
        raise ValueError("the mesh has no faces")
    vertices = tree.vertices - tree.bounds.mean(axis=0)
    radius = np.linalg.norm(vertices, axis=1).max()
    if not radius:
        raise ValueError("the mesh has zero extent")
    tree = tree.refit(vertices / radius)
    normals = bg.vertex_normals(tree.vertices, tree.faces)
    if not normals.any():
        raise ValueError("the mesh has no usable surface normals")
    return tree, normals


WHITE, STEEL, DARK = (239, 248, 255), (129, 158, 194), (41, 54, 80)
RED, GOLD, GLASS = (255, 67, 39), (255, 162, 46), (28, 207, 255)


class Hull:
    """Axial sections and swept panels. X points toward the nose, Z is up."""

    def __init__(self):
        self.vertices, self.faces, self.colors = [], [], []

    def strip(self, first, second, color):
        n = len(self.vertices)
        self.vertices.extend(first)
        self.vertices.extend(second)
        m = len(first)
        for i in range(m):
            a, b = n + i, n + (i + 1) % m
            self.faces.extend(((a, b, b + m), (a, b + m, a + m)))
            self.colors.extend((color, color))

    def tube(self, y, z, profile, aspect=1, sides=16):
        angle = np.arange(sides) * (2 * np.pi / sides)
        previous = None
        for x, radius, color in profile:
            ring = np.c_[np.full(sides, x), y + radius * np.cos(angle), z + aspect * radius * np.sin(angle)]
            if previous is not None:
                self.strip(previous, ring, color)
            previous = ring

    def panel(self, corners, thickness, color, edge=STEEL):
        top = np.asarray(corners)
        bottom = top - thickness
        self.strip(top, bottom, edge)
        for side in (top, bottom):
            n = len(self.vertices)
            self.vertices.extend(side)
            for i in range(1, len(side) - 1):
                self.faces.append((n, n + i, n + i + 1))
                self.colors.append(color)

    def mesh(self):
        # Adjacent sections share rings. The zero-radius rings at a nose
        # or nozzle cap collapse to points, leaving one triangle per sector.
        vertices, faces = bg.merge_vertices(self.vertices, self.faces)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        length = np.linalg.norm(normals, axis=1)
        valid = length > 0
        tree = bg.BVH(vertices, faces[valid])
        return tree, normals[valid] / length[valid, None], np.array(self.colors)[valid]


def rocket():
    hull = Hull()
    hull.tube(
        0,
        0,
        [
            (-1.51, 0, None),
            (-1.51, 0.16, GOLD),
            (-1.34, 0.12, DARK),
            (-1.29, 0.21, STEEL),
            (-1.19, 0.23, DARK),
            (-1.06, 0.23, RED),
            (-0.38, 0.23, WHITE),
            (-0.33, 0.23, STEEL),
            (-0.26, 0.23, DARK),
            (0.33, 0.23, WHITE),
            (0.44, 0.23, RED),
            (0.84, 0.23, WHITE),
            (0.94, 0.22, DARK),
            (1.14, 0.18, WHITE),
            (1.35, 0.105, RED),
            (1.54, 0, RED),
        ],
    )
    for side in (-1, 1):
        hull.tube(
            0,
            side * 0.31,
            [
                (-1.49, 0, None),
                (-1.49, 0.09, GOLD),
                (-1.36, 0.061, DARK),
                (-1.32, 0.112, STEEL),
                (-1.19, 0.112, RED),
                (-0.29, 0.112, WHITE),
                (-0.22, 0.112, DARK),
                (-0.06, 0.08, WHITE),
                (0.12, 0, RED),
            ],
        )
        hull.panel(
            [
                (-1.36, 0.03, side * 0.4),
                (-1.52, 0.03, side * 0.62),
                (-1.22, 0.03, side * 0.6),
                (-0.82, 0.03, side * 0.4),
            ],
            [0, 0.06, 0],
            RED,
        )
        hull.panel(
            [
                (-1.3, side * 0.19, 0.03),
                (-1.46, side * 0.51, 0.03),
                (-1.25, side * 0.5, 0.03),
                (-0.82, side * 0.19, 0.03),
            ],
            [0, 0, 0.06],
            RED,
        )
        hull.tube(
            side * 0.217, 0, [(0.52, 0, None), (0.56, 0.055, DARK), (0.69, 0.055, GLASS), (0.73, 0, DARK)]
        )
    return hull.mesh()


def ship():
    hull = Hull()
    hull.tube(
        0,
        0,
        [
            (-1.14, 0, None),
            (-1.14, 0.27, DARK),
            (-0.93, 0.38, STEEL),
            (-0.76, 0.39, DARK),
            (0.35, 0.29, WHITE),
            (1.14, 0.13, WHITE),
            (1.26, 0.11, GOLD),
            (1.69, 0, WHITE),
        ],
        aspect=0.67,
        sides=10,
    )
    hull.tube(
        0,
        0.14,
        [
            (-0.58, 0, None),
            (-0.29, 0.195, STEEL),
            (-0.18, 0.2, DARK),
            (0.12, 0.195, GLASS),
            (0.52, 0.116, GLASS),
            (0.69, 0, DARK),
        ],
    )

    def wing(sign, a, b, color):
        def section(t):
            return [(x, sign * t, 0.055 - t * 0.06) for x in (-0.87 - 0.19 * t, 1.34 - 1.55 * t)]

        hull.panel(section(a) + section(b)[::-1], [0, 0, 0.078], color)

    for s in (-1, 1):
        wing(s, 0.1, 0.93, WHITE)
        wing(s, 0.93, 1.06, GOLD)
        wing(s, 1.06, 1.26, DARK)
        hull.panel(
            [
                (-1.17, s * 0.55, 0.08),
                (-1.28, s * 0.69, 0.56),
                (-1.04, s * 0.69, 0.56),
                (-0.32, s * 0.55, 0.08),
            ],
            [0, s * 0.065, 0],
            STEEL,
        )
        hull.tube(
            s * 0.51,
            0,
            [
                (-1.38, 0, None),
                (-1.38, 0.147, GLASS),
                (-1.18, 0.13, DARK),
                (-1.13, 0.169, GLASS),
                (-0.92, 0.17, STEEL),
                (-0.8, 0.17, GOLD),
                (-0.14, 0.154, WHITE),
                (0.02, 0.115, DARK),
                (0.38, 0, STEEL),
            ],
            sides=10,
        )
        hull.tube(
            s * 1.22,
            -0.045,
            [(-1.22, 0, None), (-1.16, 0.055, GLASS), (-0.56, 0.055, WHITE), (-0.31, 0, GOLD)],
            sides=8,
        )
    return hull.mesh()


def satellite():
    """A gold instrument bus, twin photovoltaic wings and a parabolic antenna."""
    hull = Hull()

    def box(x, y, z, w, d, h, color):
        corners = [(x + i * w / 2, y + j * d / 2, z + h / 2) for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        hull.panel(corners, [0, 0, h], color, color)

    # Insulation and a pair of optical instruments on the forward face.
    box(0, 0, 0, 0.73, 0.63, 0.85, DARK)
    for i in (-1, 1):
        for j in (-1, 1):
            box(i * 0.18, j * 0.325, 0, 0.34, 0.05, 0.69, GOLD)
        box(0, 0, i * 0.38, 0.79, 0.71, 0.065, WHITE)
        box(i * 0.18, -0.36, 0.12, 0.23, 0.04, 0.23, DARK)
        box(i * 0.18, -0.39, 0.12, 0.14, 0.03, 0.14, GLASS)
        box(i * 0.39, 0, 0, 0.06, 0.42, 0.65, GOLD)

    hull.tube(0, 0, [(-0.72, 0.071, None), (0.72, 0.071, WHITE)], sides=8)

    def panel(sign, a, b, low, high, depth, color):
        corners = [
            (sign * x, 0.76 * v - depth, 0.65 * v + depth)
            for x, v in [(a, low), (b, low), (b, high), (a, high)]
        ]
        hull.panel(corners, [0, 0.016, -0.016], color)

    for sign in (-1, 1):
        # The blue panels and the backing plates are separate surfaces.
        panel(sign, 0.62, 2.44, -0.51, 0.51, 0, WHITE)
        for col in range(6):
            for row in range(4):
                x, v = 0.65 + 0.295 * col, -0.48 + 0.245 * row
                blue = (37, 84 + 12 * row, 218) if col % 2 else (44, 69 + 11 * row, 185)
                panel(sign, x, x + 0.26, v, v + 0.215, 0.021, blue)

    # Rings of increasing radius form the reflector and its raised lip.
    box(0, 0, 0.51, 0.16, 0.16, 0.22, STEEL)
    angle = np.arange(32) * np.pi / 16
    previous = None
    for radius in np.linspace(0, 0.54, 7):
        z = 0.6 + 0.8 * radius**2
        ring = np.c_[radius * np.cos(angle), radius * np.sin(angle), np.full(32, z)]
        if previous is not None:
            hull.strip(previous, ring, WHITE)
        previous = ring
    hull.strip(ring, ring + [0, 0, 0.035], STEEL)
    box(0, 0, 0.84, 0.04, 0.04, 0.5, DARK)
    box(0, 0, 1.1, 0.125, 0.125, 0.12, GOLD)
    return hull.mesh()
