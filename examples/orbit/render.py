"""Orthographic ray casting and lighting in square half-cell samples."""

from functools import cached_property
from math import cos, radians, sin
from pathlib import Path

import blood_geometry as bg
import numpy as np

from . import models

SKY = (5, 10, 21)
MINT = (91, 243, 204)
AMBER = (255, 178, 76)
VIOLET = (191, 157, 255)
WHITE = (230, 243, 255)
MUTED = (140, 164, 193)
BAR = (17, 29, 47)
SCENES = ("Earth", "Rocket", "Ship", "Satellite", "Terrain")
EARTH, ROCKET, SHIP, SATELLITE, TERRAIN = range(len(SCENES))
ORBIT_LIMIT = 1.65
VIEWS = [(10, 21), (-100, 19), (-121, 37), (-69, 24), (-55, 33)]
SUN = np.array([-0.73, 0.42, 0.51])


def basis(lon, lat, tilt=0):
    """Rows are screen right, screen up and toward the eye in world coordinates."""
    a, b, t = map(radians, (lon, lat, tilt))
    right = np.array([-sin(a), cos(a), 0])
    up = np.array([-sin(b) * cos(a), -sin(b) * sin(a), cos(b)])
    eye = np.array([cos(b) * cos(a), cos(b) * sin(a), sin(b)])
    return np.array([cos(t) * right - sin(t) * up, sin(t) * right + cos(t) * up, eye])


def palette():
    def ramp(a, b, count):
        return np.linspace(a, b, count)

    ocean = ramp([9, 43, 111], [30, 106, 192], 12)
    coast = ramp(ocean[-1], [66, 207, 220], 4)
    ice = ramp([97, 142, 193], [241, 252, 255], 16)
    land = np.vstack(
        (
            ramp([241, 161, 83], [236, 208, 126], 5),
            ramp([189, 203, 111], [54, 172, 110], 6),
            ramp([48, 168, 102], [20, 125, 91], 5),
        )
    )
    relief = np.linspace(0.46, 1.14, 13)[:, None, None] * land
    return np.vstack((ocean, coast, ice, relief.reshape(-1, 3)))


class Frame:
    def __init__(self, width, rows):
        self.rgb = np.full((2 * rows, width, 3), SKY, dtype="u1")
        self.pixels = self.rgb[2:-2]
        self.glyph = np.full((rows, width), ord("▀"), dtype="u4")
        self.triangles = 0

    def text(self, x, y, string, color=WHITE, background=SKY):
        rows, cols = self.glyph.shape
        if not (0 <= x <= cols - len(string) and 0 <= y < rows):
            return
        span = slice(x, x + len(string))
        self.glyph[y, span] = list(map(ord, string))
        self.rgb[2 * y, span] = color
        self.rgb[2 * y + 1, span] = background


class View:
    """Screen coordinates relative to the optical axis, with Y pointing up."""

    def __init__(self, width, rows):
        self.width, self.rows = width, rows
        self.height = 2 * (rows - 2)
        y, x = np.indices((self.height, width))
        self.x, self.y = x + 0.5 - width / 2, self.height / 2 - y - 0.5
        self.size = min(self.height, width)
        rng = np.random.default_rng(7)
        self.stars = np.where(rng.random((rows - 2, width)) < 0.023)
        self.magnitude = rng.random(len(self.stars[0]))

    def project(self, xy):
        return np.floor(xy * (1, -1) + (self.width / 2, self.height / 2)).astype(int).T

    def inside(self, x, y):
        return (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)

    def starlight(self, frame):
        row, x = self.stars
        visible = (frame.pixels[2 * row, x] == SKY).all(1) & (frame.pixels[2 * row + 1, x] == SKY).all(1)
        row, x, mag = row[visible], x[visible], self.magnitude[visible]
        frame.glyph[row + 1, x] = np.select([mag > 0.96, mag > 0.75], [ord("+"), ord("·")], ord("."))
        frame.pixels[2 * row, x] = (mag[:, None] ** 2 + 0.24) * (140, 171, 201)

    def cast(self, tree, camera, scale, dx=0, dy=0, radius=None):
        x, y = (self.x - dx) / scale, (self.y - dy) / scale
        if radius is None:
            projected = tree.vertices @ camera[:2].T
            low, high = projected.min(0), projected.max(0)
            target = (x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
        else:
            target = x * x + y * y <= radius**2
        row, col = np.where(target)
        origins = np.c_[x[target], y[target], np.full(len(row), 4.0)] @ camera
        hits = tree.ray_cast(origins, -camera[2])
        return (row[hits.hit], col[hits.hit]), hits


class Renderer:
    def __init__(self, mesh=None, backend="cpu"):
        self.mesh = mesh
        self.scenes = SCENES if mesh is None else (*SCENES[:-1], "Model")
        self.globe = models.earth()
        with np.load(Path(__file__).with_name("earth.npz")) as data:
            surface = data["surface"]
            self.names = data["names"].astype(str)
            coords = data["coords"]
        # Prefilter distant samples to keep coastlines from flickering as the
        # globe turns. A fourth channel controls the reflection on water.
        colors = palette()
        lut = np.c_[colors, np.arange(len(colors)) < 16].astype("f4")
        self.surface = lut[surface]
        self.distant = self.surface.reshape(360, 3, 720, 3, 4).mean((1, 3))
        self.gpu = None
        if backend != "cpu":
            from .metal import Metal

            try:
                self.gpu = Metal(self.surface, self.distant)
            except OSError:
                if backend == "metal":
                    raise
        self.cities = bg.geodetic_to_ecef(np.c_[coords, np.zeros(len(coords))]) / models.RADIUS
        self.view = self.projection = None

    @cached_property
    def rocket(self):
        return models.rocket()

    @cached_property
    def ship(self):
        return models.ship()

    @cached_property
    def satellite(self):
        return models.satellite()

    @cached_property
    def surface_mesh(self):
        return models.terrain() if self.mesh is None else self.mesh

    def draw(self, state, width, rows, fps=None):
        if not self.view or (width, rows) != (self.view.width, self.view.rows):
            self.view = View(width, rows)
            self.projection = None
        frame = Frame(width, rows)
        if state.scene == EARTH:
            self.planet(frame, state)
        elif state.scene in (ROCKET, SHIP, SATELLITE):
            self.planet(frame, state, backdrop=True)
            self.vehicle(frame, state)
        else:
            self.landscape(frame, state)
        self.view.starlight(frame)
        self.hud(frame, state, fps)
        return frame

    def footprint(self, scale, lat, dx, dy):
        # Rotational symmetry: spinning in longitude only shifts the texture.
        # Save hits and illumination until the latitude or zoom changes.
        key = (scale, lat, dx, dy)
        if self.projection and self.projection[0] == key:
            return self.projection[1]
        cam = basis(0, lat)
        ij, hits = self.view.cast(self.globe, cam, scale, dx, dy, 1)
        p = hits.position[hits.hit]
        x, y, z = p.T
        lon = np.degrees(np.arctan2(y, x))
        # Geocentric to geodetic latitude on WGS84 (1 - eccentricity squared).
        north = np.degrees(np.arctan2(z, 0.99330562 * np.hypot(x, y)))
        a, b, c = (p @ cam.T).T
        sun = p @ (cam.T @ SUN)
        light = 0.12 + 0.95 * np.sqrt(np.clip(sun + 0.13, 0, 1))
        rim = np.maximum(0, 1 - c) ** 3
        air = (rim * (0.45 + light))[:, None] * (63, 154, 245)
        glint = np.maximum(0, -0.42 * a + 0.24 * b + 0.875 * c) ** 38
        distance = np.hypot(self.view.x - dx, self.view.y - dy) / scale - 1
        halo = (np.exp(-np.maximum(distance, 0) * 34) * (distance >= -0.004))[:, :, None]
        result = ij, lon, north, light[:, None], air, glint[:, None], halo
        self.projection = key, result
        return result

    def planet(self, frame, state, backdrop=False):
        view = self.view
        scale = 0.454 * view.size * state.zoom
        dx = dy = 0
        lon, lat = state.lon, state.lat
        if backdrop:
            scale = 1.85 * view.height
            dx, dy = 0.42 * view.width, -scale - 0.19 * view.height
            lon, lat = -25 + state.time * 2.8, -24
        cam = basis(0, lat)
        # On an ellipsoid the requested geodetic position sits slightly off
        # the ray through the origin. Center on the requested position.
        center = bg.geodetic_to_ecef([0, lat, 0]) / models.RADIUS
        dy -= scale * (center @ cam[1])
        texture = self.distant if scale < 115 else self.surface
        spacing = (15 if state.zoom < 3 else 5) if state.grid and not backdrop else 0
        brightness = 0.54 if backdrop else 1
        if self.gpu:
            self.gpu.planet(
                frame.pixels, scale, dx, dy, lon, lat, spacing, brightness, texture, texture is self.distant
            )
        else:
            self.cpu_planet(frame, scale, dx, dy, lon, lat, spacing, brightness, texture)
        if not backdrop:
            cam = basis(lon, lat)
            self.places(frame, cam, scale, dy, state)
            if state.zoom < ORBIT_LIMIT:
                self.orbits(frame, cam, scale, dy, state)

    def cpu_planet(self, frame, scale, dx, dy, lon, lat, spacing, brightness, texture):
        ij, east, north, light, air, glint, halo = self.footprint(scale, lat, dx, dy)
        rows, cols, _ = texture.shape
        u = (east + lon + 180) * (cols / 360) - 0.5
        i = np.floor(u).astype(int)
        v = np.clip(((90 - north) * (rows / 180)).astype(int), 0, rows - 1)
        samples = texture[v, i % cols]
        samples += (texture[v, (i + 1) % cols] - samples) * (u - i)[:, None]
        rgb = samples[:, :3] * light + air
        rgb += glint * samples[:, 3:4] * (55, 86, 74)
        if spacing:
            d = np.minimum(
                abs((east + lon) / spacing - np.round((east + lon) / spacing)),
                abs(north / spacing - np.round(north / spacing)),
            )
            rgb += np.maximum(0, 1 - d * scale * radians(spacing))[:, None] * (62, 85, 93)
        frame.pixels[:] = SKY + halo * (15, 81, 151)
        # Drop two low bits so sub-perceptual changes do not require a redraw.
        frame.pixels[ij] = np.clip(rgb * brightness, 0, 255).astype("u1") & 252

    def places(self, frame, cam, scale, dy, state):
        view = self.view
        p = self.cities @ cam.T
        x, y = view.project(p[:, :2] * scale + (0, dy))
        visible = (p[:, 2] > 0.04) & view.inside(x, y)
        sun = p @ SUN
        night = np.flatnonzero(visible & (sun < -0.06))
        # The catalogue is ordered by population. Only the largest cities
        # should light up a whole sample at orbital distances.
        lights = np.clip(-sun[night] * 4, 0, 1) / (1 + night / (15 * scale))
        np.maximum.at(frame.pixels, (y[night], x[night]), lights[:, None] * (255, 183, 85))
        if not state.labels or state.zoom < ORBIT_LIMIT:
            return
        taken = np.zeros_like(frame.glyph, dtype=bool)
        budget = view.width
        for i in np.flatnonzero(visible):
            j, k = x[i], y[i] // 2 + 1
            text = "• " + self.names[i] + " "
            if j < 1 or j + len(text) >= view.width or k < 5 or k >= view.rows - 3:
                continue
            area = taken[k - 1 : k + 2, j - 1 : j + len(text) + 1]
            if area.any():
                continue
            frame.text(j, k, text, WHITE, BAR)
            taken[k, j : j + len(text)] = True
            budget -= len(text)
            if budget <= 0:
                break

    def orbits(self, frame, cam, scale, dy, state):
        view = self.view
        transform = basis(*VIEWS[EARTH]) @ cam.T
        distance = np.linspace(0, 2 * np.pi, int(13 * scale), endpoint=False)
        # Two Lyra satellites share a plane, half an orbit apart. Project
        # each track in Earth coordinates and clip the hidden arc.
        tracks = [
            (AMBER, "NOVA", 1.31, 0.38, 18, 1.02),
            (MINT, "KESTREL", 1.31, -0.38, -18, -1.2),
            (VIOLET, "LYRA", 1.43, -1.0, -12, 0.98),
        ]
        for color, name, radius, minor, angle, phase in tracks:
            t = phase + state.time * (0.25 / radius**1.5) - distance
            a, b = radius * np.sin(t), minor * np.cos(t)
            c, s = cos(radians(angle)), sin(radians(angle))
            z = np.sqrt(radius**2 - minor**2) * np.cos(t)
            p = np.c_[c * a - s * b, s * a + c * b, z] @ transform
            x, y = view.project(p[:, :2] * scale + (0, dy))
            visible = view.inside(x, y) & ((p[:, 2] > 0) | ((p[:, :2] ** 2).sum(1) > 1))
            count = 2 if name == "LYRA" else 1
            trail = distance[visible] % (2 * np.pi / count)
            fade = 0.2 + 0.8 * np.exp(-trail * 2)
            old = frame.pixels[y[visible], x[visible]].astype(float)
            frame.pixels[y[visible], x[visible]] = old + (color - old) * fade[:, None]
            for i in range(count):
                j = i * len(t) // count
                if not visible[j]:
                    continue
                frame.pixels[y[j], x[j]] = color
                if state.labels:
                    tag = name if count == 1 else f"{name} {i + 1}"
                    right = x[j] >= view.width / 2
                    label = f" ◆ {tag} " if right else f" {tag} ◆ "
                    left = x[j] - (1 if right else len(label) - 2)
                    frame.text(left, y[j] // 2 + 1, label, color, BAR)

    def vehicle(self, frame, state):
        view = self.view
        if state.scene == ROCKET:
            model, tilt, size, offset = self.rocket, 32, 0.36, (0.055, 0.05)
        elif state.scene == SHIP:
            model, tilt, size, offset = self.ship, 18, 0.33, (0.035, 0.035)
        else:
            model, tilt, size, offset = self.satellite, 28, 0.33, (0, -0.025)
        tree, normals, colors = model
        frame.triangles = len(tree.faces)
        tilt += 3 * sin(state.time * 0.65)
        cam = basis(state.lon, state.lat + 6 * sin(state.time * 0.84), tilt)
        scale = (
            min(view.height * size, view.width * (0.19 if state.scene == SATELLITE else 0.245)) * state.zoom
        )
        offset = view.size * np.array(offset)
        ij, hits = view.cast(tree, cam, scale, *offset)
        face = hits.face[hits.hit]
        n = normals @ cam.T
        n[n[:, 2] < 0] *= -1
        lamp = np.array([-0.45, 0.2, 0.87] if state.scene == SATELLITE else [-0.38, 0.79, 0.48])
        sun = np.clip(n @ lamp, 0, 1)
        halfway = lamp + (0, 0, 1)
        shine = np.clip(n @ (halfway / np.linalg.norm(halfway)), 0, 1) ** 18
        paint = colors * (0.32 + 0.67 * sun[:, None]) + shine[:, None] * (42, 59, 72)
        paint += np.maximum(0, -n[:, 1:2]) * (10, 25, 55)
        rgb = paint[face]
        shadow = tree.occluded(hits.position[hits.hit], lamp @ cam, t_min=1e-5)
        rgb[shadow] *= (0.48, 0.55, 0.66)
        if state.grid:
            rgb[hits.barycentric[hits.hit].min(1) < 0.06] = MINT
        frame.pixels[ij] = rgb.clip(0, 255)
        if state.scene == SATELLITE:
            return
        rocket = state.scene == ROCKET
        # World-space exhaust particles projected through the same depth buffer.
        depth = np.full(view.x.shape, -np.inf)
        depth[ij] = 4 - hits.t[hits.hit]
        engines = (
            [(-1.51, 0, 0), (-1.49, 0, 0.31), (-1.49, 0, -0.31)]
            if rocket
            else [(-1.38, 0.51, 0), (-1.38, -0.51, 0)]
        )
        rng = np.random.default_rng(42)
        tint = (255, 91, 14) if rocket else (23, 154, 255)
        for engine in engines:
            t = (rng.random(1200) + state.time * 1.8) % 1
            r = (0.056 if engine[2] else 0.094) * (1 - 0.68 * t)
            plume = np.c_[
                -t * (1.14 if engine[2] == 0 else 0.8),
                r * rng.standard_normal(len(t)),
                r * rng.standard_normal(len(t)),
            ]
            p = (engine + plume) @ cam.T
            x, y = view.project(p[:, :2] * scale + offset)
            ids = np.flatnonzero(view.inside(x, y))
            ids = ids[p[ids, 2] > depth[y[ids], x[ids]]]
            power = (1 - t[ids, None]) * (rng.random(len(t))[ids, None] + 0.55)
            glow = power * tint + power**4 * (145, 110, 93)
            np.maximum.at(frame.pixels, (y[ids], x[ids]), glow.clip(0, 255).astype("u1"))

    def landscape(self, frame, state):
        view = self.view
        tree, normals = self.surface_mesh
        frame.triangles = len(tree.faces)
        cam = basis(state.lon, state.lat)
        if self.mesh is None:
            scale = min(view.width * 0.33, view.height * 0.48) * state.zoom
            ij, hits = view.cast(tree, cam, scale, dy=-0.1 * scale)
            z = hits.position[hits.hit, 2]
        else:
            ij, hits = view.cast(tree, cam, 0.46 * view.size * state.zoom, radius=1)
            z = 0.42 * (1 + hits.position[hits.hit, 2])
        n = hits.interpolate(tree.faces, normals)[hits.hit]
        lamp = cam.T @ [-0.71, 0.63, 0.31]
        n[n @ cam[2] < 0] *= -1
        sun = np.maximum(0, n @ lamp)
        if self.mesh is not None:
            sun[tree.occluded(hits.position[hits.hit], lamp, t_min=1e-5)] = 0
        stops = [0, 0.018, 0.15, 0.31, 0.48, 0.62, 0.68, 0.84]
        ramp = [
            (20, 85, 156),
            (20, 181, 190),
            (49, 188, 112),
            (196, 209, 99),
            (241, 150, 79),
            (182, 91, 74),
            (206, 218, 226),
            (255, 255, 255),
        ]
        rgb = np.stack([np.interp(z, stops, c) for c in zip(*ramp)], axis=1)
        rgb *= 0.48 + 0.71 * sun[:, None]
        if state.grid:
            rgb[abs(z * 14 - np.round(z * 14)) < 0.085] *= 0.45
        frame.pixels[ij] = rgb.clip(0, 255)

    def hud(self, frame, state, fps):
        w, h = self.view.width, self.view.rows
        for row in (0, h - 1):
            frame.text(0, row, " " * w, background=BAR)
        frame.text(2, 0, "◢◤ ORBIT", MINT, BAR)
        if w >= 116:
            frame.text(12, 0, "/ blood-geometry", MUTED, BAR)
        if self.gpu and state.scene != TERRAIN and w >= 132:
            frame.text(30, 0, "METAL", VIOLET, BAR)
        tabs = [f" {i + 1} {s.upper()} " for i, s in enumerate(self.scenes)]
        x = (w - sum(map(len, tabs)) - len(tabs) + 1) // 2
        for i, tab in enumerate(tabs):
            if i == state.scene:
                frame.text(x, 0, tab, SKY, MINT)
            else:
                frame.text(x, 0, tab, MUTED, BAR)
            x += len(tab) + 1
        rate = "● LIVE" if fps is None else f"● {fps:.0f} FPS"
        if state.paused:
            rate = "Ⅱ PAUSED"
        elif not state.moving():
            rate = "● STILL"
        frame.text(w - 2 - len(rate), 0, rate, AMBER if state.paused else MINT, BAR)
        if state.labels:
            last = "RIDGELINE" if self.mesh is None else "USER MESH"
            name = ("WGS 84", "NOVA", "KESTREL", "LYRA", last)[state.scene]
            if state.scene == EARTH:
                position = (
                    f"{abs(state.lat):.1f}°{'N' if state.lat >= 0 else 'S'}  "
                    f"{abs(state.lon):.1f}°{'E' if state.lon >= 0 else 'W'}"
                )
            else:
                position = f"{frame.triangles:,} triangles"
            accent = (MINT, AMBER, MINT, VIOLET, MINT)[state.scene]
            frame.text(2, 2, f" {name} ", accent)
            frame.text(2, 3, f" {position} ", MUTED)
            frame.text(w - 11, 2, f" {state.zoom:5.2f}× ", WHITE)
        commands = [
            ("←↑↓→", "Rotate"),
            ("+ −", "Zoom"),
            ("G", ("Grid", "Mesh", "Mesh", "Mesh", "Contours")[state.scene]),
            ("L", "Labels"),
            ("Space", "Play" if state.paused else "Pause"),
            ("R", "Reset"),
            ("Q", "Quit"),
        ]
        if state.scene == EARTH and w >= 92:
            commands.insert(2, ("Tab", "Fly to"))
        gap = min(5, (w - sum(len(k) + len(v) + 1 for k, v in commands)) // len(commands))
        x = max(1, gap // 2)
        for key, action in commands:
            frame.text(x, h - 1, key, MINT, BAR)
            x += len(key) + 1
            frame.text(x, h - 1, action, WHITE, BAR)
            x += len(action) + gap
