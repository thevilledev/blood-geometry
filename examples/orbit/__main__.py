"""Explore an offline Earth, a rocket, a ship, satellites and a terrain mesh."""

import argparse
import math
import os
import select
import shutil
import signal
import sys
import time
from zipfile import BadZipFile

import numpy as np

from . import models, terminal
from .render import EARTH, ORBIT_LIMIT, SCENES, TERRAIN, VIEWS, Renderer

STOPS = [(14, 41), (25, 60), (139, 36), (-122, 38), (-44, -22), (32, 29)]
MIN_SIZE = (76, 20)


class State:
    def __init__(self, scene=EARTH, zoom=1.0, grid=False):
        self.scene, self.zoom, self.grid = scene, zoom, grid
        self.lon, self.lat = VIEWS[scene]
        self.paused = False
        self.labels = True
        self.spin = zoom == 1
        self.time = 0.0
        self.stop = 0
        self.goal = self.lon, self.lat, zoom

    def moving(self):
        if self.goal != (self.lon, self.lat, self.zoom):
            return True
        if self.paused:
            return False
        if self.scene == EARTH:
            return self.spin or self.zoom < ORBIT_LIMIT
        return self.scene != TERRAIN or self.spin

    def turn(self, x, y):
        lon, lat, zoom = self.goal
        self.goal = lon + x, max(-90, min(90, lat + y)), zoom
        self.spin = False

    def key(self, key):
        lon, lat, zoom = self.goal
        if key in "12345r":
            self.__init__(self.scene if key == "r" else int(key) - 1)
        elif key in "wasd":
            step = 9 / zoom
            self.turn(step * ((key == "d") - (key == "a")), step * ((key == "w") - (key == "s")))
        elif key in "+=-_":
            zoom *= 1.24 if key in "+=" else 1 / 1.24
            self.goal = lon, lat, max(0.5, min(12, zoom))
            self.spin = False
        elif key == "\t" and self.scene == EARTH:
            self.goal = (*STOPS[self.stop], 6.0)
            self.stop = (self.stop + 1) % len(STOPS)
            self.spin = False
        elif key == " ":
            self.paused = not self.paused
        elif key == "l":
            self.labels = not self.labels
        elif key == "g":
            self.grid = not self.grid

    def advance(self, dt):
        lon, lat, zoom = self.goal
        if not self.paused:
            self.time += dt
            if self.spin and self.scene in (EARTH, TERRAIN):
                lon += dt * (2.4 if self.scene == EARTH else 8)
                self.lon = lon

        # Exponential easing along the shorter arc across the date line.
        decay = math.exp(-12 * dt)

        def ease(target, delta):
            remaining = decay * delta
            return target if abs(remaining) < 0.001 else target - remaining

        lon = (lon + 180) % 360 - 180
        self.goal = lon, lat, zoom
        self.lon = ease(lon, (lon - self.lon + 180) % 360 - 180)
        if not -180 <= self.lon < 180:
            self.lon = (self.lon + 180) % 360 - 180
        self.lat = ease(lat, lat - self.lat)
        self.zoom = ease(zoom, zoom - self.zoom)


def interactive(renderer, state):
    encoder, controls = terminal.Encoder(), terminal.Controls()
    with terminal.fullscreen() as fd:
        start = last = deadline = time.monotonic()
        frames, fps = 0, None
        while True:
            now = time.monotonic()
            state.advance(now - last)
            last = now
            w, h = shutil.get_terminal_size()
            small = w < MIN_SIZE[0] or h < MIN_SIZE[1]
            idle = small or not state.moving()
            if small:
                terminal.write(b"\x1b[2J\x1b[HResize to 76 x 20 or larger. Q quits.")
                encoder = terminal.Encoder()
            else:
                frame = renderer.draw(state, w, h, fps)
                terminal.write(encoder.encode(frame))
                if frames == 0:
                    start = now
                frames += 1
                if now - start >= 0.5:
                    fps, frames = (frames - 1) / (now - start), 0
                deadline = max(deadline + 1 / 60, time.monotonic())
            # A paused scene or a stationary map only needs input and resize events.
            while True:
                wait = 0.2 if idle else max(0, deadline - time.monotonic())
                ready = select.select([fd], [], [], wait)[0]
                if not ready:
                    if idle and shutil.get_terminal_size() == (w, h):
                        continue
                    break
                keys = os.read(fd, 4096)
                if not keys or not controls.feed(keys, state, max(1, min(w, 2 * (h - 2)))):
                    return
                if idle:
                    break
            if idle:
                frames, fps = 0, None
                last = deadline = time.monotonic() - 1 / 60


def benchmark(renderer, size, count, zoom):
    backend = "Metal" if renderer.gpu else "CPU"
    print(f"{backend} | {size[0]}x{size[1]} | {count} frames/scene | uncapped, excluding terminal I/O")
    for scene, name in enumerate((*renderer.scenes, "Fly-to")):
        state = State(EARTH if name == "Fly-to" else scene, zoom)
        state.spin = True
        encoder = terminal.Encoder()
        encoder.encode(renderer.draw(state, *size))
        times = []
        total = 0
        for i in range(count):
            start = time.perf_counter()
            if name == "Fly-to" and i % 30 == 0:
                state.key("\t")
            state.advance(1 / 60)
            frame = renderer.draw(state, *size)
            render = time.perf_counter()
            total += len(encoder.encode(frame))
            times.append((render - start, time.perf_counter() - start))
        render, elapsed = np.array(times).T * 1000
        print(
            f"{name:9} render {render.mean():5.2f} ms  with ANSI {elapsed.mean():5.2f} ms"
            f"  p95 {np.percentile(elapsed, 95):5.2f} ms  {total / count / 1000:5.1f} kB/frame"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--scene", choices=[s.lower() for s in SCENES], default="earth")
    start.add_argument("--mesh", metavar="FILE.npz", help="open your vertices and faces in place of terrain")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument(
        "--backend",
        choices=("auto", "metal", "cpu"),
        default="auto",
        help="accelerate the globe on Apple GPUs when available",
    )
    parser.add_argument("--grid", action="store_true")
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        default=(160, 50),
        metavar=("COLS", "ROWS"),
        help="size for --frame or --benchmark",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", type=int, metavar="FRAMES", help="time all scenes without a TTY")
    mode.add_argument("--frame", type=float, metavar="SECONDS", help="write one ANSI frame to stdout")
    args = parser.parse_args()
    if not 0.5 <= args.zoom <= 12 or any(a < b for a, b in zip(args.size, MIN_SIZE)):
        parser.error("zoom must be 0.5–12 and size at least 76 x 20")
    try:
        mesh = models.load_mesh(args.mesh) if args.mesh else None
    except (OSError, EOFError, KeyError, TypeError, ValueError, BadZipFile) as exc:
        parser.error(f"cannot load mesh: {exc}")
    try:
        renderer = Renderer(mesh, args.backend)
    except OSError as exc:
        parser.error(str(exc))
    if args.benchmark is not None:
        if args.benchmark <= 0:
            parser.error("frame count must be positive")
        return benchmark(renderer, args.size, args.benchmark, args.zoom)
    state = State(TERRAIN if mesh else SCENES.index(args.scene.title()), args.zoom, args.grid)
    if args.frame is not None:
        if not math.isfinite(args.frame) or args.frame < 0:
            parser.error("frame time must be finite and nonnegative")
        state.advance(args.frame)
        frame = renderer.draw(state, *args.size)
        sys.stdout.buffer.write(terminal.Encoder().encode(frame))
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("use an interactive terminal, --frame SECONDS or --benchmark FRAMES")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        interactive(renderer, state)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
