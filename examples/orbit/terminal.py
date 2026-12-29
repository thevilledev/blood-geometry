"""True-color ANSI output, arrow keys and SGR mouse reports."""

import os
import re
import sys
import termios
import tty
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

START = b"\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?1002h\x1b[?1006h"
STOP = b"\x1b[?2026l\x1b[?1006l\x1b[?1002l\x1b[?7h\x1b[?25h\x1b[0m\x1b[?1049l"


@contextmanager
def fullscreen():
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        write(START)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        write(STOP)


def write(data):
    remaining = memoryview(data)
    while remaining:
        remaining = remaining[os.write(sys.stdout.fileno(), remaining) :]


@lru_cache(maxsize=16384)
def color(rgb):
    return b";2;%d;%d;%dm" % (rgb >> 16, (rgb >> 8) & 255, rgb & 255)


class Encoder:
    """Track cell changes and emit just the affected runs in one write."""

    def __init__(self):
        self.last = None

    def encode(self, frame):
        rgb = frame.rgb.astype("u4")
        packed = rgb[:, :, 0] << 16 | rgb[:, :, 1] << 8 | rgb[:, :, 2]
        fg, bg, glyph = packed[::2], packed[1::2], frame.glyph
        if self.last is None or self.last[0].shape != fg.shape:
            changed = np.ones(fg.shape, bool)
        else:
            changed = (fg != self.last[0]) | (bg != self.last[1]) | (glyph != self.last[2])
        self.last = fg, bg, glyph
        indices = np.flatnonzero(changed)
        if not len(indices):
            return b""
        width = fg.shape[1]
        parts = [b"\x1b[?2026h"]
        add = parts.append
        last = ink = paper = -1
        for i, a, b, char in zip(
            indices.tolist(), fg[changed].tolist(), bg[changed].tolist(), glyph[changed].tolist()
        ):
            if i != last + 1 or i % width == 0:
                add(b"\x1b[%d;%dH" % (i // width + 1, i % width + 1))
            if b != paper:
                add(b"\x1b[48" + color(b))
                paper = b
            if char == 32 or (char == 9600 and a == b):
                add(b" ")
            else:
                if a != ink:
                    add(b"\x1b[38" + color(a))
                    ink = a
                add(b"\xe2\x96\x80" if char == 9600 else chr(char).encode())
            last = i
        parts.append(b"\x1b[0m\x1b[?2026l")
        return b"".join(parts)


class Controls:
    def __init__(self):
        self.pending = b""
        self.drag = None

    def feed(self, keys, state, size):
        self.pending += keys
        while self.pending:
            if self.pending[0] != 27:
                key = chr(self.pending[0]).lower()
                self.pending = self.pending[1:]
                if key == "q":
                    return False
                state.key(key)
                continue
            match = re.match(rb"\x1b\[([0-9;<]*)([A-Za-z~])", self.pending)
            if not match:
                if len(self.pending) < 40 and re.fullmatch(rb"\x1b(\[[0-9;<]*)?", self.pending):
                    break
                self.pending = self.pending[1:]
                continue
            self.pending = self.pending[match.end() :]
            params, code = match.groups()
            if code in b"ABCD":
                state.key("wsda"[code[0] - 65])
            elif re.fullmatch(rb"<\d+;\d+;\d+", params):
                button, x, y = map(int, params[1:].split(b";"))
                if code == b"m":
                    self.drag = None
                elif button in (64, 65):
                    state.key("+" if button == 64 else "-")
                elif button == 0:
                    self.drag = x, y
                elif button == 32 and self.drag:
                    step = 130 / (size * state.zoom)
                    state.turn((self.drag[0] - x) * step, (y - self.drag[1]) * 2 * step)
                    self.drag = x, y
        return True
