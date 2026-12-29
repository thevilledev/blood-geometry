"""Headless coverage of the same scenes and encoder used by the terminal."""

import os
import pty
import sys
import termios

import blood_geometry as bg
import numpy as np
import pytest

from . import terminal
from .__main__ import MIN_SIZE, State
from .render import SCENES, SKY, Renderer


@pytest.fixture(scope="module")
def renderer():
    return Renderer()


@pytest.mark.parametrize("scene", range(len(SCENES)))
def test_animation_and_pause(renderer, scene):
    state = State(scene)
    first = renderer.draw(state, *MIN_SIZE)
    assert np.count_nonzero((first.pixels != SKY).any(2)) > 150
    state.advance(0.3)
    second = renderer.draw(state, *MIN_SIZE)
    assert not np.array_equal(first.pixels, second.pixels)
    state.key(" ")
    state.advance(1)
    paused = renderer.draw(state, *MIN_SIZE)
    np.testing.assert_array_equal(second.pixels, paused.pixels)
    state.key("g")
    assert not np.array_equal(paused.pixels, renderer.draw(state, *MIN_SIZE).pixels)


def test_closed_globe_and_geographic_lookup(renderer):
    globe = renderer.globe
    topology = bg.mesh_topology(globe.vertices, globe.faces)
    assert not topology.boundary_edges.size
    assert not topology.winding_conflicts.size
    # The central sample is in the Sahara, then in the Atlantic.
    state = State()
    land = renderer.draw(state, 121, 40).pixels[38, 60]
    state.turn(-45, 0)
    state.advance(2)
    water = renderer.draw(state, 121, 40).pixels[38, 60]
    assert land[0] > land[2] and water[2] > water[0]


def test_wrapping_zoom_and_fly_to(renderer):
    state = State()
    state.turn(169, 0)
    state.advance(2)
    state.turn(5, 0)
    state.advance(2)
    assert state.lon == -176
    state.key("\t")
    state.advance(2)
    assert state.zoom == 6 and not state.moving()
    frame = renderer.draw(state, 160, 50)
    assert "Rome" in "".join(map(chr, frame.glyph.ravel()))
    for direction in (1, -1):
        state.turn(0, 360 * direction)
        state.advance(2)
        assert state.lat == 90 * direction
        renderer.draw(state, 121, 37)


def test_keyboard_mouse_and_split_reports():
    controls, state = terminal.Controls(), State()
    for chunk in (b"3\x1b", b"[", b"A\x1b[<64;22;", b"18M"):
        assert controls.feed(chunk, state, 90)
    state.advance(2)
    assert (state.scene, state.lat, state.zoom) == (2, 46, 1.24)
    assert controls.feed(b"\x1b[<0;20;15M\x1b[<32;30;20M\x1b[<0;30;20m", state, 90)
    state.advance(2)
    assert state.lon < -121 and state.lat > 46 and controls.drag is None
    for keys, expected in ((b"+" * 50, 12), (b"-" * 50, 0.5), (b"r", 1)):
        assert controls.feed(keys, state, 90)
        state.advance(2)
        assert state.zoom == expected
    assert not controls.feed(b"q", state, 90)


def test_encoder_sparse_changes_and_resize(renderer):
    state = State()
    encoder = terminal.Encoder()
    frame = renderer.draw(state, 100, 30)
    full = encoder.encode(frame)
    assert b"ORBIT" in full and "▀".encode() in full
    assert not encoder.encode(renderer.draw(state, 100, 30))
    state.advance(1 / 60)
    update = encoder.encode(renderer.draw(state, 100, 30))
    assert 0 < len(update) < len(full)
    assert b"ORBIT" in encoder.encode(renderer.draw(state, 80, 24))


def test_terminal_cleanup_on_exception(monkeypatch):
    master, slave = pty.openpty()
    try:
        with os.fdopen(slave, "r") as stream:
            monkeypatch.setattr(sys, "stdin", stream)
            writes = []
            monkeypatch.setattr(terminal, "write", writes.append)
            flags = termios.ECHO | termios.ICANON
            saved = termios.tcgetattr(slave)[3] & flags
            with pytest.raises(KeyboardInterrupt), terminal.fullscreen():
                assert not termios.tcgetattr(slave)[3] & flags
                raise KeyboardInterrupt
            assert termios.tcgetattr(slave)[3] & flags == saved
            assert writes == [terminal.START, terminal.STOP]
    finally:
        os.close(master)


def test_open_user_mesh(tmp_path):
    from .models import load_mesh

    path = tmp_path / "surface.npz"
    vertices = [[10, 0, 0], [30, 0, 0], [10, 20, 0], [10, 0, 20]]
    faces = [[0, 2, 1], [1, 2, 3], [0, 3, 2], [0, 1, 3]]
    np.savez(path, vertices=vertices, faces=faces)
    tree, normals = load_mesh(path)
    np.testing.assert_allclose(tree.bounds.mean(0), 0)
    assert np.linalg.norm(tree.vertices, axis=1).max() == pytest.approx(1)
    frame = Renderer((tree, normals)).draw(State(4), 100, 30)
    assert "4 triangles" in "".join(map(chr, frame.glyph.ravel()))
    np.savez(path, vertices=vertices, faces=[[0, 1, 8]])
    with pytest.raises(ValueError, match="point"):
        load_mesh(path)


def test_satellites_share_an_orbit_and_have_a_close_up(renderer):
    state = State()
    frame = renderer.draw(state, 180, 56)
    text = "".join(map(chr, frame.glyph.ravel()))
    assert "LYRA 1" in text and "LYRA 2" in text
    state.key("4")
    frame = renderer.draw(state, 180, 56)
    assert frame.triangles == len(renderer.satellite[0].faces)
    assert "4 SATELLITE" in "".join(map(chr, frame.glyph[0]))


def test_metal_matches_cpu_atlas_and_projection(renderer):
    gpu = Renderer(backend="auto")
    if gpu.gpu is None:
        pytest.skip("requires a Metal device and the optional Orbit bridge")
    # The CPU casts against triangles and Metal intersects a smooth ellipsoid.
    # A few coastline, terminator and silhouette samples can differ.
    for scene, zoom, lat in [(0, 1, 21), (0, 6, 60), (0, 2, -89), (3, 1, 24)]:
        state = State(scene, zoom, grid=True)
        state.lat = lat
        cpu_rgb = renderer.draw(state, 161, 51).pixels
        gpu_rgb = gpu.draw(state, 161, 51).pixels
        assert np.mean(np.abs(cpu_rgb.astype(float) - gpu_rgb)) < 3
