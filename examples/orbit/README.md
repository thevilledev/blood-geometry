# Orbit

Explore a globe, a rocket, a spacecraft, satellites and a terrain mesh in a
true-color UTF-8 terminal. Each text cell holds two independently shaded
samples using the upper half block (`▀`). Orbit fills the terminal and follows
resizes. The minimum size is 76 columns by 20 rows. Try 180 by 56 for detail.

From the repository root, follow the [development setup](../../docs/development.md#set-up)
through installing NumPy, then run

```sh
make orbit
```

With a current wheel installed, `python -m examples.orbit` also works from the
repository root. Orbit needs only NumPy and blood-geometry at runtime.
The globe, names and coordinates are bundled for offline use.

![Orbit showing Earth, the Mediterranean at 6× zoom, Nova, Kestrel, Lyra and terrain](preview.png)

| Input | Action |
| --- | --- |
| 1 | Earth with orbit tracks, night lights and city labels at regional zoom |
| 2, 3, 4 | Inspect Nova, Kestrel or the Lyra satellite |
| 5 | View the synthetic mountain range or a mesh you supplied |
| Arrows, WASD or left drag | Rotate the view |
| +, − or scroll wheel | Zoom around the center from 0.5× to 12× |
| Tab on Earth | Fly between the Mediterranean, Baltic, Japan, California, southeast Brazil and Egypt |
| G | Toggle a geographic grid, triangle edges or elevation contours |
| L | Toggle labels |
| Space | Pause or resume animation. Camera controls stay active |
| R | Restore the starting view and automatic rotation |
| Q | Quit |

Two Lyra satellites share an orbit. Tracks and flight motion are illustrative.
The lights use city locations and population rank. The map shows regional
geography and relief, with no street-level imagery or live tracking.

## Open another mesh

Save an `(n, 3)` vertex array and an `(m, 3)` integer array of zero-based
triangle indices. Z points up. For example, with an existing `bg.BVH` named
`tree`, use `np.savez("model.npz", vertices=tree.vertices, faces=tree.faces)`.
A saved `tree.to_arrays()` archive also contains both arrays.

```sh
make orbit ARGS="--mesh model.npz"
```

The viewer centers and scales a copy, refits its BVH, interpolates vertex
normals and colors the surface by height. Use consistent winding for smooth
shading. This replaces the fifth view for the session.

## Rendering and timing

Orbit targets 60 frames per second, or 16.7 ms per frame. The HUD measures
the application loop including writes to the terminal. The emulator and
display can present frames at a different rate. Orbit sends only changed
cells and stops drawing when the view is stationary. For slow terminals
or remote sessions, increase the terminal font size to reduce the cell count.

On macOS, `make orbit` builds an optional Metal bridge in `build/`. The default
`auto` mode uses Metal for the globe and flight backdrops when available,
falling back to the CPU at startup. The METAL indicator appears in those
views on wide terminals. Metal intersects rays with a WGS84 ellipsoid. The
CPU path casts rays through a WGS84 mesh built with `bg.geodetic_to_ecef`
and caches hits during longitude changes. Small differences near the
silhouette and coastlines are expected.

All backends use `bg.BVH.ray_cast` for vehicles and terrain, `bg.BVH.occluded`
for mesh shadows and `bg.delaunay` for the terrain triangulation. Mesh
hierarchies stay in model coordinates as the camera moves.

```sh
make orbit ARGS="--scene satellite --grid"
make orbit ARGS="--backend cpu --benchmark 180 --size 240 72"
make orbit ARGS="--backend metal --benchmark 180 --size 240 72"
make -s orbit ARGS="--scene earth --frame 1.5 --size 160 50" > earth.ansi
```

The benchmark runs uncapped after a warm-up frame. It reports mean rendering
time, mean and 95th-percentile time including ANSI encoding, and bytes per
frame. It excludes terminal writes. The fly-to test starts a new camera
move every 30 frames. The single-frame command writes ANSI at a specified
animation time in seconds. Use `make pytest` for the Python and viewer tests.

## Rebuild the offline map (optional)

`earth.npz` contains a 2160 × 1080 palette index and city names and positions
from [Natural Earth I with Shaded Relief and Water](https://www.naturalearthdata.com/downloads/50m-raster-data/50m-natural-earth-1/)
and [Populated Places](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-populated-places/).
Both datasets are [public domain](https://www.naturalearthdata.com/about/terms-of-use/).
Only the rebuild needs Pillow, pyshp and the original downloads.

```sh
uv pip install pillow pyshp
mkdir -p build
curl -fL https://naturalearth.s3.amazonaws.com/50m_raster/NE1_50M_SR_W.zip -o build/earth.zip
curl -fL https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_populated_places_simple.zip -o build/places.zip
python examples/orbit/build_atlas.py build/earth.zip build/places.zip
```
