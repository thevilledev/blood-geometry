# Status

What was built, what was run and checked, and what was not. Dated 2026-12-26, for version
0.2.0 on Blood 0.0.23.

## Verified

| Check | Where it ran | Result |
|---|---|---|
| `blood check`, `blood lint` | Linux x86-64, Linux arm64, macOS arm64 (CI) | clean |
| `blood test` (89 tests, including the exact-rational oracle) | the same three | pass |
| `blood test --asan` (86 tests; 3 need the VM scheduler and are left out) | Linux x86-64 (CI) | pass, no reports |
| Python tests with SciPy, Shapely and trimesh cross-checks (126 tests) | the same three (CI) | pass |
| Python 3.9 with NumPy 1.22, the oldest supported pair | Linux x86-64 (CI) | pass |
| Release wheels built with `BLOOD_CPU=generic` | the same three (wheel workflow) | built |
| Each wheel installed into a clean environment with no Blood toolchain, tests run against it, Python 3.9 and 3.13 | Ubuntu 22.04 and 24.04 on both architectures, macOS 15 | 117 pass, 9 skipped (optional libraries) |
| The Linux x86-64 wheel in offline containers | Rocky Linux 9 (glibc 2.34), Ubuntu 22.04 (2.35), Debian 13 (2.41) | pass |
| The same wheel on Debian 11 (glibc 2.31) | container | refused by pip, as its tag says it should be |
| Memory growth over repeated calls, calls from many Python threads, trap messages, overlapping buffers | part of the Python tests, all three platforms | pass |
| Benchmarks at 1k, 100k and 1M | one 4-core Linux x86-64 machine | [original benchmark report](https://github.com/thevilledev/blood-geometry/blob/4bc32bcfc6bc648127de7fe44e2cbedab409079e/docs/benchmarks.md) |

The wheel tags that came out:

- `py3-none-manylinux_2_34_x86_64`
- `py3-none-manylinux_2_34_aarch64`
- `py3-none-macosx_15_0_arm64`

## Not verified

- **Nothing is published.** The release workflow has run end to end except its last job,
  which uploads to PyPI and only runs for a version tag. See "To publish" below.
- **Benchmarks ran on one machine.** No arm64 or macOS timings were taken.
- **macOS and arm64 were tested only in CI**, on GitHub's runners, never interactively.
- **Old x86-64 CPUs.** The generic build was checked to contain no AVX instructions, but it
  was not run on a CPU without AVX2.
- **Intel macOS and Windows** are not built. Blood supports neither well enough yet.
- **A browser demo** was not built (open question 3).

## Decisions made along the way

The plan left these open or unstated. Each can be changed; the reasons are here so that a
change is deliberate.

| Question | Decision | Why |
|---|---|---|
| Duplicate points (open question 2) | Merged by default: only the lowest index of each position appears in the output. `duplicates="raise"` reports them instead. | Real data is full of duplicates, and failing on them by default would make the common case awkward. The strict mode costs nothing. |
| Index type | `uint32` | Matches the plan; halves memory against `int64`. Inputs of 2³² points or more are refused. |
| 2D coordinate range | Zero, or magnitude from `1e-60` to `1e60`; anything else is a `ValueError` | Inside this range the predicates are provably exact. Outside it products overflow or underflow. |
| 3D coordinate range | Finite and at most `1e60` in magnitude | Keeps squared distances finite. |
| Sign of signed distance | Negative inside | The usual convention for distance fields. |
| Degenerate triangles in a mesh | Treated as their three edges; they add nothing to normals | A triangle with no area has no normal and no interior, but its edges are still surface. |
| Grazing rays | May be reported as a hit or a miss | The ray test is watertight (no ray passes between triangles) but not exact in the way the 2D predicates are. A ray that enters a closed mesh is always caught. |
| Crossing segments | `GeometryError` naming both segments. Segments that cross exactly at an input point are split there instead. | No points are ever added, so a crossing with no point has no answer. |
| glibc floor | 2.34 | Blood's runtime links thread functions from libc itself, which starts at 2.34. Reaching it needed one linker flag: see `tools/cc-portable`. |
| CPU target of wheels | `BLOOD_CPU=generic` | Measured cost against the default target: between -2% and +5%. |
| ABI version | 1, checked on import | A wheel never loads a library it was not built with. |

## What the tests found

Bugs in this library that its own tests caught before release. They are fixed, and each has
a regression test.

- The closest point on a triangle with two identical corners came back as the wrong corner.
- A saved BVH whose arrays had been edited was accepted if its structure was valid, even
  when its boxes no longer contained the triangles.
- Mesh coordinates such as `1e300` were accepted, although squared distances overflow there.
- A convex hull that sorted every point was slower than Qhull at 1M points. Interior points
  are now discarded first, with exact tests.
- On a machine that has never fetched it, the locked test dependency has to be downloaded
  before anything builds (`make deps`). CI found this on its first run.

## To publish

These need the repository owner and cannot be done from a build session:

1. Confirm that the name `blood-geometry` is free on PyPI, and that the Blood authors are
   content with it (open question 1). This was not checked.
2. On PyPI, add a trusted publisher for this repository: workflow `wheels.yml`,
   environment `pypi`.
3. In the repository settings, create the environment `pypi`.
4. Tag the release: `git tag v0.2.0 && git push origin v0.2.0`. The workflow checks that the
   tag matches the version in `python/pyproject.toml`, builds and tests the three wheels and
   uploads them.

There is no source distribution: building from source needs the Blood toolchain, which pip
cannot install.

## Still open

1. The PyPI name (above).
2. Whether a browser demo is wanted.
3. A lower glibc floor. Building inside a `manylinux_2_28` container might allow it; this
   was not tried, and the runtime's use of libc thread functions may prevent it.
4. Delaunay on a square grid is about 1.2 times slower than Triangle, and one-thread ray
   casts are 3 to 4 times slower than Embree (which works in single precision). Both are
   recorded in the [original benchmark report](https://github.com/thevilledev/blood-geometry/blob/4bc32bcfc6bc648127de7fe44e2cbedab409079e/docs/benchmarks.md).
