# Development

## Layout

```text
workspace.blood          members and the pinned compiler version
package.lock             pinned Incantation packages and their content hashes
pkg/geo_cabi/            the C ABI: thin @export wrappers, the only package with FFI
python/                  the Python package (ctypes) and its tests
bench/                   benchmark runner
examples/                notebooks, and a small Blood command-line program
docs/                    this documentation
tools/                   install-blood.sh, check_wheel_tag.py
```

The [Incantation](https://github.com/thevilledev/blood-incantation) packages
provide the reusable algorithms. The C package pins `geometry`, `triangulation`,
`rtree`, `kdtree`, `spatial_join`, `geodesy`, `bvh`, `mesh` and `point_cloud`
at a single revision. The lockfile also records transitive dependencies.
`geo_cabi` validates arrays, splits parallel work into batches and exports the C functions.

To upgrade the core, set the same Incantation commit in all dependencies in
`pkg/geo_cabi/package.blood` and the example in `examples/cli/package.blood`.
Run `blood pkg lock` and commit the updated manifests and lockfile together.

## Set up

From the repository root, use [uv](https://docs.astral.sh/uv/getting-started/installation/)
to create the environment. If you followed the [quickstart](../README.md), reuse its
active environment and skip to the dependency installs.

```sh
tools/install-blood.sh                     # the Blood version in workspace.blood, into ~/.blood
export PATH="$HOME/.blood/bin:$PATH"
make deps                                  # downloads the packages in package.lock, once
uv venv --python 3.12
source .venv/bin/activate
uv pip install build numpy pytest hypothesis    # wheel builds and Python tests
uv pip install scipy shapely trimesh rtree      # optional cross-checks
```

Blood needs Clang 16 or newer, and runs on Linux (x86-64 with AVX2, or arm64) and macOS 15+
on Apple silicon.

## Everyday commands

| Command | Does |
|---|---|
| `make deps` | `blood pkg fetch`: downloads what `package.lock` pins |
| `make check` | `blood check` and `blood lint` |
| `make test` | The Blood tests |
| `make asan` | The Blood tests under the address sanitizer (needs Clang's `compiler-rt`) |
| `make lib` | Builds the shared library into `python/src/blood_geometry/_lib/` and the header into `build/geo.h` |
| `make pytest` | Builds the library and runs the Python tests against the source tree |
| `make wheel` | Builds a wheel into `python/dist/` |
| `make bench` | Runs every benchmark and rewrites `docs/benchmarks.md` |

To run the Python tests against a library somewhere else, set `BLOOD_GEOMETRY_LIB` to its path.

## Tests

| Where | What |
|---|---|
| Incantation `pkg/triangulation` | Exact rational predicate comparisons, hulls and constrained Delaunay invariants |
| Incantation `pkg/bvh` | Mesh queries against brute force, shared edges and damaged hierarchies |
| `pkg/geo_cabi/*_tests.blood` | Every return code and `info` value |
| `python/tests/` | The same properties through the Python API with `hypothesis`; shapes, dtypes, strides, read-only arrays, error types; traps, threads, pickling, memory growth; cross-checks with SciPy, Shapely and trimesh |

## Conventions in the Blood code

- The C layer provides `std.tasks.PoolTasks` and sends matching input and output slices to the serial batch functions.
- Exports validate everything before allocating anything (see [c-abi.md](c-abi.md)).
- Algorithms are written from the papers listed in [robustness.md](robustness.md). Do not
  port code from Triangle, whose licence restricts commercial use.

## Upgrading Blood

1. Change `toolchain` in `workspace.blood`, in a pull request of its own.
2. Run `blood pkg lock`, then `make check test asan lib pytest`.
3. Run `blood test pkg/triangulation pkg/bvh` at the matching Incantation revision
   with the new toolchain to verify the rational predicate oracle and mesh queries.
4. Copy the new `LICENSE` and `THIRD-PARTY-NOTICES.md` from the Blood release into
   `licenses/blood/`.
5. Run `make bench` and commit the new `docs/benchmarks.md`.

## Releasing

1. Set the version in `python/pyproject.toml` and `python/src/blood_geometry/__init__.py`.
   If the C ABI changed incompatibly, raise `ABI_VERSION` in `pkg/geo_cabi/ffi.blood` and
   `python/src/blood_geometry/_native.py` together.
2. Tag `vX.Y.Z` and push the tag. The `Wheels` workflow builds a wheel on each platform with
   `BLOOD_CPU=generic`, installs each into a clean environment without the Blood toolchain,
   runs the tests there, and publishes to PyPI.
3. Publishing uses PyPI trusted publishing. Before the first release, register the project
   on PyPI with this repository, the workflow `wheels.yml` and the environment `pypi` as its
   trusted publisher. No token is stored anywhere.

### Wheel tags

Wheels are tagged `py3-none-<platform>`: there is no Python extension inside, so one wheel
serves every Python 3.

- **Linux:** the tag is `manylinux_<glibc>_<arch>`, taken from the newest glibc symbol the
  library actually needs. `auditwheel repair` computes and applies it, and
  `tools/check_wheel_tag.py` checks the result independently. The release build gets
  `manylinux_2_34`: the thread functions moved into libc in glibc 2.34, and the library
  links against them there. A plain build on Ubuntu 24.04 would need glibc 2.36, because
  its linker packs relocations by default; `tools/cc-portable` turns that off. Building
  inside a `manylinux_2_28` container might lower the floor further and has not been tried.
- **macOS:** `macosx_15_0_arm64`, Blood's own floor.

### CPU targets

Blood's default CPU targets are `x86-64-v3` (AVX2) on x86-64 and Armv8.2 on Linux arm64.
A library built that way crashes with an illegal instruction on older machines, so release
wheels use `BLOOD_CPU=generic`. `docs/benchmarks.md` records what that costs.
