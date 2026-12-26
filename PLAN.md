# blood-geometry: build plan

A robust computational geometry library written in Blood, with a NumPy-friendly Python package.

**Status:** phases 0 to 4 are built. What has been verified, what has not, and the answers to the open questions are in [docs/status.md](docs/status.md). The boxes below are ticked only for work that was run and checked.

## 1. Goals

**v0.1 ships:**

- Exact-sign 2D predicates: `orient2d`, `incircle`
- Convex hull, Delaunay triangulation, constrained Delaunay triangulation (CDT)
- `pip install blood-geometry` on Linux (x86-64, arm64) and macOS (arm64), with NumPy as the only dependency

**v0.2 ships:** BVH mesh queries: ray casts, closest point, signed distance.

**Later, in this order:** polygon booleans and offsetting, point clouds (k-d tree, normals, ICP), an SDF modeller.

**Not goals:** a CAD kernel (NURBS, B-rep), a GPU backend, a full Shapely replacement, or transpiling Blood to Python.

**What makes it worth using:** correct answers on degenerate input, one small wheel, and batch calls that use several cores. Speed claims wait for benchmarks.

## 2. Repo layout

```text
blood-geometry/
├── workspace.blood            # members, plus the pinned compiler version
├── package.lock
├── pkg/
│   ├── geo/                   # pure Blood, caps: [], no FFI
│   │   ├── package.blood
│   │   ├── types.blood        # Point2, Point3, Box2, Box3 (f64)
│   │   ├── predicates.blood
│   │   ├── hull.blood
│   │   ├── delaunay.blood
│   │   ├── cdt.blood
│   │   ├── bvh.blood          # v0.2
│   │   └── *_tests.blood
│   └── geo_cabi/              # thin @export layer, the only package with ffi
│       ├── package.blood
│       ├── ffi.blood
│       └── ffi_tests.blood
├── python/
│   ├── pyproject.toml
│   ├── src/blood_geometry/
│   │   ├── __init__.py        # public API
│   │   ├── _native.py         # ctypes loading, signatures, errors
│   │   └── py.typed
│   └── tests/
├── bench/                     # comparisons with SciPy, Shapely and trimesh
├── examples/                  # notebooks and a small Blood CLI
├── docs/
└── .github/workflows/         # ci.yml, wheels.yml
```

The split between `geo` and `geo_cabi` follows Blood's own `pkg/watch/cabi`. Blood users can depend on `geo` without granting any FFI access.

## 3. Key decisions

| Decision | Choice | Why |
|---|---|---|
| Number type | `f64`, with our own point types | Blood's `pkg/math` is `f32` only |
| Exactness | Fast floating-point filter, exact fallback when the sign is uncertain | Most calls stay fast, and the sign is still right |
| Binding | `ctypes` | No compiled Python extension, so one wheel per platform covers every Python 3 version we support |
| State | None held inside the library | No handles to leak or free |
| Output memory | NumPy allocates, Blood fills | Exports can't return slices |
| Threads | `geo` asks for `Tasks`; `geo_cabi` provides `PoolTasks` | Tests can swap in a deterministic scheduler |
| License | MIT | Same as Blood |

### Output sizes

Every v0.1 result has a known upper bound, so one call is enough:

- Hull of `n` points: at most `n` indices
- Delaunay or CDT of `n` points: fewer than `2n` triangles
- BVH over `n` triangles: at most `2n - 1` nodes

The BVH is stored as flat arrays that NumPy owns. It can then be pickled or memory-mapped, and has no lifetime to manage. CDT rejects crossing constraints in v0.1, because splitting them adds points and breaks the bound.

## 4. C ABI rules

1. Every symbol starts with `geo_`. Build with `--rt-prefix geo` so the library can sit beside other Blood libraries.
2. **Success is `1`, not `0`.** A Blood trap makes an export return zero, so `0` always means "trapped" and can't be mistaken for success.
3. Expected failures return negative codes: bad shape, non-finite input, index out of range, crossing constraints, output too small.
4. Validate everything before allocating. A trap skips cleanup and leaks that call's heap memory.
5. Input and output buffers must not overlap. The Python layer always allocates fresh outputs.
6. `geo_abi_version()` is checked on import.

```rust
// Untested sketch
@export("geo_delaunay2d")
pub fn geo_delaunay2d(pts: [f64], mut tris: [u32], mut n_tris: [u64]) -> i32 {
    // validate, call geo.delaunay, copy indices out
    1
}
```

```sh
blood build geo_cabi --release --emit cdylib --rt-prefix geo \
    --emit-header geo.h -o libblood_geometry.so
```

## 5. Python API

```python
import numpy as np
import blood_geometry as bg

pts = np.random.default_rng(0).random((100_000, 2))

bg.orient2d(a, b, c)                    # (n,) int8: -1, 0 or 1
bg.convex_hull(pts)                     # (h,) indices, counter-clockwise
tri = bg.delaunay(pts)                  # (m, 3) uint32
bg.constrained_delaunay(pts, segments)  # crossing segments raise GeometryError

bvh = bg.BVH(vertices, faces)           # v0.2
hit = bvh.ray_cast(origins, directions)
bvh.closest_point(queries)
bvh.signed_distance(queries)            # needs a closed mesh
```

- Contiguous `float64` arrays pass through without a copy. Anything else is converted once.
- `ValueError` for bad input, `GeometryError` for geometric failures, `BloodTrapError` for internal bugs, including the trap message.
- `ctypes.CDLL` releases the GIL during calls, so Python threads can run in parallel.
- Type hints are included.

## 6. Phases

Each phase ends when its exit check passes.

### Phase 0: prove the path

- [x] Pin the compiler in `workspace.blood` with `toolchain: "0.0.23"`
- [x] Export one function that takes a slice and fills another
- [x] Call it from Python with NumPy arrays
- [x] Trigger a trap on purpose and read the message from Python
- [x] Run `PoolTasks` inside an export, called from several Python threads
- [x] Build and install a wheel in a clean container

**Exit:** all six work on Linux x86-64 and macOS arm64. If threads or traps misbehave, redesign here.

### Phase 1: predicates

- [x] `orient2d` and `incircle`, with the filter and a `rational` fallback
- [x] Replace the fallback with floating-point expansions, keeping `rational` as the test oracle
- [x] Define the supported coordinate range, since expansions stop being exact on overflow or underflow

**Exit:** signs match the oracle on random, near-collinear and near-cocircular inputs across the supported range.

### Phase 2: hull and Delaunay

- [x] Convex hull (monotone chain)
- [x] Delaunay: incremental insertion in spatial order
- [x] Settle behaviour for duplicate, collinear and cocircular points, and document it
- [x] Python wrappers

**Exit:** the invariants in section 7 hold, and results match SciPy on non-degenerate input.

### Phase 3: constrained Delaunay and v0.1

- [x] Segment insertion, with crossings detected exactly
- [x] Polygon triangulation with holes
- [x] Docs, three example notebooks, benchmark page
- [ ] Publish wheels

**Exit:** v0.1 installs from PyPI on every supported platform and passes the test suite there.

### Phase 4: mesh queries and v0.2

- [x] BVH build and flat layout
- [x] Watertight ray-triangle test
- [x] Closest point, then signed distance
- [x] Parallel batch queries

**Exit:** results match brute force on small meshes and trimesh on real ones.

### Phase 5: choose the next module

Pick from polygon booleans, point clouds or the SDF modeller, based on what users ask for.

## 7. Testing

| Layer | What it checks |
|---|---|
| Property tests | Hull is convex and contains every point. No point lies inside a Delaunay circumcircle. Triangle areas sum to the hull area. CDT keeps every segment. |
| Exact oracle | Predicate signs against `Rational` |
| Nasty inputs | Grids, circles, lines, duplicates, tiny and huge coordinates, NaN, empty arrays |
| Python (`hypothesis`) | Shapes, dtypes, strides, read-only arrays, error types |
| Cross-checks | SciPy, Shapely, trimesh |
| Memory | `blood test --asan`, plus a loop that watches for memory growth |

Blood's property tests shrink failures and print a `--replay` token. Save each one as a regression test.

## 8. CI and releases

- **Every PR:** `blood check`, `blood test`, build the library, run `pytest`.
- **Tags:** build wheels, test each in a clean environment, then publish with PyPI trusted publishing.
- **Wheel tag:** `py3-none-<platform>`. Confirm the Linux tag with `auditwheel`; Blood's docs state a glibc 2.27 floor. The macOS floor is 15.
- **CPU target:** Blood defaults to `x86-64-v3`, which crashes on machines without AVX2. Ship wheels built with `BLOOD_CPU=generic`, and measure what that costs before considering a second build.
- **Notices:** include Blood's license and third-party notices, because its runtime is inside the library.
- **Windows:** wait until Blood's support is no longer experimental.

## 9. Benchmarks

| Operation | Compare with |
|---|---|
| Hull, Delaunay | `scipy.spatial` |
| Constrained Delaunay | `triangle` |
| Ray casts, closest point | `trimesh`, Embree |

Record 1k, 100k and 1M sizes, one thread and all threads, with versions and hardware. Publish the losses too.

## 10. Risks

| Risk | Response |
|---|---|
| Blood is pre-alpha and breaks between versions | Pin the version, upgrade in a separate PR, and keep `geo` to simple language features |
| The ownership checker still accepts some unsafe programs | Run ASan in CI and report bugs upstream |
| Blood's float settings change | A CI test compares predicates with the exact oracle on every upgrade |
| Existing libraries are faster | Lead with robustness and packaging, and drop modules that add nothing |
| CDT takes longer than expected | Ship v0.1 with hull and Delaunay only |
| Copying incompatible code | Work from papers. Don't port the `triangle` source, whose license restricts commercial use |

## 11. Open questions

1. Is `blood-geometry` free on PyPI, and are the Blood authors fine with the name?
2. Should duplicate points be merged silently, or reported to the caller?
3. Is a browser demo wanted? It would call the WebAssembly build from JavaScript. Running the Python package in Pyodide is a separate problem and isn't planned.

## 12. First five issues

1. Scaffold the workspace and pin the toolchain
2. Export a NumPy round trip, with a trap test
3. Add a CI job for Linux and macOS
4. Implement `orient2d` with a `rational` oracle
5. Build a wheel and install it in a clean container
