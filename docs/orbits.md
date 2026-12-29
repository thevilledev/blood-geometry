# Two-body orbits and frames

Use a right-handed, body-centred inertial frame. Each state holds
(x, y, z, vx, vy, vz) at a known epoch. Pass elapsed time from that
epoch and a positive gravitational parameter in length³/time². The
caller chooses consistent units and time scale. There is no implicit
Earth model, time conversion, drag or perturbation.

The element order is semi-latus rectum p, eccentricity e, inclination,
ascending node longitude, argument of periapsis and true anomaly. Angles
are radians. Use p = a*(1−e²) for nonparabolic conics. Equatorial states
use node zero, circular states use argument zero (threshold 1e-14).
Apsides are centre distances. The apoapsis is infinite for e >= 1.

Propagation uses the [universal Kepler equation](https://orbital-mechanics.space/time-since-periapsis-and-keplers-equation/universal-variables/)
with a bracketed solve, series near the parabolic limit, and period
reduction for elliptic motion. Degenerate radial states, invalid elements
and failed solves are rejected. Numerical errors grow near collisions
and for very long propagation times. Check conservation for your scales.

The RTN matrix maps relative inertial vectors to radial, transverse
and normal components. The body-fixed transformation assumes a common
origin and a rotation around +Z. Supply the rotation angle and angular
rate at the state epoch. Both position and velocity are transformed,
including the angular-rate term. No Earth-orientation data are inferred.

## Sampling one orbit

Pass one six-component state, an array of elapsed times and a scalar
`mu` to `propagate_two_body`. The output shape is `elapsed.shape + (6,)`.
The binding prepares the orbit once and splits samples across
the [native worker pool](c-abi.md#threads). Times can repeat or arrive
out of order. Each block starts from an independent solve, so errors
do not accumulate from one block to the next. Batched states and gravitational
parameters still follow the broadcasting rules below.

The C export `geo_propagate_two_body_series(state, times, mu, out, info)`
takes six doubles, a slice of times, one scalar double, six output doubles
per time and the usual eight-slot info buffer. All slices use pointer and
element-count pairs. Both propagation exports use the same return codes
and preserve the output buffer on failure. Nonfinite coordinates refer to
the flattened logical rows `[x,y,z,vx,vy,vz,time,mu]` even when the state
and gravitational parameter are shared. Domain errors identify the first
failing row in input order.

### Repeated times

For a single state and scalar `mu`, the independent solver can reuse the
last NumPy time array's Kepler terms. This applies to `dense=False` and
to automatic calls routed to that solver. A grid uses four doubles per time
plus two for the orbit. Python retains at most 32 MiB for this operation,
starting at 256 samples. It releases the grid when the array dies or
another grid replaces it. Every call checks the normalized time and
orbit parameters bitwise, then computes new positions and velocities.
Mismatching chunks fall back to independent solves. No states are saved.

C callers can prepare the same opaque buffer with
`geo_orbit_grid_scratch(state, times, mu, grid, info)`. Pass exactly
`2 + 4*N` doubles, unmodified and within the same build, to
`geo_propagate_two_body_grid_scratch(state, times, mu, grid, out, info)`.
On success both return the sample count in `info[0]`. The latter sets
`info[1]` to 1 if it retried any chunks, otherwise 0. Discard failed
scratch outputs. A successful grid build only guarantees the scalar
solves succeeded. Individual states can still be out of range.

### Dense sampling

The Python default (`dense=None`) checks three windows of 32 times at the
start, middle and end. On a mild ellipse with closely spaced samples it
tries local Taylor expansions. Otherwise it uses the independent solver.

- Pass `dense=False` for the previous default's bitwise results. Use it
  when changing the order or grouping of times must preserve every bit.
- Pass `dense=True` to try dense blocks even on a mixed grid. Each block
  still has to pass the same checks.

Each block solves its middle sample independently. A seventh-degree
Taylor expansion of position and velocity covers offsets up to 1/128 of
the initial dynamical time, `sqrt(norm(r)**3 / mu)`. For wider blocks,
degree 15 covers offsets up to 0.08 dynamical times. Every offset is
checked. At the farthest offset another independent solve checks each
component within 5 × 10⁻¹⁴ times the initial radius or characteristic
speed, `sqrt(mu / norm(r))`. This is a local check at one sample.
The [release test](../bench/orbit_grid_releases.json) checks all samples.

Rejected blocks shrink or fall back to independent solves. Fewer than 32
times, batched states, open orbits and unsupported grids use independent
solves. Both modes return the input state at zero. Arrays keep their
shape, order and float64 dtype. Taylor results can vary slightly with
the grouping of samples.

The optional C export `geo_orbit_dense_candidate(state, times, mu, info)`
writes the dispatch hint (0 or 1) to `info[0]`. Always check the selected
solver's return code. `geo_propagate_two_body_dense_scratch` takes the
same arguments as `geo_propagate_two_body_series`. Discard its output
on any failure. The original C exports retain independent solves.
Older libraries without the hint use independent solves by default.

## Array interface

The last axes below describe one item. Leading axes broadcast. Each C
function accepts packed input rows in the listed order, output rows and
the usual eight-slot info buffer. All components are doubles in row-major
order. See [the batch conventions](transforms.md#batch-conventions).

| Python function | Input fields | Result shape | C export |
|---|---|---|---|
| `elements_to_state` | elements 6, mu scalar | 6 | `geo_elements_to_state` |
| `state_to_elements` | state 6, mu scalar | 6 | `geo_state_to_elements` |
| `propagate_two_body` | state 6, elapsed scalar, mu scalar | 6 | `geo_propagate_two_body` |
| `orbital_apsides` | p scalar, eccentricity scalar | 2 | `geo_orbital_apsides` |
| `rtn_matrix` | state 6 | 3x3 | `geo_rtn_matrix` |
| `inertial_to_fixed` | state 6, angle scalar, rate scalar | 6 | `geo_inertial_to_fixed` |
| `fixed_to_inertial` | state 6, angle scalar, rate scalar | 6 | `geo_fixed_to_inertial` |

## Paired frame rotations

When each state has its own angle and the rate is scalar, the Python
binding can pass the arrays directly. Other shapes and older libraries
use packed rows. Both directions preserve the scalar arithmetic.

`geo_rotating_scratch(inverse, states, angles, rate, out, info)` takes a
`uint32_t` direction (0 for inertial to fixed, 1 for the inverse), six
doubles per state, one angle per state and a single double rate. Pass
each slice as a pointer and an element count. As with other
[scratch exports](c-abi.md#rules), discard the output on any failure.
Error positions follow the packed rows above.

For repeated NumPy angle arrays of at least 256 elements, Python can
retain one read-only grid of sines, cosines and angle bits up to 32 MiB.
Both directions share it. A weak reference releases it when the input
array dies. Each call checks the angles bitwise and computes new states
using the current rate. Changed chunks use the ordinary rotation kernel.

C callers can prepare a grid with
`geo_rotation_grid_scratch(angles, grid, info)` and pass exactly three
doubles per angle to
`geo_rotating_grid_scratch(inverse, states, angles, rate, grid, out, info)`.
The grid is opaque and must remain unmodified. Keep it within one build.
On success `info[0]` gives the row count. The second call sets `info[1]`
to 1 if any chunk needed a retry, otherwise 0. Discard failed outputs.
