# Visibility and sensor coverage

Supply positions and directions in the same body-fixed frame. For ground
tracks, transform inertial states with the rotation at each epoch and pass
the resulting XYZ positions to ecef_to_geodetic. Observer origins use
longitude, latitude in degrees and height in metres. Look angles return
azimuth clockwise from north, elevation above the horizon (degrees)
and slant range. Azimuth at zenith and nadir is defined as zero.

For a triaxial body, axes are three positive semi-axis lengths. The origin
is its centre. Line of sight tests the closed segment against the interior.
Tangency is visible within a 2e-15 tolerance in normalized radius.
A segment to a light source gives a point-source eclipse test.

Ground intercepts return XYZ, or NaN triples on misses. For a circular
sensor, sample the cone edge at clock angles in [0, 2π). The half-angle
is in [0, π/2), in radians. A missed rim ray is clipped at the visible
limb in its meridian. The observer must be outside and the sensor axis
must hit the surface. Partial coverage with an off-body centre is rejected.
Samples form an open ring in clock order. Convert them to an appropriate
local plane before polygon operations.

Windows linearly interpolate a sampled scalar such as elevation, retaining
closed intervals at or above a threshold. They cannot detect an event
between samples that both lie on the same side of the threshold.

## Array interface

The last axes below describe one item. Leading axes broadcast. Each C
function accepts packed input rows in the listed order, output rows and
the usual eight-slot info buffer. All components are doubles in row-major
order. See [the batch conventions](transforms.md#batch-conventions).

| Python function | Input fields | Result shape | C export |
|---|---|---|---|
| `line_of_sight` | start 3, end 3, axes 3 | scalar | `geo_line_of_sight` |
| `look_angles` | origin 3, target 3, ellipsoid 2 | 3 | `geo_look_angles` |
| `ground_intercept` | origin 3, direction 3, axes 3 | 3 | `geo_ground_intercept` |
| `footprint_boundary` | origin 3, direction 3, axes 3, half_angle scalar, clock scalar | 3 | `geo_footprint_boundary` |

The packed C line-of-sight result is 1.0 for visible or 0.0 for blocked.
Call `geo_footprint_boundary` with repeated rows at equally spaced
clock angles for the ring returned by `sensor_footprint`. The function
`geo_visibility_windows(times,values,threshold,out,info)` takes two
equal-length double slices and a scalar double. Reserve twice the sample
count in doubles. Read info[0] doubles as pairs.

## One observer and many targets

For a single start and axes of shape `(3,)`, `line_of_sight` returns a
boolean array with the leading shape of the targets.
Earlier libraries still use the packed export.

The C export `geo_line_of_sight_shared(start, targets, axes, out, info)`
takes pointer and element-count pairs. Supply three doubles for the
observer, interleaved triples for the targets and three positive doubles
for the ellipsoid axes. Reserve **one unsigned byte per target** for
`out` (1 for visible, 0 for blocked). The eight-slot info buffer reports
a target count on success, a byte count on short output, a packed index
for nonfinite input or a row for domain errors. Errors leave the supplied
mask untouched.

## Per-row observers, targets and ellipsoids

Use matching leading shapes for paired samples or broadcast along any
leading axis. For example, observers and axes of shape `(m, 1, 3)` with
targets of shape `(1, n, 3)` give an `(m, n)` boolean mask.

The C export `geo_line_of_sight_broadcast` accepts starts, targets,
axes, shapes, out and info in that order. Reserve one unsigned byte per
result and follow the [broadcast conventions](c-abi.md#broadcast-batches).
