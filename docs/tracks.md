# Sample trajectories and find encounters

A track uses at least two strictly increasing timestamps and an aligned
array of Cartesian positions in 2D or 3D. Use one time origin, frame and
unit system. Times and coordinates are finite with magnitude at most
1e60. Interpolate linearly inside the sampled domain. Estimate velocity
and acceleration with a local quadratic through three consecutive points,
using one-sided triples at the ends. Two samples give a constant velocity.

Encounter queries accept distinct time grids and require a shared time
domain. They sweep the two grids together, minimizing separation on each
linear segment. A shared endpoint alone counts. The earliest minimizer
wins ties. Intervals are closed, with isolated contacts [t, t]. Adjacent
intervals are merged. These are geometric measurements on the piecewise
linear paths, so increase the sampling frequency for curved motion.

## Binding layout

Use `resample_track(times, positions, queries)`, `track_derivatives(times,
positions)`, `closest_approach(t, p, s, q)` and `encounter_intervals(t, p,
s, q, radius)`. The first pair of each track is timestamps and coordinates.
Queries retain their shape followed by a coordinate axis. Derivatives
return separate velocity and acceleration matrices. Closest approach
returns time and distance. Interval rows are start and end times.

The C functions use double slices, uint32 dimension, and uint64 info.

- `geo_resample_track(t,p,dim,queries,out,info)` writes one point per query.
- `geo_track_derivatives(t,p,dim,out,info)` interleaves velocity and
  acceleration vectors per timestamp.
- `geo_encounters(t,p,s,q,dim,radius,out,info)` writes the closest time
  and distance followed by interval pairs. Allocate 2*(len(t)+len(s))
  doubles at most or pass an empty output for the required size.

On success or short output info[0] counts doubles. Invalid tracks and
nonoverlapping domains return ERR_RANGE.
