# Project a track and clip it to tiles

Use longitude first and latitude second, both in degrees. Projected x is
east and y is north, in metres. Inputs can have arbitrary leading dimensions.
Longitude must be in [−180°, 180°]. Both endpoints are preserved. There is
no implicit wrapping or clamping.

```python
import blood_geometry as bg

xy = bg.lonlat_to_mercator([[24.9384, 60.1699]])
print(xy)  # approximately [[2776130, 8437662]]
print(bg.mercator_to_lonlat(xy))
```

[Web Mercator](https://proj.org/en/stable/operations/projections/webmerc.html)
here is restricted to the square XYZ world. The latitude limit is
±85.0511287798066°. The inverse accepts x and y up to ±20037508.342789244 m.
For arbitrary coordinate systems use pyproj with `always_xy=True`. Choose
a suitable local projection for ground distances or area measurements.

## Split first, then project

The [date-line example](../examples/date_line.py) crosses between XYZ tiles
4/15/7 and 4/0/7. Run `python examples/date_line.py` with the installed wheel.
Install matplotlib and append `--plot tiles.png` to draw both tiles.

1. Pass directed segments of shape `(n, 2, 2)` to `split_antimeridian`.
   It returns `(offsets, parts)`. Retrieve the pieces of segment i with
   `parts[offsets[i]:offsets[i+1]]`. Longitudes more than 180° apart use
   the shorter span across the date line. Crossings interpolate latitude
   linearly in degrees, without geodesic corrections.
2. Project the pieces with `lonlat_to_mercator`. Call `tile_bounds(z, x, y)`
   for west, south, east and north in metres. Zoom runs from 0 to 30. Columns
   increase east and rows increase south, from zero to 2**z − 1.
3. `clip_lines(projected, bounds)` returns one clipped segment per row and
   a boolean mask. Misses have NaN endpoints and corner contacts return a
   point twice. Rectangles are closed, so shared edges can appear on both
   tiles. Inputs follow the [planar coordinate limits](robustness.md).

## Local 3D frames

`geodetic_to_ecef` converts WGS84 longitude, latitude and ellipsoidal height
in metres to Earth-centred XYZ metres. Latitude can reach ±90°.
`ecef_to_enu(xyz, origin)` expresses those points in metres east, north
and up from a geodetic origin. Pass the origin as one longitude, latitude,
height triple. Heights and XYZ coordinates must be finite and at most
1e60 m in magnitude. See [PROJ topocentric conversion](https://proj.org/en/stable/operations/conversions/topocentric.html).

## C interface

Use the [standard slice ABI](c-abi.md). Values are doubles unless indicated.
The conversion calls take `(rows, out, info)` with equal input and output
lengths. `geo_lonlat_to_mercator` and `geo_mercator_to_lonlat` use pairs,
`geo_geodetic_to_ecef` uses triples and `geo_ecef_to_enu` takes an extra
origin triple immediately after rows. On success `info[0]` is the row count.
Invalid coordinates report their flat position. A short output reports
the required number of doubles.

- `geo_tile_bounds(z, x, y, out, info)` takes three uint32 scalars and
  writes four doubles. Invalid addresses give `ERR_RANGE`.
- `geo_split_antimeridian(lines, parts, counts, info)` takes four doubles
  per segment. Reserve two four-double parts and one uint64 count per
  input. Read only the first count parts for each row.
- `geo_clip_lines(lines, bounds, out, valid, info)` takes four bounds and
  writes four doubles and an int8 hit flag per segment. Inverted bounds
  return `ERR_BOUNDS`.

The two segment functions return the input row count in `info[0]` or, for
`ERR_OUTPUT`, the necessary scalar capacities in `info[0]` and `info[1]`.
