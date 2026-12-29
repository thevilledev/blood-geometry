# Ellipsoid coordinates and geodesics

Specify an ellipsoid as (semi-major axis in metres, flattening).
WGS84 uses (6378137, 1/298.257223563) and is the Python default.
Flattening can range from zero (sphere) to 0.02. Longitude comes
before latitude, in degrees. Heights are relative to the ellipsoid.
The inverse excludes points within a*f*(2-f)/(1-f) of the centre.
On the rotation axis longitude is zero. ENU and NED use a geodetic
origin, with local up along the ellipsoid normal. NED means north,
east, down in metres.

The [Vincenty equations](https://www.ngs.noaa.gov/PUBS_LIB/inverse.pdf)
return distance and initial azimuth clockwise from north in degrees.
Coincident endpoints give two zeros. Antipodal endpoints have no
unique bearing, and near-antipodal cases may fail to converge. Both
are reported as domain errors. Truncation error increases with flattening.

## Array interface

The last axes below describe one item. Leading axes broadcast. Each C
function accepts packed input rows in the listed order, output rows and
the usual eight-slot info buffer. All components are doubles in row-major
order. See [the batch conventions](transforms.md#batch-conventions).

| Python function | Input fields | Result shape | C export |
|---|---|---|---|
| `geodetic_to_cartesian` | points 3, ellipsoid 2 | 3 | `geo_geodetic_to_cartesian` |
| `ecef_to_geodetic` | xyz 3, ellipsoid 2 | 3 | `geo_ecef_to_geodetic` |
| `geodesic_inverse` | start 2, end 2, ellipsoid 2 | 2 | `geo_geodesic_inverse` |
| `geodesic_destination` | start 2, bearing scalar, distance scalar, ellipsoid 2 | 2 | `geo_geodesic_destination` |
| `enu_to_ecef` | points 3, origin 3, ellipsoid 2 | 3 | `geo_enu_to_ecef` |
| `ned_to_ecef` | points 3, origin 3, ellipsoid 2 | 3 | `geo_ned_to_ecef` |
| `ecef_to_ned` | points 3, origin 3, ellipsoid 2 | 3 | `geo_ecef_to_ned` |
| `cartesian_to_enu` | points 3, origin 3, ellipsoid 2 | 3 | `geo_cartesian_to_enu` |
