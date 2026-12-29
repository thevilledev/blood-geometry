#include <metal_stdlib>
using namespace metal;
constant float rad = M_PI_F / 180.f;

// All distances are in equatorial Earth radii. Intersect each camera ray
// with the WGS84 ellipsoid, then shade the hit and sample the offline atlas.
kernel void globe(device const float4 *atlas [[buffer(0)]],
                  device packed_uchar3 *pixels [[buffer(1)]],
                  constant float *params [[buffer(2)]],
                  uint2 cell [[thread_position_in_grid]],
                  uint2 size [[threads_per_grid]]) {
    float scale = params[0], dx = params[1], dy = params[2];
    float lon = params[3], lat = params[4] * rad;
    float spacing = params[5], brightness = params[6];
    int cols = int(params[7]), rows = cols / 2;
    uint id = cell.y * size.x + cell.x;
    float2 xy = ((float2(cell) + 0.5f - 0.5f * float2(size)) * float2(1, -1) - float2(dx, dy)) / scale;

    // In the meridian plane rotate screen up and depth to ECEF X and Z.
    // Solve A * depth^2 + 2 * B * depth + C = 0 for the front surface.
    float s = sin(lat), c = cos(lat);
    constexpr float polar2 = 0.99330562f;
    constexpr float k = 1.f / polar2 - 1.f;
    float A = 1 + k*s*s, B = k*s*c*xy.y;
    float C = dot(xy, xy) - 1 + k*c*c*xy.y*xy.y;
    float discr = B*B - A*C;
    if (discr < 0) {
        float halo = exp(-34 * max(0.f, length(xy) - 1));
        pixels[id] = uchar3(float3(5, 10, 21) + halo * float3(15, 81, 151));
        return;
    }
    float depth = (sqrt(discr) - B) / A;
    float x = depth*c - xy.y*s, z = depth*s + xy.y*c;
    float east = lon + atan2(xy.x, x) / rad;
    float north = atan2(z, polar2 * length(float2(x, xy.x))) / rad;
    float u = (east + 180) * (cols / 360.f) - 0.5f;
    int i = (int(floor(u)) % cols + cols) % cols;
    int v = clamp(int((90 - north) * (rows / 180.f)), 0, rows - 1);
    float4 land = mix(atlas[v*cols+i], atlas[v*cols+(i+1)%cols], fract(u));
    float3 p = float3(xy, depth);
    float sun = dot(p, float3(-0.73, 0.42, 0.51));
    float light = 0.12 + 0.95 * sqrt(saturate(sun + 0.13));
    float rim = powr(max(0.f, 1-depth), 3.f) * (0.45f + light);
    float glint = powr(saturate(dot(p, float3(-0.42, 0.24, 0.875))), 38.f);
    float3 rgb = land.xyz * light + rim * float3(63, 154, 245) + glint * land.w * float3(55, 86, 74);
    if (spacing > 0) {
        float2 t = float2(east, north) / spacing;
        float2 d = abs(t - round(t));
        rgb += max(0.f, 1 - min(d.x, d.y) * scale * spacing * rad) * float3(62, 85, 93);
    }
    pixels[id] = uchar3(clamp(rgb * brightness, 0.f, 255.f)) & uchar3(252);
}
