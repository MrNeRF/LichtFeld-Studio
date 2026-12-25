// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

// sampleCubeLut() in io/video/cube_lut.cuh, for a planar [3, pixels] image in place.
struct Parameters {
    Ptr<float, Access.ReadWrite> image;
    Ptr<float, Access.Read> lattice; // four floats per point, the last one unused
    uint pixels, groups;
    int size;
    float min_r, min_g, min_b;
    float scale_r, scale_g, scale_b;
    uint padding;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

float3 lattice_point(int index) {
    uint64_t at = uint64_t(index) * 4;
    return float3(p.lattice[at], p.lattice[at + 1], p.lattice[at + 2]);
}

float3 sample_lut(float3 rgb) {
    float3 position = clamp((rgb - float3(p.min_r, p.min_g, p.min_b)) * float3(p.scale_r, p.scale_g, p.scale_b),
                            0.0f, float(p.size - 1));
    int3 cell = min(int3(position), p.size - 2);
    float3 f = position - float3(cell);

    int dx = 1;
    int dy = p.size;
    int dz = p.size * p.size;
    int first, second;
    float high, mid, low;
    if (f.x >= f.y) {
        if (f.y >= f.z) {
            first = dx; second = dx + dy; high = f.x; mid = f.y; low = f.z;
        } else if (f.x >= f.z) {
            first = dx; second = dx + dz; high = f.x; mid = f.z; low = f.y;
        } else {
            first = dz; second = dz + dx; high = f.z; mid = f.x; low = f.y;
        }
    } else if (f.z >= f.y) {
        first = dz; second = dz + dy; high = f.z; mid = f.y; low = f.x;
    } else if (f.z >= f.x) {
        first = dy; second = dy + dz; high = f.y; mid = f.z; low = f.x;
    } else {
        first = dy; second = dy + dx; high = f.y; mid = f.x; low = f.z;
    }

    int corner = cell.x + cell.y * dy + cell.z * dz;
    return (1.0f - high) * lattice_point(corner) + (high - mid) * lattice_point(corner + first) +
           (mid - low) * lattice_point(corner + second) + low * lattice_point(corner + dx + dy + dz);
}

[numthreads(256, 1, 1)]
void applyLut(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint64_t pixels = p.pixels;
    for (uint64_t i = uint64_t(group.x) * 256 + lane; i < pixels; i += uint64_t(p.groups) * 256) {
        float3 rgb = saturate(sample_lut(float3(p.image[i], p.image[pixels + i], p.image[2 * pixels + i])));
        p.image[i] = rgb.r;
        p.image[pixels + i] = rgb.g;
        p.image[2 * pixels + i] = rgb.b;
    }
}
