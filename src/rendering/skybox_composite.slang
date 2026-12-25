// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

// Places the learned skysphere behind a rendered image. The radiance is
// eval_skybox_sh_rgb_with_residual_raw of core/skybox_sh_snapshot.hpp; keep
// both in step.

#include "../core/include/core/gpu_address.slangh"

struct Parameters {
    Ptr<float, Access.Read> source;       // [3,H,W], or RGBA [H,W,4] / [4,H,W] for the float output
    Ptr<float, Access.Read> alpha;        // [H,W], byte output only
    Ptr<float, Access.Read> coefficients; // [K,3]
    Ptr<float, Access.Read> residual;     // [residualHeight,residualWidth,3], optional
    Ptr<uint8_t, Access.ReadWrite> bytes; // [H,W,3]
    Ptr<float, Access.ReadWrite> values;  // [H,W,3] or [3,H,W], as the source
    // Rows of the matrix from camera to sky directions.
    float4 row0;
    float4 row1;
    float4 row2;
    float4 residualEast;  // w: lowest elevation of the residual map
    float4 residualNorth; // w: exposure factor
    float4 residualUp;
    float2 focal;
    float2 center;
    uint2 fullSize;
    uint2 bandSize;
    uint bandOffset;
    uint projection; // 0 pinhole, 1 equirectangular, 2 orthographic
    uint degree;
    uint residualWidth;
    uint residualHeight;
    uint channelsLast;
    uint flipRows;
    uint padding;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

static const float kPi = 3.14159265358979323846;
static const float kHalfPi = 0.5 * kPi;

float3 coefficient(uint k) { return float3(p.coefficients[3 * k], p.coefficients[3 * k + 1], p.coefficients[3 * k + 2]); }

float3 harmonics(float3 d) {
    float3 rgb = 0.5 + coefficient(0) * 0.28209479177387814;
    if (p.degree >= 1) {
        const float c1 = 0.4886025119029199;
        rgb += coefficient(1) * (-c1 * d.y) + coefficient(2) * (c1 * d.z) + coefficient(3) * (-c1 * d.x);
    }
    if (p.degree >= 2) {
        const float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z;
        const float xy = d.x * d.y, yz = d.y * d.z, xz = d.x * d.z;
        rgb += coefficient(4) * (1.0925484305920792 * xy) + coefficient(5) * (-1.0925484305920792 * yz) +
               coefficient(6) * (0.31539156525252005 * (2.0 * zz - xx - yy)) + coefficient(7) * (-1.0925484305920792 * xz) +
               coefficient(8) * (0.5462742152960396 * (xx - yy));
        if (p.degree >= 3) {
            rgb += coefficient(9) * (-0.5900435899266435 * d.y * (3.0 * xx - yy)) +
                   coefficient(10) * (2.890611442640554 * xy * d.z) +
                   coefficient(11) * (-0.4570457994644658 * d.y * (4.0 * zz - xx - yy)) +
                   coefficient(12) * (0.3731763325901154 * d.z * (2.0 * zz - 3.0 * xx - 3.0 * yy)) +
                   coefficient(13) * (-0.4570457994644658 * d.x * (4.0 * zz - xx - yy)) +
                   coefficient(14) * (1.445305721320277 * d.z * (xx - yy)) +
                   coefficient(15) * (-0.5900435899266435 * d.x * (xx - 3.0 * yy));
        }
    }
    return rgb;
}

float3 residualTexel(int x, int y) { return loadFloat3(p.residual, uint64_t(y) * p.residualWidth + uint64_t(x)); }

float3 skyRadiance(float3 d) {
    float3 rgb = harmonics(d);
    if (p.residualWidth == 0 || p.residualHeight == 0) return max(rgb, 0.0);

    const float nadirFadeSpan = 0.3420201433256687; // sin(20 deg)
    const float sinElevation = clamp(dot(d, p.residualUp.xyz), -1.0, 1.0);
    const float3 base = coefficient(0) * 0.28209479177387814 + 0.5;
    const float baseMax = max(base.x, max(base.y, base.z));
    const float nadirGrey = clamp(baseMax, 0.0, 0.20);
    const float lowest = p.residualEast.w;
    const bool fullSphere = lowest <= -kHalfPi;
    if (!fullSphere && sinElevation <= -nadirFadeSpan) return nadirGrey;

    const float elevation = asin(sinElevation);
    const float taperSpan = 0.30;
    const float taperTop = fullSphere ? -kHalfPi : (lowest <= 0.0 ? -0.36 : lowest);
    const float taperBottom = taperTop - taperSpan;
    if (elevation > taperBottom) {
        float fade = 1.0;
        if (elevation < taperTop) {
            const float t = (elevation - taperBottom) / taperSpan;
            fade = t * t * (3.0 - 2.0 * t);
        }
        const float east = dot(d, p.residualEast.xyz);
        const float north = dot(d, p.residualNorth.xyz);
        // atan2(0, 0) is undefined in GLSL; the host math returns 0 there.
        const float azimuth = east == 0.0 && north == 0.0 ? 0.0 : atan2(north, east);
        const int width = int(p.residualWidth), height = int(p.residualHeight);
        const float u = (azimuth + kPi) / (2.0 * kPi) * float(width) - 0.5;
        const float v = clamp((elevation - lowest) / max(kHalfPi - lowest, 1e-4) * float(height - 1), 0.0, float(height - 1));
        const int left = int(floor(u));
        const float fx = u - float(left);
        const int x0 = ((left % width) + width) % width;
        const int x1 = (x0 + 1) % width;
        const int y0 = clamp(int(floor(v)), 0, height - 1);
        const int y1 = min(y0 + 1, height - 1);
        const float fy = v - float(y0);
        rgb += fade * ((1.0 - fx) * (1.0 - fy) * residualTexel(x0, y0) + fx * (1.0 - fy) * residualTexel(x1, y0) +
                       (1.0 - fx) * fy * residualTexel(x0, y1) + fx * fy * residualTexel(x1, y1));
    }
    rgb = max(rgb, 0.0);
    if (!fullSphere && sinElevation < 0.0) {
        float a = saturate(1.0 + sinElevation / nadirFadeSpan);
        a = a * a * (3.0 - 2.0 * a);
        rgb = nadirGrey * (1.0 - a) + a * rgb;
    }
    return rgb;
}

float3 skyAtPixel(uint2 pixel) {
    const uint row = p.bandOffset + pixel.y;
    const float2 full = max(float2(p.fullSize), 1.0);
    const float2 at = float2(pixel.x, p.flipRows != 0 ? float(int(p.fullSize.y) - 1 - int(row)) : float(row)) + 0.5;
    float3 local;
    if (p.projection == 1) {
        const float longitude = (at.x / full.x - 0.5) * (2.0 * kPi);
        const float latitude = (0.5 - at.y / full.y) * kPi;
        local = float3(sin(longitude) * cos(latitude), sin(latitude), -cos(longitude) * cos(latitude));
    } else if (p.projection == 2) {
        local = float3(0.0, 0.0, -1.0);
    } else {
        local = float3((at.x - p.center.x) / max(p.focal.x, 1e-6), (p.center.y - at.y) / max(p.focal.y, 1e-6), -1.0);
    }
    local = normalize(local);
    const float3 direction = normalize(float3(dot(p.row0.xyz, local), dot(p.row1.xyz, local), dot(p.row2.xyz, local)));
    return max(skyRadiance(direction) * p.residualNorth.w, 0.0);
}

float3 over(float3 background, float3 rgb, float alpha) { return background + (rgb - background) * alpha; }

[shader("compute")]
[numthreads(64, 1, 1)]
void compositeSkyBytes(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= p.bandSize.x || tid.y >= p.bandSize.y) return;
    const uint64_t pixels = uint64_t(p.bandSize.x) * p.bandSize.y;
    const uint64_t index = uint64_t(tid.y) * p.bandSize.x + tid.x;
    const float3 rgb = float3(*elementAt(p.source, index), *elementAt(p.source, pixels + index),
                              *elementAt(p.source, 2 * pixels + index));
    const float3 color = over(skyAtPixel(tid.xy), rgb, *elementAt(p.alpha, index));
    const Ptr<uint8_t, Access.ReadWrite> output = rowAt(p.bytes, index, 3);
    for (uint c = 0; c < 3; ++c) output[c] = uint8_t(saturate(color[c]) * 255.0 + 0.5);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void compositeSkyValues(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= p.bandSize.x || tid.y >= p.bandSize.y) return;
    const uint64_t pixels = uint64_t(p.bandSize.x) * p.bandSize.y;
    const uint64_t index = uint64_t(tid.y) * p.bandSize.x + tid.x;
    const uint64_t first = p.channelsLast != 0 ? 4 * index : index;
    const uint64_t step = p.channelsLast != 0 ? 1 : pixels;
    const float3 rgb = float3(*elementAt(p.source, first), *elementAt(p.source, first + step),
                              *elementAt(p.source, first + 2 * step));
    const float3 color = over(skyAtPixel(tid.xy), rgb, saturate(*elementAt(p.source, first + 3 * step)));
    const uint64_t target = p.channelsLast != 0 ? 3 * index : index;
    for (uint c = 0; c < 3; ++c) *elementAt(p.values, target + c * step) = color[c];
}
