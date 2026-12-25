// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
// Box averages, and minima of masks, of the coarse training stage (coarse_downsample.cu). One thread per destination pixel, one group
// layer per plane; `average_normals` handles the three planes of its pixel at once.
#include "../../core/include/core/gpu_address.slangh"
struct Parameters {
    Ptr<float, Access.Read> source;
    Ptr<float, Access.ReadWrite> destination;
    Ptr<uint8_t, Access.Read> sourceBytes;
    Ptr<uint8_t, Access.ReadWrite> destinationBytes;
    int sourceHeight, sourceWidth, height, width;
    float scaleY, scaleX;
    uint exact; // 2 or 4 where both sides shrink by exactly that much, else 0
    uint padding;
};
[[vk::push_constant]] ConstantBuffer<Parameters> p;

interface IPixels {
    // Whether the pixel takes part in the mean.
    static bool counts(uint64_t index);
    static float value(uint64_t index);
};
struct FloatPixels : IPixels {
    static bool counts(uint64_t index) { return true; }
    static float value(uint64_t index) { return elementAt(p.source, index)[0]; }
};
struct DepthPixels : IPixels {
    // Also false for NaN.
    static bool counts(uint64_t index) {
        const float depth = elementAt(p.source, index)[0];
        return depth > 0.0f && isfinite(depth);
    }
    static float value(uint64_t index) { return elementAt(p.source, index)[0]; }
};
struct BytePixels : IPixels {
    static bool counts(uint64_t index) { return true; }
    static float value(uint64_t index) { return float(uint(elementAt(p.sourceBytes, index)[0])); }
};
struct BoolPixels : IPixels {
    static bool counts(uint64_t index) { return true; }
    static float value(uint64_t index) { return uint(elementAt(p.sourceBytes, index)[0]) != 0u ? 1.0f : 0.0f; }
};
struct FloatMaskPixels : IPixels {
    static bool counts(uint64_t index) { return true; }
    // Negative and non-finite weights are masked out. The exponent test holds under fast math too.
    static float value(uint64_t index) {
        const float weight = elementAt(p.source, index)[0];
        return (asuint(weight) & 0x7f800000u) != 0x7f800000u && weight > 0.0f ? weight : 0.0f;
    }
};

float boxMean<Pixels : IPixels>(int2 pixel, uint plane) {
    const uint64_t layer = uint64_t(plane) * uint64_t(p.sourceHeight) * uint64_t(p.sourceWidth);
    float sum = 0.0f;
    if (p.exact != 0u) {
        const int factor = int(p.exact);
        for (int dy = 0; dy < factor; ++dy) {
            const uint64_t row = layer + uint64_t(pixel.y * factor + dy) * uint64_t(p.sourceWidth) + uint64_t(pixel.x * factor);
            for (int dx = 0; dx < factor; ++dx)
                sum += Pixels::value(row + uint64_t(dx));
        }
        return sum * (1.0f / float(factor * factor));
    }
    const float fy0 = float(pixel.y) * p.scaleY, fy1 = float(pixel.y + 1) * p.scaleY;
    const float fx0 = float(pixel.x) * p.scaleX, fx1 = float(pixel.x + 1) * p.scaleX;
    const int iy0 = max(0, int(floor(fy0))), iy1 = min(p.sourceHeight, int(ceil(fy1)));
    const int ix0 = max(0, int(floor(fx0))), ix1 = min(p.sourceWidth, int(ceil(fx1)));
    float weights = 0.0f;
    for (int iy = iy0; iy < iy1; ++iy) {
        const float wy = min(fy1, float(iy + 1)) - max(fy0, float(iy));
        if (wy <= 0.0f)
            continue;
        const uint64_t row = layer + uint64_t(iy) * uint64_t(p.sourceWidth);
        for (int ix = ix0; ix < ix1; ++ix) {
            const uint64_t index = row + uint64_t(ix);
            if (!Pixels::counts(index))
                continue;
            const float wx = min(fx1, float(ix + 1)) - max(fx0, float(ix));
            if (wx <= 0.0f)
                continue;
            const float w = wy * wx;
            sum += w * Pixels::value(index);
            weights += w;
        }
    }
    return weights > 0.0f ? sum / weights : 0.0f;
}

// The smallest value under the footprint of boxMean, so a masked-out pixel never averages into a coarse one that counts.
float boxMinimum<Pixels : IPixels>(int2 pixel, uint plane) {
    const uint64_t layer = uint64_t(plane) * uint64_t(p.sourceHeight) * uint64_t(p.sourceWidth);
    const float fy0 = float(pixel.y) * p.scaleY, fy1 = float(pixel.y + 1) * p.scaleY;
    const float fx0 = float(pixel.x) * p.scaleX, fx1 = float(pixel.x + 1) * p.scaleX;
    const int iy0 = max(0, int(floor(fy0))), iy1 = min(p.sourceHeight, int(ceil(fy1)));
    const int ix0 = max(0, int(floor(fx0))), ix1 = min(p.sourceWidth, int(ceil(fx1)));
    float smallest = 0.0f;
    bool found = false;
    for (int iy = iy0; iy < iy1; ++iy) {
        if (min(fy1, float(iy + 1)) - max(fy0, float(iy)) <= 0.0f)
            continue;
        const uint64_t row = layer + uint64_t(iy) * uint64_t(p.sourceWidth);
        for (int ix = ix0; ix < ix1; ++ix) {
            if (min(fx1, float(ix + 1)) - max(fx0, float(ix)) <= 0.0f)
                continue;
            const float value = Pixels::value(row + uint64_t(ix));
            smallest = found ? min(smallest, value) : value;
            found = true;
        }
    }
    return smallest;
}

uint64_t destinationIndex(uint3 id) {
    return (uint64_t(id.z) * uint64_t(p.height) + uint64_t(id.y)) * uint64_t(p.width) + uint64_t(id.x);
}
bool outside(uint3 id) { return id.x >= uint(p.width) || id.y >= uint(p.height); }

// Nearest integer, halves to the even one. Box means of bytes often end in exactly one half.
uint nearestEven(float value) {
    const float lower = floor(value);
    const float rest = value - lower;
    const uint base = uint(lower);
    return rest > 0.5f || (rest == 0.5f && (base & 1u) != 0u) ? base + 1u : base;
}

[shader("compute")][numthreads(16, 16, 1)]
void average_float(uint3 id : SV_DispatchThreadID) {
    if (!outside(id))
        elementAt(p.destination, destinationIndex(id))[0] = boxMean<FloatPixels>(int2(id.xy), id.z);
}

[shader("compute")][numthreads(16, 16, 1)]
void average_depth(uint3 id : SV_DispatchThreadID) {
    if (!outside(id))
        elementAt(p.destination, destinationIndex(id))[0] = boxMean<DepthPixels>(int2(id.xy), id.z);
}

[shader("compute")][numthreads(16, 16, 1)]
void average_bytes(uint3 id : SV_DispatchThreadID) {
    if (!outside(id))
        elementAt(p.destinationBytes, destinationIndex(id))[0] =
            uint8_t(nearestEven(clamp(boxMean<BytePixels>(int2(id.xy), id.z), 0.0f, 255.0f)));
}

[shader("compute")][numthreads(16, 16, 1)]
void minimum_float(uint3 id : SV_DispatchThreadID) {
    if (!outside(id))
        elementAt(p.destination, destinationIndex(id))[0] = boxMinimum<FloatMaskPixels>(int2(id.xy), id.z);
}

[shader("compute")][numthreads(16, 16, 1)]
void minimum_bytes(uint3 id : SV_DispatchThreadID) {
    if (!outside(id))
        elementAt(p.destinationBytes, destinationIndex(id))[0] = uint8_t(uint(boxMinimum<BytePixels>(int2(id.xy), id.z)));
}

[shader("compute")][numthreads(16, 16, 1)]
void minimum_bool(uint3 id : SV_DispatchThreadID) {
    if (!outside(id))
        elementAt(p.destinationBytes, destinationIndex(id))[0] = uint8_t(uint(boxMinimum<BoolPixels>(int2(id.xy), id.z)));
}

// The mean normal scaled back to unit length, 0 where it has none.
[shader("compute")][numthreads(16, 16, 1)]
void average_normals(uint3 id : SV_DispatchThreadID) {
    if (outside(id))
        return;
    const int2 pixel = int2(id.xy);
    const float3 mean = float3(boxMean<FloatPixels>(pixel, 0u), boxMean<FloatPixels>(pixel, 1u), boxMean<FloatPixels>(pixel, 2u));
    const float squared = dot(mean, mean);
    const float3 unit = squared > 1e-12f && isfinite(squared) ? mean * rsqrt(squared) : float3(0.0f);
    for (uint plane = 0u; plane < 3u; ++plane)
        elementAt(p.destination, destinationIndex(uint3(id.xy, plane)))[0] = unit[plane];
}
