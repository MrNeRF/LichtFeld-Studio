/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// Photometric stages without a window: 2 the loss over the partial sums, 4 the L1 loss, 6 an error map from a map.
[SpecializationConstant] const uint operation = 0;
struct Params {
    uint64_t corrected, raw, target, mask, error, partials;
    uint64_t ssim, cs, grad, gradRaw, sums, normalizer;
    uint count, channels, height, width, batch, stage, path, targetByte;
    uint maskByte, validPadding, partialStride, flags;
    float weight, denominator;
};
[[vk::binding(0, 0)]] ConstantBuffer<Params, Std430DataLayout> parameters;
static const uint kErrorSquare = 2, kGpuDenominator = 4;
static const uint stage = operation & 7u;
static const bool masked = (operation >> 3u) >= 4;
groupshared float2 tree[256];

float readFloat(uint64_t address, uint i) { return ((Ptr<float, Access.Read>)address)[i]; }
void writeFloat(uint64_t address, uint i, float v) { ((Ptr<float, Access.ReadWrite>)address)[i] = v; }
float targetAt(Params p, uint i) {
    return p.targetByte != 0 ? float(((Ptr<uint8_t, Access.Read>)p.target)[i]) * (1.0f / 255.0f) : readFloat(p.target, i);
}
// Sum over the group, in the same order on every device; valid in lane 0.
float2 groupSum(float2 value, uint lane) {
    tree[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128; stride > 0; stride /= 2) {
        if (lane < stride)
            tree[lane] += tree[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    return tree[0];
}

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 groups = spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
    Params p = parameters;
    const uint first = gid.x * 256 + lane, step = groups.x * 256;
    if (stage == 2) {
        float2 sum = float2(0.0f);
        for (uint i = lane; i < p.count; i += 256)
            sum += float2(readFloat(p.sums, i), masked ? readFloat(p.sums, p.count + i) : 0.0f);
        sum = groupSum(sum, lane);
        if (lane != 0)
            return;
        float normalizer = p.denominator;
        if (masked) {
            if ((p.flags & kGpuDenominator) != 0)
                normalizer = readFloat(p.normalizer, 0);
            else {
                if (normalizer <= 0.0f)
                    normalizer = sum.y * float(p.batch) * float(p.channels) + 1e-8f;
                writeFloat(p.normalizer, 0, normalizer);
            }
        }
        writeFloat(p.grad, 0, sum.x / normalizer);
    } else if (stage == 4) {
        float sum = 0.0f;
        for (uint i = first; i < p.count; i += step) {
            const float a = readFloat(p.corrected, i), t = targetAt(p, i);
            sum += abs(a - t);
            writeFloat(p.grad, i, sign(a - t) / float(p.count));
        }
        const float2 total = groupSum(float2(sum, 0.0f), lane);
        if (lane == 0)
            writeFloat(p.sums, gid.x, total.x);
    } else if (stage == 6) {
        const uint pixels = p.width * p.height;
        for (uint i = first; i < pixels; i += step) {
            float sum = 0.0f;
            for (uint channel = 0; channel < p.channels; ++channel)
                sum += readFloat(p.ssim, channel * pixels + i);
            const float error = max(1 - sum / float(p.channels), 0.0f);
            writeFloat(p.error, i, (p.flags & kErrorSquare) != 0 ? error * error : error);
        }
    }
}
