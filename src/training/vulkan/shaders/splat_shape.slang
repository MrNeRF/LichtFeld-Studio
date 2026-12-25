/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// Limits the longest and the shortest axis of every splat against the middle one and stops the momentum that would push
// a limited axis back out (enforce_elongation_scales_kernel). A group takes one block of packed moments.
#include "../../../core/include/core/gpu_address.slangh"
#include "shape_limits.slangh"

struct Push {
    // Bool masks, optional; a row past the end of one is not marked.
    uint64_t scales, frozen, deleted, skip, flatSkip;
    // 16-bit joint moments with one float4 of bounds per block, or float first moments; either may be 0.
    uint64_t packed, bounds, moments;
    uint count, firstBlock;
    uint frozenCount, deletedCount, skipCount, flatSkipCount;
    float logElongation, logThickness;
};
typedef ConstantBuffer<Push, Std430DataLayout> Parameters;
[[vk::binding(0, 0)]] Parameters parameters;

static const uint kBlock = 256;
groupshared uint limitedRows, stoppedRows, largestU, largestS; // the largest values as the bits of a float >= 0

bool flagAt(uint64_t mask, uint count, uint row) {
    return mask != 0 && row < count && elementAt<uint8_t>(mask, row)[0] != 0;
}
float2 decodeCell(uint word, float4 bounds) {
    return float2(qDecode(word & 0xffff, bounds.x, bounds.y, 16), qDecode(word >> 16, bounds.z, bounds.w, 16));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group: SV_GroupID, uint thread: SV_GroupIndex) {
    const Push p = parameters;
    const uint block = p.firstBlock + group.x, row = block * kBlock + thread;
    if (thread == 0) {
        limitedRows = 0;
        stoppedRows = 0;
        largestU = 0;
        largestS = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint upper = 0, lower = 0;
    if (row < p.count && !flagAt(p.frozen, p.frozenCount, row) && !flagAt(p.deleted, p.deletedCount, row) &&
        !flagAt(p.skip, p.skipCount, row)) {
        const Ptr<float, Access.ReadWrite> scale = rowAt<float>(p.scales, row, 3);
        const float3 s = float3(scale[0], scale[1], scale[2]);
        if (all((asuint(s) & 0x7f800000) != 0x7f800000)) {
            const ShapeLimits limits = shapeLimits(s, p.logElongation, p.logThickness, flagAt(p.flatSkip, p.flatSkipCount, row));
            upper = limits.upper;
            lower = limits.lower;
            if (upper != 0)
                scale[firstbitlow(upper)] = limits.cap;
            if (lower != 0)
                scale[firstbitlow(lower)] = limits.floor;
        }
    }
    if (p.moments != 0 && (upper | lower) != 0) {
        const Ptr<float, Access.ReadWrite> moment = rowAt<float>(p.moments, row, 3);
        if (upper != 0)
            moment[firstbitlow(upper)] = qMax(moment[firstbitlow(upper)], 0.0f);
        if (lower != 0)
            moment[firstbitlow(lower)] = qMin(moment[firstbitlow(lower)], 0.0f);
    }
    if (p.packed == 0)
        return;
    if ((upper | lower) != 0)
        InterlockedOr(limitedRows, 1);
    GroupMemoryBarrierWithGroupSync();
    if (limitedRows == 0)
        return;

    const Ptr<float, Access.ReadWrite> stored = rowAt<float>(p.bounds, block, 4);
    const float4 from = float4(stored[0], stored[1], stored[2], stored[3]);
    if (any((asuint(from) & 0x7f800000) == 0x7f800000) || all(from == 0))
        return;
    const Ptr<uint, Access.ReadWrite> cells = rowAt<uint>(p.packed, row, 3);
    // Under value -= step a negative first moment pushes a log scale up, a positive one down.
    uint stopUpper = 0, stopLower = 0;
    [unroll] for (uint a = 0; a < 3; ++a) {
        const uint bit = 1u << a;
        if (((upper | lower) & bit) == 0)
            continue;
        const float2 us = decodeCell(cells[a], from);
        if (decodeMV(us).y > 0) {
            if ((upper & bit) != 0 && us.x < 0)
                stopUpper |= bit;
            else if ((lower & bit) != 0 && us.x > 0)
                stopLower |= bit;
        }
    }
    const uint stopped = stopUpper | stopLower;
    if (from.y - from.x >= 1e-15f && from.x <= 0 && from.y >= 0) {
        [unroll] for (uint a = 0; a < 3; ++a)
            if ((stopped & (1u << a)) != 0)
                cells[a] = (cells[a] & 0xffff0000u) | stoppedCode(from.xy, (stopUpper & (1u << a)) != 0);
        return;
    }

    // No code of these bounds stands for zero: the block gets new ones around it.
    if (stopped != 0)
        InterlockedOr(stoppedRows, 1);
    GroupMemoryBarrierWithGroupSync();
    if (stoppedRows == 0)
        return;
    float2 us[3];
    float2 largest = 0;
    if (row < p.count) {
        [unroll] for (uint a = 0; a < 3; ++a) {
            const float2 value = decodeCell(cells[a], from);
            us[a] = float2((stopped & (1u << a)) != 0 ? 0.0f : value.x, max(value.y, 0.0f));
            largest = max(largest, abs(us[a]));
        }
    }
    InterlockedMax(largestU, asuint(largest.x));
    InterlockedMax(largestS, asuint(largest.y));
    GroupMemoryBarrierWithGroupSync();
    const float2 most = float2(asfloat(largestU), asfloat(largestS));
    float4 to = 0;
    if (most.x > 0 || most.y > 0) {
        const float reach = max(most.x * (32768.0f / 32767.0f), 1e-4f);
        to = float4(-reach, reach * (32767.0f / 32768.0f), 0, max(most.y, 1e-4f));
    }
    if (thread == 0) {
        [unroll] for (uint i = 0; i < 4; ++i)
            stored[i] = to[i];
    }
    if (row >= p.count)
        return;
    const float span = to.y - to.x;
    [unroll] for (uint a = 0; a < 3; ++a) {
        uint code = qCode(us[a].x, to.x, to.y, 16);
        const float decoded = to.x + span * (float(code) * (1.0f / 65535.0f));
        if ((stopUpper & (1u << a)) != 0 && decoded < 0 && code < 65535)
            ++code;
        else if ((stopLower & (1u << a)) != 0 && decoded > 0 && code > 0)
            --code;
        cells[a] = code | (qCode(us[a].y, to.z, to.w, 16) << 16);
    }
}
