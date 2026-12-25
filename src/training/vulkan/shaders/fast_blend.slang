/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// Front-to-back blend of the Fast forward for 32-lane subgroups (kFastQuadrants), as blend_quadrant_cu in
// kernels_forward.cuh does it. Four groups cover a 16x16 tile. Each owns a band of 16x4 pixels, two regions of 8x4 with
// a subgroup each, and stops once its own pixels are opaque. The tile lists stay as they are: every entry has a byte in
// p.contributors with a bit per region that blended it, from which fast_walk.slang picks its splats, and a splat that
// any region blended is flagged in the spent tile counts for the projection backward. fast_forward.slang keeps the
// blend for other subgroup sizes.
#include "fast_common.slangh"
[SpecializationConstant] const uint fastStage = 0;
[[vk::binding(0, 0)]] ConstantBuffer<FastPush, Std430DataLayout> parameters;

static const uint kThreads = 64, kChunks = kThreads / 32;
static const bool kNormal = (fastStage & (1u << 15)) != 0, kDepth = (fastStage & (1u << 16)) != 0;
static const bool kSideChannels = kNormal || kDepth;

// The next 64 entries of the list: {centre, opacity, red}, {conic scaled to base 2, green}, {regions of this group that
// its box touches, blue} and {depth, normal}.
groupshared float4 stagedGeometry[kThreads], stagedConic[kThreads], stagedSide[kSideChannels ? kThreads : 1u];
groupshared uint2 stagedMeta[kThreads];
// Entries that a region blended, 32 to a word, and whether it has pixels left.
groupshared uint chunkBlended[kChunks * 2], regionLive[2];

void blend(FastPush p, uint tile, uint band, uint thread) {
    const uint lane = WaveGetLaneIndex(), side = thread / 32;
    const uint regionX = (tile % p.gridWidth) * 2, regionY = (tile / p.gridWidth) * 4 + band;
    const uint x = (regionX + side) * 8 + lane % 8, y = regionY * 4 + lane / 8;
    const bool inside = x < p.width && y < p.height;
    // Both rows of a pair are evaluated from the upper one, as the backward does it.
    const float centerX = float(x) + 0.5f, centerY = float(y & ~1u) + 0.5f, odd = float(y & 1);
    // A pixel is done once less than kOpaque of the light behind it is left, and one outside the image from the start.
    static const float kOpaque = 1e-4f;
    float T = inside ? 1 : 0, depth = 0;
    float3 rgb = 0, normal = 0;
    uint last = 0;
    const uint begin = readOnlyUint(p.ranges, tile * 2), end = readOnlyUint(p.ranges, tile * 2 + 1);
    // Batches start at a multiple of four entries, so that a word of coverage belongs to one batch.
    for (uint batch = begin & ~3u; batch < end; batch += kThreads) {
        const uint at = batch + thread;
        const bool listed = at >= begin && at < end;
        uint work = 0, regions = 0;
        if (listed) {
            work = readOnlyUint(p.values, at);
            const float4 centre = centreRecord(p, work);
            const TileBox box = unpackBox(asuint(centre.zw));
            if (box.ymin <= regionY && box.ymax > regionY)
                regions = (box.xmin <= regionX && box.xmax > regionX ? 1u : 0u) | (box.xmin <= regionX + 1 && box.xmax > regionX + 1 ? 2u : 0u);
            if (regions != 0) {
                const float4 shape = readOnly<float4>(attributeRow(p, work)), colour = readOnly<float4>(attributeRow(p, work) + 16);
                const float3 shown = clamp(colour.xyz, float3(0), float3(4));
                stagedGeometry[thread] = float4(centre.xy, shape.w, shown.x);
                stagedConic[thread] = float4(scaledConic(shape.xyz), shown.y);
                stagedMeta[thread].y = asuint(shown.z);
                if (kSideChannels)
                    stagedSide[thread] = float4(colour.w, kNormal ? readOnly<float4>(normalRow(p, work)).xyz : float3(0));
            }
        }
        stagedMeta[thread].x = regions;
        GroupMemoryBarrierWithGroupSync();
        for (uint chunk = 0; chunk < kChunks; ++chunk) {
            uint walk = 0, blended = 0;
            if (WaveActiveAnyTrue(T >= kOpaque))
                walk = WaveActiveBallot(((stagedMeta[chunk * 32 + lane].x >> side) & 1) != 0).x;
            while (walk != 0) {
                const uint selected = firstbitlow(walk), slot = chunk * 32 + selected;
                walk &= walk - 1;
                const float dx = stagedGeometry[slot].x - centerX, dy = stagedGeometry[slot].y - centerY - odd;
                const float opacity = stagedGeometry[slot].z;
                const float power = splatExponent(stagedConic[slot].xyz, dx, dy);
                // Below 2^-8 no splat of opacity one or less is blended.
                if (T < kOpaque || (power < -8.0f && opacity <= 1.0f))
                    continue;
                const float unclamped = opacity * exp2(power);
                if (!(unclamped >= 1.0f / 255))
                    continue;
                const float alpha = min(unclamped, 0.999f), weight = T * alpha;
                rgb += weight * float3(stagedGeometry[slot].w, stagedConic[slot].w, asfloat(stagedMeta[slot].y));
                if (kDepth)
                    depth += weight * stagedSide[slot].x;
                if (kNormal)
                    normal += weight * stagedSide[slot].yzw;
                T *= 1 - alpha;
                last = batch + slot - begin + 1;
                blended |= 1u << selected;
            }
            blended = WaveActiveBitOr(blended);
            if (lane == 0)
                chunkBlended[chunk * 2 + side] = blended;
        }
        const bool open = WaveActiveAnyTrue(T >= kOpaque);
        if (lane == 0)
            regionLive[side] = open ? 1 : 0;
        GroupMemoryBarrierWithGroupSync();
        if (thread < kThreads / 4) {
            // The bits of four entries, spread over the bytes of their word.
            const uint2 bits = (uint2(chunkBlended[thread / 8 * 2], chunkBlended[thread / 8 * 2 + 1]) >> (thread % 8 * 4)) & 15;
            const uint2 bytes = (bits * 0x00204081u) & 0x01010101u;
            const uint coverage = (bytes.x | (bytes.y << 1)) << (band * 2);
            uint previous;
            if (coverage != 0)
                InterlockedOr(((Ptr<uint, Access.ReadWrite>)p.contributors)[batch / 4 + thread], coverage, previous);
        }
        if (listed && (((chunkBlended[thread / 32 * 2] | chunkBlended[thread / 32 * 2 + 1]) >> (thread % 32)) & 1) != 0) {
            Ptr<uint, Access.ReadWrite> flags = (Ptr<uint, Access.ReadWrite>)p.counts;
            uint previous;
            if (flags[2 * work] == 0)
                InterlockedOr(flags[2 * work], 1u, previous);
        }
        if ((regionLive[0] | regionLive[1]) == 0)
            break;
    }
    storeFloat(p.transmittance, tile * 256 + (y % 16) * 16 + x % 16, inside ? T : 1);
    if (inside) {
        const uint pixel = y * p.width + x, pixels = p.width * p.height;
        rgb += T * background(p, pixel);
        [unroll] for (uint c = 0; c < 3; ++c) {
            storeFloat(p.image, c * pixels + pixel, rgb[c]);
            if (kNormal)
                storeFloat(p.normal, c * pixels + pixel, normal[c]);
        }
        storeFloat(p.alpha, pixel, 1 - T);
        if (kDepth)
            storeFloat(p.depth, pixel, depth);
        storeUint(p.last, pixel, last);
    }
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(kThreads, 1, 1)] void main(uint3 gid : SV_GroupID, uint thread : SV_GroupIndex) {
    FastPush p = parameters;
    specializeFast(p, fastStage);
    const uint3 groups = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    for (uint part = gid.x; part < p.gridWidth * p.gridHeight * 4; part += groups.x)
        blend(p, tileInOrder(p, part / 4), part % 4, thread);
}
