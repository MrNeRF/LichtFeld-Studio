/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "fast_common.slangh"
[SpecializationConstant] const uint fastStage = 0;
[[vk::binding(0, 0)]] ConstantBuffer<FastPush, Std430DataLayout> parameters;
// First fault wins. Synchronization reports it through the tensor runtime;
// every invalid access below is still suppressed on the device.
void tileFault(FastPush p, uint value, uint bound, uint operation) {
    Ptr<uint, Access.ReadWrite> words = (Ptr<uint, Access.ReadWrite>)p.status;
    uint observed;
    InterlockedCompareExchange(words[0], 0u, 3u, observed);
    if (observed == 0) {
        words[1] = value;
        words[2] = bound;
        words[3] = operation;
    }
}
// Loads a row's inputs in the order they can rule it out, so most rows outside the view cost their centre only.
Projected project(FastPush p, uint i, out TileBox regions, out uint touched) {
    Projected o = (Projected)0;
    regions = (TileBox)0;
    touched = 0;
    // Primitives with NaN/Inf geometry or opacity are culled on every backend.
    float3 m = load3(p.means, i);
    if (!finiteValue(m.x) || !finiteValue(m.y) || !finiteValue(m.z))
        return o;
    float4 v0 = ((Ptr<float4, Access.Read>)p.view)[0], v1 = ((Ptr<float4, Access.Read>)p.view)[1], v2 = ((Ptr<float4, Access.Read>)p.view)[2];
    float z = dot(v2.xyz, m) + v2.w;
    if (z < 0.01f || z > 1e10f)
        return o;
    float rawOpacity = loadFloat(p.opacities, i);
    float opacity = 1 / (1 + exp(-rawOpacity));
    if (!finiteValue(rawOpacity) || opacity < 1.0f / 255)
        return o;
    float3 s = load3(p.scales, i);
    if (!finiteValue(s.x) || !finiteValue(s.y) || !finiteValue(s.z))
        return o;
    float x = (dot(v0.xyz, m) + v0.w) / z, y = (dot(v1.xyz, m) + v1.w) / z;
    float jx = p.fx / z, jy = p.fy / z;
    float3 jw0 = jx * v0.xyz - jx * clamp(x, p.clipLeft, p.clipRight) * v2.xyz;
    float3 jw1 = jy * v1.xyz - jy * clamp(y, p.clipTop, p.clipBottom) * v2.xyz;
    float blur = ((p.mip & 1u) != 0 ? 0.1f : 0.3f) * asfloat(p.mip & ~1u);
    o.mx = x * p.fx + p.cx;
    o.my = y * p.fy + p.cy;
    // Outside the image: a sphere of the longest axis bounds the footprint before the rotation is known. 3.34 is
    // just above sqrt(2 log 255), the reach of an opaque splat.
    float outsideX = max(-o.mx, o.mx - float(p.gridWidth * 16)), outsideY = max(-o.my, o.my - float(p.gridHeight * 16));
    if (outsideX > 0 || outsideY > 0) {
        float longest = exp(2 * min(max(s.x, max(s.y, s.z)), 20.0f));
        if (outsideX > 3.34f * sqrt(longest * dot(jw0, jw0) + blur) + 1 || outsideY > 3.34f * sqrt(longest * dot(jw1, jw1) + blur) + 1)
            return o;
    }
    float4 q = load4(p.rotations, i);
    if (!finiteValue(q.x) || !finiteValue(q.y) || !finiteValue(q.z) || !finiteValue(q.w) || dot(q, q) < 1e-8f)
        return o;
    float3 variance = exp(2 * min(s, float3(20)));
    float3x3 R = rotation(q);
    float3x3 scaled = float3x3(R[0] * variance, R[1] * variance, R[2] * variance);
    float3x3 cov = mul(scaled, transpose(R));
    float3 c0 = mul(jw0, cov), c1 = mul(jw1, cov);
    float a = dot(c0, jw0), b = dot(c0, jw1), c = dot(c1, jw1);
    float rawDet = (p.mip & 1u) != 0 ? max(a * c - b * b, 0.0f) : 0;
    a += blur;
    c += blur;
    float det = a * c - b * b;
    if (det < 1e-6f)
        return o;
    if ((p.mip & 1u) != 0)
        opacity *= sqrt(rawDet / det);
    if (opacity < 1.0f / 255)
        return o;
    o.a = c / det;
    o.b = -b / det;
    o.c = a / det;
    o.opacity = opacity;
    o.depth = z;
    float r = sqrt(2 * log(opacity * 255));
    float ex = max(r * sqrt(a) - 0.5f, 0.0f), ey = max(r * sqrt(c) - 0.5f, 0.0f);
    regions.xmin = min(p.gridWidth * 2, uint(max(0, int(ceil((o.mx - ex) / 8)) - 1)));
    regions.xmax = min(p.gridWidth * 2, uint(max(0, int(floor((o.mx + ex) / 8)) + 1)));
    regions.ymin = min(p.gridHeight * 4, uint(max(0, int(ceil((o.my - ey) / 4)) - 1)));
    regions.ymax = min(p.gridHeight * 4, uint(max(0, int(floor((o.my + ey) / 4)) + 1)));
    const TileBox box = tilesOf(regions);
    bool alongX = (box.ymax - box.ymin) <= (box.xmax - box.xmin);
    uint start = alongX ? box.ymin : box.xmin, end = alongX ? box.ymax : box.xmax;
    for (uint scan = start; scan < end; ++scan) {
        uint2 span = tileSpan(o, box, alongX, scan);
        touched += span.y - span.x;
    }
    return o;
}
void shade(FastPush p, uint i, inout Projected o) {
    float3 m = load3(p.means, i);
    float basis[16];
    shBasis(direction(m - load3(p.camera, 0)), basis);
    float3 color = 0.5f + basis[0] * load3(p.sh0, i);
    [unroll] for (uint bidx = 1; bidx < 16; ++bidx) if (bidx < p.activeBases) color += basis[bidx] * shColor(p, i, bidx - 1);
    o.red = color.x;
    o.green = color.y;
    o.blue = color.z;
    if (p.renderNormal != 0) {
        float3 variance = exp(2 * min(load3(p.scales, i), float3(20)));
        float3x3 R = rotation(load4(p.rotations, i));
        uint axis = variance.x <= variance.y && variance.x <= variance.z ? 0 : variance.y <= variance.z ? 1
                                                                                                        : 2;
        float3 normal = float3(R[0][axis], R[1][axis], R[2][axis]);
        if (dot(normal, m - load3(p.camera, 0)) > 0)
            normal = -normal;
        o.nx = dot(((Ptr<float4, Access.Read>)p.view)[0].xyz, normal);
        o.ny = dot(((Ptr<float4, Access.Read>)p.view)[1].xyz, normal);
        o.nz = dot(((Ptr<float4, Access.Read>)p.view)[2].xyz, normal);
    }
}
// Views of one photo that look different ways share the camera centre, so the distance to it orders their splats alike.
static const uint kRadialSort = 1u << 18;
uint depthKey(FastPush p, uint row, float depth) {
    if ((fastStage & kRadialSort) == 0)
        return asuint(depth);
    float3 d = load3(p.means, row) - load3(p.camera, 0);
    return asuint(dot(d, d));
}
void rasterSubgroup(FastPush p, uint tile, uint rank) {
    uint pixel = pixelIndex(p, tile, rank), begin = loadUint(p.ranges, tile * 2), end = loadUint(p.ranges, tile * 2 + 1);
    bool done = pixel == 0xffffffffu;
    float2 center = float2(pixel % p.width, pixel / p.width) + 0.5f;
    float2 origin = float2((tile % p.gridWidth) * 16 + (rank / 32 % 2) * 8, (tile / p.gridWidth) * 16 + (rank / 32 / 2) * 4);
    float T = 1, depth = 0;
    float3 rgb = 0, norm = 0;
    uint last = 0;
    for (uint batch = begin; batch < end; batch += 32) {
        if (WaveActiveAllTrue(done))
            break;
        uint at = batch + WaveGetLaneIndex();
        Projected fetched = (Projected)0;
        bool hit = false;
        if (at < end) {
            fetched = projectedAt(p, loadUint(p.values, at));
            hit = overlapsSubtile(fetched, origin);
        }
        uint live = WaveActiveBallot(hit).x;
        while (live != 0) {
            uint selected = firstbitlow(live);
            live &= live - 1;
            Projected o = broadcastProjected(fetched, selected, p.renderDepth != 0, p.renderNormal != 0);
            if (done)
                continue;
            float2 d = float2(o.mx, o.my) - center;
            float h = 0.5f * (o.a * d.x * d.x + o.c * d.y * d.y) + o.b * d.x * d.y;
            if (!(h >= 0))
                continue;
            float alpha = min(o.opacity * exp(-h), 0.999f);
            if (alpha < 1.0f / 255)
                continue;
            float weight = T * alpha;
            rgb += weight * clamp(float3(o.red, o.green, o.blue), float3(0), float3(4));
            if (p.renderDepth != 0)
                depth += weight * o.depth;
            if (p.renderNormal != 0)
                norm += weight * float3(o.nx, o.ny, o.nz);
            T *= 1 - alpha;
            last = batch + selected - begin + 1;
            done = T < 1e-4f;
        }
    }
    if (pixel != 0xffffffffu) {
        rgb += T * background(p, pixel);
        uint pixels = p.width * p.height;
        for (uint c = 0; c < 3; ++c) {
            storeFloat(p.image, c * pixels + pixel, rgb[c]);
            if (p.renderNormal != 0)
                storeFloat(p.normal, c * pixels + pixel, norm[c]);
        }
        storeFloat(p.alpha, pixel, 1 - T);
        if (p.renderDepth != 0)
            storeFloat(p.depth, pixel, depth);
        storeUint(p.last, pixel, last);
    }
    storeFloat(p.transmittance, tile * 256 + rank, T);
}
groupshared uint64_t scanValues[256];
groupshared uint rowMasks[8], tileBins[256];
// Orders the tiles by their number of instances, most first, up to a sixteenth of it (tile_lpt_bin in
// kernels_forward.cuh). One group does it, no other one has to know its totals.
uint tileBin(FastPush p, uint tile) {
    const uint begin = loadUint(p.ranges, tile * 2), end = loadUint(p.ranges, tile * 2 + 1), count = end > begin ? end - begin : 0;
    if (count < 16)
        return count;
    const uint high = firstbithigh(count);
    return min((high - 3) * 16 + ((count >> (high - 4)) & 15), 255u);
}
void orderTiles(FastPush p, uint lane) {
    const uint tiles = p.gridWidth * p.gridHeight;
    tileBins[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint slot;
    for (uint tile = lane; tile < tiles; tile += 256)
        InterlockedAdd(tileBins[tileBin(p, tile)], 1u, slot);
    GroupMemoryBarrierWithGroupSync();
    uint before = 0;
    for (uint bin = lane + 1; bin < 256; ++bin)
        before += tileBins[bin];
    GroupMemoryBarrierWithGroupSync();
    tileBins[lane] = before;
    GroupMemoryBarrierWithGroupSync();
    for (uint tile = lane; tile < tiles; tile += 256) {
        InterlockedAdd(tileBins[tileBin(p, tile)], 1u, slot);
        storeUint(p.tileOrder, slot, tile);
    }
}
// Marks the rows that reach the screen, 32 to a word, and counts them per 256.
void markVisible(FastPush p, uint block, uint lane) {
    uint row = block * 256 + lane;
    if (lane < 8)
        rowMasks[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
    if (row < p.count) {
        TileBox box;
        uint touched, previous;
        project(p, row, box, touched);
        if (touched != 0)
            InterlockedOr(rowMasks[lane / 32], 1u << (lane % 32), previous);
    }
    GroupMemoryBarrierWithGroupSync();
    uint word = block * 8 + lane;
    if (lane < 8 && word < (p.count + 31) / 32)
        elementAt<uint2>(p.visibleWords, word)[0] = uint2(rowMasks[lane], 0);
    if (lane == 0) {
        uint total = 0;
        for (uint i = 0; i < 8; ++i)
            total += countbits(rowMasks[i]);
        ((Ptr<uint64_t, Access.ReadWrite>)p.counts)[block] = total;
    }
    GroupMemoryBarrierWithGroupSync();
}
// Numbers the visible rows in their original order, which keeps ties in depth stable.
void compactVisible(FastPush p, uint block, uint lane) {
    uint row = block * 256 + lane, blocks = (p.count + 255) / 256;
    uint required = uint(((Ptr<uint64_t, Access.Read>)p.offsets)[blocks - 1]);
    bool fits = required <= p.visible;
    if (block == 0 && lane == 0) {
        Ptr<uint, Access.ReadWrite> control = (Ptr<uint, Access.ReadWrite>)p.control;
        uint live = fits ? required : 0;
        control[kControlLive] = live;
        control[kControlStatus] = fits ? 0 : kStatusVisible;
        control[kControlWork] = live != 0 ? 1 : 0;
        control[kControlSort] = (live + 2047) / 2048; control[kControlSort + 1] = 1; control[kControlSort + 2] = 1;
        control[kControlScan] = live != 0 ? 256 : 0; control[kControlScan + 1] = 1; control[kControlScan + 2] = 1;
        control[kControlDigits] = live != 0 ? 1 : 0; control[kControlDigits + 1] = 1; control[kControlDigits + 2] = 1;
        control[kControlVisible] = live;
        control[kControlRequired] = required;
    }
    if (row >= p.count)
        return;
    uint before = block == 0 ? 0 : uint(((Ptr<uint64_t, Access.Read>)p.offsets)[block - 1]);
    for (uint word = block * 8; word < row / 32; ++word)
        before += countbits(elementAt<uint2>(p.visibleWords, word)[0].x);
    uint mask = elementAt<uint2>(p.visibleWords, row / 32)[0].x, bit = 1u << (row % 32);
    if (lane % 32 == 0)
        ((Ptr<uint, Access.ReadWrite>)elementAt<uint2>(p.visibleWords, row / 32))[1] = before;
    uint work = before + countbits(mask & (bit - 1));
    if ((mask & bit) != 0 && work < p.visible)
        storeUint(p.workToOriginal, work, row);
}
// The tiles a splat touches, one instance each from `at` on.
struct TouchedTiles {
    Projected splat;
    TileBox box;
    uint work, key, at, end;
    bool full, alongX;

    static TouchedTiles load(FastPush p, uint work, uint at, uint end) {
        TouchedTiles t;
        t.work = work;
        t.at = at;
        t.end = end;
        t.box = tilesOf(regionBoxAt(p, work));
        t.alongX = (t.box.ymax - t.box.ymin) <= (t.box.xmax - t.box.xmin);
        // Most splats are small and touch every tile of their box, which takes no ellipse to know.
        t.full = end - at == (t.box.xmax - t.box.xmin) * (t.box.ymax - t.box.ymin);
        t.splat = (Projected)0;
        if (!t.full || p.depthOrder == 0)
            t.splat = projectedAt(p, work);
        t.key = p.depthOrder != 0                 ? 0
                : (fastStage & kRadialSort) != 0 ? depthKey(p, loadUint(p.workToOriginal, work), t.splat.depth)
                                                 : asuint(t.splat.depth);
        return t;
    }
    uint firstScan() { return alongX ? box.ymin : box.xmin; }
    uint lastScan() { return alongX ? box.ymax : box.xmax; }
    uint2 span(uint scan) {
        if (!full)
            return tileSpan(splat, box, alongX, scan);
        return alongX ? uint2(box.xmin, box.xmax) : uint2(box.ymin, box.ymax);
    }
    void emit(FastPush p, uint slot, uint scan, uint cross) {
        const uint tile = alongX ? scan * p.gridWidth + cross : cross * p.gridWidth + scan;
        if (slot >= end || slot >= p.instances || tile >= p.gridWidth * p.gridHeight) {
            tileFault(p, slot, p.instances, 1u);
            return;
        }
        if (p.depthOrder == 0)
            ((Ptr<uint64_t, Access.ReadWrite>)p.keys)[slot] = (uint64_t(tile) << 32) | uint64_t(key);
        else if (shortTileKeys(p))
            elementAt<uint16_t>(p.keys, slot)[0] = uint16_t(tile);
        else
            storeUint(p.keys, slot, tile);
        storeUint(p.values, slot, work);
    }
};
// Splats with at least this many tiles are shared out over the subgroup, so that no lane works on one alone.
static const uint kSharedTiles = 64;
void emitInstances(FastPush p, uint i) {
    const bool quadrants = (fastStage & kFastQuadrants) != 0;
    // Tile counts are spent once offsets exist; fast_blend.slang reuses them as flags of the blended splats.
    if (quadrants)
        ((Ptr<uint64_t, Access.ReadWrite>)p.counts)[i] = 0;
    const uint end = uint(((Ptr<uint64_t, Access.Read>)p.offsets)[i]);
    const uint begin = i == 0 ? 0 : uint(((Ptr<uint64_t, Access.Read>)p.offsets)[i - 1]);
    const uint work = begin == end ? 0 : p.depthOrder != 0 ? loadUint(p.depthOrder, i) : i;
    const bool shared = quadrants && end - begin >= kSharedTiles;
    if (begin != end && !shared) {
        const TouchedTiles t = TouchedTiles::load(p, work, begin, end);
        uint at = begin;
        for (uint scan = t.firstScan(); scan < t.lastScan(); ++scan) {
            const uint2 span = t.span(scan);
            for (uint cross = span.x; cross < span.y; ++cross)
                t.emit(p, at++, scan, cross);
        }
        if (at != end)
            tileFault(p, at, end, 2u);
    }
    if (!quadrants)
        return;
    const uint lanes = WaveActiveCountBits(true), lane = WavePrefixCountBits(true);
    for (uint pending = WaveActiveBallot(shared).x; pending != 0; pending &= pending - 1) {
        const uint owner = firstbitlow(pending);
        const TouchedTiles t = TouchedTiles::load(p, WaveReadLaneAt(work, owner), WaveReadLaneAt(begin, owner), WaveReadLaneAt(end, owner));
        uint at = t.at;
        for (uint from = t.firstScan(); from < t.lastScan(); from += lanes) {
            const uint scan = from + lane;
            const uint2 span = scan < t.lastScan() ? t.span(scan) : uint2(0);
            const uint before = WavePrefixSum(span.y - span.x);
            for (uint cross = span.x; cross < span.y; ++cross)
                t.emit(p, at + before + cross - span.x, scan, cross);
            at += WaveActiveSum(span.y - span.x);
        }
        if (at != t.end)
            tileFault(p, at, t.end, 2u);
    }
}
[numthreads(256, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 groups = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    FastPush p = parameters;
    specializeFast(p, fastStage);
    if (p.stage == 8) {
        if (gid.x == 0 && lane == 0) {
            uint64_t count = ((Ptr<uint64_t, Access.Read>)p.offsets)[p.visible - 1];
            Ptr<uint, Access.ReadWrite> args = (Ptr<uint, Access.ReadWrite>)p.control;
            uint status = args[kControlStatus] | (count > uint64_t(0x7fffffffu) ? kStatusRange : count > p.instances ? kStatusInstances : 0);
            uint active = status == 0 && count != 0 ? 1 : 0, live = active * uint(count);
            args[kControlLive] = live;
            args[kControlStatus] = status;
            args[kControlWork] = count != 0 ? 1 : 0;
            args[kControlInstances] = uint(count); args[kControlInstances + 1] = uint(count >> 32);
            args[kControlEmit] = active * min((args[kControlVisible] + 255) / 256, p.maxGroups); args[kControlEmit + 1] = 1; args[kControlEmit + 2] = 1;
            args[kControlSort] = (live + 2047) / 2048; args[kControlSort + 1] = 1; args[kControlSort + 2] = 1;
            args[kControlRanges] = min((live + 255) / 256, p.maxGroups); args[kControlRanges + 1] = 1; args[kControlRanges + 2] = 1;
            args[kControlScan] = active * 256; args[kControlScan + 1] = 1; args[kControlScan + 2] = 1;
            // A frame that was cut off still draws the background, so what reads it stays finite.
            args[kControlRaster] = min(p.gridWidth * p.gridHeight * ((fastStage & kFastQuadrants) != 0 ? 4 : 1), p.maxGroups); args[kControlRaster + 1] = 1; args[kControlRaster + 2] = 1;
            args[kControlDigits] = active; args[kControlDigits + 1] = 1; args[kControlDigits + 2] = 1;
        }
        return;
    }
    if (p.stage == 9) {
        if (gid.x == 0)
            orderTiles(p, lane);
        return;
    }
    if (p.maxGroups != 0 && p.stage >= 3 && p.stage <= 5)
        p.instances = loadControl(p, kControlLive);
    if (p.stage <= 1) {
        for (uint block = gid.x; block < (p.count + 255) / 256; block += groups.x) {
            if (p.stage == 0)
                markVisible(p, block, lane);
            else
                compactVisible(p, block, lane);
        }
        return;
    }
    if (p.stage == 6) {
        uint blocks = (p.count + 255) / 256;
        for (uint block = gid.x; block < blocks; block += groups.x) {
            uint index = block * 256 + lane;
            if (WaveGetLaneCount() == 32) {
                uint64_t value = index < p.count ? ((Ptr<uint64_t, Access.Read>)p.counts)[index] : uint64_t(0);
                uint wl = WaveGetLaneIndex();
                [unroll] for (uint stride = 1; stride < 32; stride <<= 1) {
                    uint2 other = WaveReadLaneAt(uint2(uint(value), uint(value >> 32)), wl >= stride ? wl - stride : 0);
                    if (wl >= stride)
                        value += uint64_t(other.x) | (uint64_t(other.y) << 32);
                }
                if (wl == 31)
                    scanValues[lane / 32] = value;
                GroupMemoryBarrierWithGroupSync();
                for (uint warp = 0; warp < lane / 32; ++warp)
                    value += scanValues[warp];
                if (index < p.count)
                    ((Ptr<uint64_t, Access.ReadWrite>)p.offsets)[index] = value;
                if (lane == 255)
                    ((Ptr<uint64_t, Access.ReadWrite>)p.control)[block] = value;
                GroupMemoryBarrierWithGroupSync();
                continue;
            }
            scanValues[lane] = index < p.count ? ((Ptr<uint64_t, Access.Read>)p.counts)[index] : uint64_t(0);
            GroupMemoryBarrierWithGroupSync();
            for (uint stride = 1; stride < 256; stride <<= 1) {
                uint64_t value = scanValues[lane] + (lane >= stride ? scanValues[lane - stride] : uint64_t(0));
                GroupMemoryBarrierWithGroupSync();
                scanValues[lane] = value;
                GroupMemoryBarrierWithGroupSync();
            }
            if (index < p.count)
                ((Ptr<uint64_t, Access.ReadWrite>)p.offsets)[index] = scanValues[lane];
            if (lane == 255)
                ((Ptr<uint64_t, Access.ReadWrite>)p.control)[block] = scanValues[255];
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }
    if (p.stage == 7) {
        for (uint i = gid.x * 256 + lane; i < p.count; i += groups.x * 256)
            if (i >= 256)
                ((Ptr<uint64_t, Access.ReadWrite>)p.offsets)[i] += ((Ptr<uint64_t, Access.Read>)p.control)[i / 256 - 1];
        return;
    }
    if (p.stage == 5 && WaveGetLaneCount() == 32) {
        for (uint tile = gid.x; tile < p.gridWidth * p.gridHeight; tile += groups.x)
            rasterSubgroup(p, tile, lane);
        return;
    }
    uint work = p.stage == 4 ? p.instances : p.stage == 5 ? p.gridWidth * p.gridHeight * 256 : p.visible;
    for (uint i = gid.x * 256 + lane; i < work; i += groups.x * 256) {
        if (p.stage == 2) {
            uint touched = 0;
            if (i < loadControl(p, kControlVisible)) {
                uint original = loadUint(p.workToOriginal, i);
                TileBox box;
                Projected o = project(p, original, box, touched);
                shade(p, original, o);
                storeProjected(p, i, o, box);
                if (p.depthOrder != 0) {
                    storeUint(p.keys, i, depthKey(p, original, o.depth));
                    storeUint(p.values, i, i);
                }
                if (p.screenShare != 0) {
                    float3 s = load3(p.scales, original);
                    float radius = exp(max(s.x, max(s.y, s.z))) * sqrt(2 * log(max(255 / (1 + exp(-loadFloat(p.opacities, original))), 1.0f)));
                    float d = length(load3(p.means, original) - load3(p.camera, 0));
                    float denominator = max(d, radius) + sqrt(max(d * d - radius * radius, 0.0f));
                    float share = radius > 0 && denominator > 0 ? clamp(radius / denominator, 0.0f, 1.0f) : 0;
                    storeFloat(p.screenShare, original, max(loadFloat(p.screenShare, original), share));
                }
            }
            ((Ptr<uint64_t, Access.ReadWrite>)p.counts)[i] = touched;
        } else if (p.stage == 10) {
            uint64_t touched = 0;
            if (i < loadControl(p, kControlVisible))
                touched = ((Ptr<uint64_t, Access.Read>)p.counts)[loadUint(p.depthOrder, i)];
            ((Ptr<uint64_t, Access.ReadWrite>)p.orderedCounts)[i] = touched;
        } else if (p.stage == 3) {
            emitInstances(p, i);
        } else if (p.stage == 4) {
            uint tile = instanceTile(p, i);
            if (tile >= p.gridWidth * p.gridHeight || loadUint(p.values, i) >= p.visible) {
                tileFault(p, tile >= p.gridWidth * p.gridHeight ? tile : loadUint(p.values, i),
                          tile >= p.gridWidth * p.gridHeight ? p.gridWidth * p.gridHeight : p.visible, 4u);
                continue;
            }
            if (i == 0 || instanceTile(p, i - 1) != tile)
                storeUint(p.ranges, 2 * tile, i);
            if (i + 1 == p.instances || instanceTile(p, i + 1) != tile)
                storeUint(p.ranges, 2 * tile + 1, i + 1);
        } else if (p.stage == 5) {
            uint tile = i / 256, rank = i % 256, pixel = pixelIndex(p, tile, rank);
            float T = 1;
            uint last = 0;
            float3 rgb = 0, norm = 0;
            float depth = 0;
            uint begin = loadUint(p.ranges, tile * 2), end = loadUint(p.ranges, tile * 2 + 1);
            if (pixel != 0xffffffffu) {
                float2 center = float2(pixel % p.width, pixel / p.width) + 0.5f;
                for (uint at = begin; at < end; ++at) {
                    Projected o = projectedAt(p, loadUint(p.values, at));
                    float2 d = float2(o.mx, o.my) - center;
                    float h = 0.5f * (o.a * d.x * d.x + o.c * d.y * d.y) + o.b * d.x * d.y;
                    if (!(h >= 0))
                        continue;
                    float alpha = min(o.opacity * exp(-h), 0.999f);
                    if (alpha < 1.0f / 255)
                        continue;
                    float weight = T * alpha;
                    rgb += weight * clamp(float3(o.red, o.green, o.blue), float3(0), float3(4));
                    if (p.renderDepth != 0)
                        depth += weight * o.depth;
                    if (p.renderNormal != 0)
                        norm += weight * float3(o.nx, o.ny, o.nz);
                    T *= 1 - alpha;
                    last = at - begin + 1;
                    if (T < 1e-4f)
                        break;
                }
                rgb += T * background(p, pixel);
                uint pixels = p.width * p.height;
                for (uint c = 0; c < 3; ++c) {
                    storeFloat(p.image, c * pixels + pixel, rgb[c]);
                    if (p.renderNormal != 0)
                        storeFloat(p.normal, c * pixels + pixel, norm[c]);
                }
                storeFloat(p.alpha, pixel, 1 - T);
                if (p.renderDepth != 0)
                    storeFloat(p.depth, pixel, depth);
                storeUint(p.last, pixel, last);
            }
            storeFloat(p.transmittance, i, T);
        }
    }
}
