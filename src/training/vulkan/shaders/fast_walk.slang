/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// Back-to-front walk of the Fast backward for 32-lane subgroups (kFastQuadrants), as blend_backward_subtile_cu in
// kernels_backward.cuh does it. A 16x16 tile is eight 8x4 regions with a subgroup each, one pixel per lane; four
// groups of two subgroups cover it. Every subgroup stages only the splats that the forward recorded as blended in its
// region, into its own slice of group memory, so no workgroup barrier is needed. fast_backward.slang keeps the walk
// for other subgroup sizes.
#include "fast_backward_common.slangh"
#include "lane_exchange.slangh"
[[vk::binding(0, 0)]] ConstantBuffer<BackPush, Std430DataLayout> parameters;

static const uint kThreads = 64;
static const bool kDepth = (fastStage & (1u << 18)) != 0, kNormal = (fastStage & (1u << 19)) != 0;
static const bool kWeight = (fastStage & (1u << 20)) != 0, kEdge = (fastStage & (1u << 21)) != 0;
// Removal impact: how much each pixel changes without the splat. POP reuses its walk, with squared colour differences
// and no gradients.
static const bool kImpact = (fastStage & (1u << 23)) != 0, kPop = (fastStage & (1u << 24)) != 0;
static const bool kPeak = (fastStage & (1u << 26)) != 0;
static const bool kSideChannels = kDepth || kNormal || kImpact;

// A staged splat: {entry of the lists, then -1 / opacity; row; list position << 3 | colour channels that are not cut off; blue},
// {centre, opacity, red}, {conic scaled to base 2, green} and {depth, normal}.
groupshared uint4 stagedMeta[kThreads];
groupshared float4 stagedGeometry[kThreads], stagedConic[kThreads], stagedSide[kSideChannels ? kThreads : 1u];

// Totals of a splat: 0-3 conic z and colour, 4 weight, 5 weighted error, 6 edge, 7-10 depth and normal, 11 impact.
static const int kPlainSums = 7, kAllSums = 12;
// Screen field (0-12), densification (13, 14), edge (15) or impact (16) of a total.
int fieldOfSum(int sum) {
    return sum == 0 ? 4 : sum < 4 ? sum + 5 : sum < 7 ? sum + 9 : sum < 11 ? sum + 2 : 16;
}
// Element of an array of n that a lane holds at `element` after halving it at three or two lane bits, or -1.
int halvingIndex(uint n, uint firstBit, uint steps, uint lane, uint element) {
    uint sizes[3];
    [unroll] for (uint s = 0; s < steps; ++s) {
        sizes[s] = n;
        n = (n + 1) / 2;
    }
    uint index = element;
    [unroll] for (int s = int(steps) - 1; s >= 0; --s) {
        index += (lane & (firstBit >> s)) != 0 ? (sizes[s] + 1) / 2 : 0;
        if (index >= sizes[s])
            return -1;
    }
    return int(index);
}
// One step of a reduction that also scatters: lanes that differ in `Bit` add up one half of the values each.
void halve<let Size : int, let N : int, let Bit : int>(inout float values[Size], uint lane) {
    const bool upper = (lane & uint(Bit)) != 0;
    [ForceUnroll] for (int i = 0; i < (N + 1) / 2; ++i) {
        const float low = values[i];
        float high = 0;
        if (i + (N + 1) / 2 < N)
            high = values[i + (N + 1) / 2];
        values[i] = (upper ? high : low) + exchangeLanes(upper ? low : high, uint(Bit));
    }
}
// `peak` holds the bits of a float that is not negative.
void raisePeak(uint64_t address, uint index, uint peak) {
    Ptr<uint, Access.ReadWrite> peaks = (Ptr<uint, Access.ReadWrite>)address;
    uint previous;
    if (peak > peaks[index])
        InterlockedMax(peaks[index], peak, previous);
}
// Writes the entries of the region that come next, back to front and at most 32, to the subgroup's slots. Reads the
// coverage of 128 entries before the cursor and moves it past those it used.
uint compactHits(FastPush p, uint begin, uint region, uint base, uint lane, inout uint cursor) {
    const uint top = (cursor + 3) / 4, word = top - 1 - lane;
    uint covered = 0;
    if (lane < top - begin / 4) {
        covered = (readOnlyUint(p.contributors, word) >> region) & 0x01010101u;
        // The first and the last word may hold entries of another tile or some already used.
        if (word == cursor / 4)
            covered &= (1u << (cursor % 4 * 8)) - 1;
        if (word == begin / 4)
            covered &= ~0u << (begin % 4 * 8);
    }
    uint slot = 0, total = 0, lowest = ~0u;
    [unroll] for (uint byte = 0; byte < 4; ++byte) {
        const uint mask = WaveActiveBallot((covered & (1u << (byte * 8))) != 0).x;
        total += countbits(mask);
        slot += countbits(mask & ((1u << lane) - 1));
    }
    while (covered != 0 && slot < 32) {
        const uint bit = firstbithigh(covered);
        covered ^= 1u << bit;
        lowest = word * 4 + bit / 8;
        stagedMeta[base + slot++].x = lowest;
    }
    cursor = total > 32 ? WaveActiveMin(lowest) : max(begin, (max(top, 32u) - 32) * 4);
    return min(total, 32u);
}

void walk<let Sums : int>(BackPush b, uint region, uint tile, uint thread) {
    const FastPush p = b.forward;
    const uint lane = WaveGetLaneIndex(), base = thread & ~31u, column = lane & 7, row = lane / 8;
    const uint x = (tile % p.gridWidth) * 16 + (region & 1) * 8 + column, y = (tile / p.gridWidth) * 16 + (region >> 1) * 4 + row;
    const bool inside = x < p.width && y < p.height;
    const uint pixel = inside ? y * p.width + x : 0, pixels = p.width * p.height;
    // The forward evaluates both rows of a pair from the upper one, and so must this.
    const float centerX = float(x) + 0.5f, centerY = float(y & ~1u) + 0.5f, odd = float(y & 1);
    const uint last = inside ? readOnlyUint(p.last, pixel) : 0;
    float T = readOnlyFloat(p.transmittance, tile * 256 + (y % 16) * 16 + x % 16), gT = 0, gd = 0, error = 1, edge = 0;
    float3 gc = 0, gn = 0, behind = 0;
    if (inside) {
        gc = image3(b.imageGradient, pixel, pixels);
        gT = dot(gc, background(p, pixel)) - (b.alphaGradient != 0 ? loadFloat(b.alphaGradient, pixel) : 0);
        if (kDepth)
            gd = loadFloat(b.depthGradient, pixel);
        if (kNormal)
            gn = image3(b.normalGradient, pixel, pixels);
        if (kWeight && b.error != 0)
            error = loadFloat(b.error, pixel);
        if (kEdge && b.edge != 0)
            edge = loadFloat(b.edge, pixel);
        if (kImpact)
            behind = background(p, pixel);
    }
    const bool signal = kImpact || (inside && (any(gc != 0) || gT != 0 || (kDepth && gd != 0) || (kNormal && any(gn != 0)) ||
                                               (kWeight && error != 0) || (kEdge && edge != 0)));
    // Under a mask nothing has a gradient, and what is left are the weights.
    const bool quiet = !WaveActiveAnyTrue(signal);
    if (quiet && !kWeight && !kPeak)
        return;
    const uint begin = readOnlyUint(p.ranges, tile * 2);
    uint cursor = begin + WaveActiveMax(last);
    const uint lastKey = min(last, 0x1fffffffu) << 3;

    // Which total the reduction leaves in this lane, and where that goes.
    static const int kVertical = (Sums + 3) / 4, kSingle = 2 + kVertical;
    const int single = halvingIndex(uint(kSingle), 4, 3, lane, 0);
    int field = -1;
    if (single == 0)
        field = int(row);
    else if (single == 1)
        field = row == 0 ? 5 : -1;
    else if (single > 1) {
        const int sum = halvingIndex(uint(Sums), 16, 2, lane, uint(single - 2));
        field = sum < 0 ? -1 : fieldOfSum(sum);
    }
    uint64_t target = 0;
    uint stride = 4;
    if (field == 16)
        target = kImpact ? b.impactSum : 0;
    else if (field >= 0 && !kPop) {
        if (field < 9) {
            target = b.screenGradient + uint64_t(field) * 4;
            stride = 48;
        } else if (field < 13) {
            target = b.sideGradient != 0 ? b.sideGradient + uint64_t(field - 9) * 4 : 0;
            stride = 16;
        } else if (field < 15)
            target = kWeight ? b.densification + uint64_t(field - 13) * p.count * 4 : 0;
        else
            target = kEdge ? b.scores : 0;
    }
    const bool stores = target != 0;
    const uint channel = field >= 6 && field < 9 ? 1u << (field - 6) : 0;

    while (cursor > begin) {
        const uint hits = compactHits(p, begin, region, base, lane, cursor);
        if (hits == 0)
            continue;
        subgroupBarrier();
        if (lane < hits) {
            const uint slot = base + lane, entry = stagedMeta[slot].x, work = readOnlyUint(p.values, entry);
            const float2 mean = centreRecord(p, work).xy;
            const float4 shape = readOnly<float4>(attributeRow(p, work)), colour = readOnly<float4>(attributeRow(p, work) + 16);
            const float3 shown = clamp(colour.xyz, float3(0), float3(4));
            const uint open = (colour.x <= 4 ? 1u : 0u) | (colour.y <= 4 ? 2u : 0u) | (colour.z <= 4 ? 4u : 0u);
            stagedMeta[slot] = uint4(asuint(-rcp(shape.w)), work, ((entry - begin) << 3) | open, asuint(shown.z));
            stagedGeometry[slot] = float4(mean, shape.w, shown.x);
            stagedConic[slot] = float4(scaledConic(shape.xyz), shown.y);
            if (kDepth || kNormal)
                stagedSide[slot] = float4(colour.w, kNormal ? readOnly<float4>(normalRow(p, work)).xyz : float3(0));
        }
        subgroupBarrier();
        for (uint slot = base; slot < base + hits; ++slot) {
            const float dx = stagedGeometry[slot].x - centerX, dy = stagedGeometry[slot].y - centerY - odd;
            const float opacity = stagedGeometry[slot].z;
            const float power = splatExponent(stagedConic[slot].xyz, dx, dy);
            // Below 2^-8 no splat of opacity one or less is blended.
            const float unclamped = stagedMeta[slot].z < lastKey && (power >= -8.0f || opacity > 1.0f) ? opacity * exp2(power) : 0.0f;
            const bool blended = unclamped >= 1.0f / 255;
            if (!WaveActiveAnyTrue(blended))
                continue;
            float removal = 0, h = 0, hDy = 0;
            float sums[Sums];
            [ForceUnroll] for (int i = 0; i < Sums; ++i)
                sums[i] = 0;
            // An alpha of zero adds nothing and leaves the light as it was, so the lanes that do not blend the splat need no
            // branch of their own.
            const float alpha = blended ? min(unclamped, 0.999f) : 0.0f, before = T * rcp(1 - alpha);
            const float weight = before * alpha;
            T = before;
            if (!quiet) {
                const float3 color = float3(stagedGeometry[slot].w, stagedConic[slot].w, asfloat(stagedMeta[slot].w));
                float shade = dot(color, gc);
                if (kDepth)
                    shade += stagedSide[slot].x * gd;
                if (kNormal)
                    shade += dot(stagedSide[slot].yzw, gn);
                h = unclamped >= 0.999f ? 0 : -alpha * (before * (shade - gT));
                hDy = h * dy;
                sums[0] = 0.5f * hDy * dy;
                sums[1] = weight * gc.x;
                sums[2] = weight * gc.y;
                sums[3] = weight * gc.z;
                if (kWeight) {
                    sums[4] = weight;
                    sums[5] = weight * error;
                }
                if (kEdge)
                    sums[6] = weight * edge;
                if (Sums == kAllSums) {
                    sums[7 % Sums] = weight * gd;
                    sums[8 % Sums] = weight * gn.x;
                    sums[9 % Sums] = weight * gn.y;
                    sums[10 % Sums] = weight * gn.z;
                    if (kImpact) {
                        const float3 difference = abs(color - behind);
                        removal = kPop ? weight * weight * dot(difference, difference) : weight * (difference.x + difference.y + difference.z);
                        sums[11 % Sums] = removal;
                        behind = alpha * color + (1 - alpha) * behind;
                    }
                }
                gT = fma(alpha, shade, gT * (1 - alpha));
            }
            if (quiet) {
                if (kWeight) {
                    const float sum = WaveActiveSum(weight);
                    if (lane == 0)
                        atomicFloat(b.densification, readOnlyUint(p.workToOriginal, stagedMeta[slot].y), sum);
                }
            } else {
                halve<Sums, Sums, 16>(sums, lane);
                halve<Sums, (Sums + 1) / 2, 8>(sums, lane);
                h += exchangeLanes(h, 16);
                h += exchangeLanes(h, 8);
                hDy += exchangeLanes(hDy, 16);
                hDy += exchangeLanes(hDy, 8);
                // A column has the sums over its rows, and each of its lanes forms one of centre x, centre y, conic x
                // and conic y from them. The conic comes from group memory again to leave the registers to the exchanges.
                static const float kDiagonal = -1.3862943611198906f, kCross = -0.6931471805599453f; // Undo the scale above.
                const float hDx = dx * h, own = (row & 1) != 0 ? hDy : hDx, other = (row & 1) != 0 ? hDx : hDy;
                float values[kSingle];
                values[0] = row < 2 ? fma(stagedConic[slot].y * kCross, other, (row == 0 ? stagedConic[slot].x : stagedConic[slot].z) * kDiagonal * own)
                                    : 0.5f * dx * own;
                values[1] = row == 0 ? h * asfloat(stagedMeta[slot].x) : 0;
                [ForceUnroll] for (int i = 0; i < kVertical; ++i)
                    values[2 + i] = sums[i];
                halve<kSingle, kSingle, 4>(values, lane);
                halve<kSingle, (kSingle + 1) / 2, 2>(values, lane);
                halve<kSingle, ((kSingle + 1) / 2 + 1) / 2, 1>(values, lane);
                if (stores && values[0] != 0 && (channel == 0 || (stagedMeta[slot].z & channel) != 0)) {
                    const uint work = stagedMeta[slot].y, index = field < 13 ? work : readOnlyUint(p.workToOriginal, work);
                    atomicFloat(target + uint64_t(index) * stride, 0, field < 13 ? clampGradient(values[0]) : values[0]);
                }
            }
            if (kPeak || (kImpact && !kPop)) {
                // Neither is negative, so the bits order as the values do, and integers have an instruction for this.
                const uint peak = kPeak ? WaveActiveMax(asuint(weight)) : 0, impact = kImpact ? WaveActiveMax(asuint(removal)) : 0;
                if (lane == 0) {
                    const uint original = readOnlyUint(p.workToOriginal, stagedMeta[slot].y);
                    if (kPeak)
                        raisePeak(b.blendPeak, original, peak);
                    if (kImpact && !kPop)
                        raisePeak(b.impactPeak, original, impact);
                }
            }
        }
        subgroupBarrier();
    }
}

[numthreads(kThreads, 1, 1)] void main(uint3 gid : SV_GroupID, uint thread : SV_GroupIndex) {
    BackPush b = parameters;
    specializeFast(b.forward, fastStage);
    if (frameDropped(b.forward))
        return;
    const uint3 groups = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    for (uint part = gid.x; part < b.forward.gridWidth * b.forward.gridHeight * 4; part += groups.x) {
        const uint region = part % 4 * 2 + thread / 32, tile = tileInOrder(b.forward, part / 4);
        if (kSideChannels)
            walk<kAllSums>(b, region, tile, thread);
        else
            walk<kPlainSums>(b, region, tile, thread);
    }
}
