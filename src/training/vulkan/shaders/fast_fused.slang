/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// The second half of the FastGS backward in one pass over the splats: a row's gradients are computed, regularized and
// spent by its Adam step without ever being stored. Two stages, because the geometry needs the SH coefficients the
// image was drawn with: the SH stage runs first and leaves the pull of the colour on the position in the screen row.
#include "fast_step.slangh"
// Specialization bits next to those of the raster half: rows the view did not use wait and catch up later.
static const uint kLazyRows = 1u << 27, kLazySh = 1u << 28;
static const uint kSlots = 5, kMaxAttributes = 4;

// The tightest bounds of a 256-row block. Each subgroup reduces its lanes and folds the result into shared words that
// order like floats, so the width of a subgroup does not matter.
uint orderable(float x) {
    uint bits = asuint(x);
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}
float ordered(uint bits) { return asfloat((bits & 0x80000000u) != 0 ? bits & 0x7fffffffu : ~bits); }
groupshared uint extremes[kSlots * 4];
groupshared float4 oldBounds[kSlots], newBounds[kSlots];
struct Range {
    float4 low; // smallest u, -largest u, smallest s, -largest s; NaN does not count
    [mutating] void add(float2 us) { low = float4(qMin(low.x, us.x), qMin(low.y, -us.x), qMin(low.z, us.y), qMin(low.w, -us.y)); }
};
Range emptyRange() {
    Range r;
    r.low = float4(1e30f);
    return r;
}
void foldRange(uint slot, Range r) {
    float4 low = WaveActiveMin(r.low);
    if (WaveIsFirstLane()) {
        uint previous;
        [unroll] for (uint i = 0; i < 4; ++i)
            InterlockedMin(extremes[slot * 4 + i], orderable(low[i]), previous);
    }
}
float4 foldedBounds(uint slot) {
    float4 low = float4(ordered(extremes[slot * 4]), ordered(extremes[slot * 4 + 1]), ordered(extremes[slot * 4 + 2]), ordered(extremes[slot * 4 + 3]));
    return low.x > -low.y ? float4(0) : float4(low.x, -low.y, low.z, -low.w);
}
void resetRanges(uint lane) {
    if (lane < kSlots * 4)
        extremes[lane] = 0xffffffffu;
}

// One Adam step of a row, with the moments it leaves as (u, log s).
void stepRow(Fused f, AdamGroup g, uint slot, uint row, float factor, bool hold, uint n, float gradient[kMaxAttributes],
             out float2 us[kMaxAttributes], inout Range range) {
    float step;
    const bool apply = rowStep(g, row, step);
    step *= factor;
    const float pull = shareHinge(g, row);
    const uint64_t first = uint64_t(row) * n;
    [unroll] for (uint a = 0; a < kMaxAttributes; ++a) {
        us[a] = float2(0);
        if (a >= n)
            continue;
        float2 mv = decodeMV(decodeCodes(loadCodes(g, first + a), oldBounds[slot], g.bits));
        if (apply) {
            float grad = gradient[a], hinge = pull > 0 ? pull * (sqrt(mv.y) * g.bc2 + f.eps) : 0;
            mv = float2(fma(f.beta1, mv.x, (1.0f - f.beta1) * (grad + hinge)),
                        fma(f.beta2, mv.y, roundedMul(roundedMul(1.0f - f.beta2, grad), grad)));
            if (!hold) {
                Ptr<float, Access.ReadWrite> parameter = elementAt<float>(g.parameter, first + a);
                parameter[0] = adamUpdate(parameter[0], step, mv.x, mv.y, g.bc2, f.eps);
            }
        }
        us[a] = encodeUS(mv.x, mv.y);
        range.add(us[a]);
    }
}
// The groups whose rows wait while no view uses them. A row the view did not use is only touched when it has no tag
// yet or the pull on its DC colour acts.
void stepLazyRows(Fused f, BackPush b, uint slots, uint row, bool contributed, float factor,
                  float gradients[kSlots][kMaxAttributes], float3 dcPull, bool3 channels) {
    if (!contributed && row < f.rowTagCount && lazyTag(f.rowTags, row) != 0 && all(dcPull == 0))
        return;
    const uint missed = lazyMissedSteps(f.rowTags, f.rowTagCount, row, f.rowStep);
    const LazyFactors lazy = lazyFactors(missed, f.beta1, f.beta2);
    const float pullScale = 2.0f * b.dcWeight / 3.0f;
    [unroll] for (uint slot = 0; slot < kSlots; ++slot) {
        LazyRow r;
        if (((slots >> slot) & 1) == 0 || !lazyRow(slot, row, hyperOf(f), lazyBounds[slot], r))
            continue;
        if (slot == 0)
            r.step *= factor;
        DcPull pull = noPull();
        if (slot == 4 && b.dcWeight > 0) {
            pull.limit = kDcLimit;
            pull.scale = contributed ? select(channels, float3(pullScale), float3(0)) : float3(pullScale);
        }
        if (contributed) {
            const float squares = r.contribute(float4(gradients[slot][0], gradients[slot][1], gradients[slot][2], gradients[slot][3]), lazy, pull);
            if (slot == 4 && b.dcWeight > 0)
                regularizerLoss(b.dcLoss, b.dcWeight / (3.0f * float(b.forward.count)) * squares);
        } else {
            if (missed > 0)
                r.catchUp(lazy, missed, pull);
            r.decay(slot == 4 ? dcPull : float3(0));
        }
    }
    storeLazyTag(f.rowTags, f.rowTagCount, row, f.rowStep);
}

// Means, scaling, rotation, opacity and sh0 of a block.
void geometryBlock(Fused f, BackPush b, uint block, uint lane) {
    const FastPush p = b.forward;
    const uint row = block * 256 + lane;
    const bool valid = row < p.count;
    resetRanges(lane);
    const uint lazySlots = (fastStage & kLazyRows) != 0 ? f.lazySlots : 0;
    if (lane < kSlots && f.groups[lane].enabled != 0 && ((lazySlots >> lane) & 1) == 0)
        oldBounds[lane] = elementAt<float4>(f.groups[lane].bounds, block)[0];
    GroupMemoryBarrierWithGroupSync();
    if ((fastStage & kLazyRows) != 0)
        prepareRows(lazySlots, block, row, valid, lane);

    float2 us[kSlots][kMaxAttributes];
    Range ranges[kSlots];
    [unroll] for (uint slot = 0; slot < kSlots; ++slot) {
        ranges[slot] = emptyRange();
        [unroll] for (uint a = 0; a < kMaxAttributes; ++a)
            us[slot][a] = float2(0);
    }
    const uint work = valid ? workOf(p, row) : kInvisible;
    float raySteps = kRayUnobserved;
    const float3 camera = load3(p.camera, 0);
    if (valid) {
        const bool contributed = blended(p, work);
        float3 gc = float3(0), meanFromColour = float3(0);
        if (contributed) {
            gc = colourGradient(b, work);
            meanFromColour = f.shStage != 0 ? screen3(b, work, 9) : shPositionGradient(p, row, gc);
        }
        const RowGradients g = rowGradients(b, row, work, contributed, meanFromColour);
        if (f.opacityLoss != 0)
            regularizerLoss(f.opacityLoss, b.opacityWeight / float(b.opacityElements) * (1 / (1 + exp(-loadFloat(p.opacities, row)))));
        float3 dc = 0.28209479177387814f * gc, dcPull = float3(0);
        bool3 channels = bool3(true);
        if (b.dcWeight > 0 && (f.channels != 0 || contributed || any(abs(load3(p.sh0, row)) > kDcLimit))) {
            if (f.channels != 0) {
                const uint bits = elementAt<uint8_t>(f.channels, row)[0];
                channels = bool3((bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0);
            } else
                channels = regularizedChannels(b, row, work);
            // A lazy row that contributes is pulled from where the skipped steps leave it.
            if ((fastStage & kLazyRows) == 0 || !contributed)
                dcPull = dcRegularization(b, row, channels);
        }
        const float factor = f.meanFar != 0 ? farFactor(f, b, row) : 1;
        if (f.rayState != 0) {
            // The proposal sees the row as the image did, before any of its steps.
            float mask = 1;
            if (flagAt(f.groups[0].frozen, f.groups[0].frozenCount, row))
                mask *= f.groups[0].frozenScale;
            if (flagAt(f.groups[0].crop, f.groups[0].cropCount, row))
                mask *= f.groups[0].cropScale;
            const float3 scales = load3(p.scales, row);
            float bound = (10.0 / 3.0) * mask * f.rayMeanLr;
            if (f.meanMedian > 0 && flagAt(f.meanFar, f.meanFarCount, row))
                bound *= clamp(exp((scales.x + scales.y + scales.z) / 3) / f.meanMedian, 1., 300.);
            raySteps = rayDepthProposal(rowAt<float>(f.rayState, row, 6), load3(p.means, row), scales,
                                        uint64_t(rowAt<float>(p.rotations, row, 4)), float3(g.mean[0], g.mean[1], g.mean[2]),
                                        camera, mask, bound, f.rayLr);
        }
        const float gradients[kSlots][kMaxAttributes] = {{g.mean[0], g.mean[1], g.mean[2], 0},
                                                         {g.scale[0], g.scale[1], g.scale[2], 0},
                                                         {g.rotation[0], g.rotation[1], g.rotation[2], g.rotation[3]},
                                                         {g.opacity, 0, 0, 0},
                                                         {dc.x + dcPull.x, dc.y + dcPull.y, dc.z + dcPull.z, 0}};
        const uint widths[kSlots] = {3, 3, 4, 1, 3};
        [unroll] for (uint slot = 0; slot < kSlots; ++slot) {
            const AdamGroup group = f.groups[slot];
            if (group.enabled != 0 && ((lazySlots >> slot) & 1) == 0)
                stepRow(f, group, slot, row, slot == 0 ? factor : 1.0f, group.hold != 0 && !contributed, widths[slot],
                        gradients[slot], us[slot], ranges[slot]);
        }
        if ((fastStage & kLazyRows) != 0)
            stepLazyRows(f, b, lazySlots, row, contributed, factor, gradients, dcPull, channels);
    }
    [unroll] for (uint slot = 0; slot < kSlots; ++slot)
        foldRange(slot, ranges[slot]);
    GroupMemoryBarrierWithGroupSync();
    if (lane < kSlots && f.groups[lane].enabled != 0 && ((lazySlots >> lane) & 1) == 0) {
        const float4 mm = foldedBounds(lane);
        newBounds[lane] = mm;
        elementAt<float4>(f.groups[lane].bounds, block)[0] = mm;
    }
    GroupMemoryBarrierWithGroupSync();
    if (valid) {
        const uint widths[kSlots] = {3, 3, 4, 1, 3};
        [unroll] for (uint slot = 0; slot < kSlots; ++slot) {
            const AdamGroup group = f.groups[slot];
            if (group.enabled == 0 || ((lazySlots >> slot) & 1) != 0)
                continue;
            [unroll] for (uint a = 0; a < widths[slot]; ++a)
                storeCodes(group, uint64_t(row) * widths[slot] + a, encodeCodes(us[slot][a], newBounds[slot], group.bits));
        }
        if (f.logElongation > 0 || f.logThickness < 0)
            clampShape(f, f.groups[1], row, newBounds[1]);
        if (f.rayState != 0)
            rayDepthCommit(rowAt<float>(f.rayState, row, 6), rowAt<float>(p.means, row, 3), rowAt<float>(p.scales, row, 3),
                           raySteps, camera, f.rayFar);
        if (work != kInvisible)
            foldStatistics(f, p.count, row);
        addNoise(f, b, row);
    }
    if ((fastStage & kLazyRows) != 0)
        finishRows(lazySlots, block, row, valid, lane);
    GroupMemoryBarrierWithGroupSync();
}

// What follows the Adam steps, for a backward that ran them separately.
void finishBlock(Fused f, BackPush b, uint block, uint lane) {
    const uint row = block * 256 + lane;
    if (row >= b.forward.count)
        return;
    if (f.logElongation > 0 || f.logThickness < 0) {
        const AdamGroup scaling = f.groups[1];
        clampShape(f, scaling, row, scaling.bounds != 0 ? elementAt<float4>(scaling.bounds, block)[0] : float4(0));
    }
    if (workOf(b.forward, row) != kInvisible)
        foldStatistics(f, b.forward.count, row);
    addNoise(f, b, row);
}

// Pull of a row's SH-rest gradient on its position, kept in the screen row for the geometry stage.
void storeFromColour(BackPush b, uint work, float3 fromColour) {
    Ptr<float, Access.ReadWrite> screenRowAt = (Ptr<float, Access.ReadWrite>)screenRow(b, work);
    screenRowAt[9] = fromColour.x;
    screenRowAt[10] = fromColour.y;
    screenRowAt[11] = fromColour.z;
}
// SH-rest of a block when rows the view did not use wait: their moments and values are not even read.
void lazyShBlock(Fused f, BackPush b, uint block, uint lane) {
    const FastPush p = b.forward;
    const uint row = block * 256 + lane;
    const bool valid = row < p.count;
    const uint work = valid ? workOf(p, row) : kInvisible;
    const bool contributed = valid && blended(p, work);
    if (!groupAny(contributed, lane))
        return;
    const ShLayout sh = {p.shFormat, p.rest, p.activeBases};
    prepareSh(sh, block, row, valid, lane);
    if (contributed) {
        const float3 offset = load3(p.means, row) - load3(p.camera, 0);
        ColourShGradient source = colourShGradient(colourGradient(b, work), direction(offset));
        float3 pull = float3(0);
        const float coef = b.shWeight > 0 ? shRegularizationScale(b) : 0;
        if (coef > 0) {
            const bool3 channels = f.groups[4].enabled != 0 ? regularizedChannels(b, row, work) : bool3(true);
            pull = select(channels, float3(2.0f * coef), float3(0));
        }
        LazyShRow r;
        if (lazyShRow(sh, row, hyperOf(f), r)) {
            const uint missed = lazyMissedSteps(f.shTags, f.shTagCount, row, f.shStep);
            const float squares = r.contribute(source, pull, lazyFactors(missed, f.beta1, f.beta2));
            if (coef > 0)
                regularizerLoss(b.shLoss, coef * squares);
            storeFromColour(b, work, directionToPosition(offset, source.byView));
        } else
            storeFromColour(b, work, shPositionGradient(p, row, source.colour));
        storeLazyTag(f.shTags, f.shTagCount, row, f.shStep);
    }
    finishSh(sh, block, row, valid, lane);
}
// SH-rest of a block. The moments and values of 48 cells do not fit in registers, so the step is computed twice: once
// for the block's new bounds, once to store.
void shBlock(Fused f, BackPush b, uint block, uint lane) {
    const FastPush p = b.forward;
    const AdamGroup g = f.groups[5];
    const uint row = block * 256 + lane, cells = (p.rest * 3 + 3) / 4 * 4;
    const uint active = p.activeBases > 9 ? 48 : p.activeBases > 4 ? 24 : 12; // cells the step moves, whole slots
    const bool valid = row < p.count, quantized = p.shFormat == 3;
    resetRanges(lane);
    if (lane == 0) {
        oldBounds[0] = elementAt<float4>(g.bounds, block)[0];
        oldBounds[1] = quantized ? float4(elementAt<float2>(g.valueBounds, block)[0], 0, 0) : float4(0);
    }
    GroupMemoryBarrierWithGroupSync();
    const float4 mm = oldBounds[0];
    ShRow values = {shRowAddress(g.parameter, p.shFormat, p.rest, row), p.shFormat, oldBounds[1].xy};
    const uint64_t moments = g.packed + shSlotStart(row, cells / 4) * 8;

    const uint work = valid ? workOf(p, row) : kInvisible;
    float3 gc = float3(0);
    float basis[16];
    [unroll] for (uint k = 0; k < 16; ++k)
        basis[k] = 0;
    float3 pull = float3(0);
    float step = 0;
    bool apply = false, hold = false;
    Range momentRange = emptyRange(), valueRange = emptyRange();
    if (valid) {
        apply = rowStep(g, row, step);
        const bool contributed = blended(p, work);
        hold = g.hold != 0 && !contributed;
        if (contributed) {
            gc = colourGradient(b, work);
            shBasis(direction(load3(p.means, row) - load3(p.camera, 0)), basis);
            storeFromColour(b, work, shPositionGradient(p, row, gc));
        }
        if (b.dcWeight > 0 || b.shWeight > 0) {
            const bool3 channels = regularizedChannels(b, row, work);
            if (f.channels != 0)
                elementAt<uint8_t>(f.channels, row)[0] = uint8_t((channels.x ? 1 : 0) | (channels.y ? 2 : 0) | (channels.z ? 4 : 0));
            if (b.shWeight > 0) {
                const float coef = shRegularizationScale(b);
                float loss = 0;
                for (uint a = 0; a < (p.activeBases - 1) * 3; ++a) {
                    const float v = values.load(a);
                    loss += coef * v * v;
                }
                regularizerLoss(b.shLoss, loss);
                pull = float3(channels.x ? 2.0f * coef : 0, channels.y ? 2.0f * coef : 0, channels.z ? 2.0f * coef : 0);
            }
        }
        for (uint a = 0; a < cells; ++a) {
            const float3 next = shStep(f, g, p, mm, moments, values, a, basis, gc, pull, active, apply, hold, step);
            momentRange.add(encodeUS(next.x, next.y));
            if (quantized && a < g.valueCells)
                valueRange.add(float2(next.z, 0));
        }
    }
    foldRange(0, momentRange);
    foldRange(1, valueRange);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        newBounds[0] = foldedBounds(0);
        elementAt<float4>(g.bounds, block)[0] = newBounds[0];
        if (quantized) {
            const float4 folded = foldedBounds(1);
            newBounds[1] = folded;
            elementAt<float2>(g.valueBounds, block)[0] = folded.xy;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (valid) {
        const float4 to = newBounds[0];
        const float2 valueTo = quantized ? newBounds[1].xy : float2(0);
        for (uint a = 0; a < cells; ++a) {
            const float3 next = shStep(f, g, p, mm, moments, values, a, basis, gc, pull, active, apply, hold, step);
            const uint2 codes = encodeCodes(encodeUS(next.x, next.y), to, 8);
            Ptr<uint8_t, Access.ReadWrite> cell = (Ptr<uint8_t, Access.ReadWrite>)moments;
            const uint index = shRowIndex(1, a) * 2;
            cell[index] = uint8_t(codes.x);
            cell[index + 1] = uint8_t(codes.y);
            if (!quantized || a < g.valueCells)
                values.store(a, next.z, valueTo);
        }
    }
    GroupMemoryBarrierWithGroupSync();
}
// Moments and value of one SH cell after its step.
float3 shStep(Fused f, AdamGroup g, FastPush p, float4 mm, uint64_t moments, ShRow values, uint a, float basis[16],
              float3 gc, float3 pull, uint active, bool apply, bool hold, float step) {
    const uint index = shRowIndex(1, a) * 2;
    Ptr<uint8_t, Access.Read> cell = (Ptr<uint8_t, Access.Read>)moments;
    float2 mv = decodeMV(decodeCodes(uint2(cell[index], cell[index + 1]), mm, 8));
    const bool stored = values.format != 3 || a < g.valueCells;
    float value = stored ? values.load(a) : 0;
    if (apply) {
        float grad = 0;
        if (a < active) {
            grad = shValueGradient(p, basis, gc, a);
            if (a < (p.activeBases - 1) * 3)
                grad += pull[a % 3] * value;
        }
        mv = float2(fma(f.beta1, mv.x, (1.0f - f.beta1) * grad),
                    fma(f.beta2, mv.y, roundedMul(roundedMul(1.0f - f.beta2, grad), grad)));
        if (a < active && !hold)
            value = adamUpdate(value, step, mv.x, mv.y, g.bc2, f.eps);
    }
    return float3(mv, value);
}

[numthreads(256, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 groups = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    BackPush b = parameters.back;
    specializeFast(b.forward, fastStage);
    if (frameDropped(b.forward))
        return;
    for (uint block = gid.x; block < (b.forward.count + 255) / 256; block += groups.x) {
        if (b.forward.stage == 0 && (fastStage & kLazySh) != 0)
            lazyShBlock(parameters, b, block, lane);
        else if (b.forward.stage == 0)
            shBlock(parameters, b, block, lane);
        else if (b.forward.stage == 1)
            geometryBlock(parameters, b, block, lane);
        else
            finishBlock(parameters, b, block, lane);
    }
}
