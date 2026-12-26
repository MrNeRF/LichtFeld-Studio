/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// The geometry step of the FastGS backward when a splat that the view did not use owes nothing but the decay of its
// moments: preprocess_backward_sparse_geom_cu and adam_decay_invisible_geom_cu of kernels_backward.cuh. The splats
// that contributed take the first stage and all others the second, which needs far fewer registers. Moments are
// stored at once under bounds that only grow (lazy_adam.slangh). fast_fused.slang has the general step.
#include "fast_step.slangh"
static const uint kUsedRows = 1, kOtherRows = 2, kStage = fastStage & 15;
// Specialization bits of this shader, next to those of the forward and the gradients (fast_rows() of
// fast_backward_vulkan.cpp). What is off does not cost registers.
static const bool kRayDepth = (fastStage & (1u << 20)) != 0, kLosses = (fastStage & (1u << 21)) != 0;
static const bool kEffectiveRank = (fastStage & (1u << 23)) != 0, kNoise = (fastStage & (1u << 24)) != 0;
static const bool kColourPull = (fastStage & (1u << 26)) != 0, kShStageRan = (fastStage & (1u << 27)) != 0;

// Slot of the i-th step: sh0, means, rotation, scaling, opacity. The steps are one loop over an index the compiler
// does not know: with a copy of the step for each group the driver takes twice the registers.
uint stepOrder(uint i) { return (0x31204u >> (i * 4)) & 15; }
void decayGroup(Fused f, uint slot, uint row, float factor, float3 gradient) {
    LazyRow r;
    if (((f.stepSlots >> slot) & 1) == 0 || !lazyRow(slot, row, hyperOf(f), lazyBounds[slot], r))
        return;
    r.step *= factor;
    r.decay(gradient);
}
void limitShape(Fused f, uint row) {
    if (f.logElongation > 0 || f.logThickness < 0)
        clampShape(f, adamGroup(1), row, lazyBounds[1]);
}

void usedRow(Fused f, BackPush b, uint row, uint work) {
    const FastPush p = b.forward;
    // Every gradient is of the row as the image saw it, before any of its steps.
    countVisible(b, row, work, true);
    const float3 gc = colourGradient(b, work);
    const SplattingGradients g = splattingGradients(b, row, work, kShStageRan ? screen3(b, work, 9) : shPositionGradient(p, row, gc));
    const float4 rotation = rotationGradients(b, row, work, g);
    const float3 shape = scaleGradients(b, row, g);
    float scale[3] = {shape.x, shape.y, shape.z};
    shapeLosses(b, row, true, scale);
    const float factor = f.meanFar != 0 ? farFactor(f, b, row) : 1;
    float raySteps = kRayUnobserved;
    float3 camera = 0;
    if (kRayDepth) {
        const AdamGroup means = adamGroup(0);
        camera = load3(p.camera, 0);
        float mask = 1;
        if (flagAt(means.frozen, means.frozenCount, row))
            mask *= means.frozenScale;
        if (flagAt(means.crop, means.cropCount, row))
            mask *= means.cropScale;
        raySteps = rayDepthProposal(rowAt<float>(f.rayState, row, 6), load3(p.means, row), load3(p.scales, row),
                                    uint64_t(rowAt<float>(p.rotations, row, 4)), g.mean, camera, mask,
                                    (10.0 / 3.0) * mask * f.rayMeanLr * factor, f.rayLr);
    }
    const LazyFactors lazy = lazyFactors(lazyMissedSteps(f.rowTags, f.rowTagCount, row, f.rowStep), f.beta1, f.beta2);
    for (uint i = 0; i < kRestSlot; ++i) {
        const uint slot = stepOrder(i);
        LazyRow r;
        const bool steps = ((f.stepSlots >> slot) & 1) != 0 && lazyRow(slot, row, hyperOf(f), lazyBounds[slot], r);
        float4 gradient = rotation;
        LazyFactors owed = lazy;
        if (((f.lazySlots >> slot) & 1) == 0)
            owed = lazyFactors(0, f.beta1, f.beta2);
        DcPull pull = noPull();
        if (slot == 0) {
            gradient = float4(g.mean, 0);
            r.step *= factor;
        } else if (slot == 1)
            gradient = float4(scale[0], scale[1], scale[2], 0);
        else if (slot == 3)
            gradient = float4(g.opacity, 0, 0, 0);
        else if (slot == 4) {
            gradient = float4(0.28209479177387814f * gc, 0);
            if (kColourPull) {
                const float3 shown = ((Ptr<float4, Access.Read>)attributeRow(p, work))[1].xyz, wanted = screen3(b, work, 6);
                pull.limit = kDcLimit;
                pull.scale = select(shown >= 0 || wanted < 0, float3(2.0f * b.dcWeight / 3.0f), float3(0));
            }
        }
        if (steps) {
            const float squares = r.contribute(gradient, owed, pull);
            if (kColourPull && kLosses && slot == 4)
                regularizerLoss(b.dcLoss, b.dcWeight / (3.0f * float(p.count)) * squares);
        }
        if (slot == 1)
            limitShape(f, row);
    }
    storeLazyTag(f.rowTags, f.rowTagCount, row, f.rowStep);
    if (kRayDepth)
        rayDepthCommit(rowAt<float>(f.rayState, row, 6), rowAt<float>(p.means, row, 3), rowAt<float>(p.scales, row, 3),
                       raySteps, camera, f.rayFar);
    foldStatistics(f, p.count, row);
    if (kNoise)
        addNoise(f, b, row);
}

void otherRow(Fused f, BackPush b, uint row, uint work) {
    const FastPush p = b.forward;
    if (work != kInvisible) {
        countVisible(b, row, work, false);
        foldStatistics(f, p.count, row);
    }
    float3 pull = 0;
    if (kColourPull && any(abs(load3(p.sh0, row)) > kDcLimit))
        pull = dcRegularization(b, row, regularizedChannels(b, row, work));
    if (kLosses) {
        float unused[3] = {0, 0, 0};
        shapeLosses(b, row, false, unused);
    }
    // A lazy row waits unless it has no tag yet or the pull on its colour acts. Then it catches up first.
    const bool tagged = f.rowTags != 0 && row < f.rowTagCount && lazyTag(f.rowTags, row) != 0;
    const uint waiting = tagged && all(pull == 0) ? f.lazySlots : 0;
    if (f.lazySlots != 0 && waiting == 0) {
        const uint missed = lazyMissedSteps(f.rowTags, f.rowTagCount, row, f.rowStep);
        if (missed > 0) {
            const LazyFactors lazy = lazyFactors(missed, f.beta1, f.beta2);
            [unroll] for (uint slot = 0; slot < kRestSlot; ++slot) {
                LazyRow r;
                if (((f.lazySlots >> slot) & 1) == 0 || !lazyRow(slot, row, hyperOf(f), lazyBounds[slot], r))
                    continue;
                DcPull owed = noPull();
                if (kColourPull && slot == 4) {
                    owed.limit = kDcLimit;
                    owed.scale = float3(2.0f * b.dcWeight / 3.0f);
                }
                r.catchUp(lazy, missed, owed);
            }
        }
        storeLazyTag(f.rowTags, f.rowTagCount, row, f.rowStep);
    }
    const float factor = f.meanFar != 0 ? farFactor(f, b, row) : 1;
    for (uint i = 0; i < kRestSlot; ++i) {
        const uint slot = stepOrder(i);
        if (((waiting >> slot) & 1) == 0)
            decayGroup(f, slot, row, slot == 0 ? factor : 1, slot == 4 ? pull : float3(0));
        if (slot == 1)
            limitShape(f, row);
    }
    if (kNoise)
        addNoise(f, b, row);
}

[numthreads(256, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    const uint3 groups = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    const Fused f = parameters;
    BackPush b = f.back;
    specializeFast(b.forward, fastStage);
    if (frameDropped(b.forward))
        return;
    // Known from the condition for this shader, or from the specialization.
    b.gradW2c = 0;
    b.regRenderedOnly = 1;
    b.opacityWeight = 0;
    if (!kEffectiveRank)
        b.erankWeight = 0;
    if (!kColourPull)
        b.dcWeight = 0;
    if (!kLosses)
        b.scaleLoss = b.erankLoss = b.dcLoss = 0;
    for (uint block = gid.x; block < (b.forward.count + 255) / 256; block += groups.x) {
        const uint row = block * 256 + lane;
        const bool valid = row < b.forward.count;
        const uint work = valid ? workOf(b.forward, row) : kInvisible;
        const bool used = blended(b.forward, work), mine = valid && used == (kStage == kUsedRows);
        if (kStage == kUsedRows && !groupAny(mine, lane))
            continue;
        prepareRows(f.stepSlots, block, row, valid, lane);
        if (mine) {
            if (kStage == kUsedRows)
                usedRow(f, b, row, work);
            else
                otherRow(f, b, row, work);
        }
        finishRows(f.stepSlots, block, row, valid, lane);
    }
}
