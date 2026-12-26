/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
// Lazy optimizer steps outside the FastGS backward, and what brings lazy rows up to date (see lazy_adam.slangh).
#include "lazy_sh.slangh"
[SpecializationConstant] const uint lazyOperation = 0;
static const uint kStepRows = 0, kSettleRows = 1, kStepSh = 2, kStepShColour = 3, kSettleSh = 4, kTightenSh = 5, kTagRows = 6;
struct LazyPush {
    AdamGroup groups[6];
    uint64_t gradients[6];
    uint64_t rowTags, shTags;
    uint64_t colour, means, view; // the gradient of the colours, where they were evaluated, and world to camera
    uint rows, seed;
    uint rowTagCount, rowStep, shTagCount, shStep;
    uint slots; // mask of the 16-bit groups
    uint shFormat, rest, activeBases, colourStride, padding;
    float beta1, beta2, eps;
    float dcLimit, dcPull; // what the skipped steps owe the regularizers
    float shPull;
};
[[vk::binding(0, 0)]] ConstantBuffer<LazyPush, Std430DataLayout> parameters;
AdamGroup adamGroup(uint slot) { return parameters.groups[slot]; }

bool nonzero(float x) { return asuint(x) != 0; }
// Clears a stored gradient once every read of it has completed.
void clearIfNonZero(Ptr<float, Access.ReadWrite> at) {
    if (nonzero(at[0]))
        at[0] = 0;
}
void stepRows(LazyPush p, uint block, uint row, bool valid, uint lane) {
    float gradient[kMomentSlots][4];
    uint bits = 0;
    [unroll] for (uint slot = 0; slot < kRestSlot; ++slot)
        [unroll] for (uint i = 0; i < 4; ++i) {
            gradient[slot][i] = 0;
            if (valid && ((p.slots >> slot) & 1) != 0 && i < slotWidth(slot))
                gradient[slot][i] = elementAt<float>(p.gradients[slot], uint64_t(row) * slotWidth(slot) + i)[0];
            bits |= asuint(gradient[slot][i]);
        }
    if (!groupAny(bits != 0, lane))
        return;
    prepareRows(p.slots, block, row, valid, lane);
    if (bits != 0) {
        const AdamHyper hyper = {p.beta1, p.beta2, p.eps, p.seed};
        const LazyFactors lazy = lazyFactors(lazyMissedSteps(p.rowTags, p.rowTagCount, row, p.rowStep), p.beta1, p.beta2);
        bool stepped = false;
        [unroll] for (uint slot = 0; slot < kRestSlot; ++slot) {
            LazyRow r;
            if (((p.slots >> slot) & 1) != 0 && lazyRow(slot, row, hyper, lazyBounds[slot], r)) {
                r.contribute(float4(gradient[slot][0], gradient[slot][1], gradient[slot][2], gradient[slot][3]), lazy, noPull());
                stepped = true;
            }
        }
        if (stepped)
            storeLazyTag(p.rowTags, p.rowTagCount, row, p.rowStep);
    }
    finishRows(p.slots, block, row, valid, lane);
    // Clear gradients only after every read and contribution is complete so SPIRV-Cross
    // on MoltenVK cannot forward PhysicalStorageBuffer loads past the store.
    if (bits != 0) {
        [unroll] for (uint slot = 0; slot < kRestSlot; ++slot)
            [unroll] for (uint i = 0; i < 4; ++i) {
                if (((p.slots >> slot) & 1) != 0 && i < slotWidth(slot))
                    clearIfNonZero(elementAt<float>(p.gradients[slot], uint64_t(row) * slotWidth(slot) + i));
            }
    }
}
void settleRows(LazyPush p, uint block, uint row) {
    const uint missed = lazyFlushSteps(p.rowTags, p.rowTagCount, row, p.rowStep);
    if (missed == 0)
        return;
    const AdamHyper hyper = {p.beta1, p.beta2, p.eps, p.seed};
    const LazyFactors lazy = lazyFactors(missed, p.beta1, p.beta2);
    [unroll] for (uint slot = 0; slot < kRestSlot; ++slot) {
        LazyRow r;
        if (((p.slots >> slot) & 1) == 0 || !lazyRow(slot, row, hyper, elementAt<float4>(adamGroup(slot).bounds, block)[0], r))
            continue;
        const DcPull pull = {p.dcLimit, float3(slot == 4 ? p.dcPull : 0)};
        r.catchUp(lazy, missed, pull);
    }
    storeLazyTag(p.rowTags, p.rowTagCount, row, p.rowStep);
}
void stepSh<G : IShGradient>(LazyPush p, ShLayout sh, uint block, uint row, bool valid, uint lane,
                             bool active, inout G source) {
    prepareSh(sh, block, row, valid, lane);
    if (active) {
        const AdamHyper hyper = {p.beta1, p.beta2, p.eps, p.seed};
        LazyShRow r;
        if (lazyShRow(sh, row, hyper, r)) {
            const uint missed = lazyMissedSteps(p.shTags, p.shTagCount, row, p.shStep);
            r.contribute(source, float3(0), lazyFactors(missed, p.beta1, p.beta2));
            storeLazyTag(p.shTags, p.shTagCount, row, p.shStep);
        }
    }
    finishSh(sh, block, row, valid, lane);
}
void settleSh(LazyPush p, ShLayout sh, uint block, uint row, bool valid, uint lane) {
    const uint missed = valid ? lazyFlushSteps(p.shTags, p.shTagCount, row, p.shStep) : 0;
    if (!groupAny(missed != 0, lane))
        return;
    prepareSh(sh, block, row, valid, lane);
    if (missed != 0) {
        const AdamHyper hyper = {p.beta1, p.beta2, p.eps, p.seed};
        LazyShRow r;
        if (lazyShRow(sh, row, hyper, r))
            r.catchUp(p.shPull, lazyFactors(missed, p.beta1, p.beta2));
        storeLazyTag(p.shTags, p.shTagCount, row, p.shStep);
    }
    GroupMemoryBarrierWithGroupSync();
}
// Shrinks the bounds of a block's moments to what they hold.
void tightenSh(ShLayout sh, uint block, uint row, bool valid, uint lane) {
    const float4 stored = elementAt<float4>(adamGroup(kRestSlot).bounds, block)[0];
    if (lane < 3)
        momentOverflow[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
    if (unsetBounds(stored))
        return;
    const uint64_t moments = momentRow(sh, row);
    float2 most = float2(0);
    if (valid)
        for (uint k = 0; k < sh.slots(); ++k) {
            const uint2 words = ((Ptr<uint2, Access.Read>)(moments + k * 256))[0];
            [unroll] for (uint c = 0; c < 4; ++c) {
                const uint pair = (words[c / 2] >> ((c & 1) * 16)) & 0xffff;
                if ((pair >> 8) != 0 || stored.z > 0)
                    most = max(most, float2(abs(stored.x + (stored.y - stored.x) * (float(pair & 0xff) * (1.0f / 255.0f))),
                                            stored.z + (stored.w - stored.z) * (float(pair >> 8) * (1.0f / 255.0f))));
            }
        }
    most = WaveActiveMax(most);
    if (WaveIsFirstLane()) {
        uint previous;
        InterlockedMax(momentOverflow[0], asuint(most.x), previous);
        InterlockedMax(momentOverflow[1], asuint(most.y), previous);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        const float u = max(roundedMul(roundedMul(asfloat(momentOverflow[0]), 128.0f / 127.0f), 1.2f), 0.25f), s = max(asfloat(momentOverflow[1]) + 2, 16.0f);
        momentOverflow[2] = sparseHalfWidth(stored, 8) > u * 1.35f || stored.w > s + 4 || stored.z > 0 ? 1 : 0;
        lazyBounds[0] = sparseBounds(u, s, 8);
    }
    GroupMemoryBarrierWithGroupSync();
    if (momentOverflow[2] != 0 && valid)
        requantizeShMoments(moments, sh.slots(), stored, lazyBounds[0]);
    // The other lanes may still read the old bounds.
    GroupMemoryBarrierWithGroupSync();
    if (momentOverflow[2] != 0 && lane == 0)
        elementAt<float4>(adamGroup(kRestSlot).bounds, block)[0] = lazyBounds[0];
    GroupMemoryBarrierWithGroupSync();
}
// Camera centre -R^T t of a row-major world-to-camera matrix.
float3 cameraCentre(uint64_t view) {
    Ptr<float, Access.Read> m = (Ptr<float, Access.Read>)view;
    return float3(-(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]), -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                  -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11]));
}

[numthreads(256, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 groupCount = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    const LazyPush p = parameters;
    const ShLayout sh = {p.shFormat, p.rest, p.activeBases};
    for (uint block = gid.x; block < (p.rows + 255) / 256; block += groupCount.x) {
        const uint row = block * 256 + lane;
        const bool valid = row < p.rows;
        if (lazyOperation == kStepRows)
            stepRows(p, block, row, valid, lane);
        else if (lazyOperation == kSettleRows) {
            if (valid)
                settleRows(p, block, row);
        } else if (lazyOperation == kStepSh) {
            StoredShGradient source = {shRowAddress(p.gradients[kRestSlot], 1, p.rest, row)};
            uint bits = 0;
            if (valid)
                for (uint a = 0; a < sh.active(); ++a)
                    bits |= asuint(source.load(a));
            if (!groupAny(bits != 0, lane))
                continue;
            stepSh(p, sh, block, row, valid, lane, bits != 0, source);
            if (bits != 0)
                for (uint a = 0; a < sh.active(); ++a)
                    clearIfNonZero(((Ptr<float, Access.ReadWrite>)source.address) + shRowIndex(1, a));
        } else if (lazyOperation == kStepShColour) {
            float3 colour = float3(0);
            if (valid) {
                Ptr<float, Access.ReadWrite> at = rowAt<float>(p.colour, row, p.colourStride);
                colour = float3(at[0], at[1], at[2]);
            }
            const bool active = any(colour != 0);
            if (!groupAny(active, lane))
                continue;
            ColourShGradient source = colourShGradient(colour, float3(0));
            if (active)
                source.view = direction(loadFloat3(p.means, row) - cameraCentre(p.view));
            stepSh(p, sh, block, row, valid, lane, active, source);
        } else if (lazyOperation == kSettleSh)
            settleSh(p, sh, block, row, valid, lane);
        else if (lazyOperation == kTightenSh)
            tightenSh(sh, block, row, valid, lane);
        else if (valid) {
            storeLazyTag(p.rowTags, p.rowTagCount, row, p.rowStep);
            storeLazyTag(p.shTags, p.shTagCount, row, p.shStep);
        }
    }
}
