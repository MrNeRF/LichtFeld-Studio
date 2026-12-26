#include "adam_codec.slangh"
#include "sh_basis.slangh"
#include "../../../core/include/core/gpu_address.slangh"
#include "../../../core/tensor/backend/vulkan/shaders/sh_decode.slangh"

struct Params {
    uint64_t parameter, packed, bounds, gradient, valueBounds;
    uint64_t frozenMask, cropMask, screenShare;
    uint64_t indices, scratch;
    uint primitives, attributes, bits, operation;
    uint slots, activeBases, valueBits, valueCells;
    uint indexCount, layout, entryCount, stage;
    uint frozenCount, cropCount;
    uint screenCount;
    float lr, bc1, bc2, beta1, beta2, eps;
    float frozenScale, cropScale;
    float screenLimit, screenPenalty, stepSize;
    uint64_t meanScales, meanFar;
    uint meanScaleCount, meanFarCount;
    float meanMedian;
    uint colourStride;
    // The SH step expands these instead of reading a gradient: the gradient of the colours, where they were evaluated,
    // and the world-to-camera matrix.
    uint64_t colour, means, view;
};
[[vk::binding(0, 0)]] ConstantBuffer<Params, Std430DataLayout> parameters;
[SpecializationConstant] const uint adamOperation = 0;
// Bits of entryCount.
static const uint kMeanStep = 1, kScreenShare = 2, kClearGradient = 4;

void clearGradientIfNonZero(Params p, uint64_t cell) {
    Ptr<float, Access.ReadWrite> at = elementAt<float>(p.gradient, cell);
    if (asuint(at[0]) != 0)
        at[0] = 0;
}
// Where a row's SH-rest gradient comes from: the stored buffer, or the colour's gradient and the viewing direction.
struct ShGradient {
    float3 colour;
    float basis[16];
};
ShGradient shGradient(Params p, uint row, bool valid) {
    ShGradient s;
    s.colour = float3(0);
    [unroll] for (uint k = 0; k < 16; ++k)
        s.basis[k] = 0;
    if (p.colour == 0 || !valid)
        return s;
    Ptr<float, Access.ReadWrite> colour = rowAt<float>(p.colour, row, p.colourStride);
    s.colour = float3(colour[0], colour[1], colour[2]);
    if (any(s.colour != 0)) {
        Ptr<float, Access.Read> m = (Ptr<float, Access.Read>)p.view;
        const float3 centre = -float3(m[0] * m[3] + m[4] * m[7] + m[8] * m[11], m[1] * m[3] + m[5] * m[7] + m[9] * m[11],
                                      m[2] * m[3] + m[6] * m[7] + m[10] * m[11]);
        shBasis(direction(loadFloat3(p.means, row) - centre), s.basis);
    }
    return s;
}
float shGradientAt(Params p, ShGradient s, uint64_t cell, uint a) {
    if (p.colour != 0)
        return a / 3 + 1 < p.activeBases ? s.basis[min(a / 3 + 1, 15u)] * s.colour[a % 3] : 0;
    return elementAt<float>(p.gradient, cell)[0];
}

groupshared float red[4][256];
groupshared float4 newMomentBounds;
groupshared float2 newValueBounds;
groupshared float4 oldMomentBounds;
groupshared float2 oldValueBounds;

// The kernel replaces a block's bounds in place, and bounds are read through
// read-only pointers the compiler may re-load at every use (SPIRV-Cross on
// MoltenVK does). Snapshot them once in shared memory so no thread decodes
// with bounds another thread already replaced. Every thread must call it.
float4 loadOldBounds(Params p, uint block, uint lane) {
    if (lane == 0) {
        oldMomentBounds = ((Ptr<float4, Access.Read>)p.bounds)[block];
        // Keep the physical read valid even when a driver speculates it past
        // the optional-buffer test. Fall back to this group's own float4 block,
        // not float2[block] of that allocation: other groups update their moment
        // bounds in place. Discard the fallback value and preserve p.valueBounds
        // itself, which also selects the SH codec.
        uint64_t valueBoundsAddress = p.valueBounds != 0
            ? p.valueBounds + uint64_t(block) * 8u
            : p.bounds + uint64_t(block) * 16u;
        float2 valueBounds = ((Ptr<float2, Access.Read>)valueBoundsAddress)[0];
        oldValueBounds = p.valueBounds != 0 ? valueBounds : float2(0);
    }
    GroupMemoryBarrierWithGroupSync();
    return oldMomentBounds;
}

// The caller consumes the result in lane zero; every lane reaches both barriers.
float4 blockMin4(float4 value, uint lane) {
    if (WaveGetLaneCount() == 32) {
        float4 part = WaveActiveMin(value);
        if (WaveGetLaneIndex() == 0) {
            [unroll] for (uint i = 0; i < 4; ++i)
                red[i][lane / 32] = part[i];
        }
        GroupMemoryBarrierWithGroupSync();
        float4 total = lane < 8 ? float4(red[0][lane], red[1][lane], red[2][lane], red[3][lane]) : float4(1e30f);
        total = WaveActiveMin(total);
        GroupMemoryBarrierWithGroupSync();
        return total;
    }
    [unroll] for (uint i = 0; i < 4; ++i)
        red[i][lane] = value[i];
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) {
            [unroll] for (uint i = 0; i < 4; ++i)
                red[i][lane] = qMin(red[i][lane], red[i][lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    return float4(red[0][0], red[1][0], red[2][0], red[3][0]);
}
float2 loadUS(Params p, uint64_t cell, float4 mm) {
    uint u, s;
    if (p.bits == 16) {
        Ptr<uint16_t, Access.ReadWrite> packed = rowAt<uint16_t>(p.packed, cell, 2);
        u = packed[0]; s = packed[1];
    } else {
        Ptr<uint8_t, Access.ReadWrite> packed = rowAt<uint8_t>(p.packed, cell, 2);
        u = packed[0]; s = packed[1];
    }
    return float2(qDecode(u, mm.x, mm.y, p.bits), qDecode(s, mm.z, mm.w, p.bits));
}
void storeUS(Params p, uint64_t cell, float2 us, float4 mm) {
    uint u = qCode(us.x, mm.x, mm.y, p.bits), s = qCode(us.y, mm.z, mm.w, p.bits);
    if (p.bits == 16) {
        Ptr<uint16_t, Access.ReadWrite> packed = rowAt<uint16_t>(p.packed, cell, 2);
        packed[0] = uint16_t(u); packed[1] = uint16_t(s);
    } else {
        Ptr<uint8_t, Access.ReadWrite> packed = rowAt<uint8_t>(p.packed, cell, 2);
        packed[0] = uint8_t(u); packed[1] = uint8_t(s);
    }
}
uint64_t shSlot(uint row, uint k, uint slots) { return shSlotStart(row, slots) + k * 32; }
uint64_t shQ16Index(Params p, uint row, uint k, uint c) {
    uint cell = k * 4 + c;
    return ((uint64_t(row / 32) * p.valueCells + cell) * 32 + row % 32);
}
float loadShValue(Params p, uint row, uint64_t slot, uint k, uint c, float2 bounds) {
    if (p.valueBits == 16 && p.valueBounds != 0 && p.valueCells > 0) {
        uint cell = k * 4 + c;
        if (cell >= p.valueCells) return 0.0f;
        uint code = elementAt<uint16_t>(p.parameter, shQ16Index(p, row, k, c))[0];
        return fma(bounds.y - bounds.x, float(code) * (1.0f / 65535.0f), bounds.x);
    }
    if (p.valueBits == 16)
        return f16tof32(elementAt<uint16_t>(p.parameter, slot * 4 + c)[0]);
    return elementAt<float>(p.parameter, slot * 4 + c)[0];
}
void storeShValue(Params p, uint row, uint64_t slot, uint k, uint c, float value, float2 bounds) {
    if (p.valueBits == 16 && p.valueBounds != 0 && p.valueCells > 0) {
        uint cell = k * 4 + c;
        if (cell >= p.valueCells) return;
        uint code = qCode(value, bounds.x, bounds.y, 16);
        elementAt<uint16_t>(p.parameter, shQ16Index(p, row, k, c))[0] = uint16_t(code);
    } else if (p.valueBits == 16) {
        elementAt<uint16_t>(p.parameter, slot * 4 + c)[0] = uint16_t(f32tof16(value));
    } else {
        elementAt<float>(p.parameter, slot * 4 + c)[0] = value;
    }
}
float rowScale(Params p, uint row, bool sh) {
    float scale = sh ? p.stepSize : p.lr * p.bc1;
    if (p.frozenMask != 0 && row < p.frozenCount && ((Ptr<uint8_t, Access.Read>)p.frozenMask)[row] != 0)
        scale *= p.frozenScale;
    if (p.cropMask != 0 && row < p.cropCount && ((Ptr<uint8_t, Access.Read>)p.cropMask)[row] != 0)
        scale *= p.cropScale;
    return scale;
}
// First-moment-only term (see screen_share.cuh): feeding it into v overflows v.
float hinge(Params p, uint row, float oldV) {
    if ((p.entryCount & kScreenShare) == 0 || p.screenShare == 0 || !(p.screenLimit > 0.0f && p.screenLimit < 1.0f) || !(p.screenPenalty > 0.0f)) return 0.0f;
    if (row >= p.screenCount) return 0.0f;
    float share = ((Ptr<float, Access.Read>)p.screenShare)[row];
    if (!(share > p.screenLimit)) return 0.0f;
    float h = p.screenPenalty * log2(share / p.screenLimit);
    return h * (sqrt(oldV) * p.bc2 + p.eps);
}

void run(Params p, uint block, uint groups, uint lane) {
    uint row = block * 256 + lane;
    if (p.operation == 0) {
        uint attrs = min(p.attributes, 16u);
        float4 oldmm = loadOldBounds(p, block, lane);
        float usU[16], usS[16], grad[16], m[16], v[16];
        float umin = 1e30f, umax = -1e30f, smin = 1e30f, smax = -1e30f;
        bool valid = row < p.primitives;
        bool apply = valid;
        float step = rowScale(p, row, false);
        if (valid && (p.entryCount & kMeanStep) != 0 && p.meanScales != 0 && p.meanFar != 0 &&
            row < p.meanFarCount && uint64_t(row) * 3 + 2 < p.meanScaleCount && p.meanMedian > 0.0f &&
            ((Ptr<uint8_t, Access.Read>)p.meanFar)[row] != 0) {
            const float3 scales = loadFloat3(p.meanScales, row);
            float extent = exp((scales[0] + scales[1] + scales[2]) * (1.0f / 3.0f));
            step *= qMin(qMax(extent / p.meanMedian, 1.0f), 300.0f);
        }
        if (valid && p.frozenMask != 0 && row < p.frozenCount && ((Ptr<uint8_t, Access.Read>)p.frozenMask)[row] != 0 && p.frozenScale == 0.0f) apply = false;
        if (valid && p.cropMask != 0 && row < p.cropCount && ((Ptr<uint8_t, Access.Read>)p.cropMask)[row] != 0 && p.cropScale == 0.0f) apply = false;
        if (valid) for (uint a=0; a<attrs; ++a) {
            uint64_t cell = uint64_t(row) * attrs + a;
            float2 mv = decodeMV(loadUS(p, cell, oldmm));
            m[a]=mv.x; v[a]=mv.y;
            float g=elementAt<float>(p.gradient, cell)[0];
            float h=0.0f;
            if (p.screenShare != 0 && row < p.primitives && (p.entryCount & kScreenShare) != 0)
                h = hinge(p,row,mv.y);
            if (apply) {
                m[a] = fma(p.beta1, mv.x, (1.0f-p.beta1)*(g+h));
                v[a] = fma(p.beta2, mv.y, roundedMul(roundedMul(1.0f-p.beta2,g),g));
                Ptr<float, Access.ReadWrite> parameter = elementAt<float>(p.parameter, cell);
                parameter[0] = adamUpdate(parameter[0], step, m[a], v[a], p.bc2, p.eps);
            }
            float2 us=encodeUS(m[a],v[a]); usU[a]=us.x; usS[a]=us.y;
            umin=qMin(umin,us.x); umax=qMax(umax,us.x); smin=qMin(smin,us.y); smax=qMax(smax,us.y);
        }
        float4 reduced = blockMin4(float4(umin, -umax, smin, -smax), lane);
        if(lane==0) {
            float4 nb=reduced.x>-reduced.y?float4(0):float4(reduced.x,-reduced.y,reduced.z,-reduced.w);
            newMomentBounds=nb; ((Ptr<float4, Access.ReadWrite>)p.bounds)[block]=nb;
        }
        GroupMemoryBarrierWithGroupSync();
        if (valid) {
            for (uint a = 0; a < attrs; ++a)
                storeUS(p, uint64_t(row) * attrs + a, float2(usU[a], usS[a]), newMomentBounds);
            // Clear gradients only after every read of p.gradient is complete so SPIRV-Cross
            // on MoltenVK cannot forward the PhysicalStorageBuffer load past the store.
            if ((p.entryCount & kClearGradient) != 0) {
                for (uint a = 0; a < attrs; ++a)
                    clearGradientIfNonZero(p, uint64_t(row) * attrs + a);
            }
        }
        return;
    }
    if (p.operation == 3) {
        Ptr<uint, Access.ReadWrite> flags = (Ptr<uint, Access.ReadWrite>)p.scratch;
        for (uint i = row; i < p.indexCount; i += groups * 256) {
            int64_t index = ((Ptr<int64_t, Access.Read>)p.indices)[i];
            if (index < 0 || index >= int64_t(p.primitives)) continue;
            uint previous;
            InterlockedOr(flags[uint(index)], 1u, previous);
            InterlockedOr(flags[p.primitives + uint(index) / 256], 1u, previous);
        }
        return;
    }
    if (p.operation == 2) {
        bool touched=((Ptr<uint,Access.Read>)p.scratch)[p.primitives+block]!=0;
        if (!touched) return;
        float4 oldmm=loadOldBounds(p, block, lane);
        if(lane==0) newMomentBounds=float4(min(oldmm.x,0.0f),max(oldmm.y,0.0f),min(oldmm.z,0.0f),max(oldmm.w,0.0f));
        GroupMemoryBarrierWithGroupSync();
        if(!touched || row>=p.primitives) return;
        uint n=p.layout==0?p.attributes:p.slots*4;
        bool selected=((Ptr<uint,Access.Read>)p.scratch)[row]!=0;
        for(uint a=0;a<n;++a) {
            uint64_t cell=p.layout==0?uint64_t(row)*n+a:shSlot(row,a/4,p.slots)*4+a%4;
            if(selected) storeUS(p,cell,float2(0),newMomentBounds);
            else if (any(oldmm != newMomentBounds)) storeUS(p,cell,loadUS(p,cell,oldmm),newMomentBounds);
        }
        if(lane==0)((Ptr<float4,Access.ReadWrite>)p.bounds)[block]=newMomentBounds;
        return;
    }

    uint slots=p.slots;
    uint activeSlots=p.activeBases>9?12u:(p.activeBases>4?6u:3u);
    uint oldIndex=block;
    float4 oldmm=loadOldBounds(p, oldIndex, lane);
    float2 oldvb=oldValueBounds;
    bool valid=row<p.primitives;
    bool apply=valid;
    if(valid&&p.frozenMask!=0&&row<p.frozenCount&&((Ptr<uint8_t,Access.Read>)p.frozenMask)[row]!=0&&p.frozenScale==0) apply=false;
    if(valid&&p.cropMask!=0&&row<p.cropCount&&((Ptr<uint8_t,Access.Read>)p.cropMask)[row]!=0&&p.cropScale==0) apply=false;
    float step=rowScale(p,row,true);
    const ShGradient source=shGradient(p,row,valid);
    const uint64_t slot0=shSlotStart(row,slots);
    float umin=1e30f,umax=-1e30f,smin=1e30f,smax=-1e30f,vmin=1e30f,vmax=-1e30f;
    if(valid) for(uint k=0;k<slots;++k) for(uint c=0;c<4;++c) {
        uint64_t slot=slot0+k*32; uint64_t cell=slot*4+c;
        float2 mv=decodeMV(loadUS(p,cell,oldmm));
        float value=loadShValue(p,row,slot,k,c,oldvb);
        float g=k<activeSlots?shGradientAt(p,source,cell,k*4+c):0.0f;
        float m=mv.x,v=mv.y;
        if(apply) {
            m=fma(p.beta1,mv.x,(1.0f-p.beta1)*g);
            v=fma(p.beta2,mv.y,roundedMul(roundedMul(1.0f-p.beta2,g),g));
            if (k < activeSlots)
                value = adamUpdate(value, step, m, v, p.bc2, p.eps);
            if(p.valueBits==16&&p.valueBounds==0) value=f16tof32(f32tof16(value));
        }
        float2 us=encodeUS(m,v); umin=qMin(umin,us.x);umax=qMax(umax,us.x);smin=qMin(smin,us.y);smax=qMax(smax,us.y);
        if(p.valueBounds!=0&&p.valueCells>k*4+c){vmin=qMin(vmin,value);vmax=qMax(vmax,value);}
    }
    float4 reduced = blockMin4(float4(umin, -umax, smin, -smax), lane);
    if(lane==0){newMomentBounds=reduced.x>-reduced.y?float4(0):float4(reduced.x,-reduced.y,reduced.z,-reduced.w);if(p.bits==8)((Ptr<float4,Access.ReadWrite>)p.bounds)[oldIndex]=newMomentBounds;}
    if(p.valueBounds!=0&&p.valueCells>0){
        float4 values = blockMin4(float4(vmin, -vmax, 1e30f, 1e30f), lane);
        if(lane==0){newValueBounds=values.x>-values.y?float2(0):float2(values.x,-values.y);((Ptr<float2,Access.ReadWrite>)p.valueBounds)[oldIndex]=newValueBounds;}
    }
    GroupMemoryBarrierWithGroupSync();
    if(valid) for(uint k=0;k<slots;++k) for(uint c=0;c<4;++c){
        uint64_t slot=slot0+k*32;uint64_t cell=slot*4+c;float2 mv=decodeMV(loadUS(p,cell,oldmm));
        float value=loadShValue(p,row,slot,k,c,oldvb);float g=k<activeSlots?shGradientAt(p,source,cell,k*4+c):0.0f;
        if (apply) {
            mv.x = fma(p.beta1, mv.x, (1 - p.beta1) * g);
            mv.y = fma(p.beta2, mv.y, roundedMul(roundedMul(1 - p.beta2, g), g));
            if (k < activeSlots)
                value = adamUpdate(value, step, mv.x, mv.y, p.bc2, p.eps);
        }
        storeUS(p,cell,encodeUS(mv.x,mv.y),newMomentBounds);
        if(p.valueBounds!=0&&p.valueCells>k*4+c) storeShValue(p,row,slot,k,c,value,newValueBounds);
        else if(p.valueBounds==0) storeShValue(p,row,slot,k,c,value,float2(0));
    }
    if (valid && p.colour == 0 && (p.entryCount & kClearGradient) != 0) {
        for (uint k = 0; k < activeSlots; ++k)
            for (uint c = 0; c < 4; ++c)
                clearGradientIfNonZero(p, (slot0 + k * 32) * 4 + c);
    }
}

[numthreads(256,1,1)]
void main(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 groups = spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
    Params p = parameters;
    p.operation = adamOperation;
    // Marking walks its indices in strides of its own.
    const uint blocks = p.operation == 3 ? groups.x : (p.primitives + 255) / 256;
    for (uint block = groupId.x; block < blocks; block += groups.x) {
        run(p, block, groups.x, lane);
        // Other lanes may still read this block's bounds.
        GroupMemoryBarrierWithGroupSync();
    }
}
