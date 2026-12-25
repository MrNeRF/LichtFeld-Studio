#include "../../../core/include/core/gpu_address.slangh"
#include "mrnf_noise.slangh"
[SpecializationConstant] const uint operation = 0;
struct Parameters {
    uint64_t a,b,c,d,e,f,g,h,i,j,k,l;
    uint64_t seed;
    uint count,countA,countB,countC,countD,width,height,channels;
    float x,y,z,w,u0,u1,scalar0,scalar1;
};
bool flagAt(uint64_t address,uint n,uint i){return address!=0 && i<n && ((Ptr<uint8_t,Access.Read>)address)[i]!=0;}
// EdgeGuidance: 1 + y * score / median (x), rounded after each step like a normalized copy scaled and shifted.
float edgeGuidance(Parameters p, uint i) {
    const float score = ((Ptr<float, Access.Read>)p.e)[i];
    precise float normalized = p.x > 0.0f && !isnan(score) ? score / max(p.x, 1e-9f) : 0.0f;
    precise float scaled = normalized * p.y;
    precise float factor = scaled + 1.0f;
    return factor;
}
float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static const uint kOpaquePreserving = 1u, kScaleRenderedOnly = 2u;
// mrnf_decay_kernel. x: opacity decay, y: scale decay, z: opacity decay of a solid splat or negative, w: train_t,
// u0: log of the soft elongation limit or 0, countC: flags; c, d, e, f: frozen, rendered count, reach, planar surfels.
void decayRow(Parameters p, uint i) {
    const Ptr<float, Access.ReadWrite> opacity = elementAt<float>(p.a, i);
    const bool planar = flagAt(p.f, p.countB, i);
    const bool opaque = (p.countC & kOpaquePreserving) != 0u, scaleRendered = (p.countC & kScaleRenderedOnly) != 0u;
    const bool rendered = p.d == 0 || ((Ptr<float, Access.Read>)p.d)[i] > 0.0f;
    const float reach = p.e != 0 ? saturate(((Ptr<float, Access.Read>)p.e)[i]) : 1.0f;
    const float t = (1.0f - p.w) * reach;
    const float delta = p.x * t;
    if (rendered && (delta != 0.0f || isinf(opacity[0])) && !isnan(opacity[0])) {
        const float value = sigmoid(opacity[0]);
        const float clear = max(1.0f - value, 0.0f);
        float effective = delta;
        if (planar)
            effective = delta * clear * clear;
        else if (opaque)
            effective = scaleRendered ? delta * (0.35f + 0.65f * clear * clear) : delta * clear * clear;
        else if (p.z >= 0.0f)
            effective = p.z * t + (delta - p.z * t) * clear * clear;
        if (effective != 0.0f || isinf(opacity[0])) {
            const float decayed = clamp(value - effective, 1e-12f, asfloat(0x3f7fffffu));
            opacity[0] = log(decayed / (1.0f - decayed));
        }
    }
    if (!(reach > 0.0f) || (scaleRendered && !rendered))
        return;
    float decay = p.y;
    if (planar || (opaque && scaleRendered)) {
        const float value = sigmoid(opacity[0]);
        const float rest = max(1.0f - value * value, 0.0f);
        decay *= planar ? 0.35f + 0.65f * rest : 0.15f + 0.85f * rest;
    }
    const float factor = 1.0f - decay * t;
    const Ptr<float, Access.ReadWrite> scales = rowAt<float>(p.b, i, 3u);
    float3 s;
    for (uint j = 0; j < 3; ++j)
        s[j] = log(max(exp(scales[j]) * factor, 1e-12f));
    if (p.u0 > 0.0f && all(isfinite(s))) {
        const uint longest = s.y > s.x ? (s.z > s.y ? 2u : 1u) : (s.z > s.x ? 2u : 0u);
        const float limit = max(s[(longest + 1u) % 3u], s[(longest + 2u) % 3u]) + p.u0;
        if (s[longest] > limit)
            s[longest] -= (0.12f * reach) * (s[longest] - limit);
    }
    for (uint j = 0; j < 3; ++j)
        scales[j] = s[j];
}
[numthreads(256,1,1)]
void main(uint3 groupId:SV_GroupID,uint lane:SV_GroupIndex,uniform Parameters p){
    uint3 groups=spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
    uint i=groupId.x*256u+lane;
    if(operation==0){if(i>=p.count)return;if(flagAt(p.d,p.countA,i)||!(((Ptr<float,Access.Read>)p.c)[i]>0.0f))return;float logit=((Ptr<float,Access.Read>)p.b)[i];float a=pow(max(1.0f-1.0f/(1.0f+exp(-logit)),0.0f),150.0f)*p.x*p.y;if(a<1e-12f)return;float3 n=normalCurand(mrnfBlock(p.seed,uint64_t(i))).xyz;Ptr<float,Access.ReadWrite> means=rowAt<float>(p.a,i,3u);for(uint j=0;j<3;++j)means[j]+=clamp(a*n[j],-p.z,p.z);return;}
    if (operation == 1) {
        if (i < p.count && !flagAt(p.c, p.countA, i))
            decayRow(p, i);
        return;
    }
    if(operation==3){if(i<p.count){Ptr<float,Access.ReadWrite> wm=(Ptr<float,Access.ReadWrite>)p.a,d=(Ptr<float,Access.ReadWrite>)p.b;wm[i]=max(wm[i],d[p.count+i]);d[p.count+i]=0.0f;}return;}
    if(operation==11){if(i>=p.count)return;Ptr<float,Access.ReadWrite> means=rowAt<float>(p.a,i,3u);Ptr<float,Access.Read> scale=(Ptr<float,Access.Read>)p.b;Ptr<uint8_t,Access.ReadWrite> mask=(Ptr<uint8_t,Access.ReadWrite>)p.c;float maxAxis=max(abs(means[0]-p.x),max(abs(means[1]-p.y),abs(means[2]-p.z)));bool finiteCoord=isfinite(means[0])&&isfinite(means[1])&&isfinite(means[2]);mask[i]=(scale[i]>p.u0 || (finiteCoord&&maxAxis>p.w))?1u:mask[i];return;}
    if(operation==12){if(i>=p.count)return;float v=((Ptr<float,Access.Read>)p.a)[i]*(((Ptr<float,Access.Read>)p.b)[i]>0.0f?1.0f:0.0f);if(p.c!=0)v*=flagAt(p.c,p.countA,i)?1.0f:0.0f;if(p.d!=0)v*=flagAt(p.d,p.countB,i)?1.0f:0.0f;if(p.e!=0)v*=p.countC!=0?edgeGuidance(p,i):((Ptr<float,Access.Read>)p.e)[i];((Ptr<float,Access.ReadWrite>)p.f)[i]=v;return;}
    if (operation == 15) {
        if (i < p.count)
            ((Ptr<float, Access.ReadWrite>)p.f)[i] *= edgeGuidance(p, i);
        return;
    }
    if(operation==13){if(i>=p.count)return;uint source=i;if(p.b!=0)source=uint(((Ptr<int64_t,Access.Read>)p.b)[i]);float weight=((Ptr<float,Access.Read>)p.a)[source];uint ordered=0u;if(weight>0.0f){uint u=mrnfBlock(p.seed,uint64_t(source)).x;float uniform=clamp(uniformCurand(u),1.0e-10f,1.0f-1.0e-7f);uint bits=asuint(log(weight)-log(-log(uniform)));ordered=(bits&0x80000000u)!=0u?~bits:(bits|0x80000000u);}((Ptr<uint,Access.ReadWrite>)p.c)[i]=~ordered;((Ptr<uint,Access.ReadWrite>)p.d)[i]=i;return;}
    if(operation==14){if(i>=p.count)return;uint rank=p.a==0?i:uint(((Ptr<uint,Access.Read>)p.a)[i]);int64_t value=p.b==0?int64_t(rank):((Ptr<int64_t,Access.Read>)p.b)[rank];((Ptr<int64_t,Access.ReadWrite>)p.c)[i]=value;return;}
    if (i >= p.count) return;
    if (operation == 21) {
        uint bits = asuint(((Ptr<float, Access.Read>)p.a)[i]);
        uint key = bits == 0x80000000u ? bits : (bits & 0x80000000u ? ~bits : bits | 0x80000000u);
        if ((bits & 0x7fffffffu) > 0x7f800000u) key = 0xfffffffeu;
        ((Ptr<uint, Access.ReadWrite>)p.c)[i] = flagAt(p.b, p.count, i) ? key : 0xffffffffu;
        ((Ptr<uint, Access.ReadWrite>)p.d)[i] = i;
    }
}
