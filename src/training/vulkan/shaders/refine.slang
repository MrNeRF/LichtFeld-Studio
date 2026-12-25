#include "../../../core/include/core/gpu_address.slangh"
[SpecializationConstant] const uint operation = 0;
struct Parameters {
    uint64_t a,b,c,d,e,f,g,h,i,j,k,l;
    uint count, countA, countB, countC, countD, rows, opacityColumns, reserved;
    float minimumOpacity, limit, median, unused;
};
groupshared uint4 partial[256];
groupshared uint medianHistogram[256];
float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
uint longestAxis(float3 v) {
    float m=max(v.x,max(v.y,v.z)); return m==v.x ? 0u : (m==v.y ? 1u : 2u);
}
float logOnePlus(float x) {
    precise float y = 1.0f + x;
    return y == 1.0f ? x : log(y) * (x / (y - 1.0f));
}
// exp(x) - 1 for x <= 0, by its series near 0 where the difference would cancel.
float expMinusOne(float x) {
    if (x < -0.25f)
        return exp(x) - 1.0f;
    return x * (1.0f + x * (1.0f / 2.0f) * (1.0f + x * (1.0f / 3.0f) * (1.0f + x * (1.0f / 4.0f) * (1.0f + x * (1.0f / 5.0f) * (1.0f + x * (1.0f / 6.0f))))));
}
[numthreads(256,1,1)]
void main(uint3 groupId:SV_GroupID,uint lane:SV_GroupIndex,uniform Parameters p) {
    uint3 groups=spirv_asm { result:$$uint3 = OpLoad builtin(NumWorkgroups:uint3); };
    uint index=groupId.x*256u+lane;
    if (operation == 9) {
        Ptr<float, Access.Read> values = (Ptr<float, Access.Read>)p.a;
        Ptr<uint, Access.ReadWrite> state = (Ptr<uint, Access.ReadWrite>)p.b;
        medianHistogram[lane] = 0;
        GroupMemoryBarrierWithGroupSync();
        uint prefix = state[256];
        const Ptr<uint, Access.Read> rows = (Ptr<uint, Access.Read>)p.c;
        for (uint i = index; i < p.count; i += groups.x * 256u) {
            float value = values[p.c != 0 ? rows[i] : i];
            uint bits = asuint(value);
            if (value > 0.0f && (((bits ^ prefix) >> p.reserved) >> 8u) == 0u)
                InterlockedAdd(medianHistogram[(bits >> p.reserved) & 255u], 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        if (medianHistogram[lane] != 0u)
            InterlockedAdd(state[lane], medianHistogram[lane]);
        return;
    }
    if (operation == 10) {
        Ptr<uint, Access.ReadWrite> state = (Ptr<uint, Access.ReadWrite>)p.b;
        const uint count = state[lane];
        medianHistogram[lane] = count;
        GroupMemoryBarrierWithGroupSync();
        for (uint offset = 1u; offset < 256u; offset <<= 1u) {
            const uint add = lane >= offset ? medianHistogram[lane - offset] : 0u;
            GroupMemoryBarrierWithGroupSync();
            medianHistogram[lane] += add;
            GroupMemoryBarrierWithGroupSync();
        }
        const uint total = medianHistogram[255];
        const uint rank = p.reserved == 24u ? total / 2u : state[257];
        const uint prefix = p.reserved == 24u ? 0u : state[256];
        const uint valid = p.reserved == 24u ? uint(total > 0u) : state[258];
        const uint below = medianHistogram[lane] - count;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u && p.reserved == 24u)
            state[258] = valid;
        if (valid != 0u && rank >= below && rank - below < count) {
            state[256] = prefix | (lane << p.reserved);
            state[257] = rank - below;
        }
        GroupMemoryBarrierWithGroupSync();
        state[lane] = 0u;
        return;
    }
    if (operation == 4) {
        if (index < p.count) {
            Ptr<float, Access.ReadWrite> values = (Ptr<float, Access.ReadWrite>)p.a;
            Ptr<uint, Access.Read> state = (Ptr<uint, Access.Read>)p.b;
            values[index] = state[258] == 0u ? 0.0f : values[index] / max(asfloat(state[256]), 1e-9f);
        }
        return;
    }
    // Edge scores of the listed rows (c), or of all, over the selected median, added to their sums (d) and cleared.
    if (operation == 11) {
        if (index >= p.count)
            return;
        const uint row = p.c != 0 ? ((Ptr<uint, Access.Read>)p.c)[index] : index;
        const Ptr<float, Access.ReadWrite> score = elementAt<float>(p.a, row);
        const Ptr<uint, Access.Read> state = (Ptr<uint, Access.Read>)p.b;
        const float value = score[0];
        if (value == 0.0f)
            return;
        const bool frozen = row < p.countA && ((Ptr<uint8_t, Access.Read>)p.e)[row] != 0;
        if (state[258] != 0u && !isnan(value) && !frozen)
            elementAt<float>(p.d, row)[0] += value / max(asfloat(state[256]), 1e-9f);
        score[0] = 0.0f;
        return;
    }
    // Rows that no training step can repair (compute_mrnf_hard_invalid_mask_kernel).
    if (operation == 12) {
        if (index >= p.count)
            return;
        const float opacity = elementAt<float>(p.d, index)[0];
        const float3 mean = loadFloat3(p.a, index), scale = loadFloat3(p.b, index);
        const Ptr<float, Access.ReadWrite> q = rowAt<float>(p.c, index, 4u);
        const float norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        const bool valid = isfinite(opacity) && opacity >= p.minimumOpacity && all(isfinite(mean)) && all(isfinite(scale)) &&
                           max(max(scale.x, scale.y), scale.z) >= p.limit && norm >= 1e-8f && isfinite(norm);
        ((Ptr<uint8_t, Access.ReadWrite>)p.e)[index] = uint8_t(valid ? 0u : 1u);
        return;
    }
    if(operation==0) {
        if(index>=p.count)return;
        Ptr<float,Access.ReadWrite> opacity=(Ptr<float,Access.ReadWrite>)p.e;
        Ptr<float,Access.ReadWrite> childOpacity=(Ptr<float,Access.ReadWrite>)p.j;
        uint src=uint(((Ptr<int64_t,Access.Read>)p.k)[index]);
        Ptr<float,Access.ReadWrite> means=rowAt<float>(p.a,src,3u), rotations=rowAt<float>(p.b,src,4u), scales=rowAt<float>(p.c,src,3u), sh0=rowAt<float>(p.d,src,3u);
        Ptr<float,Access.ReadWrite> childMeans=rowAt<float>(p.f,index,3u), childRotations=rowAt<float>(p.g,index,4u);
        Ptr<float,Access.ReadWrite> childScales=rowAt<float>(p.h,index,3u), childSh0=rowAt<float>(p.i,index,3u);
        float3 pos=float3(means[0],means[1],means[2]);
        float4 q=float4(rotations[0],rotations[1],rotations[2],rotations[3]);
        float3 s=float3(scales[0],scales[1],scales[2]);
        // Trained quaternions drift from unit norm; projection normalizes them.
        float inverseNorm=min(rsqrt(dot(q,q)),1e12f);
        float w=q.x*inverseNorm,x=q.y*inverseNorm,y=q.z*inverseNorm,z=q.w*inverseNorm;
        float3 cols[3]={float3(1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),
                        float3(2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)),
                        float3(2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y))};
        uint axis=longestAxis(s); uint other0=(axis+1)%3, other1=(axis+2)%3;
        float3 ns = s;
        float newOpacity;
        // Parents that split along their plane into two covering surfels, and at the cap the others alike in 3D.
        const bool preserve = p.reserved != 0;
        const bool surfel = preserve && (p.l == 0 || (src < p.countA && ((Ptr<uint8_t, Access.Read>)p.l)[src] != 0));
        const bool covering = surfel || (preserve && p.limit > 0);
        if (covering) {
            const uint first = axis == 0 ? 1 : 0, second = axis == 2 ? 1 : 2;
            const uint smallest = s[first] <= s[second] ? first : second;
            const uint middle = smallest == first ? second : first;
            ns[axis] += log(0.60f);
            ns[middle] += log(0.85f);
            if (!surfel)
                ns[smallest] += log(0.85f);
            // The children overlap at the parent's center with weight exp(-0.5 (0.45 / 0.60)^2) each. Their opacity
            // gives the parent's there, 1 - sqrt(1 - opacity) over that weight, up to 0.85.
            const float value = opacity[src];
            const float softplus = max(value, 0.0f) + logOnePlus(exp(-abs(value)));
            const float child = min(0.85f, max(1e-5f, -expMinusOne(-0.5f * softplus) / 0.75483960f));
            newOpacity = log(child / (1.0f - child));
        } else if (p.limit > 0) {
            uint first = axis == 0 ? 1 : 0, second = axis == 2 ? 1 : 2;
            uint smallest = s[first] <= s[second] ? first : second;
            ns[axis] += log(p.limit);
            ns[smallest] += log(p.limit);
            float value = opacity[src];
            float tail = logOnePlus(exp(-abs(value)));
            float logS = -0.5f * (max(value, 0.0f) + tail);
            newOpacity = -max(-value, 0.0f) - tail - logOnePlus(exp(logS)) - logS;
        } else {
            ns[axis] += log(0.5f);
            ns[other0] += log(0.85f);
            ns[other1] += log(0.85f);
            float probability = clamp(sigmoid(opacity[src]) * 0.6f, 1e-7f, 1.0f - 1e-7f);
            newOpacity = log(probability / (1.0f - probability));
        }
        float3 offset=cols[axis]*((covering?0.45f:0.5f)*exp(s[axis]));
        for(uint j=0;j<3;++j){means[j]=pos[j]+offset[j]; childMeans[j]=pos[j]-offset[j]; scales[j]=ns[j]; childScales[j]=ns[j]; childSh0[j]=sh0[j];}
        for(uint j=0;j<4;++j)childRotations[j]=q[j];
        opacity[src]=newOpacity; childOpacity[index]=newOpacity; return;
    }
    if(operation==1) {
        if(index>=p.count)return;
        int64_t t=((Ptr<int64_t,Access.Read>)p.a)[index]; if(t<0 || uint64_t(t)>=p.rows)return;
        uint dst=uint(t); Ptr<float,Access.Read> opacity=(Ptr<float,Access.Read>)p.f;
        Ptr<float,Access.ReadWrite> means=rowAt<float>(p.b,index,3u), rotations=rowAt<float>(p.c,index,4u), scales=rowAt<float>(p.d,index,3u), sh=rowAt<float>(p.e,index,3u);
        Ptr<float,Access.ReadWrite> dm=rowAt<float>(p.g,dst,3u), dr=rowAt<float>(p.h,dst,4u), ds=rowAt<float>(p.i,dst,3u), dh=rowAt<float>(p.j,dst,3u), dop=(Ptr<float,Access.ReadWrite>)p.k;
        for(uint j=0;j<3;++j){dm[j]=means[j];ds[j]=scales[j];dh[j]=sh[j];}
        for(uint j=0;j<4;++j)dr[j]=rotations[j];
        dop[dst]=opacity[index]; if(p.l!=0)((Ptr<uint8_t,Access.ReadWrite>)p.l)[dst]=0; return;
    }
    if(operation==2) {
        uint4 v=uint4(0);
        Ptr<uint8_t,Access.Read> ba=(Ptr<uint8_t,Access.Read>)p.a, bb=(Ptr<uint8_t,Access.Read>)p.b;
        Ptr<float,Access.Read> fc=(Ptr<float,Access.Read>)p.c, fd=(Ptr<float,Access.Read>)p.d;
        const uint stride=groups.x*256u;
        for(uint n=index;n<p.countA;n+=stride)v.x+=ba[n]!=0?1u:0u;
        for(uint n=index;n<p.countB;n+=stride)v.y+=bb[n]!=0?1u:0u;
        for(uint n=index;n<p.countC;n+=stride)v.z+=fc[n]>0.0f?1u:0u;
        for(uint n=index;n<p.countD;n+=stride)v.w+=fd[n]>0.0f?1u:0u;
        partial[lane]=v; GroupMemoryBarrierWithGroupSync();
        for(uint offset=128;offset>0;offset>>=1){if(lane<offset)partial[lane]+=partial[lane+offset];GroupMemoryBarrierWithGroupSync();}
        // The groups add to the low words of the cleared 64-bit counts; a count fits in 32 bits.
        if(lane==0){Ptr<uint,Access.ReadWrite> out=(Ptr<uint,Access.ReadWrite>)p.e;for(uint n=0;n<4;++n)InterlockedAdd(out[2u*n],partial[0][n]);} return;
    }
    if(operation==3) { if(index<p.count){Ptr<float,Access.ReadWrite> v=(Ptr<float,Access.ReadWrite>)p.a; if(isnan(v[index]))v[index]=0.0f;} return; }
    if(operation==5) {
        if(index>=p.count)return; Ptr<uint8_t,Access.Read> frozen=(Ptr<uint8_t,Access.Read>)p.a;
        if(p.countA!=0 && index<p.countA && frozen[index]!=0)return;
        Ptr<float,Access.ReadWrite> scales=rowAt<float>(p.b,index,3u); Ptr<float,Access.Read> shares=(Ptr<float,Access.Read>)p.c; float share=shares[index];
        if(!(share>p.limit))return; float delta=min(log(share/p.limit),log(1.5f)); uint axis=longestAxis(float3(scales[0],scales[1],scales[2]));scales[axis]-=delta;return;
    }
    if(operation==6) {
        if(index>=p.count)return; Ptr<uint8_t,Access.Read> frozen=(Ptr<uint8_t,Access.Read>)p.a; Ptr<float,Access.Read> error=(Ptr<float,Access.Read>)p.b, shares=(Ptr<float,Access.Read>)p.c; Ptr<float,Access.ReadWrite> score=(Ptr<float,Access.ReadWrite>)p.d;
        score[index]=p.countA!=0 && index<p.countA && frozen[index]!=0 ? 0.0f : (!(p.limit>0.0f) || !(shares[index]>p.limit) || !(error[index]>0.0f) ? 0.0f : sqrt(error[index])*shares[index]/p.limit);return;
    }
    if(operation==7 || operation==8) {
        if(index>=p.count)return; Ptr<float,Access.ReadWrite> q=rowAt<float>(p.b,index,4u); float norm=0.0f;for(uint j=0;j<4;++j)norm+=q[j]*q[j];
        ((Ptr<uint8_t,Access.ReadWrite>)p.c)[index]=(norm<1e-8f || (operation==7 && ((Ptr<float,Access.Read>)p.a)[index]<=p.minimumOpacity))?1:0;
    }
}
