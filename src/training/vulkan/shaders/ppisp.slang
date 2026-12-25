#include "ppisp_math.slangh"
[SpecializationConstant] const uint operation = 0;

struct Parameters {
    uint64_t exposure, vignetting, color, crf, rgb, gradOutput;
    uint64_t out, gradExposure, gradVignetting, gradColor, gradCrf, gradRgb;
    uint64_t moment1, moment2, gradient, loss;
    uint count, cameras, frames, height, width, yOffset, fullHeight;
    int cameraIndex, frameIndex;
    float lr, beta1, beta2, bc1Rcp, bc2SqrtRcp, eps, center, channel, nonPositive;
    uint xOffset, fullWidth;
};
groupshared float reduceData[256];

float load(uint64_t a, uint i) { return ((Ptr<float,Access.Read>)a)[i]; }
float3 loadRgb(Parameters p,uint64_t a,uint i) { const uint n=p.height*p.width; return float3(load(a,i),load(a,n+i),load(a,2*n+i)); }
void storeRgb(Parameters p,uint64_t a,uint i,float3 v) { const uint n=p.height*p.width; Ptr<float,Access.ReadWrite> q=(Ptr<float,Access.ReadWrite>)a; q[i]=v.x;q[n+i]=v.y;q[2*n+i]=v.z; }
void atomicAdd(uint64_t a,uint i,float v) {
    Ptr<uint,Access.ReadWrite> q=(Ptr<uint,Access.ReadWrite>)a; uint old=q[i],seen;
    do { InterlockedCompareExchange(q[i],old,asuint(asfloat(old)+v),seen); if(seen==old) return; old=seen; } while(true);
}
float3 applyVig(float3 rgb,uint64_t addr,float2 pixel,float rx,float ry) {
    Ptr<float,Access.Read> v=(Ptr<float,Access.Read>)addr; const float mr=max(rx,ry);
    float2 uv=float2((pixel.x-rx*0.5f)/mr,(pixel.y-ry*0.5f)/mr); float3 out=rgb;
    for(uint ch=0;ch<3;++ch) { uint b=ch*5; float dx=uv.x-ppFinite0(v[b]),dy=uv.y-ppFinite0(v[b+1]);
        float r2=fma(dx,dx,dy*dy),r4=r2*r2,r6=r4*r2;
        float f=fma(ppFinite0(v[b+4]),r6,fma(ppFinite0(v[b+3]),r4,fma(ppFinite0(v[b+2]),r2,1.0f)));
        out[ch]*=clamp(f,0.0f,1.0f); }
    return out;
}
float ppPow(float x,float y) { return x>0.0f?exp2(y*log2(x)):0.0f; }
float3 applyCrf(float3 rgb,uint64_t addr) {
    Ptr<float,Access.Read> cr=(Ptr<float,Access.Read>)addr; rgb=clamp(rgb,0.0f,1.0f); float3 out;
    for(uint ch=0;ch<3;++ch) { uint b=ch*4; float toe=ppBounded(cr[b],0.3f),shoulder=ppBounded(cr[b+1],0.3f),gamma=ppBounded(cr[b+2],0.1f),center=ppClamped(cr[b+3]);
        float lerp=fma(shoulder-toe,center,toe),a=shoulder*center/lerp,bv=1.0f-a,x=rgb[ch];
        float y=x<=center?a*ppPow(x/center,toe):1.0f-bv*ppPow((1.0f-x)/(1.0f-center),shoulder);
        out[ch]=ppPow(max(0.0f,y),gamma); }
    return out;
}
float ppBoundBwd(float raw,float grad){return !ppFinite(raw)||!ppFinite(grad)||raw>=32.0f?0.0f:grad*ppSigmoid(raw);}
float ppClampBwd(float raw,float grad){if(!ppFinite(raw)||!ppFinite(grad))return 0.0f;float s=ppSigmoid(raw);return s<=1e-4f||s>=1.0f-1e-4f?0.0f:grad*s*(1-s);}
// What every pixel of the backward needs of the parameters. One lane derives it for its workgroup.
struct Curve {
    float toe, shoulder, gamma, center, a, b;
    float toeShare, shoulderShare, centerShare; // derivatives of a
};
groupshared float exposureFactor, vignetting[15];
groupshared PpMat3 homography;
groupshared Curve curves[3];
// The backward sums per workgroup into `out`, [kSums, groups], and operation 6 adds those up: a thousand workgroups that
// add to the same few floats spend most of the pass waiting for each other.
// Per subgroup: the exposure, nine homography, fifteen vignetting and twelve curve gradients.
static const uint kSums=37,kHomography=1,kVignetting=10,kCurves=25,kMaxSubgroups=64;
groupshared float subgroupSums[kSums*kMaxSubgroups];

PpColor loadColor(Parameters p) {
    Ptr<float,Access.Read> c=(Ptr<float,Access.Read>)p.color; const uint k=uint(p.frameIndex)*8; PpColor col;
    col.b=float2(c[k],c[k+1]); col.r=float2(c[k+2],c[k+3]); col.g=float2(c[k+4],c[k+5]); col.n=float2(c[k+6],c[k+7]);
    return col;
}
void prepareBackward(Parameters p) {
    if(p.frameIndex!=-1) { exposureFactor=exp2(ppExposure(load(p.exposure,uint(p.frameIndex)))); homography=ppHomography(loadColor(p)); }
    if(p.cameraIndex==-1) return;
    const uint v=uint(p.cameraIndex)*15,c=uint(p.cameraIndex)*12;
    for(uint i=0;i<15;++i) vignetting[i]=ppFinite0(load(p.vignetting,v+i));
    for(uint ch=0;ch<3;++ch) {
        Curve k; const uint b=c+ch*4;
        k.toe=ppBounded(load(p.crf,b),0.3f); k.shoulder=ppBounded(load(p.crf,b+1),0.3f); k.gamma=ppBounded(load(p.crf,b+2),0.1f); k.center=ppClamped(load(p.crf,b+3));
        const float mix=fma(k.shoulder-k.toe,k.center,k.toe);
        k.a=k.shoulder*k.center/mix; k.b=1.0f-k.a;
        const bool smooth=abs(mix)>1e-8f; const float slope=smooth?-k.a/mix:0.0f;
        k.toeShare=slope*(1.0f-k.center);
        k.shoulderShare=smooth?k.center/mix+slope*k.center:0.0f;
        k.centerShare=smooth?k.shoulder/mix+slope*(k.shoulder-k.toe):0.0f;
        curves[ch]=k;
    }
}
float finiteOrZero(float v) { return ppFinite(v)?v:0.0f; }
// Gradient of one channel through its response curve. `sums` are the gradients of toe, shoulder, gamma and center
// before the chain rule to the raw parameters.
float curveBackward(Curve k,float raw,float gradient,inout float4 sums) {
    const float x=clamp(raw,0.0f,1.0f);
    const bool low=x<=k.center;
    const float base=low?x/k.center:(1.0f-x)/(1.0f-k.center),shape=low?k.toe:k.shoulder;
    float powered=0.0f,slope=0.0f,logBase=0.0f;
    if(base>0.0f) { const float l=log2(base); powered=exp2(shape*l); slope=exp2((shape-1.0f)*l); logBase=log(base+1e-8f); }
    const float y=low?k.a*powered:1.0f-k.b*powered;
    float gy=0.0f,gammaGradient=0.0f;
    if(y>0.0f) { const float l=log2(y); gy=gradient*k.gamma*exp2((k.gamma-1.0f)*l); gammaGradient=gradient*exp2(k.gamma*l)*log(y+1e-8f); }
    if(!(base>0.0f)) { sums.z+=finiteOrZero(gammaGradient); return 0.0f; }
    const float ga=gy*powered; float3 g=ga*float3(k.toeShare,k.shoulderShare,k.centerShare); float result;
    if(low) {
        result=gy*k.a*k.toe*slope/k.center;
        g.x+=gy*k.a*powered*logBase;
        g.z+=gy*k.a*k.toe*slope*(-x/(k.center*k.center));
    } else {
        result=gy*k.b*k.shoulder*slope/(1.0f-k.center);
        g.y-=gy*k.b*powered*logBase;
        g.z+=gy*(-k.b*k.shoulder*slope)*((1.0f-x)/((1.0f-k.center)*(1.0f-k.center)));
    }
    sums+=float4(finiteOrZero(g.x),finiteOrZero(g.y),finiteOrZero(gammaGradient),finiteOrZero(g.z));
    return result;
}
uint subgroupCount() { return spirv_asm { result:$$uint=OpLoad builtin(NumSubgroups:uint); }; }
// Leaves what each subgroup's lanes sum up in group memory.
void reduceSums(float sums[kSums]) {
    const uint subgroup=spirv_asm { result:$$uint=OpLoad builtin(SubgroupId:uint); };
    [unroll] for(uint i=0;i<kSums;++i) { const float total=WaveActiveSum(sums[i]); if(WaveIsFirstLane()) subgroupSums[subgroup*kSums+i]=total; }
    GroupMemoryBarrierWithGroupSync();
}
void backward(Parameters p,uint group,uint lane,uint groups) {
    if(lane==0) prepareBackward(p);
    GroupMemoryBarrierWithGroupSync();
    const bool frame=p.frameIndex!=-1,camera=p.cameraIndex!=-1;
    const uint n=p.height*p.width; const float mr=max(float(p.width),float(p.height));
    float sums[kSums];
    [unroll] for(uint i=0;i<kSums;++i) sums[i]=0.0f;
    for(uint i=group*256+lane;i<n;i+=groups*256) {
        const float2 uv=float2((float(i%p.width)+0.5f-float(p.width)*0.5f)/mr,(float(i/p.width)+0.5f-float(p.height)*0.5f)/mr);
        const float3 input=loadRgb(p,p.rgb,i),exposed=frame?input*exposureFactor:input;
        float falloff[3]; float3 vignetted=exposed;
        if(camera) [unroll] for(uint ch=0;ch<3;++ch) { const uint b=ch*5; const float dx=uv.x-vignetting[b],dy=uv.y-vignetting[b+1];
            const float r2=fma(dx,dx,dy*dy),r4=r2*r2,r6=r4*r2;
            falloff[ch]=fma(vignetting[b+4],r6,fma(vignetting[b+3],r4,fma(vignetting[b+2],r2,1.0f)));
            vignetted[ch]*=clamp(falloff[ch],0.0f,1.0f); }
        const float3 positive=max(vignetted,0.0f); const float intensity=positive.x+positive.y+positive.z;
        const float3 mixedIn=float3(positive.x,positive.y,intensity); float3 mixedOut=float3(0.0f),coloured=vignetted; float inverse=0.0f;
        if(frame) { mixedOut=ppMul(homography,mixedIn); inverse=1.0f/(max(mixedOut.z,0.0f)+1e-5f);
            const float3 o=mixedOut*(intensity*inverse); coloured=float3(o.x,o.y,o.z-o.x-o.y); }
        float3 grad=loadRgb(p,p.gradOutput,i);
        if(camera) [unroll] for(uint ch=0;ch<3;++ch) { float4 g=float4(0.0f); grad[ch]=curveBackward(curves[ch],coloured[ch],grad[ch],g);
            [unroll] for(uint k=0;k<4;++k) sums[kCurves+ch*4+k]+=g[k]; }
        if(frame) {
            const float factor=intensity*inverse; const float3 split=float3(grad.x-grad.z,grad.y-grad.z,grad.z); float3 g=split*factor;
            const float byFactor=ppDot(split,mixedOut); if(mixedOut.z>0.0f) g.z-=byFactor*factor*inverse;
            [unroll] for(uint r=0;r<3;++r) [unroll] for(uint c=0;c<3;++c) sums[kHomography+r*3+c]+=g[r]*mixedIn[c];
            const float3 back=ppMul(ppTranspose(homography),g); const float all=back.z+byFactor*inverse;
            grad=float3(vignetted.x<0.0f?0.0f:back.x+all,vignetted.y<0.0f?0.0f:back.y+all,vignetted.z<0.0f?0.0f:all);
        }
        if(camera) [unroll] for(uint ch=0;ch<3;++ch) { const uint b=ch*5; const float f=falloff[ch];
            if(f>=0.0f&&f<=1.0f) { const float dx=uv.x-vignetting[b],dy=uv.y-vignetting[b+1],r2=fma(dx,dx,dy*dy),r4=r2*r2,gf=grad[ch]*exposed[ch];
                const float gr=gf*fma(3.0f*vignetting[b+4],r4,fma(2.0f*vignetting[b+3],r2,vignetting[b+2]));
                sums[kVignetting+b]-=gr*2.0f*dx; sums[kVignetting+b+1]-=gr*2.0f*dy;
                sums[kVignetting+b+2]+=gf*r2; sums[kVignetting+b+3]+=gf*r4; sums[kVignetting+b+4]+=gf*(r4*r2); }
            grad[ch]*=clamp(f,0.0f,1.0f); }
        if(frame) { sums[0]+=finiteOrZero(ppDot(grad,exposed)*0.69314718f); grad*=exposureFactor; }
        storeRgb(p,p.gradRgb,i,grad);
    }
    reduceSums(sums);
    if(lane>=kSums) return;
    float total=0.0f;
    for(uint i=0;i<subgroupCount();++i) total+=subgroupSums[i*kSums+lane];
    ((Ptr<float,Access.ReadWrite>)p.out)[lane*groups+group]=total;
}
void add(uint64_t a,uint i,float v) { ((Ptr<float,Access.ReadWrite>)a)[i]+=v; }
// One workgroup: the total of each sum over the p.count workgroups of the backward, then the chain rule to the parameters.
void gather(Parameters p,uint lane) {
    const bool frame=p.frameIndex!=-1,camera=p.cameraIndex!=-1;
    float sums[kSums];
    [unroll] for(uint s=0;s<kSums;++s) sums[s]=0.0f;
    for(uint i=lane;i<p.count;i+=256)
        [unroll] for(uint s=0;s<kSums;++s) sums[s]+=load(p.out,s*p.count+i);
    reduceSums(sums);
    if(lane>=kSums) return;
    float total=0.0f;
    for(uint i=0;i<subgroupCount();++i) total+=subgroupSums[i*kSums+lane];
    if(lane==0&&frame) {
        const float raw=load(p.exposure,uint(p.frameIndex));
        if(ppFinite(raw)&&raw>-16.0f&&raw<16.0f) add(p.gradExposure,uint(p.frameIndex),total);
    } else if(lane==kHomography&&frame) {
        PpMat3 h; [unroll] for(uint k=0;k<9;++k) { h.m[k]=0.0f; for(uint i=0;i<subgroupCount();++i) h.m[k]+=subgroupSums[i*kSums+kHomography+k]; }
        float g[8]={0,0,0,0,0,0,0,0}; ppHomographyBwd(loadColor(p),h,g);
        [unroll] for(uint k=0;k<8;++k) add(p.gradColor,uint(p.frameIndex)*8+k,g[k]);
    } else if(lane>=kVignetting&&lane<kCurves&&camera)
        add(p.gradVignetting,uint(p.cameraIndex)*15+lane-kVignetting,total);
    else if(lane>=kCurves&&camera) {
        const uint slot=uint(p.cameraIndex)*12+lane-kCurves; const float raw=load(p.crf,slot);
        add(p.gradCrf,slot,(lane-kCurves)%4==3?ppClampBwd(raw,total):ppBoundBwd(raw,total));
    }
}

[numthreads(256,1,1)]
void main(uint3 groupId:SV_GroupID,uint lane:SV_GroupIndex,uint3 tid:SV_DispatchThreadID,uniform Parameters p) {
    uint3 groups=spirv_asm { result:$$uint3=OpLoad builtin(NumWorkgroups:uint3); };
    if(operation==0){for(uint i=tid.x;i<p.height*p.width;i+=groups.x*256){const uint n=p.height*p.width;uint y=i/p.width,x=i%p.width;
        float3 rgb=loadRgb(p,p.rgb,i);float2 xy=float2(float(p.xOffset+x)+0.5f,float(p.yOffset+y)+0.5f);
        if(p.frameIndex!=-1)rgb=ppApplyExposure(rgb,load(p.exposure,uint(p.frameIndex)));
        if(p.cameraIndex!=-1)rgb=applyVig(rgb,p.vignetting+uint64_t(p.cameraIndex)*60,xy,float(p.fullWidth),float(p.fullHeight));
        if(p.frameIndex!=-1){Ptr<float,Access.Read> c=(Ptr<float,Access.Read>)p.color;uint k=uint(p.frameIndex)*8;PpColor col;col.b=float2(c[k],c[k+1]);col.r=float2(c[k+2],c[k+3]);col.g=float2(c[k+4],c[k+5]);col.n=float2(c[k+6],c[k+7]);rgb=ppApplyColor(rgb,col);}
        if(p.cameraIndex!=-1)rgb=applyCrf(rgb,p.crf+uint64_t(p.cameraIndex)*48);storeRgb(p,p.out,i,rgb);}return;}
    if(operation==1){backward(p,groupId.x,lane,groups.x);return;}
    if(operation==6){gather(p,lane);return;}
    if(operation==2){const uint i=tid.x;if(i>=p.count)return;Ptr<float,Access.ReadWrite> prm=(Ptr<float,Access.ReadWrite>)p.out,m1=(Ptr<float,Access.ReadWrite>)p.moment1,m2=(Ptr<float,Access.ReadWrite>)p.moment2;Ptr<float,Access.Read> gr=(Ptr<float,Access.Read>)p.gradient;
        float old=prm[i],g=gr[i],m=m1[i],v=m2[i];bool valid=ppFinite(old);float par=valid?old:0.0f;g=valid&&ppFinite(g)?g:0;m=valid&&ppFinite(m)?m:0;v=valid&&ppFinite(v)&&v>=0?v:0;m=p.beta1*m+(1-p.beta1)*g;v=p.beta2*v+(1-p.beta2)*g*g;float upd=par-p.lr*m*p.bc1Rcp/(sqrt(v)*p.bc2SqrtRcp+p.eps);bool ok=ppFinite(upd)&&ppFinite(m)&&ppFinite(v);prm[i]=ok?upd:par;m1[i]=ok?m:0;m2[i]=ok?v:0;return;}
    if(operation==3){float local=0.0f;const uint cam=tid.x;if(cam<p.cameras){Ptr<float,Access.Read> v=(Ptr<float,Access.Read>)p.vignetting;Ptr<float,Access.ReadWrite> g=(Ptr<float,Access.ReadWrite>)p.gradVignetting;uint base=cam*15;
        float ic=1.0f/float(p.cameras*3),inp=1.0f/float(p.cameras*9),ich=1.0f/float(p.cameras*15);
        if(p.center!=0){float s=p.center*2*ic;for(uint ch=0;ch<3;++ch){float cx=v[base+ch*5],cy=v[base+ch*5+1];local+=p.center*(cx*cx+cy*cy)*ic;if(p.gradVignetting!=0){g[base+ch*5]+=s*cx;g[base+ch*5+1]+=s*cy;}}}
        if(p.nonPositive!=0)for(uint ch=0;ch<3;++ch)for(uint a=0;a<3;++a){uint k=base+ch*5+2+a;float x=v[k];if(x>0){local+=p.nonPositive*x*inp;if(p.gradVignetting!=0)g[k]+=p.nonPositive*inp;}}
        if(p.channel!=0)for(uint k=0;k<5;++k){float a=v[base+k],b=v[base+5+k],c=v[base+10+k],mean=(a+b+c)/3;float vals[3]={a,b,c};for(uint ch=0;ch<3;++ch){float d=vals[ch]-mean;local+=p.channel*d*d*ich;if(p.gradVignetting!=0)g[base+ch*5+k]+=p.channel*2*ich*d;}}
    } if(p.loss!=0&&local!=0)atomicAdd(p.loss,0,local);return;}
    if(operation==4){const uint f=p.frames;Ptr<float,Access.ReadWrite> e=(Ptr<float,Access.ReadWrite>)p.exposure,c=(Ptr<float,Access.ReadWrite>)p.color;float sum=0;
        if(groupId.x==0){for(uint i=lane;i<f;i+=256)sum+=e[i];}
        else {uint ch=groupId.x-1;for(uint i=lane;i<f;i+=256)sum+=c[i*8+ch];}
        reduceData[lane]=sum;GroupMemoryBarrierWithGroupSync();for(uint step=128;step>0;step>>=1){if(lane<step)reduceData[lane]+=reduceData[lane+step];GroupMemoryBarrierWithGroupSync();}
        const float mean=reduceData[0]/float(f);
        if(groupId.x==0){for(uint i=lane;i<f;i+=256)e[i]-=mean;}
        else {uint ch=groupId.x-1;for(uint i=lane;i<f;i+=256)c[i*8+ch]-=mean;}return;}
    if(operation==5){for(uint i=tid.x;i<p.count;i+=groups.x*256){if(i<p.frames)((Ptr<float,Access.ReadWrite>)p.exposure)[i]=0;if(i<p.cameras*15)((Ptr<float,Access.ReadWrite>)p.vignetting)[i]=0;if(i<p.frames*8)((Ptr<float,Access.ReadWrite>)p.color)[i]=0;if(i<p.cameras*12){uint k=i%4;
        // CUDA's fast exp/log inverse values for the identity curve, kept byte-exact.
        ((Ptr<float,Access.ReadWrite>)p.crf)[i]=k==0||k==1?asfloat(0x3c5fc9f4u):k==2?asfloat(0x3ec19ec3u):0.0f;}}return;}
}
