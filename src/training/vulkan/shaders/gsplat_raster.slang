// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "gsplat_common.slangh"
// Forward raster of one 16x16 tile per workgroup. Its 128 lanes stage 128 splats at a time, then each blends two
// neighbouring pixels; the 32 lanes of an 8x8 quadrant walk only the splats that touch it.
struct GsplatRasterParams {
    uint64_t camera;
    uint64_t cameraRays; // cached octahedral rays, or null
    Ptr<float, Access.ReadWrite> means, scales, quats, opacities, colors;
    uint64_t mip;
    Ptr<float, Access.ReadWrite> means2d;
    Ptr<int, Access.ReadWrite> radii;
    Ptr<uint, Access.ReadWrite> depths;
    uint64_t visible, pairs; // rows of the visible splats, and per pair the place in them
    Ptr<uint, Access.ReadWrite> offsets;
    Ptr<uint, Access.ReadWrite> control;
    Ptr<float, Access.ReadWrite> background, backgroundImage; // [3], or [3, H, W]
    Ptr<float, Access.ReadWrite> image, alpha;
    Ptr<int, Access.ReadWrite> last;
    Ptr<float, Access.ReadWrite> depth, normal;
    uint width, height, tilesX, tilesY;
    uint expectedDepth; // divide the depth by the alpha
};
[[vk::binding(0, 0)]] ConstantBuffer<GsplatRasterParams, Std430DataLayout> parameters;
[SpecializationConstant] const uint geometry = 0; // the frame has a depth or normal output

static const uint kBatch = 128;
groupshared float4 unit0[kBatch], unit1[kBatch], unit2[kBatch]; // world to unit frame, and the camera's position there
groupshared float4 shade[kBatch];                               // colour and opacity
groupshared float reach[kBatch], splatDepth[kBatch];
groupshared float3 splatNormal[kBatch];
groupshared uint quadrantSplats[4][4]; // per quadrant, one bit per staged splat that touches it
groupshared uint finished[kBatch];     // per subgroup

struct Pixel {
    float3 dir, rgb, normal;
    float T, depth;
    int last;
    bool inside, done;

    [mutating] void blend(const uint t, const uint pair) {
        if (done)
            return;
        const float3x3 M = float3x3(unit0[t].xyz, unit1[t].xyz, unit2[t].xyz);
        const float3 gro = float3(unit0[t].w, unit1[t].w, unit2[t].w);
        const float4 splat = shade[t];
        float falloff;
        const float alpha = min(0.999f, gsplat_ray_alpha(mul(dir, M), gro, splat.w, reach[t], falloff));
        if (alpha == 0.0f)
            return;
        const float next = T * (1.0f - alpha);
        if (next <= 1e-4f) {
            done = true;
            return;
        }
        const float weight = alpha * T;
        rgb += splat.xyz * weight;
        if (geometry != 0) {
            depth += splatDepth[t] * weight;
            normal += splatNormal[t] * weight;
        }
        last = int(pair);
        T = next;
    }
};
Pixel startPixel(GsplatRasterParams p, GsplatCamera camera, const uint2 at) {
    Pixel px;
    px.inside = at.x < p.width && at.y < p.height;
    px.done = true;
    px.dir = px.rgb = px.normal = 0;
    px.T = 1;
    px.depth = 0;
    px.last = 0;
    if (px.inside) {
        const GsplatRay ray = gsplat_frame_ray(camera, p.cameraRays, p.width, at);
        px.dir = ray.dir;
        px.done = !ray.valid;
    }
    return px;
}
// A frame without splats shows its background with alpha 0.
void writePixel(GsplatRasterParams p, const Pixel px, const uint2 at, const bool empty) {
    if (!px.inside)
        return;
    const uint pixel = at.y * p.width + at.x;
    const uint64_t plane = uint64_t(p.width) * p.height;
    p.alpha[pixel] = empty ? 0.0f : 1.0f - px.T;
    p.last[pixel] = px.last;
    if (p.image != 0) {
        for (uint c = 0; c < 3; ++c) {
            float background = 0;
            if (p.backgroundImage != 0)
                background = elementAt(p.backgroundImage, c * plane + pixel)[0];
            else if (p.background != 0)
                background = p.background[c];
            elementAt(p.image, c * plane + pixel)[0] = px.rgb[c] + px.T * background;
        }
    }
    if (p.depth != 0)
        p.depth[pixel] = p.expectedDepth != 0 ? px.depth / max(1.0f - px.T, 1e-10f) : px.depth;
    if (p.normal != 0)
        for (uint c = 0; c < 3; ++c)
            elementAt(p.normal, c * plane + pixel)[0] = px.normal[c];
}
// Loads a pair's splat into the lane's slot and returns the quadrants it touches.
uint stageSplat(GsplatRasterParams p, GsplatCamera camera, const uint lane, const uint pair, const float2 corner) {
    const uint g = elementAt<uint>(p.visible, elementAt<uint>(p.pairs, pair)[0])[0];
    const Ptr<float, Access.ReadWrite> mean2d = rowAt(p.means2d, g, 2);
    const Ptr<int, Access.ReadWrite> radius = rowAt(p.radii, g, 2);
    const uint touched = gsplat_quadrants(float2(mean2d[0], mean2d[1]), int2(radius[0], radius[1]), corner);
    if (touched == 0)
        return 0;
    GsplatUnit unit;
    if (!gsplat_load_unit(p.means, p.scales, p.quats, p.opacities, p.mip, g, camera.origin, unit))
        return 0;
    unit0[lane] = float4(unit.M[0], unit.gro.x);
    unit1[lane] = float4(unit.M[1], unit.gro.y);
    unit2[lane] = float4(unit.M[2], unit.gro.z);
    shade[lane] = float4(loadFloat3(p.colors, g), unit.opacity);
    reach[lane] = unit.reach;
    if (geometry != 0) {
        splatDepth[lane] = asfloat(elementAt(p.depths, g)[0]);
        splatNormal[lane] = p.normal != 0 ? gsplat_geometry_normal(camera, loadFloat3(p.means, g), loadFloat3(p.scales, g), gsplat_load4(p.quats, g)) : float3(0);
    }
    return touched;
}

[numthreads(128, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 grid = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    const GsplatRasterParams p = parameters;
    const GsplatCamera camera = gsplat_camera_load((Ptr<float, Access.ReadWrite>)p.camera);
    const bool empty = p.control[0] == 0;
    const uint quadrant = lane >> 5;
    const uint wave = lane / WaveGetLaneCount(), waves = (kBatch + WaveGetLaneCount() - 1) / WaveGetLaneCount();
    for (uint tile = gid.x; tile < p.tilesX * p.tilesY; tile += grid.x) {
        const uint2 at = gsplat_lane_pixel(tile, p.tilesX, lane), corner = uint2(tile % p.tilesX, tile / p.tilesX) * kGsplatTile;
        Pixel left = startPixel(p, camera, at), right = startPixel(p, camera, at + uint2(1, 0));
        const uint begin = empty ? 0 : p.offsets[tile], end = empty ? 0 : p.offsets[tile + 1];
        for (uint batch = begin; batch < end; batch += kBatch) {
            const bool waveDone = WaveActiveAllTrue(left.done && right.done);
            if (WaveIsFirstLane())
                finished[wave] = waveDone ? 1u : 0u;
            if (WaveGetLaneCount() != 32 && lane < 16)
                quadrantSplats[lane >> 2][lane & 3] = 0;
            GroupMemoryBarrierWithGroupSync();
            uint allDone = 1;
            for (uint other = 0; other < waves; ++other)
                allDone &= finished[other];
            if (allDone != 0)
                break;
            const uint touched = batch + lane < end ? stageSplat(p, camera, lane, batch + lane, float2(corner)) : 0u;
            for (uint q = 0; q < 4; ++q) {
                const bool touches = (touched & (1u << q)) != 0;
                if (WaveGetLaneCount() == 32) {
                    const uint splats = WaveActiveBallot(touches).x;
                    if (WaveIsFirstLane())
                        quadrantSplats[q][quadrant] = splats;
                } else if (touches) {
                    InterlockedOr(quadrantSplats[q][quadrant], 1u << (lane & 31));
                }
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint word = 0; word < 4; ++word) {
                uint splats = quadrantSplats[quadrant][word];
                while (splats != 0 && !(left.done && right.done)) {
                    const uint t = word * 32 + firstbitlow(splats);
                    splats &= splats - 1;
                    left.blend(t, batch + t);
                    right.blend(t, batch + t);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        // Synchronize after early exit (allDone != 0) so the next grid-stride tile cannot overwrite finished/quadrantSplats early.
        GroupMemoryBarrierWithGroupSync();
        writePixel(p, left, at, empty);
        writePixel(p, right, at + uint2(1, 0), empty);
    }
}
