// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "gsplat_common.slangh"
// Backward raster and chain-rule accumulation, one module per GSPLAT_BACKWARD_PASS
// so every compiled shader binds a single uniform block at (0, 0) (required by MoltenVK/SPIRV-Cross):
//   0 raster:     backward tile raster / POP scoring (GsplatRasterParams)
//   1 accumulate: visible-splat chain rule / flatten (GsplatAccumulateParams)
#ifndef GSPLAT_BACKWARD_PASS
#define GSPLAT_BACKWARD_PASS 0
#endif
// Low bits: the stage. kGeometry: the frame has a depth or normal gradient.
[SpecializationConstant] const uint variant = 0;
static const uint kRaster = 0, kAccumulate = 1, kPop = 2, kFlatten = 3, kStageMask = 15, kGeometry = 16;

#if GSPLAT_BACKWARD_PASS == 0
#include "lane_exchange.slangh"
// Backward raster of one 16x16 tile per workgroup, with the lanes of the forward raster, then the chain rule from the
// sums of each visible splat into its parameters.
//
// All rays of a frame start at the camera, so a splat's unit-frame quantities are the same for every pixel. The raster
// sums their gradients, and the rotation, scale and position take theirs once per splat instead of once per pixel.
struct GsplatRasterParams {
    uint64_t camera;
    uint64_t cameraRays; // cached octahedral rays, or null
    Ptr<float, Access.ReadWrite> means, scales, quats, opacities, colors;
    uint64_t mip;
    Ptr<float, Access.ReadWrite> means2d;
    Ptr<int, Access.ReadWrite> radii;
    Ptr<uint, Access.ReadWrite> depths;
    uint64_t visible, pairs;
    Ptr<int, Access.ReadWrite> offsets;
    Ptr<float, Access.ReadWrite> background, backgroundImage, alpha;
    Ptr<int, Access.ReadWrite> last;
    Ptr<float, Access.ReadWrite> rendered_depth, v_image, v_alpha, v_depth, v_normal;
    Ptr<float, Access.ReadWrite> rows; // [visible, columns]
    Ptr<float, Access.ReadWrite> densification, error_map, edge_map, edge_scores, pop_scores;
    uint count, width, height, tilesX, tilesY;
    uint expectedDepth, columns;
};
[[vk::binding(0, 0)]] ConstantBuffer<GsplatRasterParams, Std430DataLayout> rasterParameters;

void atomicAdd(Ptr<float, Access.ReadWrite> output, float value) {
    if (value == 0)
        return;
#if GSPLAT_NATIVE_ATOMIC
    float previous;
    InterlockedAdd(output[0], value, previous);
#else
    Ptr<uint, Access.ReadWrite> word = (Ptr<uint, Access.ReadWrite>)uint64_t(output);
    uint observed;
    InterlockedOr(word[0], 0u, observed);
    for (;;) {
        uint assumed = observed;
        InterlockedCompareExchange(word[0], assumed, asuint(asfloat(assumed) + value), observed);
        if (observed == assumed)
            break;
    }
#endif
}

static const uint kBatch = 128;
groupshared float4 unit0[kBatch], unit1[kBatch], unit2[kBatch]; // world to unit frame, and the camera's position there
groupshared float4 shade[kBatch];                               // colour and opacity
groupshared float reach[kBatch], splatDepth[kBatch];
groupshared float3 splatNormal[kBatch];
groupshared uint splatRow[kBatch], splatSlot[kBatch];
groupshared uint quadrantSplats[4][4]; // per quadrant, one bit per staged splat that touches it
groupshared int waveLasts[kBatch];     // per subgroup, the last pair that any of its pixels blended

// What one subgroup adds to a splat.
struct Sums {
    float3 colour, gro, normal;
    float3x3 M;
    float opacity, depth;
    float weight, error, edge;
};

float3 backgroundAt(GsplatRasterParams p, const uint pixel) {
    const uint64_t plane = uint64_t(p.width) * p.height;
    if (p.backgroundImage != 0)
        return float3(p.backgroundImage[pixel], elementAt(p.backgroundImage, plane + pixel)[0], elementAt(p.backgroundImage, 2 * plane + pixel)[0]);
    return p.background != 0 ? float3(p.background[0], p.background[1], p.background[2]) : float3(0);
}

// One pixel of the walk from the back to the front.
struct Pixel {
    float3 dir, v_c, buffer, v_normal, normalBuffer;
    float T, tail, error, edge, v_depth, depthBuffer;
    int last; // the last pair the forward blended here, -1 when the pixel adds nothing

    // Un-blends a pair and adds its gradient. False when the forward did not blend it here.
    [mutating] bool contribute(const uint t, const int pair, const bool pop, const bool geometry, inout Sums sums) {
        if (pair > last)
            return false;
        const float3x3 M = float3x3(unit0[t].xyz, unit1[t].xyz, unit2[t].xyz);
        const float3 gro = float3(unit0[t].w, unit1[t].w, unit2[t].w);
        const float4 splat = shade[t];
        const float3 grd = mul(dir, M);
        float falloff;
        const float raw = gsplat_ray_alpha(grd, gro, splat.w, reach[t], falloff);
        if (raw == 0.0f)
            return false;
        const float alpha = min(0.999f, raw), ra = 1.0f / (1.0f - alpha);
        T *= ra;
        const float weight = alpha * T;
        if (pop) {
            const float3 delta = weight * (splat.xyz - buffer);
            sums.edge += dot(delta, delta);
            buffer = alpha * splat.xyz + (1.0f - alpha) * buffer;
            return true;
        }
        sums.colour += weight * v_c;
        sums.weight += weight;
        sums.error += weight * error;
        if (edge > 0.0f && isfinite(weight * edge))
            sums.edge += weight * edge;
        float v_alpha = dot(splat.xyz * T - buffer * ra, v_c) + tail * ra;
        buffer += splat.xyz * weight;
        if (geometry) {
            const float depth = splatDepth[t];
            const float3 normal = splatNormal[t];
            sums.depth += weight * v_depth;
            sums.normal += weight * v_normal;
            v_alpha += (depth * T - depthBuffer * ra) * v_depth + dot(normal * T - normalBuffer * ra, v_normal);
            depthBuffer += depth * weight;
            normalBuffer += normal * weight;
        }
        if (raw <= 0.999f) {
            const float3 unitDir = gsplat_safe_normalize(grd);
            const float3 v_crossed = -(falloff * (splat.w * v_alpha)) * cross(unitDir, gro);
            const float3 v_gro = cross(v_crossed, unitDir);
            const float3 v_grd = gsplat_safe_normalize_bw(grd, -cross(v_crossed, gro));
            // One overflowing pixel must not spoil the splat's sum.
            if (isfinite(dot(v_gro, float3(1)) + dot(v_grd, float3(1)))) {
                sums.gro += v_gro;
                sums.M += gsplat_outer(v_grd, dir);
            }
            sums.opacity += falloff * v_alpha;
        }
        return true;
    }
};

Pixel startPixel(GsplatRasterParams p, GsplatCamera camera, const uint tile, const uint quadrant, const uint2 at, const bool pop, const bool geometry) {
    Pixel px = (Pixel)0;
    px.last = -1;
    if (at.x >= p.width || at.y >= p.height)
        return px;
    const uint pixel = at.y * p.width + at.x;
    const uint64_t plane = uint64_t(p.width) * p.height;
    const float alpha = p.alpha[pixel];
    float v_a = 0;
    if (!pop) {
        px.v_c = float3(p.v_image[pixel], elementAt(p.v_image, plane + pixel)[0], elementAt(p.v_image, 2 * plane + pixel)[0]);
        v_a = p.v_alpha[pixel];
        px.error = p.error_map != 0 ? p.error_map[pixel] : 0.0f;
        px.edge = p.edge_map != 0 ? p.edge_map[pixel] : 0.0f;
        if (geometry) {
            if (p.v_normal != 0)
                px.v_normal = float3(p.v_normal[pixel], elementAt(p.v_normal, plane + pixel)[0], elementAt(p.v_normal, 2 * plane + pixel)[0]);
            if (p.v_depth != 0) {
                px.v_depth = p.v_depth[pixel];
                if (p.expectedDepth != 0) {
                    px.v_depth /= max(alpha, 1e-10f);
                    if (alpha > 1e-10f)
                        v_a -= px.v_depth * p.rendered_depth[pixel];
                }
            }
        }
        const bool wanted = any(px.v_c != 0) || v_a != 0 || p.densification != 0 || px.edge > 0 ||
                            (geometry && (px.v_depth != 0 || any(px.v_normal != 0)));
        if (!wanted)
            return px;
    } else if (alpha == 0.0f) {
        return px;
    }
    const GsplatRay ray = gsplat_frame_ray(camera, p.cameraRays, p.width, at);
    if (!ray.valid)
        return px;
    px.dir = ray.dir;
    px.last = p.last[pixel];
    px.T = 1.0f - alpha;
    const float3 background = backgroundAt(p, pixel);
    if (pop) {
        px.buffer = background;
        // Recover the forward's product: 1 - alpha loses relative precision near the transmittance cutoff.
        const float2 corner = float2(tile % p.tilesX, tile / p.tilesX) * float(kGsplatTile);
        float T = 1.0f;
        for (int pair = p.offsets[tile]; pair <= px.last; ++pair) {
            const uint g = elementAt<uint>(p.visible, elementAt<uint>(p.pairs, pair)[0])[0];
            GsplatUnit unit;
            const uint touched = gsplat_quadrants(elementAt<float2>(uint64_t(p.means2d), g)[0], elementAt<int2>(uint64_t(p.radii), g)[0], corner);
            if ((touched & (1u << quadrant)) == 0 || !gsplat_load_unit(p.means, p.scales, p.quats, p.opacities, p.mip, g, camera.origin, unit))
                continue;
            float falloff;
            const float next = T * (1.0f - min(0.999f, gsplat_ray_alpha(mul(px.dir, unit.M), unit.gro, unit.opacity, unit.reach, falloff)));
            if (next <= 1e-4f)
                break;
            T = next;
        }
        px.T = T;
        return px;
    }
    px.tail = px.T * (v_a - dot(background, px.v_c));
    return px;
}

// Loads a pair's splat into the lane's slot and returns the quadrants it touches.
uint stageSplat(GsplatRasterParams p, GsplatCamera camera, const uint lane, const int pair, const float2 corner, const bool geometry) {
    const uint slot = elementAt<uint>(p.pairs, pair)[0], g = elementAt<uint>(p.visible, slot)[0];
    const uint touched = gsplat_quadrants(elementAt<float2>(uint64_t(p.means2d), g)[0], elementAt<int2>(uint64_t(p.radii), g)[0], corner);
    GsplatUnit unit;
    if (touched == 0 || !gsplat_load_unit(p.means, p.scales, p.quats, p.opacities, p.mip, g, camera.origin, unit))
        return 0;
    unit0[lane] = float4(unit.M[0], unit.gro.x);
    unit1[lane] = float4(unit.M[1], unit.gro.y);
    unit2[lane] = float4(unit.M[2], unit.gro.z);
    shade[lane] = float4(loadFloat3(p.colors, g), unit.opacity);
    reach[lane] = unit.reach;
    splatRow[lane] = g;
    splatSlot[lane] = slot;
    if (geometry) {
        splatDepth[lane] = asfloat(elementAt(p.depths, g)[0]);
        splatNormal[lane] = gsplat_geometry_normal(camera, loadFloat3(p.means, g), loadFloat3(p.scales, g), gsplat_load4(p.quats, g));
    }
    return touched;
}

// Adds the subgroup's sums to the splat's row and its statistics. Every lane of the subgroup calls this.
void store(GsplatRasterParams p, const uint t, const Sums sums, const bool geometry) {
    const uint lane = WaveGetLaneIndex();
    const Ptr<float, Access.ReadWrite> row = rowAt(p.rows, splatSlot[t], p.columns);
    if (WaveGetLaneCount() == 32) {
        // 16 sums in 31 exchanges: halves swap, and lane k ends up with the sum of column k.
        float values[16] = {sums.colour.x, sums.colour.y, sums.colour.z, sums.gro.x, sums.gro.y, sums.gro.z,
                            sums.M[0].x, sums.M[0].y, sums.M[0].z, sums.M[1].x, sums.M[1].y, sums.M[1].z,
                            sums.M[2].x, sums.M[2].y, sums.M[2].z, sums.opacity};
        [unroll] for (uint half = 8; half > 0; half >>= 1) {
            [unroll] for (uint k = 0; k < half; ++k) {
                const bool upper = (lane & half) != 0;
                const float keep = upper ? values[k + half] : values[k], send = upper ? values[k] : values[k + half];
                values[k] = keep + exchangeLanes(send, half);
            }
        }
        const float sum = values[0] + exchangeLanes(values[0], 16);
        if (lane < 16)
            atomicAdd(row + lane, sum);
    } else {
        const float4 a = WaveActiveSum(float4(sums.colour, sums.gro.x)), b = WaveActiveSum(float4(sums.gro.yz, sums.M[0].xy));
        const float4 c = WaveActiveSum(float4(sums.M[0].z, sums.M[1])), d = WaveActiveSum(float4(sums.M[2], sums.opacity));
        if (WaveIsFirstLane()) {
            [unroll] for (uint k = 0; k < 4; ++k) {
                atomicAdd(row + k, a[k]);
                atomicAdd(row + 4 + k, b[k]);
                atomicAdd(row + 8 + k, c[k]);
                atomicAdd(row + 12 + k, d[k]);
            }
        }
    }
    if (geometry) {
        const float4 extra = WaveActiveSum(float4(sums.depth, sums.normal));
        if (WaveIsFirstLane())
            [unroll] for (uint k = 0; k < 4; ++k)
                atomicAdd(row + kGsplatRowColumns + k, extra[k]);
    }
    if (p.densification != 0) {
        const float2 statistics = WaveActiveSum(float2(sums.weight, sums.error));
        if (WaveIsFirstLane()) {
            atomicAdd(elementAt(p.densification, splatRow[t]), statistics.x);
            atomicAdd(elementAt(p.densification, uint64_t(p.count) + splatRow[t]), statistics.y);
        }
    }
    if (p.edge_scores != 0) {
        const float edge = WaveActiveSum(sums.edge);
        if (WaveIsFirstLane())
            atomicAdd(elementAt(p.edge_scores, splatRow[t]), edge);
    }
}

void raster(GsplatRasterParams p, GsplatCamera camera, const uint tile, const uint lane, const bool pop, const bool geometry) {
    const uint quadrant = lane >> 5;
    const uint2 at = gsplat_lane_pixel(tile, p.tilesX, lane);
    const float2 corner = float2(tile % p.tilesX, tile / p.tilesX) * float(kGsplatTile);
    Pixel left = startPixel(p, camera, tile, quadrant, at, pop, geometry), right = startPixel(p, camera, tile, quadrant, at + uint2(1, 0), pop, geometry);
    const uint wave = lane / WaveGetLaneCount(), waves = (kBatch + WaveGetLaneCount() - 1) / WaveGetLaneCount();
    const int waveLast = WaveActiveMax(max(left.last, right.last));
    if (WaveIsFirstLane())
        waveLasts[wave] = waveLast;
    GroupMemoryBarrierWithGroupSync();
    int tileLast = -1;
    for (uint other = 0; other < waves; ++other)
        tileLast = max(tileLast, waveLasts[other]);
    // Synchronize before returning on empty tiles so the next grid-stride tile cannot overwrite waveLasts early.
    GroupMemoryBarrierWithGroupSync();
    // No pixel of the tile blended a later pair.
    const int begin = p.offsets[tile], end = min(p.offsets[tile + 1], tileLast + 1);
    for (int batchEnd = end - 1; batchEnd >= begin; batchEnd -= int(kBatch)) {
        if (WaveGetLaneCount() != 32 && lane < 16)
            quadrantSplats[lane >> 2][lane & 3] = 0;
        GroupMemoryBarrierWithGroupSync();
        const int pair = batchEnd - int(lane);
        const uint touched = pair >= begin ? stageSplat(p, camera, lane, pair, corner, geometry) : 0u;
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
        const int first = max(0, batchEnd - waveLast);
        for (uint word = max(0, first) / 32; word < 4; ++word) {
            // Lanes of a subgroup walk together. One wider than a quadrant takes the splats of all its quadrants.
            const uint own = quadrantSplats[quadrant][word];
            uint splats = WaveGetLaneCount() == 32 ? own : WaveActiveBitOr(own);
            if (word == uint(first) / 32)
                splats &= 0xffffffffu << (uint(first) & 31);
            while (splats != 0) {
                const uint bit = firstbitlow(splats), t = word * 32 + bit;
                splats &= splats - 1;
                Sums sums = (Sums)0;
                bool hit = false;
                if ((own & (1u << bit)) != 0) {
                    hit = left.contribute(t, batchEnd - int(t), pop, geometry, sums);
                    hit = right.contribute(t, batchEnd - int(t), pop, geometry, sums) || hit;
                }
                if (!WaveActiveAnyTrue(hit))
                    continue;
                if (pop) {
                    const float score = WaveActiveSum(sums.edge);
                    if (WaveIsFirstLane())
                        atomicAdd(elementAt(p.pop_scores, splatRow[t]), score);
                } else {
                    store(p, t, sums, geometry);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

#else
struct GsplatAccumulateParams {
    uint64_t camera;
    Ptr<float, Access.ReadWrite> means, scales, quats, opacities;
    uint64_t mip;
    uint64_t visible;
    Ptr<float, Access.ReadWrite> rows;
    Ptr<int, Access.ReadWrite> radii;
    Ptr<float, Access.ReadWrite> means2d;
    Ptr<float, Access.ReadWrite> means_grad, scaling_grad, rotation_grad, opacity_grad, sh0_grad;
    uint64_t sh_rest_grad;                     // swizzled float, or null
    Ptr<float, Access.ReadWrite> colour_grad;  // [N, 3] or null
    Ptr<float, Access.ReadWrite> grad_norms;   // densification row 0, or null
    Ptr<float, Access.ReadWrite> shares;       // [N] or null
    uint count, shown, columns;
    uint degree, layout_rest;
    uint width, height;
    float flatten_weight;
};
[[vk::binding(0, 0)]] ConstantBuffer<GsplatAccumulateParams, Std430DataLayout> accumulateParameters;

void accumulate(GsplatAccumulateParams p, GsplatCamera camera, const uint slot) {
    const uint g = elementAt<uint>(p.visible, slot)[0];
    const Ptr<float, Access.ReadWrite> row = rowAt(p.rows, slot, p.columns);
    const float3 mean = loadFloat3(p.means, g), logScale = loadFloat3(p.scales, g), activated = exp(logScale);
    const float3 scale = gsplat_filtered_scale(activated, p.mip, g);
    const float4 quat = gsplat_load4(p.quats, g);
    const float3x3 R = gsplat_quat_to_rotmat(quat), M = gsplat_world_to_unit(quat, scale);
    const float3 v_gro = float3(row[3], row[4], row[5]);
    float3x3 v_M = float3x3(row[6], row[7], row[8], row[9], row[10], row[11], row[12], row[13], row[14]);
    v_M += gsplat_outer(v_gro, camera.origin - mean);
    float3 v_mean = -mul(v_gro, transpose(M)), v_scale = float3(0);
    float4 v_quat = float4(0);
    gsplat_preci_half_vjp(quat, scale, R, transpose(v_M), v_quat, v_scale);
    if (p.columns > kGsplatRowColumns) {
        const float3 away = mean - camera.origin;
        v_mean += row[16] * (camera.model == kGsplatPinhole ? float3(camera.R[0][2], camera.R[1][2], camera.R[2][2]) : normalize(away));
        const uint axis = gsplat_normal_axis(logScale);
        float3x3 v_R = float3x3(0.f);
        v_R[axis] = mul(float3(row[17], row[18], row[19]), transpose(camera.R)) * (dot(R[axis], away) > 0 ? -1.f : 1.f);
        gsplat_quat_to_rotmat_vjp(quat, v_R, v_quat);
    }
    const float3 scaleChain = p.mip != 0 ? activated * activated / scale : activated;
    const Ptr<float, Access.ReadWrite> means_grad = rowAt(p.means_grad, g, 3), scaling_grad = rowAt(p.scaling_grad, g, 3),
                                       rotation_grad = rowAt(p.rotation_grad, g, 4);
    for (uint k = 0; k < 3; ++k) {
        means_grad[k] += v_mean[k];
        scaling_grad[k] += v_scale[k] * scaleChain[k];
    }
    for (uint k = 0; k < 4; ++k)
        rotation_grad[k] += v_quat[k];
    elementAt(p.opacity_grad, g)[0] += row[15] * gsplat_filter_compensation(p.mip, g) * gsplat_sigmoid_derivative_from_logit(elementAt(p.opacities, g)[0]);

    float basis[16];
    gsplat_sh_basis(mean - camera.origin, p.degree, basis);
    const uint bases = (p.degree + 1u) * (p.degree + 1u);
    // The SH-rest gradient row's 64-bit address (see shRowAddress), with its values as small indices.
    Ptr<float, Access.ReadWrite> sh_rest_row = (Ptr<float, Access.ReadWrite>)shRowAddress(p.sh_rest_grad, 1, p.layout_rest, g);
    const Ptr<float, Access.ReadWrite> sh0_grad = rowAt(p.sh0_grad, g, 3);
    for (uint c = 0; c < 3; ++c) {
        const float v_color = row[c];
        sh0_grad[c] += basis[0] * v_color;
        if (p.colour_grad != 0)
            rowAt(p.colour_grad, g, 3)[c] = v_color;
        for (uint k = 1; k < bases && p.sh_rest_grad != 0; ++k)
            sh_rest_row[shRowIndex(1, (k - 1u) * 3u + c)] += basis[k] * v_color;
    }

    if (p.grad_norms != 0)
        elementAt(p.grad_norms, g)[0] += length(v_mean);
    const Ptr<int, Access.ReadWrite> radius = rowAt(p.radii, g, 2);
    if (p.shares != 0 && radius[0] > 0 && radius[1] > 0) {
        const Ptr<float, Access.ReadWrite> center = rowAt(p.means2d, g, 2);
        const float x = center[0], y = center[1], rx = float(radius[0]), ry = float(radius[1]);
        const float w = float(p.width), h = float(p.height);
        const float dx = max(0.0f, min(w, x + rx) - max(0.0f, x - rx));
        const float dy = max(0.0f, min(h, y + ry) - max(0.0f, y - ry));
        const Ptr<float, Access.ReadWrite> share = elementAt(p.shares, g);
        share[0] = max(share[0], (dx / w) * (dy / h));
    }
}

#endif

[numthreads(128, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
    uint3 grid = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    const uint stage = variant & kStageMask;
#if GSPLAT_BACKWARD_PASS == 1
    const GsplatAccumulateParams p = accumulateParameters;
    const GsplatCamera camera = gsplat_camera_load((Ptr<float, Access.ReadWrite>)p.camera);
    for (uint i = gid.x * 128 + lane; i < (stage == kFlatten ? p.count : p.shown); i += grid.x * 128) {
        if (stage == kFlatten) {
            const float3 scale = exp(loadFloat3(p.scales, i));
            const uint axis = gsplat_normal_axis(scale);
            rowAt(p.scaling_grad, i, 3)[axis] += p.flatten_weight * scale[axis] / float(p.count);
        } else {
            accumulate(p, camera, i);
        }
    }
#else
    const GsplatRasterParams p = rasterParameters;
    const GsplatCamera camera = gsplat_camera_load((Ptr<float, Access.ReadWrite>)p.camera);
    for (uint tile = gid.x; tile < p.tilesX * p.tilesY; tile += grid.x)
        raster(p, camera, tile, lane, stage == kPop, (variant & kGeometry) != 0);
#endif
}
