// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "gsplat_project.slangh"
// Projection and tile binning, one module per GSPLAT_FORWARD_PASS so every compiled
// shader binds a single uniform block at (0, 0) (required by MoltenVK/SPIRV-Cross):
//   0 setup:   camera and lens setup (GsplatSetupParams)
//   1 project: splat projection (GsplatProjectParams)
//   2 rays:    camera ray generation/cache fill (GsplatRayParams)
//   3 scan:    in-place prefix scan (ScanParams)
//   4 bin:     counts, compaction, pair emission, tile offsets, control words (GsplatBinParams)
#ifndef GSPLAT_FORWARD_PASS
#define GSPLAT_FORWARD_PASS 0
#endif

#if GSPLAT_FORWARD_PASS == 0
[[vk::binding(0, 0)]] ConstantBuffer<GsplatSetupParams, Std430DataLayout> parameters;
#elif GSPLAT_FORWARD_PASS == 1
[[vk::binding(0, 0)]] ConstantBuffer<GsplatProjectParams, Std430DataLayout> parameters;
// The projection has the camera model in the bits above the stage, so each camera compiles only its own bounds.
[SpecializationConstant] const uint stage = 0;
#elif GSPLAT_FORWARD_PASS == 2
struct GsplatRayParams {
    uint64_t camera;
    uint64_t cached; // [H, W] octahedral camera rays
    uint64_t rays;   // [H, W, 3] camera-space rays: at depth 1 for pinhole cameras, else unit length
    uint width, height;
    uint fill; // write `cached` instead of reading it
};
[[vk::binding(0, 0)]] ConstantBuffer<GsplatRayParams, Std430DataLayout> parameters;
#elif GSPLAT_FORWARD_PASS == 3
struct ScanParams {
    Ptr<int64_t, Access.ReadWrite> values, totals;
    uint count;
};
[[vk::binding(0, 0)]] ConstantBuffer<ScanParams, Std430DataLayout> parameters;
[SpecializationConstant] const uint stage = 0;
static const uint kScan = 4, kScanCarry = 5;
groupshared int64_t prefix[256];
#elif GSPLAT_FORWARD_PASS == 4
// The visible splats are listed in the order of their rows, which keeps what the backward
// writes per splat close together in memory, and sorted by depth once. Their (tile, splat) pairs are emitted in that
// order, so a stable sort by the tile alone, 16 bits wide on up to 65536 tiles, leaves every tile front to back.
struct GsplatBinParams {
    Ptr<uint, Access.ReadWrite> counts;       // [N] tiles of each splat, 0 out of view
    Ptr<int64_t, Access.ReadWrite> blocks;    // per 256 splats the visible ones, then per 256 splats their tiles
    Ptr<int64_t, Access.ReadWrite> pairBlocks; // per 256 visible splats, front to back: their tiles
    Ptr<int, Access.ReadWrite> radii;
    Ptr<float, Access.ReadWrite> means2d;
    Ptr<uint, Access.ReadWrite> depths;
    uint64_t visible;             // rows of the visible splats, ascending
    uint64_t depthKeys, byDepth;  // visible splats: the depth, and the place in `visible`; front to back once sorted
    uint64_t tileKeys, pairs;     // pairs: the tile, and the splat's place in `visible`
    Ptr<uint, Access.ReadWrite> offsets; // [tiles + 1]
    Ptr<uint, Access.ReadWrite> control;
    uint count, tilesX, tilesY, keyBytes;
    uint pairCapacity, visibleCapacity, maxGroups;
    uint64_t rows; // [N, 3], GsplatTileRows
};
[[vk::binding(0, 0)]] ConstantBuffer<GsplatBinParams, Std430DataLayout> parameters;
[SpecializationConstant] const uint stage = 0;
static const uint kCount = 2, kOffsets = 3, kControl = 7, kCompact = 9, kPairCounts = 10, kEmit = 11;
// Indirect dispatch words of the pairs, and from here on those of the visible splats.
static const uint kVisibleControl = 32;

groupshared uint waveTotals[256];

// Sum of the workgroup's values; `before` receives that of the lanes ahead. A block of 256 splats touches at most
// 256 * 2^23 tiles, so 32 bits hold it.
uint groupSum(const uint value, const uint lane, out uint before) {
    const uint wave = lane / WaveGetLaneCount(), waves = (256 + WaveGetLaneCount() - 1) / WaveGetLaneCount();
    const uint sum = WaveActiveSum(value);
    before = WavePrefixSum(value);
    if (WaveIsFirstLane())
        waveTotals[wave] = sum;
    GroupMemoryBarrierWithGroupSync();
    uint total = 0;
    for (uint other = 0; other < waves; ++other) {
        if (other < wave)
            before += waveTotals[other];
        total += waveTotals[other];
    }
    GroupMemoryBarrierWithGroupSync();
    return total;
}
uint loadTile(GsplatBinParams p, const uint pair) {
    return p.keyBytes == 2 ? uint(elementAt<uint16_t>(p.tileKeys, pair)[0]) : elementAt<uint>(p.tileKeys, pair)[0];
}
void storeTile(GsplatBinParams p, const uint pair, const uint tile) {
    if (p.keyBytes == 2)
        elementAt<uint16_t>(p.tileKeys, pair)[0] = uint16_t(tile);
    else
        elementAt<uint>(p.tileKeys, pair)[0] = tile;
}
uint blockCount(const uint items) { return (items + 255u) / 256u; }

// Dispatch words as vulkan_pair_sort reads them, plus the words the binning stages use.
void writeControl(Ptr<uint, Access.ReadWrite> control, const uint items, const uint groups, const uint third, const uint raster) {
    control[0] = items;
    control[4] = items != 0 ? groups : 0u;
    control[8] = (items + 2047u) / 2048u;
    control[12] = items != 0 ? third : 0u;
    control[16] = items != 0 ? 256u : 0u;
    control[20] = raster;
    control[28] = items != 0 ? 1u : 0u;
    for (uint word = 4; word <= 28; word += 4) {
        if (word == 24)
            continue;
        control[word + 1] = 1;
        control[word + 2] = 1;
    }
}
#endif

[numthreads(256, 1, 1)] void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex) {
#if GSPLAT_FORWARD_PASS == 0
    if (lane == 0 && gid.x == 0) {
        const GsplatSetupParams p = parameters;
        gsplat_camera_setup(p);
        gsplat_lens_setup(uint64_t(p.camera), float2(p.width, p.height));
    }
#elif GSPLAT_FORWARD_PASS == 1
    uint3 grid = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    GsplatProjectParams p = parameters;
    for (uint i = gid.x * 256 + lane; i < p.count; i += grid.x * 256)
        gsplat_project(p, i, stage >> 4);
#elif GSPLAT_FORWARD_PASS == 2
    uint3 grid = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    GsplatRayParams p = parameters;
    const GsplatCamera camera = gsplat_camera_load((Ptr<float, Access.ReadWrite>)p.camera);
    for (uint i = gid.x * 256 + lane; i < p.width * p.height; i += grid.x * 256) {
        GsplatCameraRay ray;
        if (p.cached != 0 && p.fill == 0)
            ray = gsplat_decode_ray(elementAt<float2>(p.cached, i)[0]);
        else
            ray = gsplat_camera_ray(camera, float2(i % p.width, i / p.width) + 0.5f);
        if (p.fill != 0) {
            elementAt<float2>(p.cached, i)[0] = gsplat_encode_ray(ray);
            continue;
        }
        const float3 direction = camera.model == kGsplatPinhole ? ray.dir / ray.dir.z : ray.dir;
        const Ptr<float, Access.ReadWrite> row = rowAt<float>(p.rays, i, 3);
        for (uint c = 0; c < 3; ++c)
            row[c] = ray.valid ? direction[c] : asfloat(kGsplatNoRay);
    }
#elif GSPLAT_FORWARD_PASS == 3
    uint3 grid = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    // In place: blocks of 256 first, then the sums of the blocks ahead.
    ScanParams p = parameters;
    for (uint block = gid.x; block * 256 < p.count; block += grid.x) {
        uint i = block * 256 + lane;
        if (stage == kScanCarry) {
            if (i < p.count && block != 0)
                p.values[i] += p.totals[block - 1];
            continue;
        }
        prefix[lane] = i < p.count ? p.values[i] : 0;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 1; step < 256; step <<= 1) {
            int64_t add = lane >= step ? prefix[lane - step] : 0;
            GroupMemoryBarrierWithGroupSync();
            prefix[lane] += add;
            GroupMemoryBarrierWithGroupSync();
        }
        if (i < p.count)
            p.values[i] = prefix[lane];
        if (lane == 255)
            p.totals[block] = prefix[lane];
        GroupMemoryBarrierWithGroupSync();
    }
#elif GSPLAT_FORWARD_PASS == 4
    uint3 grid = spirv_asm {
result:
        $$uint3 = OpLoad builtin(NumWorkgroups : uint3);
    };
    GsplatBinParams p = parameters;
    const uint blocks = blockCount(p.count), tiles = p.tilesX * p.tilesY;
    if (stage == kControl) {
        if (lane != 0 || gid.x != 0)
            return;
        const int64_t visible = p.count != 0 ? p.blocks[blocks - 1] : 0;
        const int64_t total = p.count != 0 ? p.blocks[2 * blocks - 1] - visible : 0;
        const bool invalid = total < 0 || total > 0x7fffffff;
        const bool overflow = invalid || total > int64_t(p.pairCapacity) || visible > int64_t(p.visibleCapacity);
        const uint pairs = overflow ? 0u : uint(total), shown = overflow ? 0u : uint(visible);
        writeControl(p.control, pairs, min(blockCount(shown), p.maxGroups), min(blockCount(pairs), p.maxGroups),
                     overflow ? 0u : min(tiles, p.maxGroups));
        writeControl(p.control + kVisibleControl, shown, min(blocks, p.maxGroups), 0u, 0u);
        p.control[1] = invalid ? 2u : overflow ? 1u : 0u;
        p.control[2] = uint(total);
        p.control[3] = uint(visible);
    } else if (stage == kOffsets) {
        const uint pairs = p.control[0];
        for (uint i = gid.x * 256 + lane; i < pairs; i += grid.x * 256) {
            const uint current = loadTile(p, i);
            const uint previous = i == 0 ? 0 : loadTile(p, i - 1) + 1;
            for (uint tile = previous; tile <= current; ++tile)
                p.offsets[tile] = i;
            if (i + 1 == pairs)
                for (uint tile = current + 1; tile <= tiles; ++tile)
                    p.offsets[tile] = pairs;
        }
    } else if (stage == kCount || stage == kCompact) {
        for (uint block = gid.x; block < blocks; block += grid.x) {
            const uint i = block * 256 + lane;
            const uint touched = i < p.count ? elementAt(p.counts, i)[0] : 0u;
            uint before;
            const uint visible = groupSum(touched != 0 ? 1u : 0u, lane, before);
            if (stage == kCount) {
                uint unused;
                const uint pairs = groupSum(touched, lane, unused);
                if (lane == 0) {
                    p.blocks[block] = visible;
                    p.blocks[blocks + block] = pairs;
                }
            } else if (touched != 0) {
                const uint slot = before + (block != 0 ? uint(p.blocks[block - 1]) : 0u);
                elementAt<uint>(p.depthKeys, slot)[0] = elementAt(p.depths, i)[0];
                elementAt<uint>(p.visible, slot)[0] = i;
                elementAt<uint>(p.byDepth, slot)[0] = slot;
            }
        }
    } else if (stage == kPairCounts || stage == kEmit) {
        const uint shown = p.control[kVisibleControl];
        // The counts cover every block, so the scan after them finds zeros behind the last visible splat.
        for (uint block = gid.x; block < (stage == kEmit ? blockCount(shown) : blocks); block += grid.x) {
            const uint rank = block * 256 + lane;
            const uint slot = rank < shown ? elementAt<uint>(p.byDepth, rank)[0] : 0u;
            const uint i = rank < shown ? elementAt<uint>(p.visible, slot)[0] : 0u;
            uint before;
            const uint pairs = groupSum(rank < shown ? elementAt(p.counts, i)[0] : 0u, lane, before);
            if (stage == kPairCounts) {
                if (lane == 0)
                    p.pairBlocks[block] = pairs;
            } else if (rank < shown) {
                const Ptr<float, Access.ReadWrite> mean = rowAt(p.means2d, i, 2);
                const Ptr<int, Access.ReadWrite> radius = rowAt(p.radii, i, 2);
                const GsplatTileRect rect = gsplat_tile_rect(float2(mean[0], mean[1]), int2(radius[0], radius[1]), p.tilesX, p.tilesY);
                uint cursor = before + (block != 0 ? uint(p.pairBlocks[block - 1]) : 0u);
                const GsplatTileRows rows = elementAt<GsplatTileRows>(p.rows, i)[0];
                for (uint y = rect.y0; y < rect.y1; ++y) {
                    const uint2 columns = rows.columns(rect, y);
                    for (uint x = columns.x; x < columns.y; ++x) {
                        storeTile(p, cursor, y * p.tilesX + x);
                        elementAt<uint>(p.pairs, cursor++)[0] = slot;
                    }
                }
            }
        }
    }
#endif
}
