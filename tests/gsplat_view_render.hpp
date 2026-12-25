/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat/Intersect.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat/Rasterization.h"
#include "training/rasterization/gsplat/SphericalHarmonics.h"

#include <cstdint>
#include <vector>

namespace lfs::test {

    struct GsplatViewInputs {
        const float* means = nullptr;     // [N, 3]
        const float* quats = nullptr;     // [N, 4]
        const float* scales = nullptr;    // [N, 3]
        const float* opacities = nullptr; // [N]
        const float* sh0 = nullptr;       // [N, 1, 3]
        const float* background = nullptr;
        const bool* tile_mask = nullptr;
        const float* viewmat = nullptr;     // [1, 4, 4]
        const float* viewmat_end = nullptr; // rolling shutter only
        const float* K = nullptr;           // [1, 3, 3]
        ::ShutterType shutter = ::ShutterType::GLOBAL;
        uint32_t N = 0, width = 0, height = 0, tile_size = 16;
    };

    struct GsplatViewRender {
        core::Tensor radii, means2d, depths, conics, colors, tiles_per_gauss, tile_offsets;
        core::Tensor image, alpha, last_ids;
        const int32_t* flatten_ids = nullptr;
        int32_t n_sort = 0;
        std::vector<gsplat_lfs::TileBatch> batches;
    };

    // Renders one degree-0 pinhole view through the launchers gsplat_rasterize_forward uses. The
    // rolling shutter and the tile mask are launcher inputs that function does not expose. The intersection list
    // stays in the workspace.
    inline GsplatViewRender render_gsplat_view(gsplat_lfs::Workspace& workspace, const GsplatViewInputs& in) {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        const uint32_t tw = (in.width + in.tile_size - 1u) / in.tile_size;
        const uint32_t th = (in.height + in.tile_size - 1u) / in.tile_size;
        GsplatViewRender out;
        out.radii = Tensor::empty({1, in.N, 2}, Device::GPU, DataType::Int32);
        out.means2d = Tensor::empty({1, in.N, 2}, Device::GPU);
        out.depths = Tensor::empty({1, in.N}, Device::GPU);
        out.conics = Tensor::empty({1, in.N, 3}, Device::GPU);
        out.colors = Tensor::empty({1, in.N, 3}, Device::GPU);
        out.tiles_per_gauss = Tensor::empty({1, in.N}, Device::GPU, DataType::Int32);
        out.tile_offsets = Tensor::empty({tw * th + 1u}, Device::GPU, DataType::Int32);
        // The rasterizer must overwrite every pixel.
        out.image = Tensor::full({1, 3, in.height, in.width}, -99.f, Device::GPU);
        out.alpha = Tensor::full({1, in.height, in.width, 1}, -99.f, Device::GPU);
        out.last_ids = Tensor::full({1, in.height, in.width}, -1, Device::GPU, DataType::Int32);

        const ::UnscentedTransformParameters ut_params;
        gsplat_lfs::projection_ut_3dgs_fused(
            workspace, in.means, in.quats, in.scales, in.opacities, in.viewmat, in.viewmat_end, in.K,
            in.N, 1, in.width, in.height, 0.3f, 0.01f, 10000.0f, 0.0f, false, ::PINHOLE,
            ut_params, in.shutter, nullptr, nullptr, nullptr,
            out.radii.ptr<int32_t>(), out.means2d.ptr<float>(), out.depths.ptr<float>(),
            out.conics.ptr<float>(), nullptr, nullptr, nullptr);
        gsplat_lfs::launch_spherical_harmonics_swizzled_fwd_kernel(
            0, 0, 3, in.means, in.viewmat, 1, in.N, in.sh0, nullptr, nullptr,
            out.radii.ptr<int32_t>(), out.colors.ptr<float>());

        // Slabs and culling bounds describe one pose, so only the global shutter has them.
        const bool global = in.shutter == ::ShutterType::GLOBAL && in.viewmat_end == nullptr;
        const auto intersect = [&](const gsplat_lfs::TileRange tiles) {
            return gsplat_lfs::intersect_tile(
                workspace, out.means2d.ptr<float>(), out.radii.ptr<int32_t>(), out.depths.ptr<float>(),
                in.N, in.tile_size, tw, th, out.tiles_per_gauss.ptr<int32_t>(),
                out.tile_offsets.ptr<int32_t>(), nullptr, tiles,
                global ? out.conics.ptr<float>() : nullptr);
        };
        const auto rasterize = [&](const gsplat_lfs::IntersectTileResult& isect,
                                   const gsplat_lfs::TileRange tiles) {
            gsplat_lfs::launch_rasterize_fwd(workspace, {.means = in.means, .quats = in.quats, .scales = in.scales, .colors = out.colors.ptr<float>(), .opacities = in.opacities, .backgrounds = in.background, .masks = in.tile_mask, .N = in.N, .n_isects = static_cast<uint32_t>(isect.n_sort), .image_width = in.width, .image_height = in.height, .tile_size = in.tile_size, .viewmats0 = in.viewmat, .viewmats1 = in.viewmat_end, .Ks = in.K, .rs_type = in.shutter, .tile_offsets = out.tile_offsets.ptr<int32_t>(), .flatten_ids = isect.flatten_ids, .means2d = global ? out.means2d.ptr<float>() : nullptr, .radii = global ? out.radii.ptr<int32_t>() : nullptr, .tiles = tiles}, 3, {out.image.ptr<float>(), out.alpha.ptr<float>(), out.last_ids.ptr<int32_t>()});
            gsplat_lfs::record_intersect_scratch_use(workspace, nullptr);
        };

        const auto whole = intersect({});
        if (whole.n_isects == 0 || whole.n_sort > 0) {
            out.flatten_ids = whole.flatten_ids;
            out.n_sort = whole.n_sort;
            rasterize(whole, {});
            return out;
        }
        const auto visit = [&](auto&& self, const gsplat_lfs::TileRange tiles) -> void {
            const auto batch = intersect(tiles);
            if (batch.n_isects > 0 && batch.n_sort == 0) {
                const uint32_t mid = tiles.begin + (tiles.end - tiles.begin) / 2u;
                self(self, {tiles.begin, mid});
                self(self, {mid, tiles.end});
                return;
            }
            out.batches.push_back({tiles, batch.n_isects});
            rasterize(batch, tiles);
        };
        visit(visit, {0u, tw * th / 2u});
        visit(visit, {tw * th / 2u, tw * th});
        return out;
    }

} // namespace lfs::test
