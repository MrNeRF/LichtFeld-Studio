/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define FASTLFS_BACKWARD_SPLIT_TU
#define FASTLFS_DEFINE_BLEND_RGB_KERNELS
#include "backward_detail.h"
#include "kernels_backward.cuh"
#include "utils.h"
#include <algorithm>
#include <mutex>

namespace fast_lfs::rasterization::detail {

    bool launch_blend_backward(const BlendBackwardArgs& args) {
        const uint* const work_indices =
            args.sorted_indices_are_work_indices ? nullptr : args.primitive_work_indices;

        auto launch_blend_backward_typed =
            [&]<DensificationType DENS_TYPE, bool DEPTH_CHANNEL, bool NORMAL_CHANNEL, bool BLEND_PEAK, bool EDGE_CHANNEL, int WARP_CULL_MODE, bool COLOR_VARIANCE>() {
                kernels::backward::blend_backward_cu<DENS_TYPE, DEPTH_CHANNEL, NORMAL_CHANNEL, BLEND_PEAK, EDGE_CHANNEL, WARP_CULL_MODE, COLOR_VARIANCE>
                    <<<args.n_tiles, config::block_size_blend_backward, 0, args.stream>>>(
                        args.per_tile_buffers.instance_ranges,
                        (args.n_instances > 0 && args.n_tiles >= kMinTileLptTiles)
                            ? args.per_tile_buffers.tile_order
                            : nullptr,
                        args.sorted_primitive_indices,
                        args.contributor_masks,
                        args.contributor_positions,
                        work_indices,
                        args.per_primitive_buffers.projected_geometry,
                        args.per_primitive_buffers.projected_attrs,
                        args.per_primitive_buffers.depth_planes,
                        args.primitive_normals,
                        args.grad_image,
                        args.background_grad,
                        args.grad_depth,
                        args.grad_normal,
                        args.image,
                        args.per_tile_buffers.n_contributions,
                        args.per_tile_buffers.final_transmittance,
                        args.grad_geom_helper,
                        args.grad_color_helper,
                        args.grad_edge_helper,
                        args.grad_depth_plane_helper,
                        args.grad_normal_helper,
                        args.densification_error_map,
                        args.edge_weight_map,
                        args.primitive_touched,
                        args.fastgs_status,
                        static_cast<uint>(args.n_instances),
                        args.n_primitives,
                        static_cast<uint>(args.n_visible),
                        args.width,
                        args.height,
                        args.grid_x,
                        args.color_variance,
                        args.value_only_geometry_grad,
                        args.depth_coherence.mrnf_valid_pixel_mask);
                LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.blend_backward");
            };

        auto launch_blend_backward_subtile =
            [&]<DensificationType DENS_TYPE, bool BLEND_PEAK, bool EDGE_CHANNEL, bool DEPTH_CHANNEL, bool ZCONC_CHANNEL, bool NORMAL_CHANNEL>() {
                const bool use_tile_lpt = (args.n_instances > 0 && args.n_tiles >= kMinTileLptTiles);
                // Uncompacted forward lists keep the forward's LPT tile order valid.
                const bool reuse_forward_order = args.contributor_positions == nullptr && args.n_instances > 0;
                if (use_tile_lpt && !reuse_forward_order) {
                    launch_tile_lpt_sort(
                        args.per_tile_buffers.instance_ranges,
                        args.per_tile_buffers.tile_order,
                        args.per_tile_buffers.tile_lpt_scratch,
                        args.n_tiles,
                        args.stream);
                }
                static std::once_flag carveout_once;
                std::call_once(carveout_once, [] {
                    // 50% carveout gives 64 KB SMEM while retaining 64 KB L1 cache for projected-splat reuse.
                    LFS_FASTGS_CUDA_CALL(
                        cudaFuncSetAttribute(
                            kernels::backward::blend_backward_subtile_cu<DENS_TYPE, BLEND_PEAK, EDGE_CHANNEL, DEPTH_CHANNEL, ZCONC_CHANNEL, NORMAL_CHANNEL>,
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            50),
                        "cudaFuncSetAttribute(blend_backward_subtile_cu)");
                });
                const float zconc_weight_inv_hw =
                    (ZCONC_CHANNEL && args.width > 0 && args.height > 0)
                        ? (args.depth_coherence.weight /
                           (static_cast<float>(args.width) * static_cast<float>(args.height)))
                        : 0.0f;
                const float fg_spill_weight_inv_hw =
                    (ZCONC_CHANNEL && args.width > 0 && args.height > 0)
                        ? (args.depth_coherence.foreground_spill_weight /
                           (static_cast<float>(args.width) * static_cast<float>(args.height)))
                        : 0.0f;
                kernels::backward::blend_backward_subtile_cu<DENS_TYPE, BLEND_PEAK, EDGE_CHANNEL, DEPTH_CHANNEL, ZCONC_CHANNEL, NORMAL_CHANNEL>
                    <<<static_cast<uint>(args.n_tiles) * 4u, 64u, 0, args.stream>>>(
                        args.per_tile_buffers.instance_ranges,
                        use_tile_lpt ? args.per_tile_buffers.tile_order : nullptr,
                        args.sorted_primitive_indices,
                        args.contributor_masks,
                        args.contributor_positions,
                        work_indices,
                        args.per_primitive_buffers.projected_geometry,
                        args.per_primitive_buffers.projected_attrs,
                        DEPTH_CHANNEL ? args.per_primitive_buffers.depth_planes : nullptr,
                        NORMAL_CHANNEL ? args.primitive_normals : nullptr,
                        args.grad_image,
                        args.background_grad,
                        DEPTH_CHANNEL ? args.grad_depth : nullptr,
                        NORMAL_CHANNEL ? args.grad_normal : nullptr,
                        args.per_tile_buffers.n_contributions,
                        args.per_tile_buffers.final_transmittance,
                        args.grad_geom_helper,
                        args.grad_color_helper,
                        EDGE_CHANNEL ? args.grad_edge_helper : nullptr,
                        DEPTH_CHANNEL ? args.grad_depth_plane_helper : nullptr,
                        NORMAL_CHANNEL ? args.grad_normal_helper : nullptr,
                        args.densification_error_map,
                        args.edge_weight_map,
                        args.primitive_touched,
                        args.fastgs_status,
                        static_cast<uint>(args.n_instances),
                        args.n_primitives,
                        static_cast<uint>(args.n_visible),
                        args.width,
                        args.height,
                        args.grid_x,
                        args.value_only_geometry_grad,
                        ZCONC_CHANNEL ? args.depth_coherence.depth_map : nullptr,
                        ZCONC_CHANNEL ? args.alpha : nullptr,
                        ZCONC_CHANNEL ? args.depth_coherence.valid_pixel_mask : nullptr,
                        ZCONC_CHANNEL ? args.grad_depth_helper : nullptr,
                        zconc_weight_inv_hw,
                        fg_spill_weight_inv_hw,
                        ZCONC_CHANNEL ? args.depth_coherence.grad_opacity_spill : nullptr,
                        args.depth_coherence.mrnf_valid_pixel_mask);
                LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.blend_backward_subtile");
            };

        const bool depth_active = args.grad_depth != nullptr && args.grad_depth_plane_helper != nullptr;
        const bool edge_active = args.record_edge_score;
        const bool pure_zconc =
            (args.depth_coherence.weight > 0.0f || args.depth_coherence.foreground_spill_weight > 0.0f) &&
            args.depth_coherence.depth_map != nullptr &&
            args.depth_coherence.lidar_depth_map == nullptr &&
            args.depth_coherence.lidar_los_weight <= 0.0f &&
            args.depth_coherence.lidar_solid_weight <= 0.0f &&
            args.depth_coherence.lidar_band_weight <= 0.0f &&
            args.grad_depth_helper != nullptr &&
            args.alpha != nullptr &&
            args.n_tiles >= kMinTileLptTiles;

        bool zconc_fused = false;
        auto launch_blend = [&]<DensificationType DENS_TYPE, bool NORMAL_CHANNEL, int WARP_CULL_MODE>() {
            const bool blend_peak = args.record_blend_peak;
            const bool color_var = args.color_variance.weight > 0.0f;
            if constexpr (WARP_CULL_MODE == 0) {
                const bool subtile_normals_ready = !NORMAL_CHANNEL || args.primitive_normals != nullptr;
                if (!color_var && args.contributor_masks != nullptr && subtile_normals_ready &&
                    (!depth_active ||
                     (args.per_primitive_buffers.depth_planes != nullptr && args.n_tiles >= kMinTileLptTiles))) {
                    auto dispatch_subtile = [&]<bool DEPTH_CHANNEL, bool ZCONC_CHANNEL>() {
                        if (blend_peak && edge_active)
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, true, true, DEPTH_CHANNEL, ZCONC_CHANNEL, NORMAL_CHANNEL>();
                        else if (blend_peak)
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, true, false, DEPTH_CHANNEL, ZCONC_CHANNEL, NORMAL_CHANNEL>();
                        else if (edge_active)
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, false, true, DEPTH_CHANNEL, ZCONC_CHANNEL, NORMAL_CHANNEL>();
                        else
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, false, false, DEPTH_CHANNEL, ZCONC_CHANNEL, NORMAL_CHANNEL>();
                    };
                    if (depth_active) {
                        dispatch_subtile.template operator()<true, false>();
                    } else if (pure_zconc) {
                        dispatch_subtile.template operator()<false, true>();
                        zconc_fused = true;
                    } else {
                        dispatch_subtile.template operator()<false, false>();
                    }
                    return;
                }
                if constexpr (!NORMAL_CHANNEL) {
                    if (!depth_active && !color_var) {
                        if (blend_peak && edge_active)
                            launch_blend_backward_typed.template operator()<DENS_TYPE, false, false, true, true, 0, false>();
                        else if (blend_peak)
                            launch_blend_backward_typed.template operator()<DENS_TYPE, false, false, true, false, 0, false>();
                        else if (edge_active)
                            launch_blend_backward_typed.template operator()<DENS_TYPE, false, false, false, true, 0, false>();
                        else
                            launch_blend_backward_typed.template operator()<DENS_TYPE, false, false, false, false, 0, false>();
                        return;
                    }
                }
            }
            if (blend_peak && color_var)
                launch_blend_backward_typed.template operator()<DENS_TYPE, true, NORMAL_CHANNEL, true, true, WARP_CULL_MODE, true>();
            else if (blend_peak)
                launch_blend_backward_typed.template operator()<DENS_TYPE, true, NORMAL_CHANNEL, true, true, WARP_CULL_MODE, false>();
            else if (color_var)
                launch_blend_backward_typed.template operator()<DENS_TYPE, true, NORMAL_CHANNEL, false, true, WARP_CULL_MODE, true>();
            else
                launch_blend_backward_typed.template operator()<DENS_TYPE, true, NORMAL_CHANNEL, false, true, WARP_CULL_MODE, false>();
        };
        auto launch_production = [&]<DensificationType DENS_TYPE>() {
            if (args.grad_normal != nullptr && args.grad_normal_helper != nullptr)
                launch_blend.template operator()<DENS_TYPE, true, 0>();
            else
                launch_blend.template operator()<DENS_TYPE, false, 0>();
        };
        if (args.warp_cull_mode == 1) {
            if (args.effective_densification_type == DensificationType::MRNF) {
                launch_blend.template operator()<DensificationType::MRNF, false, 1>();
            } else if (args.effective_densification_type == DensificationType::MCMC) {
                launch_blend.template operator()<DensificationType::MCMC, false, 1>();
            } else {
                launch_blend.template operator()<DensificationType::None, false, 1>();
            }
        } else if (args.warp_cull_mode == 2) {
            launch_blend.template operator()<DensificationType::None, false, 2>();
        } else if (args.effective_densification_type == DensificationType::MRNF) {
            launch_production.template operator()<DensificationType::MRNF>();
        } else if (args.effective_densification_type == DensificationType::MCMC) {
            launch_production.template operator()<DensificationType::MCMC>();
        } else {
            launch_production.template operator()<DensificationType::None>();
        }
        return zconc_fused;
    }

} // namespace fast_lfs::rasterization::detail
