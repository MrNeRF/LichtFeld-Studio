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

    void launch_blend_backward(const BlendBackwardArgs& args) {
        auto launch_blend_backward_typed =
            [&]<DensificationType DENS_TYPE, bool DEPTH_CHANNEL, bool NORMAL_CHANNEL, bool BLEND_PEAK, bool EDGE_CHANNEL, int WARP_CULL_MODE, bool COLOR_VARIANCE>() {
                kernels::backward::blend_backward_cu<DENS_TYPE, DEPTH_CHANNEL, NORMAL_CHANNEL, BLEND_PEAK, EDGE_CHANNEL, WARP_CULL_MODE, COLOR_VARIANCE>
                    <<<args.n_tiles, config::block_size_blend_backward, 0, args.stream>>>(
                        args.per_tile_buffers.instance_ranges,
                        args.n_tiles > 1 ? args.per_tile_buffers.tile_order : nullptr,
                        args.sorted_primitive_indices,
                        args.contributor_masks,
                        args.contributor_positions,
                        args.primitive_work_indices,
                        args.per_primitive_buffers.projected,
                        args.per_primitive_buffers.depth_planes,
                        args.primitive_normals,
                        args.grad_image,
                        args.background_grad,
                        args.grad_depth,
                        args.grad_normal,
                        args.image,
                        args.per_tile_buffers.n_contributions,
                        args.per_tile_buffers.final_transmittance,
                        args.grad_mean2d_helper,
                        args.grad_conic_helper,
                        args.grad_depth_plane_helper,
                        args.grad_normal_helper,
                        args.grad_opacity_helper,
                        args.grad_color_helper,
                        args.densification_weight,
                        args.densification_error,
                        args.densification_error_map,
                        args.edge_weight_map,
                        args.edge_score_out,
                        args.blend_peak,
                        args.primitive_touched,
                        args.fastgs_status,
                        static_cast<uint>(args.n_instances),
                        args.n_primitives,
                        static_cast<uint>(args.n_visible),
                        args.width,
                        args.height,
                        args.grid_x,
                        args.color_variance,
                        args.value_only_geometry_grad);
                LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.blend_backward");
            };

        auto launch_blend_backward_subtile =
            [&]<DensificationType DENS_TYPE, bool BLEND_PEAK, bool EDGE_CHANNEL>() {
                const bool use_tile_lpt = (args.n_tiles > 1);
                // Uncompacted forward lists keep the forward's LPT tile order valid.
                const bool reuse_forward_order = args.contributor_positions == nullptr && args.n_instances > 0;
                if (use_tile_lpt && !reuse_forward_order) {
                    const uint n_tiles_u32 = static_cast<uint>(args.n_tiles);
                    kernels::backward::prepare_tile_lpt_keys_bwd_cu<<<div_round_up(n_tiles_u32, 256u), 256u, 0, args.stream>>>(
                        args.per_tile_buffers.instance_ranges,
                        args.per_tile_buffers.tile_counts_in,
                        args.per_tile_buffers.tile_ids_in,
                        n_tiles_u32);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.prepare_tile_lpt_keys");
                    const int count_bits = std::max(1, extract_end_bit(static_cast<uint>(args.n_instances)));
                    sort_tile_lpt_pairs_descending(
                        args.per_tile_buffers.tile_sort_cub,
                        args.per_tile_buffers.tile_sort_cub_bytes,
                        args.per_tile_buffers.tile_counts_in,
                        args.per_tile_buffers.tile_counts_out,
                        args.per_tile_buffers.tile_ids_in,
                        args.per_tile_buffers.tile_order,
                        args.n_tiles,
                        count_bits,
                        args.stream,
                        "FastGS backward tile LPT sort");
                }
                static std::once_flag carveout_once;
                std::call_once(carveout_once, [] {
                    // 50% carveout gives 64 KB SMEM (fits 21 x 3 KB blocks = 42 warps/SM)
                    // while retaining 64 KB L1 cache for projected-splat reuse.
                    LFS_FASTGS_CUDA_CALL(
                        cudaFuncSetAttribute(
                            kernels::backward::blend_backward_subtile_cu<DENS_TYPE, BLEND_PEAK, EDGE_CHANNEL>,
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            50),
                        "cudaFuncSetAttribute(blend_backward_subtile_cu)");
                });
                kernels::backward::blend_backward_subtile_cu<DENS_TYPE, BLEND_PEAK, EDGE_CHANNEL>
                    <<<static_cast<uint>(args.n_tiles) * 4u, 64u, 0, args.stream>>>(
                        args.per_tile_buffers.instance_ranges,
                        use_tile_lpt ? args.per_tile_buffers.tile_order : nullptr,
                        args.sorted_primitive_indices,
                        args.contributor_masks,
                        args.contributor_positions,
                        args.primitive_work_indices,
                        args.per_primitive_buffers.projected,
                        args.grad_image,
                        args.background_grad,
                        args.per_tile_buffers.n_contributions,
                        args.per_tile_buffers.final_transmittance,
                        args.grad_mean2d_helper,
                        args.grad_conic_helper,
                        args.grad_opacity_helper,
                        args.grad_color_helper,
                        args.densification_weight,
                        args.densification_error,
                        args.densification_error_map,
                        args.edge_weight_map,
                        args.edge_score_out,
                        args.blend_peak,
                        args.primitive_touched,
                        args.fastgs_status,
                        static_cast<uint>(args.n_instances),
                        args.n_primitives,
                        static_cast<uint>(args.n_visible),
                        args.width,
                        args.height,
                        args.grid_x);
                LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.blend_backward_subtile");
            };

        const bool depth_active = args.grad_depth != nullptr && args.grad_depth_plane_helper != nullptr;
        const bool edge_active = args.edge_weight_map != nullptr && args.edge_score_out != nullptr;
        auto launch_blend = [&]<DensificationType DENS_TYPE, bool NORMAL_CHANNEL, int WARP_CULL_MODE>() {
            const bool blend_peak = args.blend_peak != nullptr;
            const bool color_var = args.color_variance.weight > 0.0f;
            if constexpr (!NORMAL_CHANNEL && WARP_CULL_MODE == 0) {
                if (!depth_active && !color_var) {
                    if (args.contributor_masks != nullptr) {
                        if (blend_peak && edge_active)
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, true, true>();
                        else if (blend_peak)
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, true, false>();
                        else if (edge_active)
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, false, true>();
                        else
                            launch_blend_backward_subtile.template operator()<DENS_TYPE, false, false>();
                        return;
                    }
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
            if (args.densification_weight != nullptr && args.densification_error != nullptr &&
                (args.densification_type == DensificationType::MRNF || args.densification_error_map != nullptr)) {
                launch_blend.template operator()<DensificationType::MRNF, false, 1>();
            } else if (args.densification_error != nullptr && args.densification_error_map != nullptr) {
                launch_blend.template operator()<DensificationType::MCMC, false, 1>();
            } else {
                launch_blend.template operator()<DensificationType::None, false, 1>();
            }
        } else if (args.warp_cull_mode == 2) {
            launch_blend.template operator()<DensificationType::None, false, 2>();
        } else if (args.densification_weight != nullptr && args.densification_error != nullptr &&
                   (args.densification_type == DensificationType::MRNF || args.densification_error_map != nullptr)) {
            launch_production.template operator()<DensificationType::MRNF>();
        } else if (args.densification_error != nullptr && args.densification_error_map != nullptr) {
            launch_production.template operator()<DensificationType::MCMC>();
        } else {
            launch_production.template operator()<DensificationType::None>();
        }
    }

} // namespace fast_lfs::rasterization::detail
