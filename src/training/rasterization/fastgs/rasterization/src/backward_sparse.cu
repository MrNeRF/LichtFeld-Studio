/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define FASTLFS_BACKWARD_SPLIT_TU
#define FASTLFS_DEFINE_SPARSE_GEOM_KERNELS
#include "backward_detail.h"
#include "kernels_backward.cuh"
#include "utils.h"
#include <algorithm>
#include <type_traits>

namespace fast_lfs::rasterization::detail {

    void launch_sparse_backward(const SparseBackwardArgs& args) {
        const uint n_blocks = args.rebound.n_blocks;
        const bool can_update_shN =
            args.fused_adam.shN.enabled && args.sh_layout_slots > 0u && args.fused_adam.shN.joint_bits == 8 &&
            args.fused_adam.shN.joint_packed != nullptr && args.fused_adam.shN.joint_bounds != nullptr;
        if (can_update_shN && args.fused_adam.step_seed > 0u && (args.fused_adam.step_seed & 127u) == 0u) {
            kernels::backward::tighten_shN_joint_bounds_cu<<<n_blocks, 256u, 0, args.stream>>>(
                args.fused_adam.shN, static_cast<uint>(args.n_primitives), args.sh_layout_slots);
            LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.tighten_shN_joint_bounds");
        }

        kernels::backward::prepare_sparse_bounds_cu<<<div_round_up(n_blocks, 256u), 256u, 0, args.stream>>>(
            args.fused_adam, args.rebound, args.sh_layout_slots);
        LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.prepare_sparse_bounds");

        const dim3 rebound_grid(std::min<uint>(n_blocks, 512u), static_cast<uint>(kSparseReboundSlots), 1u);
        kernels::backward::rebound_sparse_blocks_cu<false><<<rebound_grid, 256u, 0, args.stream>>>(
            args.fused_adam, args.rebound, static_cast<uint>(args.n_primitives), args.sh_layout_slots);
        LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.rebound_sparse_pre");

        const uint full_grid = div_round_up(static_cast<uint>(args.n_primitives),
                                            static_cast<uint>(config::block_size_preprocess_backward));
        const uint sparse_grid = (args.active_block_ids != nullptr)
                                     ? static_cast<uint>(std::max(args.n_active_blocks, 0))
                                     : full_grid;

        // Step 1: sparse SH-rest view-dir backward + lazy 8-bit joint Adam (warp-coalesced).
        if (args.active_sh_bases > 1 && sparse_grid > 0u) {
            kernels::backward::SparseShAdamArgs sh_adam{};
            sh_adam.shN = args.fused_adam.shN;
            sh_adam.lazy_last_step = args.fused_adam.lazy_last_step;
            sh_adam.lazy_last_step_n = args.fused_adam.lazy_last_step_n;
            sh_adam.current_step = args.fused_adam.step_seed;
            sh_adam.beta1 = args.fused_adam.beta1;
            sh_adam.beta2 = args.fused_adam.beta2;
            sh_adam.eps = args.fused_adam.eps;
            sh_adam.sh_rest_reg_weight = args.fused_adam.sh_rest_reg_weight;
            sh_adam.sh_rest_band_weighted = args.fused_adam.sh_rest_band_weighted;
            sh_adam.sh_rest_reg_loss_out = args.fused_adam.sh_rest_reg_loss_out;
            sh_adam.has_sh0 = args.fused_adam.sh0.param != nullptr;

            const bool shN_is_q16 =
                sh_adam.shN.sh_value_bits == 16 &&
                sh_adam.shN.sh_value_bounds != nullptr && sh_adam.shN.sh_value_n_cells > 0;
            const bool report_sh_loss = args.fused_adam.sh_rest_reg_loss_out != nullptr;

            auto launch_sparse_sh_impl = [&]<int ACTIVE_SH_BASES, bool UPDATE_SHN, bool VALUE_Q16>() {
                if (report_sh_loss) {
                    kernels::backward::preprocess_backward_sparse_sh_cu<ACTIVE_SH_BASES, UPDATE_SHN, VALUE_Q16, true>
                        <<<sparse_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.sh_coefficients_rest, args.cam_position, args.active_block_flag,
                            args.active_block_ids, args.primitive_work_indices, args.primitive_touched,
                            args.projected, args.grad_color_helper, args.grad_color_mean_helper,
                            static_cast<uint>(args.n_primitives),
                            args.sh_layout_slots, sh_adam, args.rebound,
                            args.shN_value_bounds, args.shN_value_n_cells, args.shN_value_bits);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward_sparse_sh");
                } else {
                    kernels::backward::preprocess_backward_sparse_sh_cu<ACTIVE_SH_BASES, UPDATE_SHN, VALUE_Q16, false>
                        <<<sparse_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.sh_coefficients_rest, args.cam_position, args.active_block_flag,
                            args.active_block_ids, args.primitive_work_indices, args.primitive_touched,
                            args.projected, args.grad_color_helper, args.grad_color_mean_helper,
                            static_cast<uint>(args.n_primitives),
                            args.sh_layout_slots, sh_adam, args.rebound,
                            args.shN_value_bounds, args.shN_value_n_cells, args.shN_value_bits);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward_sparse_sh");
                }
            };
            auto launch_sparse_sh = [&]<int ACTIVE_SH_BASES>() {
                if (!can_update_shN)
                    launch_sparse_sh_impl.template operator()<ACTIVE_SH_BASES, false, false>();
                else if (shN_is_q16)
                    launch_sparse_sh_impl.template operator()<ACTIVE_SH_BASES, true, true>();
                else
                    launch_sparse_sh_impl.template operator()<ACTIVE_SH_BASES, true, false>();
            };
            if (args.active_sh_bases <= 4)
                launch_sparse_sh.template operator()<4>();
            else if (args.active_sh_bases <= 9)
                launch_sparse_sh.template operator()<9>();
            else
                launch_sparse_sh.template operator()<16>();
        }

        const bool report_geom_loss =
            args.fused_adam.dc_reg_loss_out != nullptr ||
            args.fused_adam.scale_reg_loss_out != nullptr ||
            args.fused_adam.erank_reg_loss_out != nullptr;

        // Step 2: visible geometry + sh0 backward & lazy 16-bit joint Adam (warp-coalesced).
        {
            kernels::backward::SparseGeomAdamArgs geom_adam{};
            geom_adam.means = args.fused_adam.means;
            geom_adam.sh0 = args.fused_adam.sh0;
            geom_adam.scaling = args.fused_adam.scaling;
            geom_adam.rotation = args.fused_adam.rotation;
            geom_adam.opacity = args.fused_adam.opacity;
            geom_adam.geom_last_step = args.fused_adam.geom_last_step;
            geom_adam.geom_last_step_n = args.fused_adam.geom_last_step_n;
            geom_adam.current_step = args.fused_adam.step_seed;
            geom_adam.beta1 = args.fused_adam.beta1;
            geom_adam.beta2 = args.fused_adam.beta2;
            geom_adam.eps = args.fused_adam.eps;
            geom_adam.dc_reg_weight = args.fused_adam.dc_reg_weight;
            geom_adam.scale_reg_weight = args.fused_adam.scale_reg_weight;
            geom_adam.scale_reg_log = args.fused_adam.scale_reg_log;
            geom_adam.scale_reg_normalizer = args.fused_adam.scale_reg_normalizer;
            geom_adam.erank_reg_weight = args.fused_adam.erank_reg_weight;
            geom_adam.flatten_reg_weight = args.fused_adam.flatten_reg_weight;
            geom_adam.vis_weight = args.mrnf_vis_weight;
            geom_adam.inv_hw = args.inv_hw;
            geom_adam.vis_opacity_entropy_reg_weight = args.fused_adam.vis_opacity_entropy_reg_weight;
            geom_adam.sky_nullspace_reg_weight = args.fused_adam.sky_nullspace_reg_weight;
            geom_adam.sky_nullspace_exclude_mask = args.fused_adam.sky_nullspace_exclude_mask;
            geom_adam.sky_nullspace_exclude_mask_n = args.fused_adam.sky_nullspace_exclude_mask_n;
            geom_adam.sky_fg_render_mask = args.fused_adam.sky_fg_render_mask;
            geom_adam.sky_fg_bwd_mask = args.fused_adam.sky_fg_bwd_mask;
            geom_adam.sky_mask_w = args.fused_adam.sky_mask_w;
            geom_adam.sky_mask_h = args.fused_adam.sky_mask_h;
            geom_adam.sky_mask_x_offset = args.fused_adam.sky_mask_x_offset;
            geom_adam.sky_mask_y_offset = args.fused_adam.sky_mask_y_offset;
            geom_adam.splat_zone_flags = args.fused_adam.splat_zone_flags;
            geom_adam.splat_zone_flags_n = args.fused_adam.splat_zone_flags_n;
            geom_adam.sky_sh_coeffs = args.fused_adam.sky_sh_coeffs;
            geom_adam.sky_sh_degree = args.fused_adam.sky_sh_degree;
            geom_adam.sky_up_x = args.fused_adam.sky_up_x;
            geom_adam.sky_up_y = args.fused_adam.sky_up_y;
            geom_adam.sky_up_z = args.fused_adam.sky_up_z;
            geom_adam.sky_cap_center_x = args.fused_adam.sky_cap_center_x;
            geom_adam.sky_cap_center_y = args.fused_adam.sky_cap_center_y;
            geom_adam.sky_cap_center_z = args.fused_adam.sky_cap_center_z;
            geom_adam.sky_cap_radius = args.fused_adam.sky_cap_radius;
            geom_adam.sky_render_alpha = args.fused_adam.sky_render_alpha;
            geom_adam.sky_render_alpha_w = args.fused_adam.sky_render_alpha_w;
            geom_adam.sky_render_alpha_h = args.fused_adam.sky_render_alpha_h;
            geom_adam.rendered_count = args.fused_adam.rendered_count;
            geom_adam.dc_reg_loss_out = args.fused_adam.dc_reg_loss_out;
            geom_adam.scale_reg_loss_out = args.fused_adam.scale_reg_loss_out;
            geom_adam.erank_reg_loss_out = args.fused_adam.erank_reg_loss_out;
            geom_adam.per_splat_mean_step = args.fused_adam.per_splat_mean_step;
            geom_adam.mean_step_median_extent = args.fused_adam.mean_step_median_extent;
            geom_adam.mean_step_far_mask = args.fused_adam.mean_step_far_mask;
            geom_adam.mean_step_far_mask_n = args.fused_adam.mean_step_far_mask_n;
            geom_adam.ray_depth_state = args.fused_adam.ray_depth_state;
            geom_adam.ray_depth_n = args.fused_adam.ray_depth_n;
            geom_adam.ray_depth_lr = args.fused_adam.ray_depth_lr;
            geom_adam.ray_depth_mean_lr = args.fused_adam.ray_depth_mean_lr;
            geom_adam.ray_depth_far_limit = args.fused_adam.ray_depth_far_limit;
            geom_adam.mrnf_fold = args.fused_adam.mrnf_fold;
            geom_adam.mrnf_noise = args.fused_adam.mrnf_noise;

            auto launch_sparse_geom = [&]<bool MIP_FILTER, bool HAS_COLOR_MEAN_GRAD, typename... NativeLensArg>(
                                          const NativeLensArg&... native_lens) {
                if (report_geom_loss) {
                    kernels::backward::preprocess_backward_sparse_geom_cu<MIP_FILTER, HAS_COLOR_MEAN_GRAD, true, NativeLensArg...>
                        <<<sparse_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.scales_raw, args.rotations_raw, args.w2c, args.cam_position,
                            args.raw_opacities, args.active_block_flag, args.active_block_ids,
                            args.primitive_work_indices, args.primitive_touched, args.projected,
                            args.grad_mean2d_helper, args.grad_conic_helper, args.grad_depth_helper,
                            args.grad_depth_plane_helper,
                            (args.grad_normal != nullptr) ? args.grad_normal_helper : nullptr,
                            args.grad_opacity_helper, args.grad_color_helper, args.grad_color_mean_helper,
                            (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_weight : nullptr,
                            (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_error : nullptr,
                            static_cast<uint>(args.n_primitives),
                            args.w_f, args.h_f, args.fx, args.fy, args.clip_left, args.clip_right,
                            args.clip_top, args.clip_bottom, args.dilation_scale, args.surface_depth, geom_adam, args.rebound,
                            native_lens...);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward_sparse_geom");
                } else {
                    kernels::backward::preprocess_backward_sparse_geom_cu<MIP_FILTER, HAS_COLOR_MEAN_GRAD, false, NativeLensArg...>
                        <<<sparse_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.scales_raw, args.rotations_raw, args.w2c, args.cam_position,
                            args.raw_opacities, args.active_block_flag, args.active_block_ids,
                            args.primitive_work_indices, args.primitive_touched, args.projected,
                            args.grad_mean2d_helper, args.grad_conic_helper, args.grad_depth_helper,
                            args.grad_depth_plane_helper,
                            (args.grad_normal != nullptr) ? args.grad_normal_helper : nullptr,
                            args.grad_opacity_helper, args.grad_color_helper, args.grad_color_mean_helper,
                            (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_weight : nullptr,
                            (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_error : nullptr,
                            static_cast<uint>(args.n_primitives),
                            args.w_f, args.h_f, args.fx, args.fy, args.clip_left, args.clip_right,
                            args.clip_top, args.clip_bottom, args.dilation_scale, args.surface_depth, geom_adam, args.rebound,
                            native_lens...);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward_sparse_geom");
                }
            };
            auto launch_sparse_geom_for_filter = [&](const auto&... native_lens) {
                if (args.mip_filter) {
                    if (args.active_sh_bases > 1)
                        launch_sparse_geom.template operator()<true, true>(native_lens...);
                    else
                        launch_sparse_geom.template operator()<true, false>(native_lens...);
                } else {
                    if (args.active_sh_bases > 1)
                        launch_sparse_geom.template operator()<false, true>(native_lens...);
                    else
                        launch_sparse_geom.template operator()<false, false>(native_lens...);
                }
            };
            if (sparse_grid == 0u) {
            } else if (args.lens.kind != ProjectionKind::Pinhole) {
                const bool need_surface = args.surface_depth && args.grad_depth_plane_helper != nullptr;
                dispatch_native_lens(args.lens, need_surface, [&]<class Lens>(const Lens& lens) {
                    const bool value_only = args.fused_adam.value_only_geometry_grad;
                    // The radial lens types already encode whether the surface plane is needed.
                    if constexpr (std::is_same_v<Lens, NativeLens>) {
                        if (need_surface)
                            launch_sparse_geom_for_filter(native::SparseLens<Lens, true>{lens, value_only});
                        else
                            launch_sparse_geom_for_filter(native::SparseLens<Lens, false>{lens, value_only});
                    } else {
                        launch_sparse_geom_for_filter(native::SparseLens<Lens, true>{lens, value_only});
                    }
                });
            } else {
                launch_sparse_geom_for_filter();
            }
        }

        // Step 3: exact invisible geometry + sh0 momentum decay.
        {
            kernels::backward::SparseInvisGeomArgs invis_adam{};
            invis_adam.means = args.fused_adam.means;
            invis_adam.means.hold_invisible = args.fused_adam.mrnf_fold.hold_invisible_means;
            invis_adam.sh0 = args.fused_adam.sh0;
            invis_adam.scaling = args.fused_adam.scaling;
            invis_adam.rotation = args.fused_adam.rotation;
            invis_adam.opacity = args.fused_adam.opacity;
            invis_adam.step_seed = args.fused_adam.step_seed;
            invis_adam.geom_last_step = args.fused_adam.geom_last_step;
            invis_adam.geom_last_step_n = args.fused_adam.geom_last_step_n;
            invis_adam.beta1 = args.fused_adam.beta1;
            invis_adam.beta2 = args.fused_adam.beta2;
            invis_adam.eps = args.fused_adam.eps;
            invis_adam.dc_reg_weight = args.fused_adam.dc_reg_weight;
            invis_adam.scale_reg_weight = args.fused_adam.scale_reg_weight;
            invis_adam.scale_reg_log = args.fused_adam.scale_reg_log;
            invis_adam.scale_reg_normalizer = args.fused_adam.scale_reg_normalizer;
            invis_adam.erank_reg_weight = args.fused_adam.erank_reg_weight;
            invis_adam.dc_reg_loss_out = args.fused_adam.dc_reg_loss_out;
            invis_adam.scale_reg_loss_out = args.fused_adam.scale_reg_loss_out;
            invis_adam.erank_reg_loss_out = args.fused_adam.erank_reg_loss_out;
            invis_adam.per_splat_mean_step = args.fused_adam.per_splat_mean_step;
            invis_adam.mean_step_median_extent = args.fused_adam.mean_step_median_extent;
            invis_adam.mean_step_far_mask = args.fused_adam.mean_step_far_mask;
            invis_adam.mean_step_far_mask_n = args.fused_adam.mean_step_far_mask_n;
            invis_adam.splat_zone_flags = args.fused_adam.splat_zone_flags;
            invis_adam.splat_zone_flags_n = args.fused_adam.splat_zone_flags_n;
            invis_adam.mrnf_noise = args.fused_adam.mrnf_noise;

            auto launch_invis = [&]<int ACTIVE_SH_BASES>() {
                if (report_geom_loss) {
                    kernels::backward::adam_decay_invisible_geom_cu<ACTIVE_SH_BASES, true>
                        <<<full_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.sh_coefficients_rest, args.cam_position, args.active_block_flag,
                            args.primitive_work_indices, args.primitive_touched, args.projected,
                            static_cast<uint>(args.n_primitives), args.sh_layout_slots,
                            invis_adam, args.rebound,
                            args.shN_value_bounds, args.shN_value_n_cells, args.shN_value_bits);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.adam_decay_invisible_geom");
                } else {
                    kernels::backward::adam_decay_invisible_geom_cu<ACTIVE_SH_BASES, false>
                        <<<full_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.sh_coefficients_rest, args.cam_position, args.active_block_flag,
                            args.primitive_work_indices, args.primitive_touched, args.projected,
                            static_cast<uint>(args.n_primitives), args.sh_layout_slots,
                            invis_adam, args.rebound,
                            args.shN_value_bounds, args.shN_value_n_cells, args.shN_value_bits);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.adam_decay_invisible_geom");
                }
            };
            if (args.active_sh_bases <= 1)
                launch_invis.template operator()<1>();
            else if (args.active_sh_bases <= 4)
                launch_invis.template operator()<4>();
            else if (args.active_sh_bases <= 9)
                launch_invis.template operator()<9>();
            else
                launch_invis.template operator()<16>();
        }

        kernels::backward::rebound_sparse_blocks_cu<true><<<rebound_grid, 256u, 0, args.stream>>>(
            args.fused_adam, args.rebound, static_cast<uint>(args.n_primitives), args.sh_layout_slots);
        LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.rebound_sparse_post");
    }

    void launch_flush_lazy_adam_kernels(const FusedAdamSettings& fused_adam,
                                        const int n_primitives,
                                        const int active_sh_bases,
                                        const uint sh_layout_slots,
                                        cudaStream_t stream) {
        const uint full_grid = div_round_up(static_cast<uint>(n_primitives),
                                            static_cast<uint>(config::block_size_preprocess_backward));
        if (fused_adam.geom_last_step != nullptr && fused_adam.geom_last_step_n >= n_primitives &&
            fused_adam.rotation.enabled && fused_adam.rotation.joint_bits == 16 &&
            fused_adam.sh0.enabled && fused_adam.sh0.joint_bits == 16) {
            kernels::backward::SparseInvisGeomArgs geom{};
            geom.sh0 = fused_adam.sh0;
            geom.rotation = fused_adam.rotation;
            geom.geom_last_step = fused_adam.geom_last_step;
            geom.geom_last_step_n = fused_adam.geom_last_step_n;
            geom.step_seed = fused_adam.step_seed;
            geom.beta1 = fused_adam.beta1;
            geom.beta2 = fused_adam.beta2;
            geom.eps = fused_adam.eps;
            geom.dc_reg_weight = fused_adam.dc_reg_weight;
            kernels::backward::flush_lazy_geom_cu<<<full_grid, config::block_size_preprocess_backward, 0, stream>>>(
                static_cast<uint>(n_primitives), geom);
            LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.backward.flush_lazy_geom");
        }
        if (fused_adam.lazy_last_step == nullptr || fused_adam.lazy_last_step_n <= 0) {
            return;
        }
        const bool flush_shN =
            active_sh_bases > 1 && fused_adam.shN.enabled && sh_layout_slots > 0u &&
            fused_adam.shN.joint_bits == 8 &&
            fused_adam.shN.joint_packed != nullptr && fused_adam.shN.joint_bounds != nullptr;

        if (flush_shN) {
            kernels::backward::SparseShAdamArgs sh_adam{};
            sh_adam.shN = fused_adam.shN;
            sh_adam.lazy_last_step = fused_adam.lazy_last_step;
            sh_adam.lazy_last_step_n = fused_adam.lazy_last_step_n;
            sh_adam.current_step = fused_adam.step_seed;
            sh_adam.beta1 = fused_adam.beta1;
            sh_adam.beta2 = fused_adam.beta2;
            sh_adam.eps = fused_adam.eps;
            sh_adam.sh_rest_reg_weight = fused_adam.sh_rest_reg_weight;
            sh_adam.sh_rest_band_weighted = fused_adam.sh_rest_band_weighted;

            const bool shN_is_q16 =
                sh_adam.shN.sh_value_bits == 16 &&
                sh_adam.shN.sh_value_bounds != nullptr && sh_adam.shN.sh_value_n_cells > 0;
            auto launch_flush_sh = [&]<int ACTIVE_SH_BASES>() {
                if (shN_is_q16) {
                    kernels::backward::flush_lazy_shN_cu<ACTIVE_SH_BASES, true>
                        <<<full_grid, config::block_size_preprocess_backward, 0, stream>>>(
                            static_cast<uint>(n_primitives), sh_layout_slots, sh_adam);
                    LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.backward.flush_lazy_shN");
                } else {
                    kernels::backward::flush_lazy_shN_cu<ACTIVE_SH_BASES, false>
                        <<<full_grid, config::block_size_preprocess_backward, 0, stream>>>(
                            static_cast<uint>(n_primitives), sh_layout_slots, sh_adam);
                    LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.backward.flush_lazy_shN");
                }
            };
            if (active_sh_bases <= 4)
                launch_flush_sh.template operator()<4>();
            else if (active_sh_bases <= 9)
                launch_flush_sh.template operator()<9>();
            else
                launch_flush_sh.template operator()<16>();
        }
    }

} // namespace fast_lfs::rasterization::detail
