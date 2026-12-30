/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define FASTLFS_BACKWARD_SPLIT_TU
#define FASTLFS_DEFINE_SPARSE_GEOM_KERNELS
#include "adam_api.h"
#include "backward_detail.h"
#include "kernels_backward.cuh"
#include "utils.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <type_traits>

namespace fast_lfs::rasterization::detail {

    namespace {
        struct LazyGeomModeEntry {
            const uint16_t* ptr = nullptr;
            bool lazy_means = false;
        };

        std::mutex g_sparse_state_mutex;
        std::array<LazyGeomModeEntry, 8> g_lazy_geom_modes{};
        size_t g_lazy_geom_next = 0;

        [[nodiscard]] bool lookup_and_set_lazy_geom_mode(const uint16_t* ptr, const bool new_mode) {
            if (!ptr)
                return false;
            const std::lock_guard<std::mutex> lock(g_sparse_state_mutex);
            for (auto& entry : g_lazy_geom_modes) {
                if (entry.ptr == ptr) {
                    const bool prev = entry.lazy_means;
                    entry.lazy_means = new_mode;
                    return prev;
                }
            }
            g_lazy_geom_modes[g_lazy_geom_next] = LazyGeomModeEntry{ptr, new_mode};
            g_lazy_geom_next = (g_lazy_geom_next + 1u) % g_lazy_geom_modes.size();
            return false;
        }

        [[nodiscard]] bool query_lazy_geom_mode(const uint16_t* ptr) {
            if (!ptr)
                return false;
            const std::lock_guard<std::mutex> lock(g_sparse_state_mutex);
            for (const auto& entry : g_lazy_geom_modes) {
                if (entry.ptr == ptr)
                    return entry.lazy_means;
            }
            return false;
        }
    } // namespace

    void launch_sparse_backward(const SparseBackwardArgs& args) {
        const uint n_blocks = args.rebound.n_blocks;
        const bool can_update_shN =
            args.fused_adam.shN.enabled && args.sh_layout_slots > 0u && args.fused_adam.shN.joint_bits == 8 &&
            args.fused_adam.shN.joint_packed != nullptr && args.fused_adam.shN.joint_bounds != nullptr;
        if (can_update_shN && args.fused_adam.step_seed > 0u && (args.fused_adam.step_seed & 127u) == 0u) {
            const FusedAdamParam& shN = args.fused_adam.shN;
            fast_lfs::optimizer::tighten_shN_joint_bounds(
                shN.joint_packed, shN.joint_bounds,
                shN.n_primitives > 0 ? shN.n_primitives : static_cast<int>(args.n_primitives),
                static_cast<int>(args.sh_layout_slots), args.stream);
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

        const bool has_geom_last_step =
            args.fused_adam.geom_last_step != nullptr &&
            args.fused_adam.geom_last_step_n >= args.n_primitives &&
            args.fused_adam.step_seed > 1u;
        const bool lazy_means =
            has_geom_last_step && args.fused_adam.mrnf_fold.hold_invisible_means;
        const bool was_lazy_means =
            lookup_and_set_lazy_geom_mode(args.fused_adam.geom_last_step, lazy_means);
        if (was_lazy_means && !lazy_means &&
            args.fused_adam.geom_last_step != nullptr && args.fused_adam.step_seed > 1u) {
            kernels::backward::SparseInvisGeomArgs flush_geom{};
            flush_geom.means = args.fused_adam.means;
            flush_geom.means.hold_invisible = true;
            flush_geom.sh0 = args.fused_adam.sh0;
            flush_geom.rotation = args.fused_adam.rotation;
            flush_geom.geom_last_step = args.fused_adam.geom_last_step;
            flush_geom.geom_last_step_n = args.fused_adam.geom_last_step_n;
            flush_geom.step_seed = args.fused_adam.step_seed;
            flush_geom.beta1 = args.fused_adam.beta1;
            flush_geom.beta2 = args.fused_adam.beta2;
            flush_geom.eps = args.fused_adam.eps;
            flush_geom.dc_reg_weight = args.fused_adam.dc_reg_weight;
            flush_geom.lazy_means = true;
            kernels::backward::flush_lazy_geom_cu<<<full_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                static_cast<uint>(args.n_primitives), flush_geom, /*before_step=*/true);
            LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.flush_lazy_geom_transition");
        }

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

            auto launch_sparse_sh_kernel = [&]<int ACTIVE_SH_BASES, bool UPDATE_SHN, bool VALUE_Q16>(auto camera, float3* sh_grad_cam_pos) {
                if (report_sh_loss) {
                    kernels::backward::preprocess_backward_sparse_sh_cu<ACTIVE_SH_BASES, UPDATE_SHN, VALUE_Q16, true>
                        <<<sparse_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.sh_coefficients_rest, camera, args.active_block_flag,
                            args.active_block_ids, args.primitive_work_indices, args.primitive_touched,
                            args.projected_attrs, args.grad_color_helper, args.grad_color_mean_helper, sh_grad_cam_pos,
                            static_cast<uint>(args.n_primitives),
                            args.sh_layout_slots, sh_adam, args.rebound,
                            args.shN_value_bounds, args.shN_value_n_cells, args.shN_value_bits);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward_sparse_sh");
                } else {
                    kernels::backward::preprocess_backward_sparse_sh_cu<ACTIVE_SH_BASES, UPDATE_SHN, VALUE_Q16, false>
                        <<<sparse_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.sh_coefficients_rest, camera, args.active_block_flag,
                            args.active_block_ids, args.primitive_work_indices, args.primitive_touched,
                            args.projected_attrs, args.grad_color_helper, args.grad_color_mean_helper, sh_grad_cam_pos,
                            static_cast<uint>(args.n_primitives),
                            args.sh_layout_slots, sh_adam, args.rebound,
                            args.shN_value_bounds, args.shN_value_n_cells, args.shN_value_bits);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward_sparse_sh");
                }
            };
            auto launch_sparse_sh_impl = [&]<int BASES, bool UPDATE, bool Q16>() {
                // Rolling shutter pulls SH camera-center gradients through endpoint Jacobians inside sparse geom.
                if (args.rolling.samples)
                    launch_sparse_sh_kernel.template operator()<BASES, UPDATE, Q16>(
                        static_cast<const float4*>(args.rolling.samples), nullptr);
                else
                    launch_sparse_sh_kernel.template operator()<BASES, UPDATE, Q16>(
                        args.cam_position, args.grad_cam_position);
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

        const kernels::backward::SparseElongationArgs sparse_elongation =
            kernels::backward::make_sparse_elongation_args(args.fused_adam.elongation);

        // Step 2: visible geometry + sh0 backward & lazy 16-bit joint Adam (warp-coalesced).
        {
            kernels::backward::SparseGeomAdamArgs geom_adam{};
            geom_adam.means = args.fused_adam.means;
            geom_adam.means.hold_invisible = args.fused_adam.mrnf_fold.hold_invisible_means;
            geom_adam.sh0 = args.fused_adam.sh0;
            geom_adam.scaling = args.fused_adam.scaling;
            geom_adam.scaling.hold_invisible = args.fused_adam.mrnf_fold.hold_invisible_means;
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
            geom_adam.vis_weight = (args.densification_type == DensificationType::MRNF) ? args.densification_weight : nullptr;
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
            geom_adam.window_contrib_views = args.fused_adam.window_contrib_views;
            geom_adam.window_expected_alpha = args.fused_adam.window_expected_alpha;
            geom_adam.polish_window_vis = args.fused_adam.polish_window_vis;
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
            geom_adam.ray_depth_symmetric = args.fused_adam.ray_depth_symmetric;
            geom_adam.camera_clearance = args.fused_adam.camera_clearance;
            geom_adam.support_envelope = args.fused_adam.support_envelope;
            geom_adam.signed_evidence = args.fused_adam.signed_evidence;
            geom_adam.signed_evidence_n = args.fused_adam.signed_evidence_n;
            geom_adam.signed_evidence_inv_cell = args.fused_adam.signed_evidence_inv_cell;
            geom_adam.signed_evidence_observer_bucket = args.fused_adam.signed_evidence_observer_bucket;
            geom_adam.grad_opacity_spill = args.fused_adam.grad_opacity_spill;
            geom_adam.edge_score_out = args.edge_score_out;
            geom_adam.blend_peak_out = args.blend_peak_out;
            geom_adam.blend_dens_weight_out =
                (args.effective_blend_dens_type == DensificationType::MRNF) ? args.densification_weight : nullptr;
            geom_adam.blend_dens_error_out =
                (args.effective_blend_dens_type != DensificationType::None) ? args.densification_error : nullptr;
            geom_adam.use_gs_vis_weight = (args.effective_blend_dens_type == DensificationType::MRNF);
            geom_adam.lazy_means = lazy_means;
            geom_adam.mrnf_fold = args.fused_adam.mrnf_fold;
            geom_adam.mrnf_noise = args.fused_adam.mrnf_noise;
            geom_adam.elongation = sparse_elongation;

            auto launch_sparse_geom = [&]<bool MIP_FILTER, bool HAS_COLOR_MEAN_GRAD, bool HAS_DEPTH_PLANE, typename... NativeLensArg>(
                                          const NativeLensArg&... native_lens) {
                auto launch = [&]<bool REPORT_LOSS, bool CAMERA_GRAD>() {
                    kernels::backward::preprocess_backward_sparse_geom_cu<MIP_FILTER, HAS_COLOR_MEAN_GRAD, REPORT_LOSS,
                                                                          HAS_DEPTH_PLANE, CAMERA_GRAD, NativeLensArg...>
                        <<<sparse_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                            args.means, args.scales_raw, args.rotations_raw, args.w2c, args.cam_position,
                            args.raw_opacities, args.active_block_flag, args.active_block_ids,
                            args.primitive_work_indices, args.primitive_touched,
                            args.projected_geometry, args.projected_attrs,
                            args.grad_geom_helper, args.grad_color_helper,
                            args.grad_depth_helper, args.grad_edge_helper,
                            args.grad_depth_plane_helper,
                            (args.grad_normal != nullptr) ? args.grad_normal_helper : nullptr,
                            args.grad_color_mean_helper, args.grad_w2c, args.grad_cam_position,
                            args.fused_adam.value_only_geometry_grad,
                            (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_weight : nullptr,
                            (args.densification_error_map == nullptr && args.densification_type == DensificationType::None) ? args.densification_error : nullptr,
                            static_cast<uint>(args.n_primitives),
                            args.w_f, args.h_f, args.fx, args.fy, args.clip_left, args.clip_right,
                            args.clip_top, args.clip_bottom, args.dilation_scale, args.surface_depth, geom_adam, args.rebound,
                            native_lens...);
                    LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.preprocess_backward_sparse_geom");
                };
                if (args.grad_w2c) {
                    if (report_geom_loss)
                        launch.template operator()<true, true>();
                    else
                        launch.template operator()<false, true>();
                } else if (report_geom_loss) {
                    launch.template operator()<true, false>();
                } else {
                    launch.template operator()<false, false>();
                }
            };
            auto launch_sparse_geom_for_filter = [&]<bool HAS_DEPTH_PLANE>(const auto&... native_lens) {
                if (args.mip_filter) {
                    if (args.active_sh_bases > 1)
                        launch_sparse_geom.template operator()<true, true, HAS_DEPTH_PLANE>(native_lens...);
                    else
                        launch_sparse_geom.template operator()<true, false, HAS_DEPTH_PLANE>(native_lens...);
                } else {
                    if (args.active_sh_bases > 1)
                        launch_sparse_geom.template operator()<false, true, HAS_DEPTH_PLANE>(native_lens...);
                    else
                        launch_sparse_geom.template operator()<false, false, HAS_DEPTH_PLANE>(native_lens...);
                }
            };
            if (sparse_grid == 0u) {
            } else if (args.rolling.samples) {
                const auto lens = rolling_lens(args.lens, args.rolling);
                launch_sparse_geom_for_filter.template operator()<false>(
                    native::SparseLens<RollingLens>{lens, args.fused_adam.value_only_geometry_grad});
            } else if (args.lens.kind != ProjectionKind::Pinhole) {
                const bool need_surface = args.surface_depth && args.grad_depth_plane_helper != nullptr;
                dispatch_native_lens(args.lens, need_surface, [&]<class Lens>(const Lens& lens) {
                    const bool value_only = args.fused_adam.value_only_geometry_grad;
                    // The radial lens types already encode whether the surface plane is needed.
                    if constexpr (std::is_same_v<Lens, NativeLens>) {
                        if (need_surface)
                            launch_sparse_geom_for_filter.template operator()<false>(native::SparseLens<Lens, true>{lens, value_only});
                        else
                            launch_sparse_geom_for_filter.template operator()<false>(native::SparseLens<Lens, false>{lens, value_only});
                    } else {
                        launch_sparse_geom_for_filter.template operator()<false>(native::SparseLens<Lens, true>{lens, value_only});
                    }
                });
            } else if (args.grad_depth_plane_helper != nullptr) {
                launch_sparse_geom_for_filter.template operator()<true>();
            } else {
                launch_sparse_geom_for_filter.template operator()<false>();
            }
        }

        // Step 3: invisible geometry + sh0 momentum decay. Scaling and opacity always decay
        // eagerly; under lazy_means (hold_invisible_means), means join rotation and sh0 in
        // closed-form lazy coasting under geom_last_step.
        {
            kernels::backward::SparseInvisGeomArgs invis_adam{};
            invis_adam.means = args.fused_adam.means;
            invis_adam.means.hold_invisible = args.fused_adam.mrnf_fold.hold_invisible_means;
            invis_adam.sh0 = args.fused_adam.sh0;
            invis_adam.scaling = args.fused_adam.scaling;
            invis_adam.scaling.hold_invisible = args.fused_adam.mrnf_fold.hold_invisible_means;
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
            invis_adam.support_envelope = args.fused_adam.support_envelope;
            invis_adam.lazy_means = lazy_means;
            invis_adam.mrnf_noise = args.fused_adam.mrnf_noise;
            invis_adam.elongation = sparse_elongation;

            auto launch_invis_typed = [&]<int ACTIVE_SH_BASES, bool REPORT_LOSS, bool LAZY_MEANS>() {
                kernels::backward::adam_decay_invisible_geom_cu<ACTIVE_SH_BASES, REPORT_LOSS, LAZY_MEANS>
                    <<<full_grid, config::block_size_preprocess_backward, 0, args.stream>>>(
                        args.means, args.sh_coefficients_rest, args.cam_position, args.active_block_flag,
                        args.primitive_work_indices, args.primitive_touched, args.projected_attrs,
                        static_cast<uint>(args.n_primitives), args.sh_layout_slots,
                        invis_adam, args.rebound,
                        args.shN_value_bounds, args.shN_value_n_cells, args.shN_value_bits);
                LFS_CUDA_LAUNCH_CHECK(args.stream, "fastgs.backward.adam_decay_invisible_geom");
            };
            auto launch_invis = [&]<int ACTIVE_SH_BASES>() {
                if (lazy_means) {
                    if (report_geom_loss)
                        launch_invis_typed.template operator()<ACTIVE_SH_BASES, true, true>();
                    else
                        launch_invis_typed.template operator()<ACTIVE_SH_BASES, false, true>();
                } else {
                    if (report_geom_loss)
                        launch_invis_typed.template operator()<ACTIVE_SH_BASES, true, false>();
                    else
                        launch_invis_typed.template operator()<ACTIVE_SH_BASES, false, false>();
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
                                        cudaStream_t stream, const bool before_step) {
        const uint full_grid = div_round_up(static_cast<uint>(n_primitives),
                                            static_cast<uint>(config::block_size_preprocess_backward));
        if (fused_adam.geom_last_step != nullptr && fused_adam.geom_last_step_n >= n_primitives &&
            fused_adam.rotation.enabled && fused_adam.rotation.joint_bits == 16 &&
            fused_adam.sh0.enabled && fused_adam.sh0.joint_bits == 16) {
            const bool flush_lazy_means = query_lazy_geom_mode(fused_adam.geom_last_step);
            kernels::backward::SparseInvisGeomArgs geom{};
            geom.means = fused_adam.means;
            geom.means.hold_invisible = true;
            geom.sh0 = fused_adam.sh0;
            geom.rotation = fused_adam.rotation;
            geom.geom_last_step = fused_adam.geom_last_step;
            geom.geom_last_step_n = fused_adam.geom_last_step_n;
            geom.step_seed = fused_adam.step_seed;
            geom.beta1 = fused_adam.beta1;
            geom.beta2 = fused_adam.beta2;
            geom.eps = fused_adam.eps;
            geom.dc_reg_weight = fused_adam.dc_reg_weight;
            geom.lazy_means = flush_lazy_means;
            kernels::backward::flush_lazy_geom_cu<<<full_grid, config::block_size_preprocess_backward, 0, stream>>>(
                static_cast<uint>(n_primitives), geom, before_step);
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
                            static_cast<uint>(n_primitives), sh_layout_slots, sh_adam, before_step);
                    LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.backward.flush_lazy_shN");
                } else {
                    kernels::backward::flush_lazy_shN_cu<ACTIVE_SH_BASES, false>
                        <<<full_grid, config::block_size_preprocess_backward, 0, stream>>>(
                            static_cast<uint>(n_primitives), sh_layout_slots, sh_adam, before_step);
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
