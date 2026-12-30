/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define FASTLFS_BACKWARD_SPLIT_TU
#define FASTLFS_DEFINE_ZCONC_KERNEL
#include "backward.h"
#include "backward_detail.h"
#include "buffer_utils.h"
#include "forward.h"
#include "helper_math.h"
#include "kernels_backward.cuh"
#include "rasterization_config.h"
#include "utils.h"
#include <algorithm>
#include <atomic>
#include <mutex>

namespace {
    std::atomic_bool g_force_generic_preprocess_for_testing{false};
} // namespace

void fast_lfs::rasterization::set_force_generic_preprocess_for_testing(const bool force) noexcept {
    g_force_generic_preprocess_for_testing.store(force, std::memory_order_relaxed);
}

bool fast_lfs::rasterization::force_generic_preprocess_for_testing() noexcept {
    return g_force_generic_preprocess_for_testing.load(std::memory_order_relaxed);
}

bool fast_lfs::rasterization::backward(
    const float* densification_error_map,
    const float* grad_image,
    const BackgroundAlphaGradient& background_grad,
    const float* grad_depth,
    const float* grad_normal,
    const float* image,
    const float* alpha,
    const float3* means,
    const float3* scales_raw,
    const float4* rotations_raw,
    const float* raw_opacities,
    const float4* sh_coefficients_rest,
    const float4* w2c,
    const float3* cam_position,
    const float3* depth_planes,
    const float3* primitive_normals,
    char* per_primitive_buffers_blob,
    char* per_tile_buffers_blob,
    const uint* sorted_primitive_indices,
    const bool sorted_indices_are_work_indices,
    const unsigned char* contributor_masks,
    const uint* contributor_positions,
    std::uint8_t* primitive_touched,
    const uint* primitive_work_indices,
    const uint* visible_indices,
    const std::uint8_t* active_block_flag,
    const uint* active_block_ids,
    const int n_active_blocks,
    char* sparse_rebound_blob,
    const bool rebound_already_cleared,
    GradGeom* grad_geom_helper,
    GradColor* grad_color_helper,
    float* grad_depth_helper,
    float* grad_edge_helper,
    float3* grad_color_mean_helper,
    float3* grad_depth_plane_helper,
    float3* grad_normal_helper,
    float4* grad_w2c,
    float3* grad_cam_position,
    float* densification_weight,
    float* densification_error,
    const int n_primitives,
    const int n_instances,
    const int n_visible,
    const int visible_capacity,
    const int active_sh_bases,
    const int sh_layout_bases,
    const int width,
    const int height,
    const float fx,
    const float fy,
    const float cx,
    const float cy,
    bool mip_filter,
    float dilation_scale,
    DensificationType densification_type,
    FusedAdamSettings fused_adam,
    // model-truth shN-rest decode binds (independent of fused Adam
    // enablement, which is off during SH warmup while the buffer is already q16).
    const float2* shN_value_bounds,
    const uint shN_value_n_cells,
    const uint shN_value_bits,
    const float* edge_weight_map,
    float* edge_score_out,
    cudaStream_t stream,
    const ColorVarianceLoss& color_variance,
    const DepthCoherenceLoss& depth_coherence,
    const bool surface_depth,
    const NativeLens& lens, const RollingFrame rolling_frame) {
    const dim3 grid(div_round_up(width, config::tile_width), div_round_up(height, config::tile_height), 1);
    const uint64_t n_tiles_u64 = static_cast<uint64_t>(grid.x) * static_cast<uint64_t>(grid.y);
    const int n_tiles = checked_to_int(n_tiles_u64, "n_tiles exceeds int range");
    const uint sh_layout_slots = kernels::shSlotsForBases(static_cast<uint>(sh_layout_bases));

    // These blobs are from the arena and are guaranteed to be valid
    PerPrimitiveBuffers per_primitive_buffers =
        PerPrimitiveBuffers::from_persistent_blob(
            per_primitive_buffers_blob,
            visible_capacity > 0 ? visible_capacity : std::max(n_visible, 1));
    per_primitive_buffers.depth_planes = const_cast<float3*>(depth_planes);
    PerTileBuffers per_tile_buffers = PerTileBuffers::from_blob(per_tile_buffers_blob, n_tiles);
    auto* fastgs_status = per_primitive_buffers.forward_status;

    const int warp_cull_mode = warp_cull_mode_for_testing();
    const bool record_polish_vis =
        fused_adam.polish_window_vis != nullptr ||
        fused_adam.window_expected_alpha != nullptr ||
        fused_adam.window_contrib_views != nullptr;
    const DensificationType effective_blend_dens_type =
        (warp_cull_mode == 2) ? DensificationType::None
        : ((densification_weight != nullptr && densification_error != nullptr &&
            (densification_type == DensificationType::MRNF || densification_error_map != nullptr)) ||
           (densification_type == DensificationType::MRNF && record_polish_vis))
            ? DensificationType::MRNF
        : (densification_error != nullptr && densification_error_map != nullptr)
            ? DensificationType::MCMC
            : DensificationType::None;
    const bool record_blend_peak =
        fused_adam.blend_peak != nullptr ||
        (fused_adam.mrnf_fold.n_primitives != 0u &&
         fused_adam.mrnf_fold.step_peak != nullptr &&
         fused_adam.mrnf_fold.peak != nullptr &&
         fused_adam.mrnf_fold.renders != nullptr);
    const bool record_edge_score = (edge_weight_map != nullptr && edge_score_out != nullptr);
    const bool depth_coherence_active =
        (((depth_coherence.weight > 0.0f || depth_coherence.foreground_spill_weight > 0.0f) &&
          depth_coherence.depth_map != nullptr) ||
         (depth_coherence.lidar_los_weight > 0.0f && depth_coherence.lidar_depth_map != nullptr) ||
         (depth_coherence.lidar_solid_weight > 0.0f && depth_coherence.lidar_solid_depth_map != nullptr) ||
         (depth_coherence.lidar_band_weight > 0.0f && depth_coherence.lidar_band_depth_map != nullptr));

    if (n_instances > 0) {
        const bool zconc_fused = detail::launch_blend_backward({
            .per_primitive_buffers = per_primitive_buffers,
            .per_tile_buffers = per_tile_buffers,
            .sorted_primitive_indices = sorted_primitive_indices,
            .sorted_indices_are_work_indices = sorted_indices_are_work_indices,
            .contributor_masks = contributor_masks,
            .contributor_positions = contributor_positions,
            .primitive_work_indices = primitive_work_indices,
            .primitive_normals = primitive_normals,
            .grad_image = grad_image,
            .background_grad = background_grad,
            .grad_depth = grad_depth,
            .grad_normal = grad_normal,
            .image = image,
            .alpha = alpha,
            .grad_geom_helper = grad_geom_helper,
            .grad_color_helper = grad_color_helper,
            .grad_depth_helper = depth_coherence_active ? grad_depth_helper : nullptr,
            .grad_edge_helper = grad_edge_helper,
            .grad_depth_plane_helper = grad_depth_plane_helper,
            .grad_normal_helper = grad_normal_helper,
            .densification_error_map = densification_error_map,
            .edge_weight_map = edge_weight_map,
            .record_blend_peak = record_blend_peak,
            .record_edge_score = record_edge_score,
            .primitive_touched = primitive_touched,
            .fastgs_status = fastgs_status,
            .n_tiles = n_tiles,
            .n_instances = n_instances,
            .n_primitives = n_primitives,
            .n_visible = n_visible,
            .width = width,
            .height = height,
            .grid_x = grid.x,
            .color_variance = color_variance,
            .depth_coherence = depth_coherence,
            .value_only_geometry_grad = fused_adam.value_only_geometry_grad,
            .effective_densification_type = effective_blend_dens_type,
            .warp_cull_mode = warp_cull_mode,
            .stream = stream,
        });

        check_cuda_with_fastgs_status(cudaGetLastError(), "blend_backward", fastgs_status, "blend_backward", static_cast<uint64_t>(n_primitives), n_tiles_u64);
        sync_fastgs_phase_if_requested("blend_backward", fastgs_status, "blend_backward", static_cast<uint64_t>(n_primitives), n_tiles_u64);

        if (depth_coherence_active && !zconc_fused && grad_geom_helper != nullptr && alpha != nullptr) {
            static std::once_flag zconc_carveout_once;
            std::call_once(zconc_carveout_once, [] {
                LFS_FASTGS_CUDA_CALL(
                    cudaFuncSetAttribute(
                        kernels::backward::zconc_backward_cu,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        50),
                    "cudaFuncSetAttribute(zconc_backward_cu)");
            });
            kernels::backward::zconc_backward_cu<<<static_cast<uint>(n_tiles) * 4u, 64u, 0, stream>>>(
                per_tile_buffers.instance_ranges,
                (n_tiles >= kMinTileLptTiles) ? per_tile_buffers.tile_order : nullptr,
                sorted_primitive_indices,
                contributor_masks,
                sorted_indices_are_work_indices ? nullptr : primitive_work_indices,
                visible_indices,
                per_primitive_buffers.projected_geometry,
                per_primitive_buffers.projected_attrs,
                depth_coherence.depth_map,
                alpha,
                depth_coherence.lidar_depth_map,
                depth_coherence.lidar_los_block_mask,
                depth_coherence.lidar_solid_depth_map,
                depth_coherence.lidar_band_depth_map,
                depth_coherence.valid_pixel_mask,
                depth_coherence.lidar_solid_band_mask,
                depth_coherence.lidar_solid_band_mask_n,
                means,
                depth_coherence.sky_carve_cap_center,
                depth_coherence.sky_carve_cap_radius,
                depth_coherence.sfm_sky_vote_fg,
                depth_coherence.sfm_sky_vote_sky,
                depth_coherence.sfm_sky_vote_n,
                grad_geom_helper,
                grad_depth_helper,
                depth_coherence.grad_opacity_spill,
                primitive_touched,
                depth_coherence.weight,
                depth_coherence.foreground_spill_weight,
                depth_coherence.lidar_los_weight,
                depth_coherence.lidar_solid_weight,
                depth_coherence.lidar_band_weight,
                depth_coherence.lidar_band_conic_scale,
                depth_coherence.lidar_depth_is_radial,
                depth_coherence.lidar_ray_fx,
                depth_coherence.lidar_ray_fy,
                depth_coherence.lidar_ray_cx,
                depth_coherence.lidar_ray_cy,
                static_cast<uint>(width),
                static_cast<uint>(height),
                grid.x);
            LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.backward.zconc_backward");
        }
    }

    // Backward preprocess over all primitives: visible rows get their backward and
    // Adam step, invisible rows the Adam-only momentum decay. The sparse path splits
    // this into SH-rest, visible geometry and invisible geometry launches; otherwise
    // one full-N preprocess_backward_cu handles both.
    const float w_f = static_cast<float>(width);
    const float h_f = static_cast<float>(height);
    const float inv_hw = (w_f > 0.0f && h_f > 0.0f) ? (1.0f / (w_f * h_f)) : 0.0f;
    const float* mrnf_vis_weight = (densification_type == DensificationType::MRNF) ? densification_weight : nullptr;
    fused_adam.vis_weight = mrnf_vis_weight;
    fused_adam.inv_hw = inv_hw;
    float clip_left, clip_right, clip_top, clip_bottom;
    ewa_clip_bounds(w_f, h_f, fx, fy, cx, cy, clip_left, clip_right, clip_top, clip_bottom);
    if (n_primitives > 0) {
        auto ok_geom16 = [](const FusedAdamParam& p) {
            return !p.enabled || (p.joint_bits == 16 && p.joint_packed != nullptr && p.joint_bounds != nullptr);
        };
        const bool sky_null_active =
            fused_adam.sky_nullspace_reg_weight > 0.0f &&
            fused_adam.sky_sh_coeffs != nullptr;
        const bool need_projected_geometry =
            sky_null_active || fused_adam.window_expected_alpha != nullptr;
        // projected_geometry (16B/V) is dead after blend/zconc when sky nullspace reg and
        // footprint expected-alpha tracking are both off, so reuse it as the float3 (12B/V)
        // SH-to-mean3d scratch without allocating a separate buffer.
        float3* const sparse_color_mean_helper =
            (grad_color_mean_helper != nullptr)
                ? grad_color_mean_helper
                : ((!need_projected_geometry && active_sh_bases > 1 && per_primitive_buffers.projected_geometry != nullptr)
                       ? reinterpret_cast<float3*>(per_primitive_buffers.projected_geometry)
                       : nullptr);
        const bool can_use_sparse =
            visible_indices != nullptr &&
            sparse_rebound_blob != nullptr &&
            (sparse_color_mean_helper != nullptr || active_sh_bases <= 1) &&
            n_visible > 0 &&
            fused_adam.enabled &&
            fused_adam.reg_rendered_only &&
            fused_adam.opacity_reg_weight <= 0.0f &&
            fused_adam.means.gradient_out == nullptr &&
            fused_adam.scaling.gradient_out == nullptr &&
            fused_adam.rotation.gradient_out == nullptr &&
            fused_adam.opacity.gradient_out == nullptr &&
            fused_adam.sh0.gradient_out == nullptr &&
            fused_adam.shN.gradient_out == nullptr &&
            ok_geom16(fused_adam.means) &&
            ok_geom16(fused_adam.sh0) &&
            ok_geom16(fused_adam.scaling) &&
            ok_geom16(fused_adam.rotation) &&
            ok_geom16(fused_adam.opacity) &&
            !force_generic_preprocess_for_testing();

        if (can_use_sparse) {
            const SparseReboundState rebound = SparseReboundState::from_blob(sparse_rebound_blob, n_primitives);
            if (!rebound_already_cleared) {
                LFS_FASTGS_CUDA_CALL(cudaMemsetAsync(sparse_rebound_blob, 0, rebound.clear_bytes, stream),
                                     "cudaMemsetAsync(sparse_rebound_header)");
            }

            detail::launch_sparse_backward({
                .means = means,
                .scales_raw = scales_raw,
                .rotations_raw = rotations_raw,
                .sh_coefficients_rest = sh_coefficients_rest,
                .w2c = w2c,
                .cam_position = cam_position,
                .raw_opacities = raw_opacities,
                .active_block_flag = active_block_flag,
                .active_block_ids = active_block_ids,
                .primitive_work_indices = primitive_work_indices,
                .primitive_touched = primitive_touched,
                .projected_geometry = need_projected_geometry
                                          ? per_primitive_buffers.projected_geometry
                                          : nullptr,
                .projected_attrs = per_primitive_buffers.projected_attrs,
                .grad_geom_helper = grad_geom_helper,
                .grad_color_helper = grad_color_helper,
                .grad_depth_helper = depth_coherence_active ? grad_depth_helper : nullptr,
                .grad_edge_helper = record_edge_score ? grad_edge_helper : nullptr,
                .grad_depth_plane_helper = grad_depth_plane_helper,
                .grad_normal_helper = grad_normal_helper,
                .grad_normal = grad_normal,
                .grad_color_mean_helper = sparse_color_mean_helper,
                .grad_w2c = grad_w2c,
                .grad_cam_position = grad_cam_position,
                .densification_weight = densification_weight,
                .densification_error = densification_error,
                .densification_error_map = densification_error_map,
                .edge_score_out = edge_score_out,
                .blend_peak_out = fused_adam.blend_peak,
                .densification_type = densification_type,
                .effective_blend_dens_type = effective_blend_dens_type,
                .fused_adam = fused_adam,
                .rebound = rebound,
                .shN_value_bounds = shN_value_bounds,
                .shN_value_n_cells = shN_value_n_cells,
                .shN_value_bits = shN_value_bits,
                .inv_hw = inv_hw,
                .w_f = w_f,
                .h_f = h_f,
                .fx = fx,
                .fy = fy,
                .clip_left = clip_left,
                .clip_right = clip_right,
                .clip_top = clip_top,
                .clip_bottom = clip_bottom,
                .dilation_scale = dilation_scale,
                .mip_filter = mip_filter,
                .surface_depth = surface_depth,
                .lens = lens,
                .rolling = rolling_frame,
                .n_primitives = n_primitives,
                .n_active_blocks = n_active_blocks,
                .active_sh_bases = active_sh_bases,
                .sh_layout_slots = sh_layout_slots,
                .stream = stream,
            });

            check_cuda_with_fastgs_status(cudaGetLastError(), "preprocess_backward_sparse", fastgs_status, "preprocess_backward", static_cast<uint64_t>(n_primitives), n_tiles_u64);
            sync_fastgs_phase_if_requested("preprocess_backward_sparse", fastgs_status, "preprocess_backward", static_cast<uint64_t>(n_primitives), n_tiles_u64);
            return true;
        }

        // Settle only completed steps. Dense Adam consumes the current gradient below.
        if (fused_adam.enabled && fused_adam.step_seed > 1u &&
            (fused_adam.geom_last_step || fused_adam.lazy_last_step)) {
            detail::launch_flush_lazy_adam_kernels(fused_adam, n_primitives, active_sh_bases, sh_layout_slots,
                                                   stream, /*before_step=*/true);
        }

        const detail::DensePreprocessBackwardArgs dense_args{
            .means = means,
            .scales_raw = scales_raw,
            .rotations_raw = rotations_raw,
            .sh_coefficients_rest = sh_coefficients_rest,
            .w2c = w2c,
            .cam_position = cam_position,
            .raw_opacities = raw_opacities,
            .active_block_flag = active_block_flag,
            .primitive_work_indices = primitive_work_indices,
            .primitive_touched = primitive_touched,
            .projected_geometry = per_primitive_buffers.projected_geometry,
            .projected_attrs = per_primitive_buffers.projected_attrs,
            .grad_geom_helper = grad_geom_helper,
            .grad_color_helper = grad_color_helper,
            .grad_depth_helper = depth_coherence_active ? grad_depth_helper : nullptr,
            .grad_edge_helper = record_edge_score ? grad_edge_helper : nullptr,
            .grad_depth_plane_helper = grad_depth_plane_helper,
            .grad_normal_helper = grad_normal_helper,
            .grad_normal = grad_normal,
            .grad_w2c = grad_w2c,
            .grad_cam_position = grad_cam_position,
            .densification_weight = densification_weight,
            .densification_error = densification_error,
            .densification_error_map = densification_error_map,
            .edge_score_out = edge_score_out,
            .blend_peak_out = fused_adam.blend_peak ? fused_adam.blend_peak : fused_adam.mrnf_fold.step_peak,
            .densification_type = densification_type,
            .effective_blend_dens_type = effective_blend_dens_type,
            .n_primitives = n_primitives,
            .active_sh_bases = active_sh_bases,
            .w_f = w_f,
            .h_f = h_f,
            .fx = fx,
            .fy = fy,
            .cx = cx,
            .cy = cy,
            .clip_left = clip_left,
            .clip_right = clip_right,
            .clip_top = clip_top,
            .clip_bottom = clip_bottom,
            .dilation_scale = dilation_scale,
            .sh_layout_slots = sh_layout_slots,
            .mip_filter = mip_filter,
            .surface_depth = surface_depth,
            .lens = lens,
            .rolling = rolling_frame,
            .fused_adam = fused_adam,
            .shN_value_bounds = shN_value_bounds,
            .shN_value_n_cells = shN_value_n_cells,
            .shN_value_bits = shN_value_bits,
            .stream = stream,
        };
        const bool disabled_features = fused_adam.erank_reg_weight <= 0.0f &&
                                       fused_adam.dc_reg_weight <= 0.0f &&
                                       fused_adam.sh_rest_reg_weight <= 0.0f &&
                                       fused_adam.vis_opacity_entropy_reg_weight <= 0.0f &&
                                       fused_adam.sky_nullspace_reg_weight <= 0.0f &&
                                       fused_adam.splat_zone_flags == nullptr &&
                                       fused_adam.sky_fg_render_mask == nullptr &&
                                       fused_adam.flatten_reg_weight <= 0.0f &&
                                       !fused_adam.scale_reg_log &&
                                       !fused_adam.per_splat_mean_step &&
                                       fused_adam.ray_depth_state == nullptr &&
                                       fused_adam.signed_evidence == nullptr &&
                                       fused_adam.grad_opacity_spill == nullptr &&
                                       fused_adam.rendered_count == nullptr &&
                                       fused_adam.window_contrib_views == nullptr &&
                                       fused_adam.window_expected_alpha == nullptr &&
                                       fused_adam.polish_window_vis == nullptr &&
                                       !fused_adam.reg_rendered_only &&
                                       !fused_adam.elongation.enabled;
        if (rolling_frame.samples || lens.kind != ProjectionKind::Pinhole) {
            if (mip_filter)
                detail::launch_dense_preprocess_native_mip(dense_args);
            else
                detail::launch_dense_preprocess_native_nomip(dense_args);
        } else if (grad_w2c != nullptr) {
            if (mip_filter)
                detail::launch_dense_preprocess_camgrad_mip(dense_args);
            else
                detail::launch_dense_preprocess_camgrad_nomip(dense_args);
        } else if (disabled_features && !force_generic_preprocess_for_testing()) {
            if (mip_filter)
                detail::launch_dense_preprocess_fast_mip(dense_args);
            else
                detail::launch_dense_preprocess_fast_nomip(dense_args);
        } else if (mip_filter) {
            detail::launch_dense_preprocess_generic_mip(dense_args);
        } else {
            detail::launch_dense_preprocess_generic_nomip(dense_args);
        }
        check_cuda_with_fastgs_status(cudaGetLastError(), "preprocess_backward", fastgs_status, "preprocess_backward", static_cast<uint64_t>(n_primitives), n_tiles_u64);
        sync_fastgs_phase_if_requested("preprocess_backward", fastgs_status, "preprocess_backward", static_cast<uint64_t>(n_primitives), n_tiles_u64);
    }
    return false;
}

void fast_lfs::rasterization::flush_lazy_adam(
    const FusedAdamSettings& fused_adam,
    const int n_primitives,
    const int active_sh_bases,
    const int sh_layout_bases,
    cudaStream_t stream) {
    if (n_primitives <= 0 || !fused_adam.enabled || fused_adam.step_seed == 0u) {
        return;
    }
    const uint sh_layout_slots = kernels::shSlotsForBases(static_cast<uint>(sh_layout_bases));
    detail::launch_flush_lazy_adam_kernels(fused_adam, n_primitives, active_sh_bases, sh_layout_slots, stream);
}
