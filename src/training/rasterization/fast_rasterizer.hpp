/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "components/temporal_motion_state.hpp"
#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "kernels/camera_ray_cache.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/render_output.hpp"
#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <rasterization_api.h>
#include <string>
#include <utility>
#include <vector>

namespace lfs::training {
    // Forward pass context - holds intermediate buffers needed for backward
    struct FastRasterizeContext {
        FastRasterizeContext() = default;
        ~FastRasterizeContext() {
            release_forward_context();
        }

        FastRasterizeContext(const FastRasterizeContext&) = delete;
        FastRasterizeContext& operator=(const FastRasterizeContext&) = delete;

        FastRasterizeContext(FastRasterizeContext&& other) noexcept {
            move_from(std::move(other));
        }

        FastRasterizeContext& operator=(FastRasterizeContext&& other) noexcept {
            if (this != &other) {
                release_forward_context();
                move_from(std::move(other));
            }
            return *this;
        }

        lfs::core::Tensor image;
        lfs::core::Tensor alpha;
        lfs::core::Tensor depth;
        lfs::core::Tensor normal;   // [3, H, W] camera-space accumulated normals, empty unless rendered
        lfs::core::Tensor bg_color; // Saved for alpha gradient computation

        // Gaussian parameters (saved to avoid re-fetching in backward)
        lfs::core::Tensor means;
        lfs::core::Tensor raw_scales;
        lfs::core::Tensor raw_rotations;
        lfs::core::Tensor raw_opacities;
        lfs::core::Tensor shN;
        std::optional<GsplatTemporalSample> temporal;
        TemporalRasterTensors canonical;

        const float* w2c_ptr = nullptr;
        const float* cam_position_ptr = nullptr;
        int camera_uid = -1;

        // Forward context (contains buffer pointers, frame_id, etc.)
        fast_lfs::rasterization::ForwardContext forward_ctx = {};

        int active_sh_bases = 0;
        int width = 0;
        int height = 0;
        // Size of the whole render this context is a tile of; differs from the camera's for scaled renders.
        int full_width = 0;
        int full_height = 0;
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
        float near_plane = 0.0f;
        float far_plane = 0.0f;
        bool mip_filter = false;

        // Tile information (for tile-based training)
        int tile_x_offset = 0; // Horizontal offset of this tile
        int tile_y_offset = 0; // Vertical offset of this tile
        int tile_width = 0;    // Width of this tile (0 = full image)
        int tile_height = 0;   // Height of this tile (0 = full image)

        // Background image for per-pixel blending (optional, empty = use bg_color)
        lfs::core::Tensor bg_image;

        // Cached native-lens support stashed by fast_rasterize_forward so
        // native_render_validity avoids re-locking the calibration cache.
        kernels::CameraSupport camera_support{};

        void set_forward_context(fast_lfs::rasterization::ForwardContext ctx) noexcept {
            release_forward_context();
            forward_ctx = ctx;
            owns_forward_context_ = ctx.success;
        }

        void release_forward_context() noexcept {
            if (!owns_forward_context_) {
                camera_support = {};
                return;
            }
            owns_forward_context_ = false;
            fast_lfs::rasterization::release_forward_context(forward_ctx);
            forward_ctx = {};
            camera_support = {};
        }

        void mark_forward_context_released() noexcept {
            owns_forward_context_ = false;
            forward_ctx = {};
            camera_support = {};
        }

    private:
        bool owns_forward_context_ = false;

        void move_from(FastRasterizeContext&& other) noexcept {
            image = std::move(other.image);
            alpha = std::move(other.alpha);
            depth = std::move(other.depth);
            normal = std::move(other.normal);
            bg_color = std::move(other.bg_color);
            means = std::move(other.means);
            raw_scales = std::move(other.raw_scales);
            raw_rotations = std::move(other.raw_rotations);
            raw_opacities = std::move(other.raw_opacities);
            shN = std::move(other.shN);
            temporal = std::move(other.temporal);
            canonical = std::move(other.canonical);
            w2c_ptr = std::exchange(other.w2c_ptr, nullptr);
            cam_position_ptr = std::exchange(other.cam_position_ptr, nullptr);
            camera_uid = std::exchange(other.camera_uid, -1);
            forward_ctx = std::exchange(other.forward_ctx, {});
            active_sh_bases = std::exchange(other.active_sh_bases, 0);
            width = std::exchange(other.width, 0);
            height = std::exchange(other.height, 0);
            full_width = std::exchange(other.full_width, 0);
            full_height = std::exchange(other.full_height, 0);
            focal_x = std::exchange(other.focal_x, 0.0f);
            focal_y = std::exchange(other.focal_y, 0.0f);
            center_x = std::exchange(other.center_x, 0.0f);
            center_y = std::exchange(other.center_y, 0.0f);
            near_plane = std::exchange(other.near_plane, 0.0f);
            far_plane = std::exchange(other.far_plane, 0.0f);
            mip_filter = std::exchange(other.mip_filter, false);
            tile_x_offset = std::exchange(other.tile_x_offset, 0);
            tile_y_offset = std::exchange(other.tile_y_offset, 0);
            tile_width = std::exchange(other.tile_width, 0);
            tile_height = std::exchange(other.tile_height, 0);
            bg_image = std::move(other.bg_image);
            camera_support = std::move(other.camera_support);
            other.camera_support = {};
            owns_forward_context_ = std::exchange(other.owns_forward_context_, false);
        }
    };

    struct FastGSFusedExtraGradients {
        float scale_reg_weight = 0.0f;
        bool scale_reg_log = false;
        float scale_reg_normalizer = 1.0f;
        float erank_reg_weight = 0.0f;
        float dc_reg_weight = 0.0f;
        float sh_rest_reg_weight = 0.0f;
        bool sh_rest_band_weighted = false;
        float vis_opacity_entropy_reg_weight = 0.0f;
        float sky_nullspace_reg_weight = 0.0f;
        const bool* sky_nullspace_exclude_mask = nullptr;
        int sky_nullspace_exclude_mask_n = 0;
        const uint8_t* sky_fg_render_mask = nullptr;
        const uint8_t* sky_fg_bwd_mask = nullptr;
        int sky_mask_w = 0;
        int sky_mask_h = 0;
        const uint8_t* splat_zone_flags = nullptr;
        int splat_zone_flags_n = 0;
        const float* sky_sh_coeffs = nullptr;
        int sky_sh_degree = 3;
        float sky_up_x = 0.0f;
        float sky_up_y = -1.0f;
        float sky_up_z = 0.0f;
        // SfM foreground protection for sky_nullspace_reg (ignored when LiDAR zone/fg masks are bound):
        // - capture-volume smoothstep gate over distance from camera centroid [r_g, 2 * r_g]
        // - open-sky transmittance gate from current tile render alpha at mean2d
        float sky_cap_center_x = 0.0f;
        float sky_cap_center_y = 0.0f;
        float sky_cap_center_z = 0.0f;
        float sky_cap_radius = 0.0f;
        const float* sky_render_alpha = nullptr;
        int sky_render_alpha_w = 0;
        int sky_render_alpha_h = 0;
        float depth_coherence_reg_weight = 0.0f;
        float foreground_spill_reg_weight = 0.0f;
        const float* lidar_depth_map = nullptr;
        const uint8_t* lidar_los_block_mask = nullptr;
        float lidar_los_weight = 0.0f;
        const float* lidar_solid_depth_map = nullptr;
        float lidar_solid_weight = 0.0f;
        const float* lidar_band_depth_map = nullptr;
        float lidar_band_weight = 0.0f;
        float lidar_band_conic_scale = 0.0f;
        const float* valid_pixel_mask = nullptr;
        // Independent valid-pixel mask [H, W] float32 strictly for MRNF ignored-pixel visibility
        // (_blend_peak / dens_weight / dens_error), decoupled from depth-coherence and LiDAR masks.
        const float* mrnf_valid_pixel_mask = nullptr;
        const bool* lidar_solid_band_mask = nullptr;
        int lidar_solid_band_mask_n = 0;
        float sky_carve_cap_center_x = 0.0f;
        float sky_carve_cap_center_y = 0.0f;
        float sky_carve_cap_center_z = 0.0f;
        float sky_carve_cap_radius = 0.0f;
        const int* sfm_sky_vote_fg = nullptr;
        const int* sfm_sky_vote_sky = nullptr;
        int sfm_sky_vote_n = 0;
        bool lidar_depth_is_radial = false;
        float lidar_ray_fx = 0.0f;
        float lidar_ray_fy = 0.0f;
        float lidar_ray_cx = 0.0f;
        float lidar_ray_cy = 0.0f;
        float flatten_reg_weight = 0.0f;
        float opacity_reg_weight = 0.0f;
        float* rendered_count = nullptr;
        float* window_contrib_views = nullptr;
        float* window_expected_alpha = nullptr;
        float* polish_window_vis = nullptr;
        // Optional [N] peak blend weight row (see FusedAdamSettings).
        float* blend_peak = nullptr;
        bool reg_rendered_only = false;
        // Route depth & normal gradients through primitive values only (fog-safe: zero alpha/opacity/conic haze).
        bool value_only_geometry_grad = false;
        // Optional persistent device scalars (caller zeros each step). Accumulated in
        // preprocess_backward so loss-only reg kernels can be skipped on the FastGS path.
        float* scale_reg_loss_out = nullptr;
        float* opacity_reg_loss_out = nullptr;
        float* erank_reg_loss_out = nullptr;
        float* sh_rest_reg_loss_out = nullptr;
        float* dc_reg_loss_out = nullptr;
        // Optional edge guidance folded into the main blend backward. The map
        // is a median-normalized row-major float32 [H,W], and the destination
        // is a zeroed float32 [N] per-view scratch vector.
        const float* edge_weight_map = nullptr;
        float* edge_score_out = nullptr;
        // Optional camera gradient, set together (zeroed by the backward): dL/d(w2c) float32 [4*4], rows 0-2, and
        // dL/d(camera position) float32 [3], the two taken as independent inputs.
        float* grad_w2c = nullptr;
        float* grad_cam_position = nullptr;
        fast_lfs::rasterization::PostBackwardVisibleHook post_backward_hook{};
        // Optional MRNF step-stat fold and mean noise fused into the sparse backward.
        fast_lfs::rasterization::MrnfFoldArgs mrnf_fold{};
        fast_lfs::rasterization::MrnfNoiseArgs mrnf_noise{};
        // Optional post-Adam elongation/thickness/scale clamp fused after scaling updates.
        fast_lfs::rasterization::ElongationClampParams elongation{};
    };

    // MRNF per-step work the strategy hands to the sparse FastGS backward. Prepared
    // before the backward without touching strategy state; committed only when the
    // backward took the sparse path that consumed it.
    struct FastGSFusedMrnfHooks {
        fast_lfs::rasterization::MrnfFoldArgs fold{};
        fast_lfs::rasterization::MrnfNoiseArgs noise{};
        core::Tensor frozen_mask_keepalive;
        double next_blend_peak_scale = 1.0;
        bool fold_prepared = false;
        bool noise_prepared = false;
    };

    // SteadySplats color variance against each pixel's expected splat color, which the
    // backward derives from the context's forward image: that image must still hold the
    // raw render, so callers must not clamp or correct it in place before the backward.
    struct FastGSColorVarianceLoss {
        core::Tensor loss; // Optional caller-zeroed CUDA float32 scalar.
        float weight = 0.0f;
        // Optional CUDA Float32 [H, W] pixel weights, such as the crop box ROI. The loss
        // then takes their weighted mean over the pixels, like the photometric loss.
        core::Tensor pixel_weight;
    };

    // Accumulates FP64 removal energy into aligned CUDA UInt8 [N, sizeof(double)] storage.
    // The caller zeros these bytes once; each call adds a view without clearing them.
    lfs::Status fast_accumulate_pop_scores(const FastRasterizeContext& ctx, lfs::core::Tensor& scores);

    [[nodiscard]] fast_lfs::rasterization::FusedAdamSettings make_fastgs_fused_adam_settings(
        const FastGSFusedAdamState& optimizer_fused,
        const FastGSFusedExtraGradients& fused_extra_gradients = {});

    // An unrectified fisheye or thin-prism fisheye camera, or an unrectified pinhole whose OpenCV lens FastGS
    // projects, renders through its calibrated lens in both rasterizers; undistorted views and plain pinholes
    // through their pinhole intrinsics.
    [[nodiscard]] bool renders_through_calibrated_lens(const lfs::core::Camera& camera);

    // The lens FastGS projects the camera through, and the lens domain its rays, sky, supervision and evaluation
    // share: core::resolve_native_lens, its reason an error naming the camera.
    [[nodiscard]] std::expected<fast_lfs::rasterization::NativeLens, lfs::Error> resolve_fastgs_lens(
        const lfs::core::Camera& camera);

    // Source-lens parameters of a resolved native lens at the camera's current intrinsics, for parent::unproject.
    [[nodiscard]] lfs::core::UndistortParams native_lens_params(const lfs::core::Camera& camera,
                                                                const fast_lfs::rasterization::NativeLens& lens);

    // Calibrated pixel validity [H, W] UInt8 of a resolved native lens at the camera's current size: 1 where the
    // pixel centre has a ray below the lens limit.
    [[nodiscard]] lfs::core::Tensor native_lens_validity(const lfs::core::Camera& camera,
                                                         const fast_lfs::rasterization::NativeLens& lens,
                                                         cudaStream_t stream);

    // The same validity over the pixels of a render: resampled to the size of a scaled render, where a pixel is valid
    // only if every camera pixel under it is, then cropped to the tile. Empty for pinhole renders. Read-only: the
    // result can share its storage with later calls.
    [[nodiscard]] core::Tensor native_render_validity(const core::Camera& camera, const FastRasterizeContext& ctx,
                                                      cudaStream_t stream, core::DataType dtype = core::DataType::Float32);

    // Explicit forward pass - returns render output and context for backward
    // Optional tile parameters for memory-efficient training (tile_width/height=0 means full image)
    // Optional render_width/render_height (> 0) renders at a scaled resolution with proportional intrinsics
    // bg_image is optional - if provided, uses per-pixel background blending instead of solid color
    // reserve_color_mean / reserve_edge: the backward of this render will run sky-nullspace regularization / edge
    // scoring, so its helpers are reserved here, where running out of memory can still be retried
    std::expected<std::pair<RenderOutput, FastRasterizeContext>, lfs::Error> fast_rasterize_forward(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        int tile_x_offset = 0,
        int tile_y_offset = 0,
        int tile_width = 0,
        int tile_height = 0,
        bool mip_filter = false,
        const lfs::core::Tensor& bg_image = {},
        bool render_normal = false,
        bool render_depth = true,
        float dilation_scale = 1.0f,
        bool update_screen_share = true,
        const GsplatTemporalSample* temporal = nullptr,
        bool surface_depth = false,
        int render_width = 0,
        int render_height = 0,
        bool reserve_color_mean = false,
        bool reserve_edge = false);

    // Backward pass with optional extra alpha gradient for masked training
    void fast_rasterize_backward(
        FastRasterizeContext& ctx,
        const lfs::core::Tensor& grad_image,
        lfs::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const lfs::core::Tensor& grad_alpha_extra = {},
        const lfs::core::Tensor& pixel_error_map = {},
        DensificationType densification_type = DensificationType::None,
        int iteration = 0,
        const FastGSFusedExtraGradients& fused_extra_gradients = {},
        const lfs::core::Tensor& grad_depth = {},
        const lfs::core::Tensor& grad_normal = {},
        bool defer_optimizer_step = false,
        const FastGSColorVarianceLoss& color_variance = {},
        TemporalRasterTensors* temporal_gradient_scratch = nullptr);

    // Applies the closed-form lazy Adam updates that rows still owe as of the last committed step.
    // No-op when every row is settled.
    void fast_rasterize_flush_lazy_adam(
        lfs::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        float dc_reg_weight = 0.0f,
        float sh_rest_reg_weight = 0.0f,
        cudaStream_t stream = nullptr,
        bool sh_rest_band_weighted = false);

    // The camera gradient (as in FastGSFusedExtraGradients) of a forward against a frozen model: nothing in
    // gaussian_model or its optimizer changes.
    void fast_rasterize_camera_backward(
        FastRasterizeContext& ctx,
        const lfs::core::Tensor& grad_image,
        lfs::core::SplatData& gaussian_model,
        float* grad_w2c,
        float* grad_cam_position);

    // Release per-thread renderer caches, and the shared validity masks of scaled renders, before the owning CUDA
    // stream is torn down.
    bool release_fast_rasterizer_thread_local_caches() noexcept;

    // Release only the per-thread cached normal output buffer once normal supervision ends.
    void release_fast_rasterizer_normal_cache() noexcept;

    // Convenience wrapper for inference (no backward needed)
    inline RenderOutput fast_rasterize(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        bool mip_filter = false,
        const lfs::core::Tensor& bg_image = {},
        bool render_normal = false,
        float dilation_scale = 1.0f,
        bool surface_depth = false) {
        auto result = fast_rasterize_forward(
            viewpoint_camera, gaussian_model, bg_color, 0, 0, 0, 0, mip_filter,
            bg_image, render_normal, /*render_depth=*/true, dilation_scale, /*update_screen_share=*/false,
            nullptr, surface_depth);
        if (!result) {
            throw lfs::Exception(std::move(result.error()));
        }
        RenderOutput output = std::move(result->first);
        result->second.release_forward_context();
        return output;
    }

    inline RenderOutput fast_rasterize(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        bool mip_filter,
        bool render_normal) {
        return fast_rasterize(
            viewpoint_camera, gaussian_model, bg_color, mip_filter, {}, render_normal);
    }

    // Inference-only rasterization does not mutate the camera; this overload avoids
    // forcing callers with const camera handles to cast away constness at the call site.
    inline RenderOutput fast_rasterize(
        const lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        bool mip_filter = false,
        const lfs::core::Tensor& bg_image = {},
        bool render_normal = false,
        float dilation_scale = 1.0f,
        bool surface_depth = false) {
        return fast_rasterize(
            const_cast<lfs::core::Camera&>(viewpoint_camera),
            gaussian_model,
            bg_color,
            mip_filter,
            bg_image,
            render_normal,
            dilation_scale,
            surface_depth);
    }

    inline RenderOutput fast_rasterize(
        const lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        bool mip_filter,
        bool render_normal) {
        return fast_rasterize(
            const_cast<lfs::core::Camera&>(viewpoint_camera),
            gaussian_model,
            bg_color,
            mip_filter,
            render_normal);
    }
} // namespace lfs::training
