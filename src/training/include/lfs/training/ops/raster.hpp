/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/domain_types.hpp"
#include "lfs/training/ops/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>

namespace lfs::gpu_ops {

    struct ShParams {
        ShStorage storage = ShStorage::Float32;
        uint32_t active_bases = 1;
        uint32_t layout_bases = 1;
    };

    struct SplatInputs {
        In means, raw_scales, raw_rotations, raw_opacities;
        In sh0, shN, sh_value_bounds;
    };

    struct RenderOutputs {
        Out image, alpha, depth, normal;
    };
    struct RenderGradients {
        In image, alpha, depth, normal;
    };

    // The calibrated lens a view is projected through without undistorting it first.
    // Same members and values as the CUDA rasterizer's NativeLens.
    struct FastNativeLens {
        enum class Kind : int {
            Pinhole = 0,
            Fisheye = 1,
            DistortedPerspective = 2,
        };
        Kind kind = Kind::Pinhole;
        int num_distortion = 0;
        // Fisheye: k1 k2 k3 k4 p1 p2 sx1 sx2 sy1 sy2. DistortedPerspective: k1..k6 p1 p2.
        std::array<float, 12> distortion{};
        // Rays at or beyond this are not projected. Fisheye: angle off the axis in radians.
        // DistortedPerspective: length of (x / z, y / z).
        float domain_limit = 0.f;
        bool has_prism_or_tangential = false;
        // DistortedPerspective only: clip box in normalized distorted coordinates, active when
        // render_max_dx > render_min_dx.
        float render_min_dx = 0.f, render_max_dx = 0.f;
        float render_min_dy = 0.f, render_max_dy = 0.f;
    };

    // Tile size is the rendered viewport. Clipping stays 0.01 / 1e10 inside
    // the implementation.
    struct FastParams {
        HW full_image;
        Intrinsics intrinsics;
        int tile_x = 0;
        int tile_y = 0;
        int tile_w = 0;
        int tile_h = 0;
        ShParams sh;
        bool mip_filter = false;
        bool render_normal = false;
        bool render_depth = true;
        float dilation_scale = 1.0f;
        // Empty: the pinhole intrinsics. Needs FastRasterOps::native_lens.
        std::optional<FastNativeLens> lens;
        // Depth of the splat surface along each pixel's ray instead of the splat center.
        // Needs FastRasterOps::surface_depth.
        bool surface_depth = false;
        // Sort by distance to the camera center instead of view depth, as fisheye and split views need.
        // Needs FastRasterOps::radial_sort.
        bool radial_sort = false;
        // Hints that the backward will use SkyNullspace or edge scores, so that their memory is reserved while
        // the forward can still be retried. They never change the result, so a backend may skip them.
        bool reserve_sky_nullspace = false;
        bool reserve_edge_scores = false;
    };

    // One enabled group is one parameter updated exactly once.
    // Order: means, scaling, rotation, opacity, sh0, shN.
    enum class AdamSlot : std::size_t {
        Means = 0,
        Scaling = 1,
        Rotation = 2,
        Opacity = 3,
        Sh0 = 4,
        ShN = 5,
    };

    struct BackwardAdamParam {
        Out parameter, packed_moments, joint_bounds, sh_value_bounds;
        In frozen_mask, crop_damping_mask, screen_share;

        int joint_bits = 0;
        int value_bits = 0;
        int value_cells = 0;
        int primitives = 0;
        int elements = 0;
        int attributes = 0;
        float step_size = 0.f;
        float bc2_sqrt_rcp = 1.f;
        float frozen_lr_scale = 0.f;
        float cropbox_lr_scale = 1.f;
        float screen_share_limit = 0.f;
        float screen_share_penalty = 0.f;
        bool enabled = false;
        // When valid, backward adds this group's raw gradient into it, laid out like the
        // optimizer gradient, and leaves the parameter and its moments untouched.
        Tensor gradient;
        // Rows without a gradient decay their moments but do not move. Needs FastRasterOps::fused_mrnf.
        bool hold_invisible = false;
    };

    // Folds this view's coverage, error and blend peak into the MRNF window inside the backward, the result
    // MrnfGrowthOps::fold_step_stats_sparse gives. Off while both refine_weight and step_peak are invalid.
    struct MrnfFold {
        Tensor refine_weight, densification_info, coverage_views, frozen;
        Tensor step_peak, peak, renders;
        float inverse_peak_scale = 1.f;
        // BackwardAdamParam::hold_invisible for the means, which then also share the tags of
        // BackwardAdam::lazy_geometry.
        bool hold_invisible_means = false;
    };

    // MrnfOps::noise, applied after the mean update inside the backward.
    struct MrnfNoise {
        bool enabled = false;
        Tensor visibility, frozen;
        // Mean learning rate times noise weight.
        float lr_mean_noise_weight = 0.f;
        float median_scale = 0.f;
        // Rows with a raw opacity above this get no noise.
        float max_logit = -1e30f;
        std::uint64_t seed = 0;
    };

    // Clamps the log scales after their update inside the backward. Off at the defaults.
    struct ShapeClamp {
        bool enabled = false;
        // Above 1: longest axis <= middle axis * max_elongation.
        float max_elongation = 0.f;
        // In (0, 1): shortest axis >= middle axis * min_thickness.
        float min_thickness = 0.f;
        // Optional Bool [N]: rows left alone, and rows exempt from the thickness clamp only.
        Tensor deleted, skip, flat_skip;
    };

    // Fades out splats in front of open sky whose color the background already shows there. Off at weight 0.
    struct SkyNullspace {
        float weight = 0.f;
        Tensor exclude;                    // optional Bool [N]
        Tensor render_mask, backward_mask; // optional UInt8 [mask height, mask width], nonzero is foreground
        int mask_x = 0, mask_y = 0;        // the tile's offset in the masks
        Tensor sh;                         // Float32 background SH coefficients
        int sh_degree = 3;
        std::array<float, 3> up{0.f, -1.f, 0.f};
        // Splats closer to the capture center than the radius are kept; the term fades in up to twice the radius.
        std::array<float, 3> capture_center{};
        float capture_radius = 0.f;
        Tensor alpha; // optional Float32 [H, W] alpha of this render
    };

    // Depth, LiDAR and sky opacity terms along each pixel's ray, added to the raster gradients. All maps are
    // Float32 [H, W] of the tile unless noted, 0 where there is no measurement. Off while all weights are 0.
    struct DepthCoherence {
        // Concentrates the weights of a pixel around its rendered depth. Needs the forward's depth output.
        float weight = 0.f;
        Tensor lidar_depth;
        Tensor line_of_sight_block; // optional UInt8 [H, W]
        float line_of_sight_weight = 0.f;
        Tensor solid_depth;
        float solid_weight = 0.f;
        Tensor band_depth;
        float band_weight = 0.f;
        float band_conic_scale = 0.f;
        Tensor valid_pixels; // optional, pixels below 0.5 get no gradient
        Tensor band_splats;  // optional Bool [N]
        std::array<float, 3> carve_center{};
        float carve_radius = 0.f;
        Tensor votes_foreground, votes_sky; // optional Int32 [N]
        // LiDAR depths are distances along the ray, with these intrinsics, instead of view depths.
        bool radial_depth = false;
        Intrinsics ray_intrinsics;
    };

    // A successful backward schedules exactly one update of every enabled Adam
    // binding, including its moment and bound updates and the requested
    // regularization contributions. Those writes are ordered
    // before later dependent work. The trainer does its existing bookkeeping
    // once and does not run another parameter update. CUDA performs the update
    // inside backward with the fused kernels. Another backend may compute
    // gradients and apply Adam inside this same call. Disabled groups stay
    // untouched. Success means the work was submitted; it does not synchronize.
    struct BackwardAdam {
        std::array<BackwardAdamParam, 6> groups;
        Out scale_reg_loss, opacity_reg_loss;

        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-15f;
        float scale_reg_weight = 0.f;
        float flatten_reg_weight = 0.f;
        float opacity_reg_weight = 0.f;
        bool per_splat_mean_step = false;
        float mean_step_median_extent = 0.f;
        Tensor mean_step_far_mask;
        bool scale_reg_log = false;
        float scale_reg_normalizer = 1.f;
        float erank_reg_weight = 0.f;
        float dc_reg_weight = 0.f;
        float sh_rest_reg_weight = 0.f;
        Tensor rendered_count, erank_reg_loss, dc_reg_loss, sh_rest_reg_loss;
        // Optional per-splat [N] float32 outputs: summed and peak per-pixel blend weight.
        Tensor impact_sum, impact_peak;
        Tensor blend_peak;
        bool reg_rendered_only = false;
        // SteadySplats color variance loss against the expected splat color, off at
        // weight 0. The saved forward image must retain the raw render until backward.
        // color_variance_loss is an optional
        // caller-zeroed float32 scalar that receives the weighted loss, and
        // color_variance_pixel_weight optional float32 [H, W] pixel weights (the crop box
        // ROI). Only backends whose FastRasterOps::color_variance is set accept it.
        float color_variance_weight = 0.f;
        Tensor color_variance_loss, color_variance_pixel_weight;
        Tensor grad_w2c, grad_cam_position;
        Tensor ray_depth_state;
        float ray_depth_lr = 0.f, ray_depth_mean_lr = 0.f;

        // Fields below stay at their defaults unless the FastRasterOps flag named with them is set.

        // Seed of the stochastic moment rounding, normally the optimizer step (lazy_adam).
        std::uint32_t step_seed = 0;
        LazyRows lazy_geometry; // sh0 and rotation share one tag (lazy_adam)
        LazyRows lazy_sh_rest;  // (lazy_adam)
        // sh_rest_reg_weight grows with the SH band (sh_rest_band_weights).
        bool sh_rest_band_weighted = false;
        // Depth and normal gradients move only the mean depth and the rotation, never opacity, footprint or
        // camera (value_only_geometry_grad).
        bool value_only_geometry_grad = false;
        // Entropy penalty on the opacity of rows this view reached (opacity_entropy). visibility_weight is this
        // view's coverage, Float32 [N]; invalid: the coverage row of the densification output.
        float opacity_entropy_weight = 0.f;
        Tensor visibility_weight;
        // Optional UInt8 [N] LidarSplatMasks::zone_flags. They scale the geometry steps, the opacity entropy
        // and the sky term of each splat (splat_zones).
        Tensor splat_zones;
        // The rasterizer's far plane for the ray-depth step, world units (ray_depth_far_limit).
        float ray_depth_far_limit = 0.f;
        MrnfFold fold;            // (fused_mrnf)
        MrnfNoise noise;          // (fused_mrnf)
        ShapeClamp clamp;         // (shape_clamp)
        SkyNullspace sky;         // (sky_nullspace)
        DepthCoherence coherence; // (depth_coherence)
        // Called once by a successful backward while the frame is still live, with the rows the view projected,
        // UInt32 [n], and whether fold and noise were applied. The tensor is valid only during the call
        // (visible_rows).
        std::function<void(In rows, bool fused_mrnf_applied)> on_visible_rows;
    };

    struct RasterResult {
        enum class Code { Success,
                          Pending,
                          CapacityOverflow,
                          ResourceExhausted,
                          InstanceOverflow,
                          Failed };
        Code code = Code::Failed;
        bool has_work = false;
        std::string_view message;
    };

    struct FastSaved {
        State backend;
    };

    struct FastRasterOps {
        State (*create)();
        // The backward implements BackwardAdam::color_variance_weight.
        bool color_variance = false;
        bool camera_gradient = false;

        RasterResult (*forward)(
            FastSaved&, const SplatInputs&, In view, In camera_position,
            In bg_color, In bg_image, const FastParams&,
            const RenderOutputs&, Out max_screen_share);

        void (*backward)(
            FastSaved&, const RenderGradients&,
            Out densification, In error_map, In edge_map, Out edge_scores,
            const BackwardAdam&, DensificationType);

        void (*release)(FastSaved&) noexcept;
        void (*warmup)();

        // Rasterizer-owned VRAM rows. Image and alpha are the bound outputs.
        void (*record_vram)(
            const FastSaved&, In image, In alpha,
            bool run_gaussian_backward, size_t num_primitives);
        // Drops cached output tensors. The live forward frame stays owned by release.
        void (*release_caches)(FastSaved&) noexcept;

        // Backends with a GPU-valid speculative forward may defer capacity
        // validation until immediately before the step's persistent commit.
        // A CapacityOverflow result means the attempted raster/backward was a
        // device-side no-op and the same step must be replayed.
        void (*set_deferred_count)(FastSaved&, bool) = nullptr;
        RasterResult (*resolve_deferred_count)(FastSaved&, bool wait) = nullptr;
        void (*set_instance_capacity_for_testing)(FastSaved&, uint32_t) = nullptr;

        // Adds the live forward frame's POPSpa removal energy, the sum over pixels of
        // |T * alpha * (color - color behind)|^2, into scores ([N, 8], the PopspaOps
        // encoding). The frame stays live; backward or release still follows.
        void (*pop_scores)(const FastSaved&, In bg_color, In bg_image, Out scores) = nullptr;
        StepScratchAllocator (*begin_loss_phase)(FastSaved&) = nullptr;

        // What this backend implements. While a flag is false the caller leaves the fields it covers at their
        // defaults and the backend asserts that. Nothing is ignored silently.
        bool native_lens = false;              // FastParams::lens
        bool surface_depth = false;            // FastParams::surface_depth
        bool radial_sort = false;              // FastParams::radial_sort
        bool lazy_adam = false;                // BackwardAdam::step_seed, lazy_geometry, lazy_sh_rest; settle_lazy
        bool fused_mrnf = false;               // BackwardAdam::fold, noise; BackwardAdamParam::hold_invisible
        bool shape_clamp = false;              // BackwardAdam::clamp
        bool sky_nullspace = false;            // BackwardAdam::sky
        bool depth_coherence = false;          // BackwardAdam::coherence
        bool visible_rows = false;             // BackwardAdam::on_visible_rows
        bool sh_rest_band_weights = false;     // BackwardAdam::sh_rest_band_weighted
        bool value_only_geometry_grad = false; // BackwardAdam::value_only_geometry_grad
        bool opacity_entropy = false;          // BackwardAdam::opacity_entropy_weight, visibility_weight
        bool splat_zones = false;              // BackwardAdam::splat_zones
        bool ray_depth_far_limit = false;      // BackwardAdam::ray_depth_far_limit

        // Settles every row of lazy_geometry and lazy_sh_rest up to their current_step, including the pull of
        // dc_reg_weight and sh_rest_reg_weight the skipped steps owe. AdamOps::settle and settle_sh have no
        // regularizers, so rows this backward left behind are settled here. Set with lazy_adam.
        void (*settle_lazy)(const BackwardAdam&, const ShParams&) = nullptr;

        // Bytes begin_loss_phase can hand out for the live forward frame.
        size_t (*loss_phase_available_bytes)(const FastSaved&) = nullptr;
    };

} // namespace lfs::gpu_ops
