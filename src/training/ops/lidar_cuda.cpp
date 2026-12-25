/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/lidar_cuda.hpp"

#include "core/tensor_cuda_interop.hpp"
#include "training/kernels/lidar/lidar_mono_fusion.hpp"
#include "training/kernels/lidar/lidar_prior_projector.hpp"

namespace lfs::training {
    namespace {
        using namespace lfs::gpu_ops;
        using Cameras = std::span<const std::shared_ptr<core::Camera>>;

        struct LidarState final : BackendState {
            LidarPriorProjector projector;
        };

        LidarPriorProjector& native(BackendState& state) { return static_cast<LidarState&>(state).projector; }
        const LidarPriorProjector& native(const BackendState& state) {
            return static_cast<const LidarState&>(state).projector;
        }

        State create() { return std::make_unique<LidarState>(); }

        bool initialize(BackendState& state, In points, In normals, In reflectivity, const LidarConfig& config) {
            return native(state).initialize(points, normals,
                                            {.radius_scale = config.radius_scale,
                                             .min_radius = config.min_radius,
                                             .max_radius = config.max_radius,
                                             .min_depth = config.min_depth,
                                             .max_depth = config.max_depth,
                                             .min_view_cos = config.min_view_cos,
                                             .max_splat_px = config.max_splat_px,
                                             .min_planarity = config.min_planarity,
                                             .full_planarity = config.full_planarity,
                                             .retroreflector_threshold = config.retroreflector_threshold,
                                             .zero_intensity_planarity_guard = config.zero_intensity_planarity_guard,
                                             .native_lens_domain = config.native_lens_domain,
                                             .compact_voxel_hash = config.compact_voxel_hash},
                                            reflectivity);
        }

        LidarInfo info(const BackendState& state) {
            const auto& projector = native(state);
            return {.points = projector.point_count(),
                    .fine_surfels = projector.fine_surfel_count(),
                    .coarse_surfels = projector.coarse_surfel_count(),
                    .bridge_surfels = projector.bridge_surfel_count(),
                    .visual_points = projector.visual_support_point_count(),
                    .hash_overflow = projector.voxel_hash_overflow_count(),
                    .fine_voxel_size = projector.fine_voxel_size(),
                    .coarse_voxel_size = projector.coarse_voxel_size(),
                    .median_depth_floor = projector.median_depth_floor(),
                    .oriented_normals = projector.has_oriented_normals(),
                    .support_shell = projector.has_support_shell(),
                    .solid_field = projector.has_solid_field()};
        }

        LidarSplatMasks& splat_masks(BackendState& state) { return native(state).splat_masks(); }

        Tensor borrow_scratch(BackendState& state, const size_t offset, const core::TensorShape& shape) {
            return native(state).borrow_projection_scratch(offset, shape, core::getCurrentCUDAStream());
        }

        size_t set_camera_corridor(BackendState& state, const Cameras cameras, const float safety_fraction,
                                   const float max_radius, const float min_lidar_distance, const float dedup_spacing) {
            return native(state).set_camera_corridor(cameras, safety_fraction, max_radius, min_lidar_distance,
                                                     dedup_spacing, core::getCurrentCUDAStream());
        }

        size_t build_solid_field(BackendState& state, const Cameras cameras, const int max_views, const int max_dim) {
            return native(state).build_solid_field(cameras, core::getCurrentCUDAStream(), max_views, max_dim);
        }

        size_t add_visual_support(BackendState& state, In points) {
            return native(state).add_visual_support_points(points, core::getCurrentCUDAStream());
        }

        bool project(BackendState& state, const core::Camera& camera, const LidarTile& tile, Out depth,
                     Tensor* const normal, Tensor* const normal_confidence) {
            return native(state).project(camera, tile.tile.w, tile.tile.h, depth, normal, core::getCurrentCUDAStream(),
                                         tile.tile_x, tile.tile_y, tile.full.w, tile.full.h, normal_confidence);
        }

        bool project_solid_labels(BackendState& state, const core::Camera& camera, const LidarTile& tile,
                                  const std::array<float, 3> up, In photo, const LidarSolidLabels& labels) {
            return native(state).project_solid_labels(
                camera, tile.tile.w, tile.tile.h, up, labels.foreground, labels.backward_mask, labels.behind_porous,
                labels.solid_depth, core::getCurrentCUDAStream(), tile.tile_x, tile.tile_y, photo, tile.full.w,
                tile.full.h);
        }

        bool project_solid_depth(BackendState& state, const core::Camera& camera, const LidarTile& tile,
                                 Out solid_depth) {
            return native(state).project_solid_depth_only(camera, tile.tile.w, tile.tile.h, solid_depth,
                                                          core::getCurrentCUDAStream(), tile.tile_x, tile.tile_y,
                                                          tile.full.w, tile.full.h);
        }

        bool foreground_sky_mask(BackendState& state, const core::Camera& camera, const LidarTile& tile,
                                 const std::array<float, 3> up, In photo, Out mask) {
            return native(state).build_foreground_sky_mask(camera, tile.tile.w, tile.tile.h, up, mask,
                                                           core::getCurrentCUDAStream(), tile.tile_x, tile.tile_y,
                                                           photo, tile.full.w, tile.full.h);
        }

        ShellAdamParam native(const LidarMoments& moments, const size_t rows) {
            if (moments.bits == 0 || !moments.packed.is_valid())
                return {};
            auto packed = moments.packed;
            auto bounds = moments.bounds;
            return {.packed = static_cast<uint8_t*>(packed.data_ptr()),
                    .bounds = bounds.is_valid() ? bounds.ptr<float>() : nullptr,
                    .joint_bits = moments.bits,
                    .num_rows = rows};
        }

        size_t enforce_shell(BackendState& state, Out means, Out raw_opacity, Out raw_scales, Out raw_rotations,
                             In frozen, In deleted, const LidarShell& shell, const bool count) {
            const auto rows = [](const LidarMoments& moments) {
                return moments.packed.is_valid() ? static_cast<size_t>(moments.packed.shape()[0]) : size_t{0};
            };
            const ShellAdamState moments{.means = native(shell.means, rows(shell.means)),
                                         .scaling = native(shell.scaling, rows(shell.scaling)),
                                         .rotation = native(shell.rotation, rows(shell.rotation)),
                                         .opacity = native(shell.opacity, rows(shell.opacity))};
            return native(state).enforce_support_shell(
                means, raw_opacity, raw_scales, raw_rotations, frozen, deleted, shell.allow_distant_sky,
                core::getCurrentCUDAStream(), shell.project_surface, count, moments, shell.max_flatness, shell.up,
                shell.floater_only);
        }

        size_t sweep_freespace(BackendState& state, const Cameras cameras, In means, Out raw_opacity, In frozen,
                               In deleted, Tensor* const raw_scales, const Tensor* const raw_rotations,
                               const LidarSweep& sweep) {
            return native(state).sweep_freespace_floaters(
                cameras, means, raw_opacity, frozen, deleted, sweep.max_views, sweep.max_dim, sweep.min_violations,
                sweep.logit_penalty, core::getCurrentCUDAStream(), raw_scales, raw_rotations, sweep.up,
                sweep.virtual_raised, sweep.carve_opaque, sweep.max_logit);
        }

        void reset_freespace(BackendState& state) {
            native(state).reset_freespace_counters(core::getCurrentCUDAStream());
        }

        void vote_transients(BackendState& state, const core::Camera& camera, const LidarTile& tile,
                             const std::array<float, 3> up, const LidarSkyPhoto& sky) {
            const auto stream = core::getCurrentCUDAStream();
            if (sky.exposure.is_valid())
                sky.exposure.sync_to_stream(stream);
            native(state).accumulate_transient_sky_evidence(
                camera, tile.tile.w, tile.tile.h, up, sky.photo, sky.sky_coefficients, sky.sky_degree,
                sky.exposure.is_valid() ? sky.exposure.ptr<float>() : nullptr, sky.mask, sky.lidar_depth, stream,
                tile.tile_x, tile.tile_y, tile.full.w, tile.full.h);
        }

        size_t finalize_transients(BackendState& state) {
            return native(state).finalize_transient_voxels(core::getCurrentCUDAStream());
        }

        void release_transients(BackendState& state) { native(state).release_transient_evidence(); }

        LidarNoReturn no_return_fraction(BackendState& state, const Cameras cameras, const LidarNoReturnParams& params) {
            const auto stats = native(state).measure_no_return_fraction(
                cameras, params.apply_ignore_masks, params.resize_factor, params.max_width, params.invert_masks,
                params.mask_threshold, core::getCurrentCUDAStream(), params.max_views, params.max_dim, params.up);
            return {.fraction = stats.no_return_fraction,
                    .max_view_fraction = stats.max_view_no_return_fraction,
                    .valid_pixels = stats.total_valid_pixels,
                    .views = stats.views_sampled};
        }

        void foreground_seal(In solid_depth, In foreground, In backward_mask, Out seal, Out seal_depth) {
            LidarPriorProjector::build_foreground_seal_mask(solid_depth, foreground, backward_mask, seal, seal_depth,
                                                            core::getCurrentCUDAStream());
        }

        void apply_ignore_mask(In mask, const bool segment_and_ignore, Tensor* const backward_mask,
                               Tensor* const seal_depth, Tensor* const solid_depth) {
            LidarPriorProjector::apply_ignore_mask_to_sky_and_seal_maps(
                mask, segment_and_ignore, backward_mask, seal_depth, solid_depth, core::getCurrentCUDAStream());
        }

        void solid_hole_error(In alpha, In solid_depth, In foreground, In valid, In roi, Out error_map,
                              const float gain) {
            LidarPriorProjector::add_solid_hole_error_boost(
                alpha, solid_depth, foreground, error_map, gain, core::getCurrentCUDAStream(),
                valid.is_valid() ? &valid : nullptr, roi.is_valid() ? &roi : nullptr);
        }

        LidarMonoDepthFusionConfig native(const LidarMonoDepth& config) {
            return {.mono_weight_scale = config.weight,
                    .edge_rel_thresh = config.edge_threshold,
                    .sky_erode_radius = config.sky_erode,
                    .mask_erode_radius = config.mask_erode,
                    .min_depth_m = config.min_depth,
                    .max_depth_m = config.max_depth,
                    .far_taper_m = config.far_taper,
                    .min_anchor_corr = config.min_correlation,
                    .min_anchor_inliers = config.min_inliers};
        }

        const float* weight_on(In weight, const cudaStream_t stream) {
            if (!weight.is_valid())
                return nullptr;
            weight.sync_to_stream(stream);
            return weight.ptr<float>();
        }

        kernels::DepthAnchor fit_mono_depth(In lidar_depth, In mono_depth, In weight, const LidarMonoDepth& config) {
            const auto stream = core::getCurrentCUDAStream();
            return fit_lidar_mono_depth_anchor(lidar_depth, mono_depth, native(config), stream,
                                               weight_on(weight, stream));
        }

        void fuse_mono_depth(In lidar_depth, In mono_depth, In weight, const kernels::DepthAnchor& anchor, Out depth,
                             Out depth_weight, const LidarMonoDepth& config) {
            const auto stream = core::getCurrentCUDAStream();
            fuse_lidar_mono_depth(lidar_depth, mono_depth, weight_on(weight, stream), anchor, depth, depth_weight,
                                  native(config), stream);
        }

        std::pair<float, int> mono_normal_alignment(In lidar_normal, In mono_normal, In weight,
                                                    const float min_prior_norm) {
            const auto stream = core::getCurrentCUDAStream();
            return measure_lidar_mono_normal_alignment(lidar_normal, mono_normal, min_prior_norm, stream,
                                                       weight_on(weight, stream));
        }

        void fuse_mono_normals(In lidar_normal, In lidar_confidence, In mono_normal, In mono_depth, In weight,
                               Out normal, Out normal_weight, const LidarMonoNormal& config) {
            const auto stream = core::getCurrentCUDAStream();
            fuse_lidar_mono_normals(lidar_normal, mono_normal, mono_depth, weight_on(weight, stream), normal,
                                    normal_weight,
                                    {.mono_weight_scale = config.weight,
                                     .edge_rel_thresh = config.edge_threshold,
                                     .mask_erode_radius = config.mask_erode,
                                     .min_prior_norm = config.min_prior_norm,
                                     .min_alignment_cos = config.min_alignment_cos},
                                    stream, weight_on(lidar_confidence, stream));
        }

        void refine_sky_mask(In mono_depth, Out backward_mask, const int erode) {
            refine_sky_bwd_mask_with_mono_depth(mono_depth, backward_mask, erode, core::getCurrentCUDAStream());
        }

        const LidarOps kCudaLidarOps{
            .create = create,
            .initialize = initialize,
            .info = info,
            .splat_masks = splat_masks,
            .borrow_scratch = borrow_scratch,
            .set_camera_corridor = set_camera_corridor,
            .build_solid_field = build_solid_field,
            .add_visual_support = add_visual_support,
            .project = project,
            .project_solid_labels = project_solid_labels,
            .project_solid_depth = project_solid_depth,
            .foreground_sky_mask = foreground_sky_mask,
            .enforce_shell = enforce_shell,
            .sweep_freespace = sweep_freespace,
            .reset_freespace = reset_freespace,
            .vote_transients = vote_transients,
            .finalize_transients = finalize_transients,
            .release_transients = release_transients,
            .no_return_fraction = no_return_fraction,
            .foreground_seal = foreground_seal,
            .apply_ignore_mask = apply_ignore_mask,
            .solid_hole_error = solid_hole_error,
            .fit_mono_depth = fit_mono_depth,
            .fuse_mono_depth = fuse_mono_depth,
            .mono_normal_alignment = mono_normal_alignment,
            .fuse_mono_normals = fuse_mono_normals,
            .refine_sky_mask = refine_sky_mask,
        };
    } // namespace

    const LidarOps& cuda_lidar_ops() {
        return kCudaLidarOps;
    }
} // namespace lfs::training
