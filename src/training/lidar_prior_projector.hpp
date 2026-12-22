/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/tensor.hpp"
#include <array>
#include <cstddef>
#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace lfs::training {

    struct LidarPriorProjectorConfig {
        float radius_scale = 1.05f;
        float min_radius = 0.018f;
        float max_radius = 0.25f;
        float min_depth = 0.30f;
        float max_depth = 60.0f;
        float min_view_cos = 0.22f;
        int max_splat_px = 14;
        // Planarity gating on normal supervision (Demantke 2D planarity gate + flatness score from kNN PCA).
        // Points below min_planarity (e.g. dense foliage/bushes/branches) still contribute metric depth
        // but zero normal supervision. Set min_planarity <= 0 to disable planarity gating.
        float min_planarity = 0.65f;
        float full_planarity = 0.85f;
        // Optional reflectivity confidence guard when normalized [0, 1] LiDAR reflectivity is present:
        // saturated retroreflectors (>= retroreflector_threshold) and zero-return edge ghosts
        // (<= 0 at planarity < zero_intensity_planarity_guard) are excluded from planar solid-field
        // masonry classification and normal supervision, while matte returns in (0, threshold) stay bit-identical.
        float retroreflector_threshold = 0.98f;
        float zero_intensity_planarity_guard = 0.75f;
        bool native_lens_domain = false;
        bool compact_voxel_hash = true;
    };

    struct ShellAdamParam {
        uint8_t* packed = nullptr;
        float* bounds = nullptr;
        int joint_bits = 0;
        size_t num_rows = 0;
    };

    struct ShellAdamState {
        ShellAdamParam means;
        ShellAdamParam scaling;
        ShellAdamParam rotation;
        ShellAdamParam opacity;
    };

    // GPU ray-plane z-buffered surfel projector that synthesizes per-view metric LiDAR
    // depth maps ([H, W] float32, meters; 0 = uncovered) and OpenCV camera-space unit
    // normal maps ([3, H, W] float32, camera-facing; 0 = uncovered) directly from a
    // seed LiDAR point cloud (positions + optional normals).
    class LidarPriorProjector {
    public:
        using Config = LidarPriorProjectorConfig;

        LidarPriorProjector() = default;

        // Initializes GPU surfel buffers from the seed point cloud. Local kNN PCA computes
        // clean geometric normals and local planarity; when `normals` is provided, its sign
        // orients the PCA normals toward the LiDAR viewpoint. Optional `reflectivity` ([N] float32
        // normalized in [0, 1]) guards planar solid-field classification against saturated
        // retroreflectors and zero-return edge ghosts.
        bool initialize(const core::Tensor& means,
                        const core::Tensor& normals,
                        const Config& config = Config{},
                        const core::Tensor& reflectivity = {});

        [[nodiscard]] bool valid() const noexcept { return count_ > 0; }
        [[nodiscard]] size_t point_count() const noexcept { return count_; }
        [[nodiscard]] size_t fine_hash_capacity() const noexcept { return fine_voxel_keys_.numel(); }
        [[nodiscard]] size_t coarse_hash_capacity() const noexcept { return coarse_voxel_keys_.numel(); }
        [[nodiscard]] bool has_sweep_buffers() const noexcept {
            return sweep_w_ != 0 || sweep_h_ != 0 || sweep_zbuf_u32_.is_valid() || sweep_zbuf_max_u32_.is_valid() ||
                   sweep_zbuf_solid_u32_.is_valid() || sweep_depth_.is_valid() || sweep_max_depth_.is_valid() ||
                   sweep_solid_depth_.is_valid();
        }
        [[nodiscard]] bool has_freespace_buffers() const noexcept {
            return fs_violations_.is_valid() || fs_surface_hit_.is_valid() || fs_occluded_.is_valid() ||
                   fs_open_.is_valid() || fs_virt_violations_.is_valid() || fs_lobe_violations_.is_valid();
        }
        [[nodiscard]] bool has_oriented_normals() const noexcept { return oriented_normals_; }
        [[nodiscard]] bool has_reflectivity() const noexcept { return reflectivity_.is_valid(); }
        [[nodiscard]] float median_depth_floor() const noexcept { return default_depth_floor_; }

        // Projects the LiDAR surfel cloud into `cam` at render size (width, height),
        // writing metric depth to `depth_out` ([H, W] CUDA float32) and optionally camera-facing
        // unit normals to `normal_out` ([3, H, W] CUDA float32).
        // Returns true if projection executed; uncovered pixels are 0.
        bool project(const core::Camera& cam,
                     int width,
                     int height,
                     core::Tensor& depth_out,
                     core::Tensor* normal_out,
                     cudaStream_t stream = nullptr,
                     int tile_x_offset = 0,
                     int tile_y_offset = 0,
                     int full_width = 0,
                     int full_height = 0,
                     core::Tensor* normal_confidence_out = nullptr);

        bool project(const core::Camera& cam,
                     int width,
                     int height,
                     core::Tensor& depth_out,
                     core::Tensor& normal_out,
                     cudaStream_t stream = nullptr,
                     int tile_x_offset = 0,
                     int tile_y_offset = 0,
                     int full_width = 0,
                     int full_height = 0,
                     core::Tensor* normal_confidence_out = nullptr) {
            return project(cam, width, height, depth_out, &normal_out, stream,
                           tile_x_offset, tile_y_offset, full_width, full_height,
                           normal_confidence_out);
        }

        // Borrows a contiguous Float32 sub-view of `projection_scratch_` at float offset
        // `offset_floats` when the scratch buffer is already allocated with sufficient capacity.
        // Callers must guarantee lifetime disjointness from any projection call.
        [[nodiscard]] core::Tensor borrow_projection_scratch(size_t offset_floats,
                                                             const core::TensorShape& shape,
                                                             cudaStream_t stream = nullptr);

        // Projects front-most metric LiDAR depth only ([H, W] CUDA float32; 0 = uncovered)
        // using a fast single-pass Z-buffer splat (used by multi-view free-space sweeps).
        // When `max_near_splat_radius > 0`, near points (d <= `near_max_dist`) are capped to
        // `max_near_splat_radius` so thin bar gaps stay open during pass-through detection;
        // when `max_depth_out` is non-null, also records per-pixel farthest LiDAR depth.
        bool project_depth_only(const core::Camera& cam,
                                int width,
                                int height,
                                core::Tensor& depth_out,
                                cudaStream_t stream = nullptr,
                                int tile_x_offset = 0,
                                int tile_y_offset = 0,
                                float max_near_splat_radius = 0.0f,
                                float near_max_dist = 0.0f,
                                core::Tensor* max_depth_out = nullptr,
                                float radius_mult = 0.50f,
                                core::Tensor* solid_depth_out = nullptr,
                                int full_width = 0,
                                int full_height = 0);

        // Builds LiDAR-verified clear corridor bubbles around training camera centers AND
        // anchors for the 2-level (near/far) 3D LiDAR occupancy support shell.
        // For each deduplicated camera center C_k, computes nearest LiDAR surface distance d_k
        // and sets bubble radius r_k = min(max_radius, safety_fraction * d_k) when
        // d_k >= min_lidar_distance (otherwise inactive). Guaranteed not to touch LiDAR surfaces.
        size_t set_camera_corridor(std::span<const std::shared_ptr<core::Camera>> cameras,
                                   float safety_fraction = 0.70f,
                                   float max_radius = 0.80f,
                                   float min_lidar_distance = 0.25f,
                                   float dedup_spacing = 0.10f,
                                   cudaStream_t stream = nullptr);

        // Builds the compact LiDAR Solid Field (LSF) extending the existing fine surfel hash:
        // classifies each fine voxel as SOLID (planar/corner/vault masonry) vs POROUS/THIN
        // (foliage, iron gate bars, spokes) via 5x5x5 coplanar tangent-isotropy + multi-view
        // ray pass-through rejection, and constructs a 0.50m planar bridge hash for safe
        // near-zone LiDAR shadow-dropout bridging.
        size_t build_solid_field(std::span<const std::shared_ptr<core::Camera>> cameras,
                                 cudaStream_t stream = nullptr,
                                 int max_views = 160,
                                 int max_sweep_dim = 960);

        // Accumulates per-voxel sky-see-through evidence for candidate transient dynamic LiDAR
        // voxels (voxels with measured static LiDAR behind them in >=3 views that project onto
        // pure smooth sky matching the exposure-adjusted SH3 skybox above the horizon).
        void accumulate_transient_sky_evidence(const core::Camera& cam,
                                               int width,
                                               int height,
                                               const std::array<float, 3>& up_axis,
                                               const core::Tensor& photo_chw,
                                               const core::Tensor& sky_sh_coeffs,
                                               int sky_sh_degree,
                                               const float* exposure_ev_ptr,
                                               const core::Tensor& mask,
                                               const core::Tensor& lidar_depth,
                                               cudaStream_t stream = nullptr,
                                               int tile_x_offset = 0,
                                               int tile_y_offset = 0,
                                               int full_width = 0,
                                               int full_height = 0);

        // Marks transient dynamic LiDAR voxels (moving vehicles/pedestrians baked into points3D)
        // as kSolidTransient, revokes their raw subvoxel immunity, excludes their points from
        // future depth/solid projection, and rebuilds the bridge hash. Returns total transient voxels.
        size_t finalize_transient_voxels(cudaStream_t stream = nullptr);

        // Releases transient sky-see-through evidence counters and fine-voxel reverse keys
        // once the transient-detection window has permanently ended.
        void release_transient_evidence();

        // Evaluates the analytic signed distance phi(x) of the LiDAR Solid Field at query points
        // `points` ([Q, 3] CUDA float32), writing signed distance to `phi_out` ([Q] float32) and
        // validity mask to `valid_out` ([Q] uint8: 1 if within 3x3x3 SOLID voxel neighborhood).
        bool query_solid_phi(const core::Tensor& points,
                             core::Tensor& phi_out,
                             core::Tensor& valid_out,
                             cudaStream_t stream = nullptr) const;

        // Hard-enforces the laser-anchored GPU 3D LiDAR occupancy support shell, endpoint-checked
        // tangent scale clamping, GPU LidarSurfelField surface/normal-cone projection, optional
        // planarity-gated flatness enforcement, and camera-corridor clear bubbles:
        // - Any Gaussian inside a LiDAR-verified camera bubble or outside the LiDAR support shell
        //   (fine Euclidean shell in near-field <= 6m, coarse Euclidean shell beyond 6m) is hard-killed
        //   (`raw_op = -10`). Only when `allow_distant_sky` is true (no active skybox) are points beyond
        //   the scene bounding sphere preserved for a splat sky dome.
        // - Any Gaussian whose `±2.5σ` visible extent protrudes outside the LiDAR shell has its
        //   protruding scale clamped cleanly back inside the shell (both near-field and mid/far-field).
        // - When `project_surface` is true, planar near-field surfels (coherence-weighted planarity
        //   >= 0.65) have their normal offset clamped to the denoised laser plane band and their
        //   thin-axis normal clamped inside a planarity-adaptive cone around the local LiDAR normal.
        // - When `max_flatness_ratio` is in (0, 1), planar surfels are flattened to `max_flatness_ratio`
        //   while non-planar regions (foliage, carvings) keep a relaxed ratio so 3D detail stays crisp.
        // - Pass `readback_count = false` on hot periodic training calls for zero-sync GPU execution.
        // - When `floater_only_mode` is true (Phase 2 MRNF release), camera-corridor bubbles,
        //   transient sky ghosts, and front-of-wall puffs are still hard-killed while unmeasured
        //   surfaces (water, glass, overhangs) and planar positions/scales/flatness are released
        //   to full 3D MRNF freedom.
        size_t enforce_support_shell(core::Tensor& means,
                                     core::Tensor& raw_opacities,
                                     core::Tensor& scaling_raw,
                                     core::Tensor& rotations_raw,
                                     const core::Tensor& frozen_mask,
                                     const core::Tensor& deleted_mask,
                                     bool allow_distant_sky = false,
                                     cudaStream_t stream = nullptr,
                                     bool project_surface = true,
                                     bool readback_count = false,
                                     const ShellAdamState& adam_state = {},
                                     float max_flatness_ratio = 0.0f,
                                     std::array<float, 3> up_axis = {0.0f, 0.0f, 0.0f},
                                     bool floater_only_mode = false);

        // Registers verified 3D visual-only Zone-B support points (from SLAM visual landmarks)
        // into the separate 0.25m visual support hash.
        // Never touches the LiDAR fine/coarse/solid/bridge hashes or depth/normal supervision.
        size_t add_visual_support_points(const core::Tensor& points, cudaStream_t stream = nullptr);

        // Builds a per-view [H, W] UInt8 forward skybox keep mask strictly for verified solid
        // interiors without porous foreground in front (solid_depth > 0.25m && behind_porous == 0)
        // plus enclosed solid dropout holes (fg_render == 254, e.g. dark fresco vaults).
        // Leaves 100% of porous foliage, iron bars, hedges, boundary rims, and far below-horizon
        // street ends at 0 so they composite smoothly over the skybox without random-noise static.
        static void build_solid_only_sky_mask(const core::Tensor& solid_depth,
                                              const core::Tensor& fg_render_mask,
                                              const core::Tensor& behind_porous_mask,
                                              core::Tensor& out_mask,
                                              cudaStream_t stream = nullptr);

        // Builds unified per-view foreground random-bg sealing mask [H, W] UInt8 and
        // completeness sentinel depth map [H, W] Float32:
        // - Measured solid depth (> 0.25m): kept as positive depth (band-restricted opacity pull)
        // - Eroded depth-less foreground (fg_render >= 254 away from sky boundary by >= 2px:
        //   grazing ground/cobblestones, parapet shadows, water, dark alcoves, far buildings):
        //   sealed with random bg (255) and tagged -1.0f (depth-unrestricted opacity pull -> 0.995)
        // - Eroded interior verified open sky (fg_bwd == 0 across 5x5): unsealed (0) and tagged -2.0f
        // - Sky silhouettes and porous-against-sky edges: unsealed (0) and tagged 0.0f (neutral).
        static void build_foreground_seal_mask(const core::Tensor& solid_depth,
                                               const core::Tensor& fg_render_mask,
                                               const core::Tensor& fg_bwd_mask,
                                               core::Tensor& out_seal_mask,
                                               core::Tensor& out_seal_depth,
                                               cudaStream_t stream = nullptr);

        struct EnclosureStats {
            float no_return_fraction = 1.0f;
            float max_view_no_return_fraction = 1.0f;
            size_t total_valid_pixels = 0;
            size_t views_sampled = 0; // Informative views (>= 1000 valid pixels)
        };

        // Measures pooled and worst-view fractions of valid (in-FOV, unmasked) pixels lacking any
        // LiDAR return across up to `max_views` cameras (sampled via golden-ratio low-discrepancy
        // order plus the most upward-tilted cameras when `up_axis` is provided) scaled to at most
        // `max_dim` on the longer side.
        EnclosureStats measure_no_return_fraction(std::span<const std::shared_ptr<core::Camera>> cameras,
                                                  bool apply_ignore_masks = false,
                                                  int resize_factor = 1,
                                                  int max_width = 3840,
                                                  bool invert_masks = false,
                                                  float mask_threshold = 0.5f,
                                                  cudaStream_t stream = nullptr,
                                                  int max_views = 48,
                                                  int max_dim = 480,
                                                  const std::array<float, 3>* up_axis = nullptr);

        // Gates per-view sky backward masks and seal/solid depth maps against an ignored-pixel
        // user mask: on ignored pixels, sets fg_bwd_mask to 255 (blocks skybox backward, sky
        // nullspace carving, and sky-floater votes) and zeroes seal_depth / solid_depth so
        // ignored pixels never seal, sky-carve, or receive solid-hole error boosts.
        static void apply_ignore_mask_to_sky_and_seal_maps(const core::Tensor& mask,
                                                           bool segment_and_ignore,
                                                           core::Tensor* fg_bwd_mask,
                                                           core::Tensor* seal_depth,
                                                           core::Tensor* solid_depth,
                                                           cudaStream_t stream = nullptr);

        [[nodiscard]] bool has_support_shell() const noexcept { return fine_hash_mask_ > 0; }
        [[nodiscard]] size_t visual_support_point_count() const noexcept { return visual_point_count_; }
        [[nodiscard]] bool has_solid_field() const noexcept {
            return fine_solid_.is_valid() && num_fine_surfels_ > 0;
        }
        [[nodiscard]] size_t fine_surfel_count() const noexcept { return num_fine_surfels_; }
        [[nodiscard]] size_t coarse_surfel_count() const noexcept { return num_coarse_surfels_; }
        [[nodiscard]] size_t bridge_surfel_count() const noexcept { return num_bridge_surfels_; }
        [[nodiscard]] size_t voxel_hash_overflow_count() const noexcept { return voxel_hash_overflow_count_; }
        [[nodiscard]] float fine_voxel_size() const noexcept { return fine_voxel_size_; }
        [[nodiscard]] float coarse_voxel_size() const noexcept { return coarse_voxel_size_; }
        [[nodiscard]] const core::Tensor& lidar_core_mask() const noexcept { return lidar_core_mask_; }
        [[nodiscard]] const core::Tensor& raw_support_mask() const noexcept { return raw_support_mask_; }
        [[nodiscard]] const core::Tensor& solid_band_mask() const noexcept { return solid_band_mask_; }
        [[nodiscard]] const core::Tensor& bridge_candidate_mask() const noexcept { return bridge_candidate_mask_; }
        [[nodiscard]] const core::Tensor& flat_class_mask() const noexcept { return flat_class_mask_; }
        [[nodiscard]] const core::Tensor& planar_surfel_mask() const noexcept { return planar_surfel_mask_; }
        [[nodiscard]] const core::Tensor& zone_b_supported_mask() const noexcept { return zone_b_supported_mask_; }
        [[nodiscard]] const core::Tensor& splat_zone_flags() const noexcept { return splat_zone_flags_; }

        // Visits every contiguous per-splat classification mask whose row count matches `expected_n`
        // (used by Morton reordering so per-splat masks stay aligned with permuted rows).
        void for_each_splat_mask(const std::function<void(core::Tensor&)>& visit, size_t expected_n);
        [[nodiscard]] const core::Tensor& point_solid_mask() const noexcept { return point_solid_; }
        [[nodiscard]] static int scaled_max_splat_px(int base_max_splat_px, float f_eff) noexcept;
        [[nodiscard]] static int scaled_erosion_px(float f_eff) noexcept;

        // Deterministic multi-view GPU free-space carving sweep across `cameras` plus
        // optional virtual raised equirectangular LiDAR poses (+1.5m / +3.0m along `up_axis`).
        // Also detects hidden-behind-LiDAR floaters (occluded >= 3, open == 0, surface == 0),
        // prunes low-opacity Zone-B outer haze (< 0.15), and halves major-axis lobes overhanging
        // into empty space when `scaling_raw` and `rotations_raw` are provided.
        size_t sweep_freespace_floaters(std::span<const std::shared_ptr<core::Camera>> cameras,
                                        const core::Tensor& means,
                                        core::Tensor& raw_opacities,
                                        const core::Tensor& frozen_mask,
                                        const core::Tensor& deleted_mask,
                                        int max_views = 240,
                                        int max_sweep_dim = 384,
                                        int min_violations = 3,
                                        float logit_penalty = 16.0f,
                                        cudaStream_t stream = nullptr,
                                        core::Tensor* scaling_raw = nullptr,
                                        const core::Tensor* rotations_raw = nullptr,
                                        std::array<float, 3> up_axis = {0.0f, -1.0f, 0.0f},
                                        bool enable_virtual_raised = false,
                                        bool carve_opaque = true,
                                        float max_logit_to_suppress = 10.0f);

        void reset_freespace_counters(cudaStream_t stream = nullptr);

        // Builds a per-view [H, W] UInt8 foreground-vs-sky mask for BackgroundSH training:
        //   255 = solid foreground (below horizontal plane OR inside closed angle-free LiDAR
        //         disc coverage) -> composited over random RGB background & zero skybox grad,
        //         forcing watertight alpha -> 1 on all walls, roads, curbs, and facades.
        //     0 = open sky (above horizon and outside LiDAR coverage) -> trains & renders skybox.
        bool build_foreground_sky_mask(const core::Camera& cam,
                                       int width,
                                       int height,
                                       const std::array<float, 3>& up_axis,
                                       core::Tensor& fg_mask_out,
                                       cudaStream_t stream = nullptr,
                                       int tile_x_offset = 0,
                                       int tile_y_offset = 0,
                                       const core::Tensor& photo_chw = {},
                                       int full_width = 0,
                                       int full_height = 0);

        // Projects per-view 4-class LiDAR Solid Field labels (SOLID_CLEAN / SOLID_BEHIND_POROUS /
        // POROUS / OPEN):
        // - `fg_render_mask_out` [H, W] UInt8: 255 on SOLID/below-horizon/non-sky, 254 on enclosed solid
        //   dropout holes (kept_share=1 in BackgroundSH), 0 on sky-verified POROUS/OPEN (renders skybox).
        // - `fg_sky_bwd_mask_out` [H, W] UInt8: 255 on SOLID/POROUS/below-horizon/non-sky (skybox grad=0),
        //   0 ONLY on photo-verified OPEN sky.
        // - `behind_porous_mask_out` [H, W] UInt8: 255 on SOLID_BEHIND_POROUS (zero kept_bg to black).
        // - `solid_depth_out` [H, W] Float32: eroded interior SOLID depth (0 elsewhere) for L_solid.
        bool project_solid_labels(const core::Camera& cam,
                                  int width,
                                  int height,
                                  const std::array<float, 3>& up_axis,
                                  core::Tensor& fg_render_mask_out,
                                  core::Tensor& fg_sky_bwd_mask_out,
                                  core::Tensor& behind_porous_mask_out,
                                  core::Tensor& solid_depth_out,
                                  cudaStream_t stream = nullptr,
                                  int tile_x_offset = 0,
                                  int tile_y_offset = 0,
                                  const core::Tensor& photo_chw = {},
                                  int full_width = 0,
                                  int full_height = 0);

        // Projects ONLY eroded interior SOLID surface depth ([H, W] Float32; 0 elsewhere),
        // bit-identical to `project_solid_labels`'s `solid_depth_out`, without splatting porous
        // or visual-barrier points or modifying foreground/sky label masks.
        bool project_solid_depth_only(const core::Camera& cam,
                                      int width,
                                      int height,
                                      core::Tensor& solid_depth_out,
                                      cudaStream_t stream = nullptr,
                                      int tile_x_offset = 0,
                                      int tile_y_offset = 0,
                                      int full_width = 0,
                                      int full_height = 0);

        // Adds `gamma * (1 - alpha) * valid_mask * roi_weight` into [H, W] float32 `error_map`
        // wherever `solid_depth > 0.25f` or `fg_render_mask == 254` (enclosed solid dropout hole)
        // so MRNF grows into dark/black-bg holes without weighting or squaring existing error values.
        static void add_solid_hole_error_boost(const core::Tensor& rendered_alpha,
                                               const core::Tensor& solid_depth,
                                               const core::Tensor& fg_render_mask,
                                               core::Tensor& error_map,
                                               float gamma = 0.25f,
                                               cudaStream_t stream = nullptr,
                                               const core::Tensor* valid_mask = nullptr,
                                               const core::Tensor* roi_weight = nullptr);

    private:
        void build_support_shell(cudaStream_t stream,
                                 const core::Tensor& linearity,
                                 const core::Tensor& major_axis);
        void rebuild_bridge_hash(cudaStream_t stream);
        [[nodiscard]] float* ensure_work_buffers(int width, int height, cudaStream_t stream);
        void ensure_sweep_buffers(int width, int height, cudaStream_t stream);
        void release_sweep_buffers();
        void ensure_freespace_buffers(size_t num_splats, cudaStream_t stream);
        void release_freespace_buffers();

        Config config_{};
        size_t count_ = 0;
        bool oriented_normals_ = false;
        float default_depth_floor_ = 0.25f;

        core::Tensor positions_;       // [M, 3] CUDA float32
        core::Tensor normals_;         // [M, 3] CUDA float32 (unit length, or 0 if invalid)
        core::Tensor reflectivity_;    // Optional [M] CUDA float32 normalized in [0, 1]
        core::Tensor planarity_;       // [M]    CUDA float32 (raw [0, 1] kNN PCA planarity)
        core::Tensor normal_weights_;  // [M]    CUDA float32 ([0, 1] planarity confidence)
        core::Tensor surfel_oriented_; // [M]    CUDA uint8 (1 if stored viewpoint-oriented normal was valid)
        core::Tensor radii_;           // [M]    CUDA float32 (world-space surfel disk radius)

        // 2-level GPU 3D LiDAR occupancy hash grid (near fine shell + mid/far coarse shell)
        // plus compacted GPU LidarSurfelField payloads indexed by occupied voxel slots.
        core::Tensor fine_voxel_keys_;          // [fine_cap]         int64 (reinterpreted uint64 keys)
        core::Tensor fine_voxel_payload_idx_;   // [fine_cap]         int32 (-1 = empty, else [0, num_fine_surfels_))
        core::Tensor fine_surfel_pos_;          // [num_fine_surfels_ * 4] float32 (cx, cy, cz, mean_spacing)
        core::Tensor fine_surfel_nrm_;          // [num_fine_surfels_ * 4] float32 (nx, ny, nz, coh_planarity)
        core::Tensor fine_surfel_line_;         // [num_fine_surfels_ * 4] float32 (dir.xyz, r_perp; w=0 if non-linear)
        core::Tensor fine_subvoxel_mask_;       // [num_fine_surfels_]     int64 (reinterpreted uint64 4x4x4 raw-point bits)
        core::Tensor fine_keys_by_vid_;         // [num_fine_surfels_]     int64 (packed voxel key per fine vid)
        core::Tensor fine_solid_;               // [num_fine_surfels_]     uint8 (0=porous, 1=+planar, 2=-planar, 3=corner, 4=transient)
        core::Tensor fine_has_behind_;          // [num_fine_surfels_]     uint8 (1 if >=3 views have static LiDAR behind voxel)
        core::Tensor fine_sky_vis_cnt_;         // [num_fine_surfels_]     int32 (above-horizon unoccluded views)
        core::Tensor fine_sky_see_through_cnt_; // [num_fine_surfels_]     int32 (views seeing uniform sky through voxel)
        core::Tensor point_solid_;              // [count_]                uint8 (per-point solid state from fine hash)
        core::Tensor coarse_voxel_keys_;        // [coarse_cap]       int64 (reinterpreted uint64 keys)
        core::Tensor coarse_voxel_payload_idx_; // [coarse_cap]       int32 (-1 = empty, else [0, num_coarse_surfels_))
        core::Tensor coarse_surfel_pos_;        // [num_coarse_surfels_ * 4] float32 (cx, cy, cz, mean_spacing)
        core::Tensor coarse_surfel_nrm_;        // [num_coarse_surfels_ * 4] float32 (nx, ny, nz, coh_planarity)
        core::Tensor bridge_voxel_keys_;        // [bridge_cap]       int64 (0.50m planar solid bridge hash)
        core::Tensor bridge_voxel_payload_idx_; // [bridge_cap]       int32 (-1 = empty, else [0, num_bridge_surfels_))
        core::Tensor bridge_surfel_pos_;        // [num_bridge_surfels_ * 4] float32 (cx, cy, cz, mean_spacing)
        core::Tensor bridge_surfel_nrm_;        // [num_bridge_surfels_ * 4] float32 (nx, ny, nz, coh_planarity)
        // Visual-only Zone-B support hash (0.25m voxels from SLAM visual landmarks & in-trainer seeder;
        // completely separate from measured LiDAR shells/depth/normals).
        core::Tensor visual_points_;     // [visual_point_count_, 3] float32
        core::Tensor visual_voxel_keys_; // [visual_cap]       int64 (reinterpreted uint64 keys)
        size_t visual_point_count_ = 0;
        size_t visual_hash_mask_ = 0;
        size_t fine_hash_mask_ = 0;
        size_t num_fine_surfels_ = 0;
        size_t num_solid_surfels_ = 0;
        size_t num_transient_surfels_ = 0;
        size_t coarse_hash_mask_ = 0;
        size_t num_coarse_surfels_ = 0;
        size_t bridge_hash_mask_ = 0;
        size_t num_bridge_surfels_ = 0;
        size_t voxel_hash_overflow_count_ = 0;
        float fine_voxel_size_ = 0.05f;
        float coarse_voxel_size_ = 0.25f;
        float bridge_voxel_size_ = 0.50f;
        float near_field_radius_ = 6.0f;
        float mid_field_radius_ = 12.0f;
        float zone_b_ang_cap_ = 0.0075f;
        float shell_center_[3]{0.0f, 0.0f, 0.0f};
        float shell_far_sky_r2_ = 0.0f;

        // LiDAR-verified camera-corridor clear bubbles: [K, 4] float32 (cx, cy, cz, r^2),
        // plus coarse 1m-spaced camera anchors [Ka, 3] for fast near/far shell dispatch.
        core::Tensor corridor_spheres_;
        size_t corridor_count_ = 0;
        core::Tensor near_cam_anchors_;
        std::vector<float> near_cam_anchors_host_;
        size_t near_cam_count_ = 0;

        // Per-splat shell classification masks updated by enforce_support_shell:
        // - lidar_core_mask_: true for live Zone-A (LiDAR-covered) splats; gates sky_nullspace_reg
        //   strictly to Zone B so pale LiDAR walls never punch holes.
        // - raw_support_mask_: true for live splats on own 4x4x4 raw LiDAR sub-voxel; gates MRNF
        //   keep_covered exemption so off-surface blobs are never protected.
        core::Tensor lidar_core_mask_;       // [N] bool
        core::Tensor raw_support_mask_;      // [N] bool
        core::Tensor solid_band_mask_;       // [N] bool (measured fine SOLID surfels only)
        core::Tensor bridge_candidate_mask_; // [N] bool (near-zone planar dropout bridge surfels)
        core::Tensor flat_class_mask_;       // [N] bool (Phase-1 planar SOLID surfels eligible for 0.08 flatness & surfel split)
        core::Tensor planar_surfel_mask_;    // [N] bool (persistent verified planar LiDAR surfels across Phase 1 & 2)
        core::Tensor zone_b_supported_mask_; // [N] bool (live Zone-B splats anchored by visual support hash)
        core::Tensor splat_zone_flags_;      // [N] uint8 (bits 0-1: zone cls 0=Asolid,1=Aporous,2=Bsupp,3=Bunsupp; bits 2-7: step_q)

        // Shared by serialized projection calls. Outputs and depth-only sweeps live separately.
        core::Tensor projection_scratch_;

        // Compact scratch buffers for depth-only free-space sweeps.
        int sweep_w_ = 0;
        int sweep_h_ = 0;
        core::Tensor sweep_zbuf_u32_;       // [sH * sW]     int32
        core::Tensor sweep_zbuf_max_u32_;   // [sH * sW]     int32
        core::Tensor sweep_zbuf_solid_u32_; // [sH * sW]     int32 (non-porous SOLID occluders only)
        core::Tensor sweep_depth_;          // [sH, sW]      float32
        core::Tensor sweep_max_depth_;      // [sH, sW]      float32
        core::Tensor sweep_solid_depth_;    // [sH, sW]      float32

        // Per-Gaussian free-space carving counters (resized lazily to N splats).
        core::Tensor fs_violations_;      // [N] int32
        core::Tensor fs_surface_hit_;     // [N] int32
        core::Tensor fs_occluded_;        // [N] int32
        core::Tensor fs_open_;            // [N] int32
        core::Tensor fs_virt_violations_; // [N] int32
        core::Tensor fs_lobe_violations_; // [N] int32
        core::Tensor fs_count_dev_;       // [1] int32
        core::Tensor virt_w2c_dev_;       // [12] float32 reusable virtual pose transform
        uint32_t sweep_iter_count_ = 0;
    };

} // namespace lfs::training
