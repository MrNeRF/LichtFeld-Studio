/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <core/tensor.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <glm/glm.hpp>
#include <limits>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::slam {
    enum class SurfacePolicy : uint8_t { Complete,
                                         Balanced,
                                         Clean };
    SurfacePolicy surfacePolicyFromString(std::string_view value);
    const char* surfacePolicyName(SurfacePolicy policy);

    struct DepthFusionInput;
    struct DepthFusionResult;
    struct DepthFusionEvidenceSink;
    struct DepthFusionVolumeOrigin {
        bool known = false;
        float scene_span = 0;
        // The span is an AABB diagonal. With more than two cameras its extrema
        // need not belong to a single pair, so preserve all six real cameras.
        std::array<uint32_t, 6> extrema_ids{};
        std::array<glm::vec3, 6> extrema_centers{};
    };
    struct DepthFusionPlanePolicy {
        bool enabled = false;
        // Explicit coordinate frame for reproducible grid placement. No surface
        // reference is consumed. Identity uses the current map coordinates.
        glm::dmat3 rotation{1};
        glm::dvec3 translation{0};
        double scale = 1;
        double span = 0; // Zero uses the supplied camera span in this frame.
    };

    // Experimental geometric admission. Defaults leave the established live
    // policy unchanged until the stricter policy passes capture validation.
    struct DepthFusionConsistency {
        bool geometric = false;
        bool legacy_admission = false;
        SurfacePolicy surface_policy = SurfacePolicy::Complete;
        DepthFusionPlanePolicy local_plane;
        // Null disables all evidence kernels, transfers and writer callbacks.
        std::shared_ptr<DepthFusionEvidenceSink> evidence;
        int minimum_images = 5; // Source plus distinct supporting physical images.
        float maximum_relative_depth_error = .01f;
        float maximum_reprojection_error = 2.f;
        float maximum_normal_angle_degrees = 10.f;
    };

    struct DepthFusionInput {
        // Optional proof of immutable depth/normal/RGB/confidence contents. A new token is
        // required for every content change; null disables contribution reuse.
        // Cache entries retain the token, so allocator address reuse cannot alias
        // an earlier revision. Camera and ordered support metadata are checked
        // independently. This never authorizes a changed relative pose.
        std::shared_ptr<const void> contribution_identity;
        uint64_t input_revision = 0;
        core::Tensor depth, normal, rgb;
        core::Tensor confidence;
        // Optional immutable CPU payload loader. Fusion retains both returned
        // tensors until their asynchronous uploads complete, including eviction.
        std::function<std::pair<core::Tensor, core::Tensor>()> materialize_depth_normal;
        std::function<core::Tensor()> materialize_mask;
        std::function<core::Tensor()> materialize_rgb;
        // Final-pass coefficients and frozen source classes. Null leaves fusion unchanged.
        std::shared_ptr<const std::vector<float>> joint_log_field;
        std::shared_ptr<const std::vector<uint8_t>> joint_kind;
        glm::vec3 joint_gravity_down{0};
        int width = 0, height = 0;
        float fx = 0, fy = 0, cx = 0, cy = 0;
        glm::mat3 rotation{1};
        glm::vec3 center{0};
        uint32_t keyframe_id = 0;
        // Rectified directions from one physical image share this identity.
        // Geometric admission requires an explicit finite capture timestamp.
        double timestamp = std::numeric_limits<double>::quiet_NaN();
        unsigned lens_index = 0;
        int neighbor_indices[8]{};
        // Negative selects the automatic window; zero is an explicit empty list.
        int neighbor_count = -1;
    };

    enum class DepthFusionPixelOutcome : uint8_t {
        InvalidDepth,
        DepthBoundary,
        InvalidNormal,
        Grazing,
        ZeroSupport,
        SingleSupport,
        ThreePercent,
        Geometric,
        Deposited,
        Overflow
    };
    struct DepthFusionPixelEvidence {
        uint64_t voxel_key = 0;
        uint32_t pixel = 0;
        float original_depth = 0, deposited_depth = 0;
        float confidence = 0, weight = 0;
        float world[3]{}, normal[3]{};
        // Slots address the source's ordered neighbor list in the header.
        uint32_t supporter_pixels[8]{};
        float supporter_depths[8]{};
        uint8_t supporter_slots[8]{};
        int8_t anchor_supporter = -1; // -1 means source or no anchor.
        uint8_t rgb[3]{};
        uint8_t support_count = 0, confidence_present = 0, anchor = 0;
        DepthFusionPixelOutcome outcome = DepthFusionPixelOutcome::InvalidDepth;
    };
    struct DepthFusionEvidenceHeader {
        uint64_t generation = 0, map_version = 0;
        size_t source_begin = 0, source_count = 0, hash_capacity = 0;
        float fusion_voxel_size = 0, scene_span = 0;
        bool replaces_volume = false;
        DepthFusionVolumeOrigin first_volume;
        SurfacePolicy surface_policy = SurfacePolicy::Complete;
        bool geometric = false, legacy_admission = false;
    };
    // Writes are provisional until finish(true). A stopped/failed transaction
    // calls finish(false); sinks must discard it. Spans expire on return.
    // Each lattice identity appears once; source metadata includes all actual
    // supporter cameras, intrinsics, revisions, timestamps and lens identities.
    struct DepthFusionEvidenceSink {
        virtual ~DepthFusionEvidenceSink() = default;
        virtual void begin(const DepthFusionEvidenceHeader&, std::span<const DepthFusionInput>) = 0;
        virtual void write(size_t source_index, std::span<const DepthFusionPixelEvidence>) = 0;
        // Plane updates address original deposited identities without replacing
        // the immutable evidence. keep=false excludes it from the new volume.
        virtual void correction(size_t, uint32_t, bool, const std::array<float, 3>&) {}
        virtual void completed(const DepthFusionResult&) {}
        virtual void finish(bool committed) = 0;
    };

    std::shared_ptr<DepthFusionEvidenceSink> makeDepthFusionEvidenceWriter(const std::filesystem::path& directory);

    struct SurfaceConsolidationParameters {
        // The nearest-camera range of a floor point is about half the
        // floor-to-ceiling span.
        float radius_fraction = .08f;
        float separation_fraction = .08f;
        float cell_percentile = .995f;
        unsigned cell_point_bound = 32;
        bool remove_outliers = true;
        float minor_mode_share = .25f;
        float minor_mode_overlap = .75f;
        float sparse_neighbor_percentile = .02f;
        int sparse_neighbor_cap = 18;
        unsigned free_space_ray_steps = 0;
        // Visibility and walked-tube carving. Active only with remove_outliers.
        bool carve_visibility = true;
        int carve_min_see_through = 3;
        float carve_see_through_ratio = 3.f;
        float carve_see_through_margin = .15f;
        float carve_support_band = .045f;
        float carve_support_band_safety = 2.f;
        float carve_max_range_multiple = 8.f;
        float tube_height_fraction = .2f;
        float carve_grazing_cosine = .3f;
        int carve_depth_edge_px = 4;
        float carve_depth_edge_relative = .08f;
        bool carve_incidence_margin = true;
        int carve_dense_neighbors = 8;
        float carve_dense_normal_dot = .9f;
        glm::vec3 up_hint{0, 0, 0};
    };

    struct SurfaceConsolidationDiagnostics {
        bool enabled = false;
        size_t points_moved = 0;
        size_t coherent_points = 0;
        size_t bimodal_points = 0;
        size_t clamped_radii = 0;
        size_t points = 0;
        size_t minor_mode_removed = 0;
        size_t free_space_removed = 0;
        size_t free_space_candidates = 0;
        size_t carving_see_through_removed = 0;
        size_t carving_tube_removed = 0;
        double carving_seconds = 0;
        size_t carving_peak_extra_bytes = 0;
        double carving_tube_radius = 0;
        double carving_height = 0;
        bool carving_height_valid = false;
        double carving_clearance = 0;
        size_t carving_views = 0;
        std::string carving_up_source = "none";
        std::string carving_tube_radius_source = "none";
        size_t carving_spared_grazing = 0;
        size_t carving_spared_depth_smooth = 0;
        size_t carving_spared_incidence_margin = 0;
        size_t carving_spared_dense = 0;
        size_t carving_spared_floor = 0;
        size_t carving_spared_ceiling = 0;
        size_t carving_spared_wall = 0;
        size_t carving_spared_clutter = 0;
        size_t carving_spared_grazing_floor = 0;
        size_t carving_spared_grazing_ceiling = 0;
        size_t carving_spared_grazing_wall = 0;
        size_t carving_spared_grazing_clutter = 0;
        size_t carving_spared_depth_smooth_floor = 0;
        size_t carving_spared_depth_smooth_ceiling = 0;
        size_t carving_spared_depth_smooth_wall = 0;
        size_t carving_spared_depth_smooth_clutter = 0;
        size_t carving_spared_incidence_margin_floor = 0;
        size_t carving_spared_incidence_margin_ceiling = 0;
        size_t carving_spared_incidence_margin_wall = 0;
        size_t carving_spared_incidence_margin_clutter = 0;
        size_t carving_spared_dense_floor = 0;
        size_t carving_spared_dense_ceiling = 0;
        size_t carving_spared_dense_wall = 0;
        size_t carving_spared_dense_clutter = 0;
        double median_radius = 0;
        double radius_percentile = 0;
        double cell_side = 0;
        double seconds = 0;
        size_t peak_extra_bytes = 0;
    };

    struct DepthFusionResult {
        core::Tensor points, colors, normals;
        core::Tensor voxel_keys;
        size_t reused_source_views = 0, recomputed_source_views = 0;
        size_t cached_source_views = 0, cached_contribution_bytes = 0;
        float voxel_size = 0;
        float fusion_voxel_size = 0, scene_span = 0;
        size_t hash_capacity = 0;
        uint64_t evidence_generation = 0;
        DepthFusionVolumeOrigin first_volume;
        size_t plane_input_deposits = 0, plane_cells = 0, plane_qualified_cells = 0;
        size_t plane_snapped = 0, plane_rejected = 0;
        size_t fused_views = 0;
        int overflow_voxels = 0;
        // Occupied voxels dropped because opposing depositor normals cancelled.
        int degenerate_normals = 0;
        double seconds = 0;
        bool rebuilt = false;
        bool incremental = false;
        // Hash allocations, including growth; no search for a target point count.
        int allocation_attempts = 0;
        // Occupied voxels that passed gather weight/normal gates.
        int output_count = 0;
        // Zero means that reconstruction detail has no point-count target.
        int output_target = 0;
        // Exact source-pixel contributions that found a voxel slot, keyed by
        // input keyframe_id. A supported pixel whose hash table insertion
        // overflows is deliberately excluded.
        std::vector<std::pair<uint32_t, uint64_t>> supported_pixels_by_keyframe;
        uint64_t pixels_with_zero_support = 0, pixels_with_one_support = 0, pixels_with_two_or_more_supports = 0;
        uint64_t single_support_deposited = 0;
        uint64_t pixels_dropped_single_support = 0, pixels_dropped_three_percent = 0, anchor_deposits = 0;
        double consensus_displacement_median = 0, consensus_displacement_p95 = 0;
        SurfaceConsolidationDiagnostics surface_consolidation;
    };

    void consolidateDepthSurface(DepthFusionResult& result, std::span<const glm::vec3> camera_centers,
                                 float scene_span, std::stop_token stop,
                                 const SurfaceConsolidationParameters& parameters = {},
                                 std::span<const DepthFusionInput> views = {},
                                 core::Tensor* retained_input_indices = nullptr);

    DepthFusionResult applyFrozenJointDisplacement(const DepthFusionResult& consolidated_baseline,
                                                   const core::Tensor& raw_baseline_points,
                                                   const core::Tensor& raw_baseline_keys,
                                                   DepthFusionResult corrected_raw,
                                                   const core::Tensor& retained_input_indices,
                                                   glm::vec3 gravity_down, float scene_span,
                                                   const glm::dmat3& level_rotation,
                                                   glm::dvec2 footprint_origin, double fine_cell,
                                                   const std::vector<uint8_t>& apply_deposit,
                                                   size_t* footprint_skips = nullptr);

    struct DepthFusionContributionCache;
    struct DepthFusionPlaneState;
    class DepthFusionAccumulator {
    public:
        DepthFusionAccumulator() = default;
        explicit DepthFusionAccumulator(const DepthFusionConsistency& consistency);
        // Restore a captured volume's resolution without deriving it from the
        // later, usually larger, scene span. Normal live sessions start at zero.
        explicit DepthFusionAccumulator(float voxel_size);
        DepthFusionAccumulator(float voxel_size, const DepthFusionConsistency& consistency);
        // Share immutable source contributions while allocating a separate volume.
        DepthFusionAccumulator forkForUpdate() const;
        void clear();
        bool empty() const { return !ready_ || fused_views_ == 0; }
        float voxel_size() const { return voxel_size_; }
        float scene_span() const { return scene_span_; }
        size_t fused_views() const { return fused_views_; }
        size_t cachedContributionBytes() const;
        // Final opt-in pass retains every accepted source's admission on the
        // host; the normal live GPU memo remains bounded.
        void enableFrozenAdmission();
        size_t hashCapacity() const { return capacity_; }
        uint64_t evidenceGeneration() const { return evidence_generation_; }
        const DepthFusionVolumeOrigin& firstVolumeOrigin() const { return first_volume_; }
        int overflowVoxels() const { return last_count_[1]; }
        int degenerateNormals() const { return last_degenerate_normals_; }
        uint64_t map_version = 0;

        // Counts are for the current volume. Rebuild replaces them (including
        // retries); successful incremental integration extends them.
        const std::vector<std::pair<uint32_t, uint64_t>>& supported_pixels_by_keyframe() const {
            return supported_pixels_by_keyframe_;
        }

        DepthFusionResult rebuild(std::span<const DepthFusionInput> views, float scene_span,
                                  std::stop_token stop, const std::function<void(size_t)>& progress);
        bool integrate(std::span<const DepthFusionInput> views, size_t add_begin, size_t add_count,
                       float scene_span, std::stop_token stop, const std::function<void(size_t)>& progress);
        DepthFusionResult gather(std::stop_token stop);
        void beginStepDiagnostics();

    private:
        bool prepare(float scene_span);
        bool evaluate_planes(std::span<const DepthFusionInput> views, std::stop_token stop);
        void capture_origin(std::span<const DepthFusionInput> views);
        DepthFusionVolumeOrigin first_volume_;
        bool restored_voxel_size_ = false;
        uint64_t evidence_generation_ = 0;
        std::shared_ptr<DepthFusionPlaneState> plane_state_;
        void reserve_voxels(size_t needed);
        bool fuse_range(std::span<const DepthFusionInput> views, size_t begin, size_t count,
                        std::stop_token stop, const std::function<void(size_t)>& progress, bool reset_hash);
        int last_count_[3]{}; // gathered points, failed insertions, occupied slots
        int last_degenerate_normals_ = 0;
        std::vector<std::pair<uint32_t, uint64_t>> last_supported_pixels_;
        std::vector<std::pair<uint32_t, uint64_t>> supported_pixels_by_keyframe_;
        uint64_t last_pixels_with_zero_support_ = 0, last_pixels_with_one_support_ = 0;
        uint64_t last_pixels_with_two_or_more_supports_ = 0;
        uint64_t last_single_support_deposited_ = 0;
        uint64_t last_pixels_dropped_single_support_ = 0, last_pixels_dropped_three_percent_ = 0, last_anchor_deposits_ = 0;
        double last_consensus_displacement_median_ = 0, last_consensus_displacement_p95_ = 0;
        std::vector<float> step_consensus_displacements_;
        core::Tensor keys_, values_, counts_, view_cameras_;
        int n_view_cameras_ = 0;
        float voxel_size_ = 0, scene_span_ = 0;
        size_t capacity_ = 0;
        size_t fused_views_ = 0;
        int allocation_attempts_ = 0;
        bool ready_ = false;
        bool frozen_admission_ = false;
        DepthFusionConsistency consistency_;
        std::shared_ptr<DepthFusionContributionCache> contribution_cache_;
        size_t reused_source_views_ = 0, recomputed_source_views_ = 0;
    };

    DepthFusionResult fuseDepthViews(std::span<const DepthFusionInput> views, float scene_span,
                                     std::stop_token stop, const std::function<void(size_t)>& progress);
} // namespace lfs::slam
