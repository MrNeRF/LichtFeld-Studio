/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <core/tensor.hpp>
#include <cstdint>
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

    struct DepthFusionConsistency {
        SurfacePolicy surface_policy = SurfacePolicy::Complete;
    };

    struct DepthFusionInput {
        // Optional proof of immutable depth/normal/RGB/confidence contents. A new token is
        // required for every content change; null disables contribution reuse.
        std::shared_ptr<const void> contribution_identity;
        uint64_t input_revision = 0;
        core::Tensor depth, normal, rgb;
        core::Tensor confidence;
        // Optional immutable CPU payload loader. Fusion retains both returned
        // tensors until their asynchronous uploads complete, including eviction.
        std::function<std::pair<core::Tensor, core::Tensor>()> materialize_depth_normal;
        // Optional depth-only CPU loader (avoids normal recomputation when only depth is needed).
        std::function<core::Tensor()> materialize_depth;
        // Optional [H, W] confirmed-sky mask: UInt8 (0 = non-sky / invalid / excluded;
        // binary 0/1 maps 1 -> confirmed sky, [0..255] probability maps >= 242 -> confirmed sky)
        // or Float32 ([0, 1] sky probability, >= 0.95 -> confirmed sky). Must never mark
        // excluded camera regions, invalid depths, or depth-edge-suppressed pixels as sky.
        std::function<core::Tensor()> materialize_sky_mask;
        std::function<core::Tensor()> materialize_rgb;
        int width = 0, height = 0;
        float fx = 0, fy = 0, cx = 0, cy = 0;
        glm::mat3 rotation{1};
        glm::vec3 center{0};
        uint32_t keyframe_id = 0;
        // Rectified directions from one physical image share this identity.
        double timestamp = std::numeric_limits<double>::quiet_NaN();
        unsigned lens_index = 0;
        int neighbor_indices[8]{};
        // Negative selects the automatic window; zero is an explicit empty list.
        int neighbor_count = -1;
        bool monocular = false;
    };

    struct SurfaceConsolidationParameters {
        float radius_fraction = .065f;
        float normal_radius_fraction = .155f;
        float separation_fraction = .025f;
        float cell_percentile = .85f;
        unsigned cell_point_bound = 128;
        bool remove_outliers = true;
        float minor_mode_share = .38f;
        float minor_mode_overlap = .50f;
        float sparse_neighbor_percentile = .02f;
        int sparse_neighbor_cap = 18;
        unsigned free_space_ray_steps = 0;
        // Visibility and walked-tube carving. Active only with remove_outliers.
        bool carve_visibility = true;
        int carve_min_see_through = 3;
        float carve_see_through_ratio = 3.f;
        float carve_see_through_margin = .065f;
        float carve_support_band = .038f;
        float carve_support_band_safety = 1.65f;
        float carve_max_range_multiple = 8.f;
        float tube_height_fraction = .2f;
        float carve_grazing_cosine = .32f;
        int carve_depth_edge_px = 4;
        float carve_depth_edge_relative = .08f;
        bool carve_incidence_margin = true;
        int carve_dense_neighbors = 8;
        float carve_dense_normal_dot = .9f;
        int carve_dense_override_see_through = 5;
        float carve_dense_override_ratio = 1.05f;
        int carve_sky_min_see_through = 4;
        float carve_sky_see_through_ratio = .40f;
        bool carve_photometric = true;
        int carve_photo_min_contra = 4;
        float carve_photo_contra_ratio = 1.15f;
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
        double median_radius = 0;
        double radius_percentile = 0;
        double cell_side = 0;
        double seconds = 0;
        size_t peak_extra_bytes = 0;
        std::array<size_t, 4> tsdf_level_points{};
    };

    struct DepthFusionResult {
        core::Tensor points, colors, normals;
        size_t reused_source_views = 0, recomputed_source_views = 0;
        size_t cached_source_views = 0, cached_contribution_bytes = 0;
        float voxel_size = 0;
        float fusion_voxel_size = 0, scene_span = 0;
        size_t hash_capacity = 0;
        size_t fused_views = 0;
        int overflow_voxels = 0;
        // Occupied voxels dropped because opposing depositor normals cancelled.
        int degenerate_normals = 0;
        double seconds = 0;
        bool rebuilt = false;
        bool incremental = false;
        int allocation_attempts = 0;
        int output_count = 0;
        int output_target = 0;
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
                                 std::span<const DepthFusionInput> views = {});

    // Directly reconstruct an adaptive sparse-brick TSDF surface from views without running
    // downstream point-cloud outlier removal or carving. Used by consolidateDepthSurface when
    // remove_outliers is enabled and by isolated TSDF unit tests.
    bool reconstructTsdfSurface(DepthFusionResult& result, std::span<const DepthFusionInput> views,
                                float scene_span, std::stop_token stop);

    struct DepthFusionContributionCache;
    class DepthFusionAccumulator {
    public:
        DepthFusionAccumulator() = default;
        explicit DepthFusionAccumulator(const DepthFusionConsistency& consistency);
        // Share immutable source contributions while allocating a separate volume.
        DepthFusionAccumulator forkForUpdate() const;
        void clear();
        void releaseHashStorage();
        void clearContributionCache();
        void setHashMemoryBudgetBytes(size_t bytes) { hash_memory_budget_bytes_ = bytes; }
        size_t hashMemoryBudgetBytes() const { return hash_memory_budget_bytes_; }
        void setUpHint(glm::vec3 up);
        bool empty() const { return !ready_ || fused_views_ == 0; }
        float voxel_size() const { return voxel_size_; }
        float scene_span() const { return scene_span_; }
        size_t fused_views() const { return fused_views_; }
        size_t cachedContributionBytes() const;
        size_t hashCapacity() const { return capacity_; }
        int overflowVoxels() const { return last_count_[1]; }
        int degenerateNormals() const { return last_degenerate_normals_; }
        uint64_t map_version = 0;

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
        enum class ReserveOutcome : uint8_t {
            Ready,
            InsufficientMemory,
            AddressableLimitExceeded,
        };
        enum class FailureReason : uint8_t {
            None,
            HashOverflow,
            InsufficientMemory,
            AddressableLimitExceeded,
        };
        bool prepare(float scene_span);
        ReserveOutcome reserve_voxels(size_t needed, size_t occupied, bool allow_tight_fit, bool& reclaimed,
                                      const std::function<void()>& reclaim_caches = {});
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
        size_t hash_memory_budget_bytes_ = 0;
        FailureReason last_failure_ = FailureReason::None;
        size_t last_failed_capacity_ = 0;
        int allocation_attempts_ = 0;
        bool ready_ = false;
        DepthFusionConsistency consistency_;
        glm::vec3 up_hint_{0, 0, 0};
        std::shared_ptr<DepthFusionContributionCache> contribution_cache_;
        size_t reused_source_views_ = 0, recomputed_source_views_ = 0;
    };

    // Builds a canonical [H*W] binary confirmed-sky mask (1 = confirmed sky, 0 = non-sky /
    // excluded / invalid depth / depth-edge-suppressed) matching DA3's suppress_depth_edges
    // discontinuity gate (rel_lo = 0.06f). Returns nullptr when no confirmed sky pixels exist.
    std::shared_ptr<std::vector<uint8_t>> buildConfirmedSkyMask(
        const float* sky_prob,
        const float* raw_depth,
        const uint8_t* domain_mask,
        int width,
        int height,
        float sky_threshold,
        float edge_rel_lo = 0.06f);
} // namespace lfs::slam
