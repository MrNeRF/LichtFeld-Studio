/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <algorithm>
#include <array>
#include <core/native_fs.hpp>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <slam/session.hpp>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace lfs::slam {

    inline constexpr size_t kDepthPendingViewCap = 2; // root queue, not an internal backlog
    inline constexpr size_t kDepthWorkingNeighborhood = 8;
    inline constexpr size_t kDepthMaxInferencesPerStep = 2;
    inline constexpr size_t kDepthDrainInferencesPerStep = 16;
    inline constexpr size_t kDepthFullRefusionViewCadence = 8;
    inline constexpr double kDepthAdmissionGapSeconds = 0.4;
    inline constexpr size_t kDepthHostMemoryHighWaterBytes = 2ull << 30;
    inline constexpr size_t kDepthHostMemoryLowWaterBytes = (1ull << 30) + (400ull << 20);
    inline constexpr size_t kDepthHostMemoryLimitBytes = 16ull << 30;
    static_assert(kDepthHostMemoryLowWaterBytes < kDepthHostMemoryHighWaterBytes &&
                  kDepthHostMemoryHighWaterBytes < kDepthHostMemoryLimitBytes);
    inline constexpr double kDepthFusionRebuildMinIntervalSeconds = 2.0;
    inline constexpr double kDepthFusionPoseVoxelBound = 2.0;
    inline constexpr double kDepthStatusPublishIntervalSeconds = 0.1;
    inline constexpr double kDepthScaleGraphBound = 0.20;
    inline constexpr double kDepthScaleGraphMinLogMedianImprovement = 0.015;
    inline constexpr double kDepthRevisitGapSeconds = 3.5;
    inline constexpr size_t kDepthRigSparseMinTotal = 4;
    inline constexpr size_t kDepthRigSparseMinPeers = 3;
    inline constexpr double kDepthRigSparsePeerWindowSeconds = 12.0;
    inline constexpr float kDepthFarFieldMinMask = 0.68f;
    inline constexpr float kDepthFarFieldNeighbor1MinMask = 0.55f;
    inline constexpr float kDepthFarFieldNeighbor2MinMask = 0.35f;
    inline constexpr size_t kDepthProvenanceMetadataCapBytes = 200000;
    inline constexpr float kDepthFrontendInformationMin = 1e-4f;
    inline constexpr float kDepthFrontendInformationMax = 16.f;
    inline constexpr int kDepthScaleFitIrlsIterations = 4;
    inline constexpr float kDepthScaleLogCauchyWidth = 0.12f;
    inline constexpr float kDepthPermissiveHoldoutMedianLimit = 0.25f;

    // Require both relative and absolute stability on independent anchors.
    // A small noise floor avoids dividing by a perfect fit.
    inline bool preservesSparseHoldout(double med, double new_med, double p90, double new_p90) {
        return new_med <= med + std::min(0.012, 0.20 * std::max(med, 0.005)) &&
               new_p90 <= p90 + std::min(0.020, 0.10 * std::max(p90, 0.010));
    }

    struct DepthScaleFit {
        bool valid = false;
        float scale = 0;
        float shift = 0;
        float corr = 0;
        int samples = 0;
    };

    struct DepthAnchorSplit {
        size_t fit = 0;
        size_t holdout = 0;
    };

    DepthAnchorSplit depthAnchorSplit(const CameraSample& camera);

    DepthScaleFit fitDepthScaleFromSamples(std::span<const float2> pairs, size_t min_samples);
    bool depthViewGateAccepts(std::string_view gate, const DepthScaleFit& fit, size_t holdout_samples,
                              float median_error, float p90_error, bool scale_only = false);

    inline const std::vector<CameraSample>& depthCameraSamples(const Snapshot& snapshot) {
        if (snapshot.lens_count == 2 && !snapshot.has_hybrid_clips) {
            if (!snapshot.depth_cameras.empty())
                return snapshot.depth_cameras;
            if (snapshot.depth_cameras_shared)
                return *snapshot.depth_cameras_shared;
            return snapshot.depth_cameras;
        }
        if (snapshot.has_hybrid_clips && !snapshot.depth_cameras.empty())
            return snapshot.depth_cameras;
        return snapshot.cameras;
    }
    inline std::vector<CameraSample>& depthCameraSamples(Snapshot& snapshot) {
        if (snapshot.lens_count == 2 && !snapshot.has_hybrid_clips) {
            if (snapshot.depth_cameras.empty() && snapshot.depth_cameras_shared) {
                snapshot.depth_cameras = *snapshot.depth_cameras_shared;
                snapshot.depth_cameras_shared.reset();
            }
            return snapshot.depth_cameras;
        }
        if (snapshot.has_hybrid_clips && !snapshot.depth_cameras.empty())
            return snapshot.depth_cameras;
        return snapshot.cameras;
    }

    inline bool depthCameraHasAdmissionAnchors(const CameraSample& camera) {
        const size_t own_anchors = (camera.depth_anchors.is_valid() && camera.depth_anchors.ndim() == 2 &&
                                    camera.depth_anchors.shape()[1] == 3)
                                       ? camera.depth_anchors.shape()[0]
                                       : 0;
        const size_t projected_anchors = camera.projected_depth_anchors ? camera.projected_depth_anchors->size() : 0;
        if (camera.depth_rectified)
            return own_anchors + projected_anchors >= 4;
        return own_anchors > 0 || projected_anchors > 0;
    }

    inline bool depthCameraHasAdmissionImage(const CameraSample& camera) {
        if (camera.image_rgb.is_valid())
            return true;
        std::error_code error;
        const auto& path = camera.depth_image_path.empty() ? camera.image_path : camera.depth_image_path;
        return !path.empty() && lfs::core::native_fs::is_regular_file(path, error);
    }

    enum class DepthObservationClass : uint8_t {
        SequentialTemporal, // temporal-neighborhood proxy unless root-labeled
        SpeculativeRevisit, // spatial overlap of distant-in-index views; not a SLAM loop
        ProvenSequential,   // only when root supplies sequential track provenance
        ProvenLoop,         // only when root supplies loop/revisit observation provenance
        LocalGeometry,      // triangulation/covisibility origin, not a sequential chain
        Unknown
    };

    enum class DepthEdgeProvenance : uint8_t {
        TemporalIndexProxy,  // |id| / timestamp neighborhood, not a proven sequential track
        SpatialOverlapProxy, // geometric overlap, not a proven loop
        RootSequentialTrack,
        RootLoopObservation,
        RootLocalGeometry
    };

    enum class DepthDecision : uint8_t {
        Accepted,
        Rejected,
        Superseded,
        Deferred,
        Pending,
        Unchanged
    };

    struct DepthPairProvenance {
        uint32_t keyframe_a = 0;
        uint32_t keyframe_b = 0;
        DepthObservationClass edge_class = DepthObservationClass::Unknown;
        DepthEdgeProvenance provenance = DepthEdgeProvenance::TemporalIndexProxy;
        float empirical_weight = 1.f;            // uncalibrated frontend confidence; exclude if nonfinite or <=0
        uint64_t observation_id = 0;             // 0 = absent; exclude, do not invent
        uint64_t track_id = 0;                   // compatibility alias of chain_id_a
        uint64_t chain_id_a = 0, chain_id_b = 0; // immutable auxiliary endpoint chains; 0 = unassigned
    };

    struct DepthLiveImage {
        uint32_t keyframe_id = 0;
        core::Tensor rgb; // HWC uint8, CPU or CUDA
    };

    struct DepthStepRequest {
        uint64_t map_version = 0; // 0 = derive a pose/loop proxy; prefer an explicit map lock version
        int depth_tokens = core::nn::models::kDa3ProductionTokens;
        size_t max_new_inferences = kDepthMaxInferencesPerStep;
        size_t working_neighborhood = kDepthWorkingNeighborhood;
        bool drain = false;
        bool allow_full_refusion = false;
        bool defer_fusion = false; // Infer leftover views without integrating; EOF rebuild owns the surface.
        bool learned_depth_refinement = true;
        int learned_depth_refinement_sources = 5;
        bool learned_depth_refinement_diverse = true;
        bool learned_depth_refinement_pyramid = false;
        bool views_preselected = false; // live worker already owns admission and spacing
        // Present only for a truncated recording, in seconds from its first frame.
        std::optional<double> processed_capture_span;
        // A present set limits inference/cache membership, including an empty set.
        // Keep the complete camera snapshot available for independent image support
        // and surface certificates. Absent preserves the caller's full inventory.
        std::optional<std::unordered_set<uint32_t>> inference_view_ids;
        std::vector<DepthPairProvenance> pair_provenance;
        std::vector<DepthLiveImage> images;
        std::string depth_calibration = "scale";
        std::string depth_view_gate = "permissive";
    };

    class DepthFatalError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    bool depthFusionInvariantFailure(const std::exception& error);
    double depthAdmissionGap(double recording_duration, const std::optional<double>& processed_capture_span);

    struct DepthSparseHoldout {
        uint32_t keyframe_id = 0;
        size_t samples = 0;
        double median_relative = std::numeric_limits<double>::infinity();
        double p90_relative = std::numeric_limits<double>::infinity();
        bool adequate = false;
        bool passed = false;
    };

    struct DepthAcceptanceMetrics {
        double dense_log_median_before = std::numeric_limits<double>::infinity();
        double dense_log_median_after = std::numeric_limits<double>::infinity();
        double dense_log_p90_before = std::numeric_limits<double>::infinity();
        double dense_log_p90_after = std::numeric_limits<double>::infinity();
        size_t dense_support_before = 0;
        size_t dense_support_after = 0;
        size_t dense_invalid_after = 0;
        double sparse_median_before = std::numeric_limits<double>::infinity();
        double sparse_median_after = std::numeric_limits<double>::infinity();
        double sparse_p90_before = std::numeric_limits<double>::infinity();
        double sparse_p90_after = std::numeric_limits<double>::infinity();
        size_t sparse_support = 0;
        double max_relative_scale_change = 0;
        bool scales_positive_finite = false;
        bool scales_within_bound = false;
        std::vector<DepthSparseHoldout> per_view_sparse;
    };

    struct DepthProvenanceClassStats {
        size_t pairs = 0;
        size_t groups = 0;
        size_t unique_observations = 0;
        size_t unique_tracks = 0;
        size_t residuals = 0;
        float confidence_min = std::numeric_limits<float>::infinity();
        float confidence_max = 0.f;
    };

    struct DepthProvenanceStats {
        size_t supplied_records = 0;
        size_t excluded_records = 0;
        size_t excluded_missing_observation_id = 0;
        size_t excluded_invalid_confidence = 0;
        size_t excluded_duplicate_observation = 0;
        size_t excluded_outside_working_graph = 0;
        size_t excluded_untrusted_class = 0;
        size_t sequential_groups = 0;
        size_t loop_groups = 0;
        size_t local_geometry_groups = 0;
        size_t proxy_groups = 0;
        size_t admitted_pairs = 0;
        size_t validation_pairs = 0;
        size_t validation_frozen_pixels = 0;
        uint64_t identity_hash = 0;
        uint64_t validation_population_hash = 0;
        bool id_lists_stored = false;
        size_t id_lists_bytes = 0;
        float confidence_min = std::numeric_limits<float>::infinity();
        float confidence_max = 0.f;
        DepthProvenanceClassStats sequential;
        DepthProvenanceClassStats loop;
        DepthProvenanceClassStats local_geometry;
        std::string residual_weighting =
            "uncalibrated_frontend_mean_w2_x_depth_mask_not_covariance";
    };

    struct DepthViewDiagnostics {
        uint32_t keyframe_id = 0;
        double source_timestamp = 0;
        unsigned lens_index = 0;
        unsigned face = 0;
        uint64_t pose_revision = 0;
        uint64_t map_version = 0;
        bool inference_cache_hit = false;
        bool affine_recomputed = false;
        bool affine_accepted = false;
        bool calibrated_with_holdout = false;
        DepthDecision decision = DepthDecision::Deferred;
        std::string reason;
        double inference_seconds = 0;
        double affine_seconds = 0;
    };

    struct LearnedDepthRefinementSourceDiagnostics {
        uint32_t keyframe_id = 0;
        double timestamp = 0;
        unsigned lens_index = 0;
        float baseline = 0, baseline_fraction = 0, overlap = 0, score = 0;
        size_t finite_patch = 0, ncc_below_gate = 0, curve_margin = 0, agreeing_group = 0;
    };

    struct LearnedDepthRefinementDiagnostics {
        uint32_t keyframe_id = 0;
        double source_time = 0;
        uint64_t map_version = 0;
        uint64_t seed_revision = 0;
        uint64_t validation_revision = 0;
        bool witness_invalidated = false;
        bool refined = false;
        size_t source_count = 0, attempt = 0;
        size_t candidates_before = 0, candidates_after = 0, physical_candidates_before = 0, physical_candidates_after = 0;
        size_t pool_faces = 0, pool_physical_images = 0, pool_rgb_resident = 0;
        size_t rejected_same_physical = 0, rejected_baseline_small = 0, rejected_baseline_large = 0, rejected_overlap = 0;
        size_t eligible_before = 0, eligible_after = 0, eligible_round2 = 0;
        double median_seed_depth = 0, stereo_baseline = 0;
        bool revision_suppressed = false, rescaled = false;
        double supported_fraction = 0, seconds = 0;
        std::string reason, seed_reason, diagnostic_error;
        std::vector<LearnedDepthRefinementSourceDiagnostics> sources;
    };

    struct LearnedDepthRefinementWitness {
        uint32_t first = UINT32_MAX, second = UINT32_MAX;
        float cost = std::numeric_limits<float>::infinity();
    };

    struct DepthSurfaceView {
        uint32_t keyframe_id = 0;
        double source_timestamp = 0;
        uint64_t supported_pixels = 0;
    };

    // Opaque immutable certificate for a surface result. The implementation
    // retains the exact output handles and frozen fusion inputs internally.
    struct DepthSurfaceDependencyCertificate;

    struct DepthMemoryAccounting {
        size_t rectified_rgb_bytes = 0;
        size_t raw_depth_bytes = 0;
        size_t accepted_depth_bytes = 0;
        size_t learned_payload_bytes = 0;
        size_t refinement_seed_witness_bytes = 0;
        size_t fusion_contribution_cache_bytes = 0;
        size_t keyframe_preview_bytes = 0;
        size_t cached_views = 0;
        size_t evicted_views = 0;
        size_t total_bytes = 0;
    };

    struct DepthStepDiagnostics {
        bool idle = false;
        uint64_t map_version = 0;
        uint64_t snapshot_revision = 0;
        bool map_version_is_pose_proxy = false;
        bool surface_stale_for_map_version = false;
        // A retained surface may have an older producing map version when its
        // complete frozen fusion dependency set still matches the current map.
        bool surface_map_version_compatible = false;
        uint64_t surface_compatible_map_version = 0;
        bool surface_dependency_version_match = false;
        bool surface_dependency_version_failure = false;
        std::shared_ptr<const DepthSurfaceDependencyCertificate> surface_dependency_certificate;
        bool previous_surface_retained = false;
        size_t inferences_this_step = 0;
        size_t inference_cache_hits = 0;
        size_t eligible_keyframes = 0;
        size_t cached_validated_views = 0;
        size_t working_neighborhood = 0;
        size_t views_affine_accepted = 0;
        size_t views_affine_rejected = 0;
        size_t views_deferred = 0;
        size_t views_superseded = 0;
        size_t temporal_proxy_pairs = 0;
        size_t speculative_revisit_pairs = 0;
        size_t proven_sequential_pairs = 0;
        size_t proven_loop_pairs = 0;
        size_t graph_residuals = 0;
        DepthDecision graph_decision = DepthDecision::Unchanged;
        std::string graph_reason;
        DepthAcceptanceMetrics candidate;
        DepthAcceptanceMetrics applied;
        double inference_seconds = 0;
        double affine_seconds = 0;
        double graph_seconds = 0;
        double validation_seconds = 0;
        double fusion_seconds = 0;
        // Subsets of full reconstruction/step time, not additional work clocks.
        double fusion_input_seconds = 0, fusion_rebuild_seconds = 0, fusion_progress_seconds = 0;
        double depth_status_publication_seconds = 0;
        size_t depth_status_publications = 0;
        size_t learned_depth_refinement_skipped = 0;
        size_t learned_depth_refinement_attempts = 0, learned_depth_refinement_retries = 0;
        size_t learned_depth_refinement_k2_runs = 0, learned_depth_refinement_seed_changes = 0;
        size_t learned_depth_refinement_suppressed_revisions = 0, learned_depth_refinement_rescales = 0;
        double learned_depth_refinement_seconds = 0;
        double learned_depth_refinement_cpu_seconds = 0;
        size_t learned_depth_refinement_witness_changes = 0;
        size_t learned_refinement_capture_bytes = 0;
        std::vector<LearnedDepthRefinementDiagnostics> learned_depth_refinement;
        double step_seconds = 0;
        bool fusion_rebuilt = false;
        bool fusion_incremental = false;
        bool fusion_dirty_refit = false;
        bool fusion_deferred = false;
        float fusion_voxel_size = 0;
        size_t fusion_views = 0;
        size_t fusion_new_views = 0;
        size_t fusion_moved_views = 0;
        double fusion_pose_delta_max_voxels = 0;
        double fusion_pose_delta_median_voxels = 0;
        size_t fusion_reused_source_views = 0, fusion_recomputed_source_views = 0;
        size_t fusion_cached_source_views = 0, fusion_cached_contribution_bytes = 0;
        size_t fusion_allocation_attempts = 0, fusion_output_count = 0, fusion_output_target = 0;
        uint64_t fusion_pixels_with_zero_support = 0, fusion_pixels_with_one_support = 0;
        uint64_t fusion_pixels_with_two_or_more_supports = 0;
        uint64_t fusion_single_support_deposited = 0;
        uint64_t fusion_pixels_dropped_single_support = 0, fusion_pixels_dropped_three_percent = 0, fusion_anchor_deposits = 0;
        double fusion_consensus_displacement_median = 0, fusion_consensus_displacement_p95 = 0;
        size_t fusion_stale_views_rebuilt = 0;
        std::string fusion_failure;
        bool fusion_fatal = false;
        DepthMemoryAccounting memory;
        std::string residual_weighting =
            "uncalibrated_frontend_mean_w2_x_depth_mask_not_covariance";
        DepthProvenanceStats provenance;
        std::vector<uint32_t> working_view_ids;
        std::vector<DepthSurfaceView> surface_views; // Actual current cloud contributions, including retained clouds.
        std::vector<DepthViewDiagnostics> views;
    };

    // Pure, fail-closed revalidation of a queued result against the current public
    // source snapshot. The certificate is produced only after the worker proves
    // its private input generations and retains the exact output handles.
    bool depthSurfaceDependenciesMatch(
        const Snapshot& candidate,
        const Snapshot& latest,
        const DepthSurfaceDependencyCertificate& certificate);

    class DepthProcessor {
    public:
        explicit DepthProcessor(std::filesystem::path weights, std::string surface_policy = "balanced",
                                SurfaceConsolidationMode surface_consolidation = SurfaceConsolidationMode::On);
        ~DepthProcessor();
        DepthProcessor(const DepthProcessor&) = delete;
        DepthProcessor& operator=(const DepthProcessor&) = delete;
        DepthProcessor(DepthProcessor&&) noexcept;
        DepthProcessor& operator=(DepthProcessor&&) noexcept;

        DepthStepDiagnostics process(Snapshot& state, const DepthStepRequest& request,
                                     std::stop_token stop, const std::function<void()>& publish);
        const DepthStepDiagnostics& last() const;
        const std::string& fatalError() const;
        size_t retainedRefinementCaptureBytes() const;
        DepthMemoryAccounting memoryAccounting() const;
        bool model_loaded() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    struct DepthFusionInput;

    struct LearnedDepthCorrectionReport {
        bool accepted = false;
        bool used_field = false;
        size_t train_samples = 0;
        size_t validation_samples = 0;
        size_t lower_half_mvs_samples = 0;
        double val_error_before = 0.0;
        double val_error_after = 0.0;
        double planar_residual_before = 0.0;
        double planar_residual_after = 0.0;
        double boundary_jump_before = 0.0;
        double boundary_jump_after = 0.0;
        double inv_depth_scale = 1.0;
        double inv_depth_shift = 0.0;
    };

    // Fits and validates a plane-preserving inverse-depth affine correction (plus optional
    // gated residual field) on unrefined pixels of `input` using spatially stratified anchors,
    // planar curvature preservation, and MVS-boundary continuity checks. Installs lazy
    // bounded materializers on `input` instead of retaining dense depth/normal copies.
    LearnedDepthCorrectionReport applyValidatedLearnedDepthCorrection(
        DepthFusionInput& input,
        const CameraSample& camera,
        std::span<const float> seed_depth,
        bool refresh_mvs_normals_when_rejected);

    void addDepthDetail(Snapshot& state, const std::filesystem::path& weights,
                        std::stop_token stop, const std::function<void()>& publish,
                        int depth_tokens = core::nn::models::kDa3ProductionTokens);

    // Copies depth progress/telemetry onto `to` without overwriting tensor-identity metadata
    // (`depth_map_version`, `depth_warp_epoch`, `depth_surface_stale`, compatibility version)
    // owned by `to.depth_points` until `acceptDepth` actually swaps in the new tensors.
    void copyDepthStatus(Snapshot& to, const Snapshot& from);
} // namespace lfs::slam
