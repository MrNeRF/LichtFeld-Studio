/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "calibration.hpp"
#include "preview.hpp"
#include "rig_frontend.hpp"
#include "rig_state.hpp"
#include "video.hpp"

#include <slam/session.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <unordered_set>
#include <vector>

namespace lfs::slam::engine {
    class SlamMap;
    class CameraModel;
} // namespace lfs::slam::engine

namespace lfs::slam {

    struct LoopClosureReceipt {
        uint64_t closure_serial = 0;
        bool applied = false;
        uint32_t current_keyframe_id = 0;
        uint32_t candidate_keyframe_id = 0;
        double current_timestamp = 0.0;
        double candidate_timestamp = 0.0;
        uint32_t raw_matches = 0;
        uint32_t optimized_inliers = 0;
        uint32_t final_projection_matches = 0;
        double candidate_to_current_scale = 1.0;
        std::array<double, 9> candidate_to_current_rotation{};
        std::array<double, 3> candidate_to_current_translation{};
    };

    // Immutable RootSIFT output prepared on the decoder-side feature worker.
    struct PreparedSlamFeatures;
    struct RecordingMetadata;

    class Tracker {
    public:
        Tracker(const Calibration& calibration, const Options& options, std::stop_token stop,
                const RecordingMetadata* metadata = nullptr);
        Tracker(const rig::RigFrontendOptions& cameras, const Options& options, std::stop_token stop,
                const RecordingMetadata& metadata);
        Tracker(const std::vector<rig::RigFrontendOptions>& rig_bodies, uint8_t initial_body_index,
                const Options& options, std::stop_token stop, const RecordingMetadata& metadata);
        ~Tracker();

        Tracker(const Tracker&) = delete;
        Tracker& operator=(const Tracker&) = delete;

        struct KltDiagnostics {
            bool enabled = false;
            bool clip_disabled = false;
            size_t cooldown_remaining = 0;
            size_t consecutive_failures = 0;
            size_t failed_probes = 0;
            size_t clip_accepted = 0;
            size_t frames_total = 0;
            size_t sift_frames_total = 0;
            size_t fail_seed = 0;
            size_t fail_low_track = 0;
            size_t fail_pose = 0;
            size_t fail_kf_due = 0;
            size_t fail_warp = 0;
        };

        std::shared_ptr<PreparedSlamFeatures> prepare(const VideoFrame& frame);
        [[nodiscard]] bool shouldSkipEagerPrepare() const;
        [[nodiscard]] bool isTrackingConfidently() const;
        [[nodiscard]] KltDiagnostics kltDiagnostics() const;
        uint8_t beginNewClip(uint32_t clip_id, const Calibration* mono_calibration = nullptr,
                             double time_offset = 0.0, const RecordingMetadata* rig_metadata = nullptr,
                             uint8_t rig_body_index = 0);
        void setApertureMasks(uint32_t clip_id, core::Tensor tracking_mask, core::Tensor native_mask);
        void process(const VideoFrame& frame, Snapshot& state,
                     const std::shared_ptr<PreparedSlamFeatures>& prepared = {});
        // Defer any flight-derived vertical until depth processing has finished.
        GravityAlignment finish(Snapshot& state, const std::function<void()>& publish,
                                const std::function<bool(engine::SlamMap&, engine::CameraModel&)>& on_refine_camera = {},
                                const RecordingMetadata* metadata = nullptr);

        [[nodiscard]] bool tryProcessRigKlt(uint64_t pair_index, double timestamp,
                                            const std::array<core::Tensor, 2>& lens_rgb,
                                            const std::array<core::Tensor, 2>& lens_masks,
                                            Snapshot& state, rig::RigTrackingState& out,
                                            double* out_klt_ms = nullptr);
        rig::RigTrackingState process(const rig::RigFrontendFrame& frame, Snapshot& state,
                                      const rig::CrossLensSiftMatches* cross_lens_matches = nullptr,
                                      const std::array<core::Tensor, 2>* lens_rgb = nullptr,
                                      const std::array<core::Tensor, 2>* klt_lens_rgb = nullptr);
        rig::MapSnapshot rigMap(bool bulk = true, bool include_depth_provenance = true, bool incremental = false,
                                const std::unordered_set<uint64_t>* depth_view_pairs = nullptr,
                                const std::unordered_set<uint64_t>* refresh_depth_pairs = nullptr,
                                const std::unordered_set<uint64_t>* sparse_obs_pairs = nullptr) const;
        void publishSnapshot(Snapshot& state, bool force_bulk = false);
        engine::SlamMap& map();
        const engine::SlamMap& map() const;
        [[nodiscard]] engine::CameraModel cameraModel() const;
        std::optional<Eigen::Vector3d> rigImageUp(double timestamp) const;

        struct SlamKeyframePose {
            uint64_t pair_index = 0;
            double timestamp = 0.0;
            Eigen::Matrix3d R_cw = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_cw = Eigen::Vector3d::Zero();
        };
        std::vector<SlamKeyframePose> slamKeyframePoses() const;
        std::vector<SlamKeyframePose> trackedTrajectoryPoses() const;

        const std::vector<DisplayPoint>& imagePoints() const;
        MatchPreviewInput matchPreviewInput(unsigned sensor = 0) const;
        void cacheRigPreview(double timestamp, unsigned sensor, const core::Tensor& preview_rgb);
        const std::vector<LoopClosureReceipt>& loopClosureReceipts() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    [[nodiscard]] rig::CrossLensSiftMatches matchRigCrossLensSift(const rig::RigFrontendFrame& frame);

} // namespace lfs::slam
