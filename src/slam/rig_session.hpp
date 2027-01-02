/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "recording_metadata.hpp"
#include "rig_frontend.hpp"
#include "rig_self_calibration.hpp"
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <slam/session.hpp>
#include <span>

namespace lfs::slam::rig {
    struct MapPoint;
}

namespace lfs::slam {
    struct NativeColmapCamera {
        int model_id = 0; // 5 = OPENCV_FISHEYE, 10 = THIN_PRISM_FISHEYE
        int width = 0;
        int height = 0;
        std::vector<double> params;
        double rms_error_px = 0.0;
        double max_error_px = 0.0;
        double radial_limit_deg = 0.0;
    };
    NativeColmapCamera rigLensToNativeColmapCamera(const rig::RigFrontendCamera& lens,
                                                   int native_w, int native_h);
    core::Tensor buildNativeLensValidMask(const rig::RigFrontendCamera& lens,
                                          int native_w, int native_h,
                                          const core::Tensor& sample_rgb_tracking,
                                          const CaptureMaskSpec* capture_masks = nullptr,
                                          size_t lens_idx = 0);
    bool rigProjectedAnchorInPhysicalDomain(const CameraSample&, const rig::RigFrontendCamera&, glm::dvec3 world);
    struct RigDepthProjectionVisibility {
        CameraSample camera;
        std::vector<float> nearest_depth;
        std::vector<uint32_t> nearest_landmark;
        std::optional<uint32_t> occluder(glm::dvec3 world) const;
    };
    RigDepthProjectionVisibility rigDepthProjectionVisibility(const CameraSample&, std::span<const rig::MapPoint>);
    struct PreparedRigFrame {
        RigVideoFrame frame;
        rig::RigFrontendFrame features;
        FrameTiming timing;
        bool features_prepared = false;
        bool cross_lens_matches_ready = false;
        rig::CrossLensSiftMatches cross_lens_matches;
        bool starts_new_clip = false;
        uint32_t clip_id = 0;
        uint8_t rig_body_index = 0;
        double clip_time_offset = 0.0;
        std::shared_ptr<const RecordingMetadata> clip_metadata;
        VideoCounterTotals completed_counters;
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_video_colors;
    };
    // Owns the synchronized reader, calibrated frontend and one shared rig map.
    // Session owns thread lifetime, pause, cancellation and publication.
    class RigTrackingPipeline {
    public:
        RigTrackingPipeline(const Options&, const RecordingMetadata&, std::stop_token,
                            const SelfCalibProgressCallback& startup_progress = {});
        ~RigTrackingPipeline();
        void setSourceEpoch(std::chrono::steady_clock::time_point);
        void shiftSourceEpoch(std::chrono::steady_clock::duration);
        bool prepareNext(PreparedRigFrame&);
        bool decodeNext(PreparedRigFrame&);
        void extractFeatures(PreparedRigFrame&);
        [[nodiscard]] bool canSkipEagerFeatures() const noexcept;
        void releaseDecodeResources();
        [[nodiscard]] std::filesystem::path detachDepthRgbDirectory();
        [[nodiscard]] double sourceFrameRate() const noexcept;
        [[nodiscard]] double durationSeconds() const noexcept;
        bool process(PreparedRigFrame&&, Snapshot&, FrameTiming&);
        void finish(Snapshot&, const std::function<void()>& publish = {});
        void refreshMap(Snapshot&);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lfs::slam
