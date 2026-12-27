/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "gpu_service.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace lfs::slam {

    struct SkyMaskConfig {
        bool enabled = true;
        bool cache_only = true;
        size_t expected_lens_count = 1;
        std::filesystem::path weights;
        int depth_tokens = 256;
        float erosion_margin_fraction = 0.025f;
        float indoor_sky_threshold_fraction = 0.02f;
        int indoor_probe_streak_required = 3;
        int indoor_wake_keyframe_interval = 40;
        double min_probe_interval_s = 0.5;
        uint64_t min_probe_frame_gap = 15;
        uint64_t init_probe_frame_gap = 5;
        double min_rotation_reprobe_deg = 15.0;
        size_t min_valid_keypoints_guard = 80;
        float max_drop_fraction_guard = 0.85f;
        int max_consecutive_failures = 3;
    };

    struct SkyValidMaskResult {
        std::vector<uint8_t> valid_mask; // 255 = valid non-sky, 0 = sky (with margin erosion)
        int width = 0;
        int height = 0;
        float raw_sky_fraction = 0.0f;
        float masked_sky_fraction = 0.0f;
    };

    // Detects near-black outside-circle / letterbox border regions connected to all 4 image corners
    // (such as circular-fisheye lenses) from per-pixel max(R, G, B) values and returns a width*height
    // mask (1 = active lens pixel, 0 = excluded black corner border). Returns an empty vector when no
    // valid corner border is present or if the frame is predominantly black, leaving full-frame
    // denominators unchanged on normal rectilinear imagery.
    [[nodiscard]] std::vector<uint8_t> buildActiveLensPixelMask(
        const uint8_t* max_rgb,
        int width,
        int height);

    // Builds a compact CPU uint8 valid mask (255 = non-sky, 0 = sky) from DA3 sky head output,
    // eroding non-sky boundaries by a small margin so cloud-horizon fringes do not spawn SIFT corners.
    // Optional `active_pixel_mask` (width * height; nonzero = inside active lens domain, 0 = excluded
    // outside-circle border) restricts sky classification and sky-fraction denominators to active
    // sensor pixels so black circular-fisheye corners never dilute `raw_sky_fraction`.
    [[nodiscard]] SkyValidMaskResult buildSkyValidMask(
        const float* sky_prob,
        const float* raw_depth,
        int width,
        int height,
        float sky_threshold,
        float erosion_margin_fraction = 0.025f,
        const uint8_t* active_pixel_mask = nullptr);

    struct SkyFilterResult {
        std::vector<uint8_t> keep; // 1 = keep, 0 = sky-rejected
        size_t rejected_count = 0;
        bool fallback_triggered = false;
    };

    // Strictly SLAM-internal sky keypoint filter using the existing DA3METRIC-LARGE sky head.
    // Never modifies exported user/operator masks. Supports pinhole, fisheye, and dual-lens rigs
    // via exact rotation-at-infinity bearing reprojection between sparse DA3 sky probes, with
    // adaptive indoor fast-skip and a starvation safety guard.
    class SkyMaskTracker {
    public:
        enum class Mode : uint8_t { Active = 0,
                                    IndoorSkip = 1 };

        // Optional injectable probe function for deterministic CPU unit testing.
        using ProbeFn = std::function<SkyValidMaskResult(
            size_t lens_slot, const core::Tensor& rgb, int display_rotation)>;

        explicit SkyMaskTracker(SkyMaskConfig config = {},
                                std::stop_token stop = {},
                                ProbeFn custom_probe = {});
        ~SkyMaskTracker();

        SkyMaskTracker(const SkyMaskTracker&) = delete;
        SkyMaskTracker& operator=(const SkyMaskTracker&) = delete;

        [[nodiscard]] bool enabled() const noexcept { return active_; }
        [[nodiscard]] Mode mode() const noexcept { return mode_; }
        [[nodiscard]] bool hasActiveSkyMask(size_t lens_slot) const noexcept;
        [[nodiscard]] float lastSkyFraction() const noexcept { return last_sky_fraction_; }
        [[nodiscard]] size_t probeCount() const noexcept { return probe_count_; }
        [[nodiscard]] size_t totalRejectedKeypoints() const noexcept { return total_rejected_keypoints_; }

        void resetForClip();
        void invalidateReference(size_t lens_slot);
        void invalidateAllReferences();
        void release();

        // Notify that a new keyframe was inserted (tracks indoor wake-up cadence).
        void notifyKeyframeInserted();

        [[nodiscard]] bool shouldProbe(size_t lens_slot,
                                       bool initialized,
                                       bool is_new_keyframe,
                                       double timestamp,
                                       uint64_t frame_index,
                                       const std::optional<Eigen::Matrix3d>& R_cur_sensor_cw) const;

        // Run a DA3 sky probe for `lens_slot` and store the resulting reference mask + rotation.
        bool probeFrame(size_t lens_slot,
                        const core::Tensor& rgb,
                        int image_width,
                        int image_height,
                        int display_rotation,
                        double timestamp,
                        uint64_t frame_index,
                        const std::optional<Eigen::Matrix3d>& R_ref_sensor_cw);

        // Update the stored reference rotation for a just-probed initialization frame once its pose is known.
        void updateReferenceRotation(size_t lens_slot, const Eigen::Matrix3d& R_ref_sensor_cw);

        // Filter candidate feature bearings on `lens_slot` using rotation-at-infinity reprojection
        // into the last probed sky keyframe mask. Enforces starvation guard (< 80 valid or > 85% drop).
        [[nodiscard]] SkyFilterResult filterBearings(
            size_t lens_slot,
            std::span<const Eigen::Vector3d> bearings_sensor,
            const std::optional<Eigen::Matrix3d>& R_cur_sensor_cw,
            const engine::CameraModel& camera,
            unsigned sensor_idx) const;

        // Record accepted rejections into telemetry counter.
        void recordRejections(size_t count) noexcept { total_rejected_keypoints_ += count; }

    private:
        struct LensRef {
            std::vector<uint8_t> valid_mask;
            int mask_w = 0;
            int mask_h = 0;
            int image_w = 0;
            int image_h = 0;
            Eigen::Matrix3d R_ref_cw = Eigen::Matrix3d::Identity();
            bool has_R_ref = false;
            float raw_sky_fraction = 0.0f;
            float masked_sky_fraction = 0.0f;
            double last_probe_timestamp = -1e9;
            uint64_t last_probe_frame = 0;
            bool has_ever_probed = false; // Tracks probe cadence throttling (preserved across reference invalidation).
            bool has_valid_mask = false;  // True when valid_mask holds an active reference mask.
        };

        void ensureLensSlot(size_t lens_slot);
        void updateAdaptiveMode(float frame_sky_fraction);
        void recordProbeCycleResult(size_t lens_slot, uint64_t frame_index, float raw_sky_fraction);
        void recordProbeFailure(uint64_t frame_index, double timestamp, bool permanent);
        [[nodiscard]] SkyValidMaskResult runDa3SkyProbe(const core::Tensor& rgb, int display_rotation,
                                                        bool& out_permanent_error);

        SkyMaskConfig config_;
        std::stop_token stop_;
        ProbeFn custom_probe_;
        std::filesystem::path resolved_weights_;
        SlamGpuService::DepthModelLease depth_lease_;
        bool active_ = false;
        Mode mode_ = Mode::Active;
        int consecutive_no_sky_probes_ = 0;
        int keyframes_since_probe_ = 0;
        float last_sky_fraction_ = 0.0f;
        size_t probe_count_ = 0;
        size_t total_rejected_keypoints_ = 0;
        int consecutive_failures_ = 0;
        uint64_t next_retry_frame_ = 0;
        double next_retry_timestamp_ = -1e9;
        std::vector<uint8_t> cycle_probed_;
        float cycle_max_sky_ = 0.0f;
        bool wake_cycle_active_ = false;
        uint64_t cycle_frame_index_ = UINT64_MAX;
        std::vector<LensRef> lenses_;
    };

} // namespace lfs::slam
