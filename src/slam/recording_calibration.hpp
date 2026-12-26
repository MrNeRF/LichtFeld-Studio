/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "calibration.hpp"
#include "rig_frontend.hpp"
#include <limits>
#include <nlohmann/json.hpp>
#include <slam/recording.hpp>
#include <stop_token>

namespace lfs::slam {
    struct RecordingMetadata;

    // A named calibration from this recording. Native coordinates retain the
    // vendor's focal lengths and distortion; the local image may be one tile
    // of the vendor calibration canvas. Rig extrinsics remain separate.
    struct RecordingLensProfile {
        std::string id, name, role, source;
        int metadata_stream_index = -1;
        unsigned lens_index = 0;
        rig::LensCalibration calibration;
        nlohmann::json raw_geometry;
        std::string mapping, status;
        bool supported = false;
    };

    [[nodiscard]] std::shared_ptr<const RecordingPreviewCalibration> recordingPreviewCalibration(const RecordingMetadata&);

    std::vector<RecordingLensProfile> recordingLensProfiles(const RecordingMetadata&);

    // Computes a physically valid, strictly monotonic angular limit theta_max (in radians)
    // for a five-term theta-polynomial + tangential fisheye profile, bounded by both
    // derivative monotonicity and the valid image-circle radius.
    [[nodiscard]] double computeMonotonicThetaMax5(const rig::LensCalibration& calibration,
                                                   double physical_radius_px = 0.0);

    // Selects the highest-priority supported (master, slave) lens profile pair for
    // dual-fisheye Osmo 360 recordings (preferring native_refine_* over native_*).
    [[nodiscard]] bool selectBestOsmoProfilePair(const RecordingMetadata& metadata,
                                                 RecordingLensProfile& master_out,
                                                 RecordingLensProfile& slave_out);

    // The caller selects the profile and its video stream explicitly. The
    // affine composes calibration-to-source and source-to-processing resize
    // using pixel centers; coefficients are never refitted or shared by lenses.
    rig::RigFrontendCamera recordingLensCamera(const RecordingMetadata&,
                                               const std::string& profile_id,
                                               int video_stream_index,
                                               int processing_width,
                                               int processing_height,
                                               rig::InverseBranch branch = rig::InverseBranch::RejectAmbiguous);

    struct RecordingLensSelection {
        int video_stream_index = -1;
        std::string profile_id;
        rig::InverseBranch inverse_branch = rig::InverseBranch::RejectAmbiguous;
    };

    // Geometry is supplied independently: loading lens intrinsics must not
    // silently manufacture a baseline or an opposite-camera rotation.
    rig::RigFrontendOptions recordingRigFrontendOptions(
        const RecordingMetadata&, const std::array<RecordingLensSelection, 2>&,
        int processing_width, int processing_height,
        const std::array<Eigen::Matrix3d, 2>& sensor_from_rig_rotations,
        const std::array<Eigen::Vector3d, 2>& sensor_from_rig_translations);

    // A recording sidecar supplies only the fixed sensor relationship and
    // explicit profile/stream assignments. Intrinsics still come from the video.
    std::filesystem::path recordingRigSidecar(const std::filesystem::path& video);
    rig::RigFrontendOptions loadRecordingRigConfiguration(
        const RecordingMetadata&, const std::filesystem::path&, int processing_width);

    struct InsvMetadata;

    struct Insta360SingleLensCandidate {
        Calibration calibration;
        std::string crop_label;
        double fit_rms_px = 0.0;
        double fit_max_px = 0.0;
    };

    // Derives physically valid OPENCV_FISHEYE calibration candidates for a single-track
    // Insta360 recording from its embedded 1-lens calibration profile (offset_v3 / offset_v6)
    // and window_crop_info at the encoded video resolution.
    [[nodiscard]] std::vector<Insta360SingleLensCandidate>
    deriveInsta360SingleLensFisheyeCandidates(const InsvMetadata& metadata,
                                              int video_width, int video_height);

    // Reads maker-only Insta360 trailer metadata (if present) and derives single-lens
    // OPENCV_FISHEYE calibration candidates at (video_width, video_height).
    // Returns empty for non-Insta360 recordings or recordings without a valid 1-lens profile.
    [[nodiscard]] std::vector<Insta360SingleLensCandidate>
    deriveInsta360SingleLensFisheyeCandidatesForVideo(const std::filesystem::path& video_path,
                                                      int video_width, int video_height,
                                                      std::stop_token stop = {});

    struct VideoOptions;

    struct MotionMatchPair {
        std::vector<glm::dvec2> pts1; // Matched pixels in frame 1 at probe resolution.
        std::vector<glm::dvec2> pts2; // Matched pixels in frame 2 at probe resolution.
    };

    struct EpipolarModelScore {
        double mean_msac_px = std::numeric_limits<double>::infinity();
        double peripheral_msac_px = std::numeric_limits<double>::infinity();
        double median_inlier_px = std::numeric_limits<double>::infinity();
        size_t inliers_2px = 0;
        size_t total_matches = 0;
        size_t peripheral_matches = 0;
        size_t pairs_evaluated = 0;
        bool valid = false;
    };

    // Evaluates a candidate Calibration (scaled to probe resolution) on two-view matched
    // correspondences via exact directional pixel-space 5-point Essential Matrix RANSAC.
    [[nodiscard]] EpipolarModelScore scoreCalibrationOnMatchPairs(
        const Calibration& cal_at_probe,
        const std::vector<MotionMatchPair>& pairs,
        std::stop_token stop = {});

    struct EpipolarSelectionDecision {
        int best_index = -1;
        EpipolarModelScore best_score;
        EpipolarModelScore pinhole_score;
    };

    // Compares factory fisheye candidates against a pinhole baseline using exact directional
    // pixel-space two-view epipolar residuals over a common match population. Accepts a fisheye
    // candidate ONLY when it strictly improves overall and peripheral pixel epipolar error
    // (with sufficient peripheral evidence) and strictly increases <2px inlier count, ensuring
    // Linear / Dewarp-ON rectilinear clips always fall back cleanly to pinhole.
    [[nodiscard]] EpipolarSelectionDecision selectBestCandidateByEpipolarGeometry(
        const std::vector<Calibration>& candidates_at_probe,
        const Calibration& pinhole_at_probe,
        const std::vector<MotionMatchPair>& pairs,
        std::stop_token stop = {});

    // End-to-end single-lens Insta360 factory fisheye verification: derives candidates from
    // embedded trailer metadata (no-op for non-Insta360 videos) and verifies them against
    // pinhole_baseline using SIFT matches on sampled video frame pairs.
    [[nodiscard]] std::optional<Insta360SingleLensCandidate>
    verifyInsta360SingleLensFisheyeForVideo(const std::filesystem::path& video_path,
                                            const VideoOptions& base_video_opts,
                                            const Calibration& pinhole_baseline,
                                            std::stop_token stop = {});

    void appendRecordingLensReport(RecordingMetadata&);
} // namespace lfs::slam
