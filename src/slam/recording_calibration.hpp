/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "rig_frontend.hpp"
#include <nlohmann/json.hpp>
#include <slam/recording.hpp>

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

    void appendRecordingLensReport(RecordingMetadata&);
} // namespace lfs::slam
