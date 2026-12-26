/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "gpmf_metadata.hpp"

#include <Eigen/Core>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    struct CompanionTelemetryResult {
        GpmfMetadata gpmf;
        std::string format;
        std::vector<std::filesystem::path> source_paths;
    };

    // Transforms a 3D vector from the Android hardware sensor frame (+X right, +Y up, +Z out of screen)
    // into upright OpenCV camera coordinates (+X right, +Y down, +Z forward) composed with the video's
    // display rotation (clockwise degrees to rotate raw video upright) and raw pixel orientation.
    [[nodiscard]] Eigen::Matrix3d androidSensorToUprightOpenCV(int display_rotation_degrees,
                                                               int video_width = 0,
                                                               int video_height = 0) noexcept;

    // Auto-discovers and parses companion IMU/GPS telemetry beside an MP4/MOV recording:
    //  - OpenCamera Sensors (*_gyro.csv, *_accel.csv, *_timestamps.csv, *_gps.csv)
    //  - VideoIMUCapture (.pb wire-format protobuf or .csv)
    //  - Generic companion .csv / .txt / .srt IMU+GPS logs
    // Returns std::nullopt when no supported companion telemetry is found beside `video_path`.
    [[nodiscard]] std::optional<CompanionTelemetryResult> readCompanionTelemetry(
        const std::filesystem::path& video_path,
        int display_rotation_degrees = 0,
        int video_width = 0,
        int video_height = 0,
        double video_fps = 0.0,
        double duration_seconds = 0.0,
        std::stop_token stop = {});

} // namespace lfs::slam
