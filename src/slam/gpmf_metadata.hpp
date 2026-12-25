/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    struct GpmfVecSample {
        double time_s = 0.0; // seconds relative to video frame 0
        Eigen::Vector3d value = Eigen::Vector3d::Zero();
    };

    struct GpmfGpsSample {
        double time_s = 0.0;
        double lat_deg = 0.0;
        double lon_deg = 0.0;
        double alt_m = 0.0;
        double dop = 99.99;
        int fix = 0;
    };

    // Parsed embedded GPMF (`gpmd`) container telemetry for an MP4/MOV recording.
    // Gyroscope (rad/s), accelerometer (m/s^2, specific force), and gravity vectors are
    // transformed via each stream's declared ORIN mapping and display rotation into
    // right-handed upright OpenCV camera coordinates (+X right, +Y down, +Z forward).
    struct GpmfMetadata {
        bool recognized = false;
        std::string device_name;
        std::string warning;
        int display_rotation_degrees = 0;
        double video_fps = 0.0;
        double duration_seconds = 0.0;
        bool stabilization_known = false;
        bool stabilization_off = true;
        double iori_variation_p95_deg = 0.0;

        std::vector<GpmfVecSample> gyroscope;     // upright OpenCV camera frame, rad/s
        std::vector<GpmfVecSample> accelerometer; // upright OpenCV camera frame, m/s^2
        std::vector<GpmfVecSample> gravity;       // upright OpenCV camera frame, unit down vector
        std::vector<GpmfGpsSample> gps;

        [[nodiscard]] bool usableGyro() const {
            return recognized && warning.empty() && stabilization_off && gyroscope.size() >= 20;
        }

        [[nodiscard]] bool usableImu() const {
            return usableGyro() && accelerometer.size() >= 20;
        }

        // Integrate angular velocity from t_start to t_end (forward or backward), returning
        // R_cam(t_end)_from_cam(t_start) = exp(-integral omega_cam dt).
        [[nodiscard]] std::optional<Eigen::Matrix3d> integrateRotation(double t_start, double t_end) const;

        // Unit gravity direction (+down in OpenCV camera frame) near t_s.
        [[nodiscard]] std::optional<Eigen::Vector3d> gravityAt(double t_s) const;
    };

    struct GpmfRigSync {
        bool valid = false;
        std::vector<double> offsets_s;             // t_common = t_local_s + offsets_s[s]; offsets_s[0] == 0
        std::vector<Eigen::Matrix3d> R_s_from_ref; // gyro-estimated relative rotation cam_s <- cam_0
        std::vector<double> correlation;
        std::vector<double> gravity_median_deg;
        std::string summary;
    };

    // Bounded reader for MP4/MOV files containing a `gpmd` data stream.
    // Returns std::nullopt immediately when no `gpmd` track is present.
    std::optional<GpmfMetadata> readGpmfMetadata(const std::filesystem::path& path,
                                                 std::stop_token stop = {});

    // Synchronize N >= 2 multi-camera GPMF clips by 200 Hz gyroscope cross-correlation,
    // 3D Kabsch rotation fitting, sub-millisecond vector refinement, and gravity verification.
    GpmfRigSync synchronizeGpmfRig(std::span<const std::optional<GpmfMetadata>> clips);
} // namespace lfs::slam
