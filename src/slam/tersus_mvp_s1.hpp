/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "recording_metadata.hpp"
#include "rig_camera.hpp"
#include <io/mcap_reader.hpp>

#include <Eigen/Core>
#include <array>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    struct TersusCameraCalibration {
        std::string name;
        std::string topic;
        int width = 0;
        int height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        std::array<double, 4> k{}; // OPENCV_FISHEYE k1..k4
        double theta_max = 1.65;

        // OpenCV camera frame (+X right, +Y down, +Z forward) from LiDAR frame:
        // p_cam = R_cam_lidar * p_lidar + t_cam_lidar.
        Eigen::Matrix3d R_cam_lidar = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_cam_lidar = Eigen::Vector3d::Zero();

        // Derived camera frame from IMU frame:
        // p_cam = R_cam_imu * p_imu + t_cam_imu.
        Eigen::Matrix3d R_cam_imu = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_cam_imu = Eigen::Vector3d::Zero();

        [[nodiscard]] rig::LensCalibration toRigLensCalibration() const;
    };

    struct TersusMvpS1Capture {
        std::filesystem::path root_dir;
        std::filesystem::path mcap_path;
        std::filesystem::path calibration_path;
        std::filesystem::path device_info_path;
        std::filesystem::path metadata_yaml_path;
        std::filesystem::path preview_cloud_path;
        std::filesystem::path preview_image_path;
        std::filesystem::path odometry_path;
        std::string model = "MVP-S1";
        std::string serial_number;
        std::string firmware;
        std::string calibration_time;
        bool imu_calibrated = false;

        // LiDAR-to-IMU transform: p_imu = R_imu_lidar * p_lidar + t_imu_lidar.
        Eigen::Matrix3d R_imu_lidar = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_imu_lidar = Eigen::Vector3d::Zero();

        // Optional GNSS antenna phase-center lever arm expressed in IMU body frame.
        Eigen::Vector3d t_imu_gnss = Eigen::Vector3d::Zero();
        bool has_gnss_lever_arm = false;

        std::vector<TersusCameraCalibration> cameras; // Ordered [left, right]
        std::string imu_topic = "/livox/imu";
        std::string lidar_topic = "/livox/lidar";
        std::string rtk_nmea_topic = "/rtk/nmea";
        std::string rtk_time_topic = "/rtk/time";
        std::string system_info_topic = "/system_info";
    };

    // Computes the monotonic angular limit for a 4-term equidistant fisheye polynomial.
    [[nodiscard]] double computeFisheyeThetaMax(const std::array<double, 4>& k, double f_min, int min_dim) noexcept;

    // Fast non-throwing check for a Tersus MVP-S1 capture directory or MCAP file.
    [[nodiscard]] bool isTersusMvpS1Capture(const std::filesystem::path& path) noexcept;

    // Resolves paths and loads factory camera/LiDAR/IMU calibration from info/calibration.json.
    [[nodiscard]] TersusMvpS1Capture loadTersusMvpS1Capture(const std::filesystem::path& path);

    // Inspects a Tersus MVP-S1 capture and builds RecordingMetadata for the UI and Session.
    [[nodiscard]] RecordingMetadata readTersusMvpS1Metadata(const std::filesystem::path& path,
                                                            CameraVendor vendor,
                                                            std::stop_token stop = {});

} // namespace lfs::slam
