/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "mcap_reader.hpp"
#include "recording_metadata.hpp"
#include "rig_camera.hpp"

#include <Eigen/Core>
#include <array>
#include <core/tensor.hpp>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>
#include <utility>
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

        std::vector<TersusCameraCalibration> cameras; // Ordered [left, right]
        std::string imu_topic = "/livox/imu";
        std::string lidar_topic = "/livox/lidar";
    };

    struct TersusMetadataYaml {
        std::string start_time;
        std::string end_time;
        std::string duration;
        std::string size;
        std::string rtk_fixed_ratio;
        int image_num = 0;
    };

    struct TersusOdometrySample {
        double time_s = 0.0; // Seconds relative to MCAP start.
        Eigen::Vector3d pos_world = Eigen::Vector3d::Zero();
        Eigen::Vector3d pos_dataset = Eigen::Vector3d::Zero();
        double yaw_rad = 0.0;
        double speed_mps = 0.0;
    };

    struct TersusOdometry {
        std::vector<TersusOdometrySample> samples;
        double path_length_m = 0.0;
        std::vector<std::pair<double, double>> at_rest_spans; // [start_s, end_s] on canonical MCAP clock.
    };

    struct BinaryPcdCloud {
        core::Tensor positions; // CPU float32 [N, 3] in LichtFeld dataset frame (+X right, +Y down, +Z fwd).
        core::Tensor colors;    // CPU uint8 [N, 3] RGB.
        size_t total_points_in_file = 0;
    };

    // Parses Tersus metadata.yaml (start_time, duration, rtk_fixed_ratio, image_num).
    [[nodiscard]] TersusMetadataYaml loadTersusMetadataYaml(const std::filesystem::path& path);

    // Reads Tersus odom-realtime.csv aligned to canonical MCAP start_time_ns, computing walked path
    // length, smoothed walking speed (1 s centered window), and at-rest spans (< 0.08 m/s for >= 2.0 s).
    [[nodiscard]] TersusOdometry loadTersusOdometry(const std::filesystem::path& csv_path,
                                                    uint64_t mcap_start_ns,
                                                    double at_rest_speed_mps = 0.08,
                                                    double at_rest_min_s = 2.0);

    // Loads binary PCD (x y z rgb) into LichtFeld dataset-frame float32 positions + uint8 RGB colors.
    [[nodiscard]] BinaryPcdCloud loadBinaryPcd(const std::filesystem::path& path, int keep_every = 1);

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
