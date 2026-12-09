/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "recording_metadata.hpp"
#include "rig_video.hpp"

#include <io/mcap_reader.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    struct ViImuSample {
        uint64_t timestamp_ns = 0;
        std::array<double, 3> gyro_radps{}; // rad/s in IMU body frame
        std::array<double, 3> accel_mps2{}; // m/s^2 specific force in IMU body frame
    };

    struct ViPoseStamped {
        uint64_t timestamp_ns = 0;
        std::string frame_id;
        std::array<double, 3> position{};
        std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
    };

    struct ViCameraCalibration {
        int width = 0;
        int height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        std::array<double, 4> k{}; // equidistant (OpenCV fisheye) k1..k4
        std::string distortion_model;
        bool has_intrinsics = false;

        // T_cam_imu: X_cam = R_cam_imu * X_imu + t_cam_imu (row-major 3x3).
        std::array<double, 9> R_cam_imu{1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::array<double, 3> t_cam_imu{};
        bool has_extrinsics = false;
    };

    struct ViMcapFramePair {
        uint64_t pair_index = 0;
        uint64_t cam0_ts_ns = 0;
        uint64_t cam1_ts_ns = 0;
        size_t cam0_entry_idx = 0;
        size_t cam1_entry_idx = 0;
        double timestamp_s = 0.0; // relative to start_time_ns
    };

    struct ViMcapMetadata {
        std::filesystem::path path;
        io::McapSummary summary;
        std::array<ViCameraCalibration, 2> cameras{};
        std::array<io::McapChannelIndex, 2> cam_indices{};
        std::array<bool, 2> cam_is_foxglove{true, true};
        std::vector<ViMcapFramePair> pairs;
        std::vector<uint64_t> all_cam0_timestamps_ns;
        std::vector<ViImuSample> imu;
        std::optional<ViPoseStamped> floorplan_init_pose;
        uint64_t start_time_ns = 0;
        double duration_seconds = 0.0;
        double native_fps = 30.0;
        double rolling_shutter_readout_s = 0.0;
    };

    // Fast non-throwing check for a dual-camera visual-inertial MCAP recording
    // (without a LiDAR point cloud stream).
    [[nodiscard]] bool isViMcapCapture(const std::filesystem::path& path) noexcept;

    // Reads calibration, extrinsics, IMU samples, and synchronized dual-camera frame index
    // from a visual-inertial MCAP recording without decoding image payloads.
    [[nodiscard]] RecordingMetadata readViMcapMetadata(
        const std::filesystem::path& path,
        CameraVendor vendor = CameraVendor::Auto,
        std::stop_token stop = {});

    // Extracts native-resolution RGB frames for requested timestamps/PTS from one camera stream
    // of a visual-inertial MCAP recording (stream_index 0 = cam0, 1 = cam1).
    void extractNativeViMcapFrames(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb_cpu)>& on_frame,
        std::stop_token stop = {});

    // Synchronized dual-fisheye random-access reader backed directly by a visual-inertial MCAP.
    class ViMcapRigReader {
    public:
        ViMcapRigReader(std::shared_ptr<const ViMcapMetadata> metadata,
                        int processing_width_per_camera,
                        std::stop_token stop = {});
        ~ViMcapRigReader();
        ViMcapRigReader(const ViMcapRigReader&) = delete;
        ViMcapRigReader& operator=(const ViMcapRigReader&) = delete;

        bool next(RigVideoFrame& output, double minimum_timestamp = 0.0);
        void seek(double timestamp);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::slam
