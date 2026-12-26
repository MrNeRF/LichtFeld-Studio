/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "recording_metadata.hpp"
#include "rig_video.hpp"

#include <io/mcap_reader.hpp>
#include <io/rosbag_reader.hpp>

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

    enum class ViContainerKind : uint8_t {
        Mcap = 0,
        Rosbag = 1,
    };

    enum class ViImageEncoding : uint8_t {
        FoxgloveProto = 0,
        Ros2CompressedCdr = 1,
        Ros1Compressed = 2,
        Ros2RawCdr = 3,
        Ros1Raw = 4,
    };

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

    struct ViOdometrySample {
        uint64_t timestamp_ns = 0;
        double timestamp_s = 0.0; // relative to start_time_ns
        std::string frame_id;
        std::string child_frame_id;
        std::array<double, 3> position{};
        std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
        std::array<double, 3> linear_vel{};
        std::array<double, 3> angular_vel{};
    };

    struct ViCameraCalibration {
        int width = 0;
        int height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        std::array<double, 4> k{}; // equidistant (OpenCV fisheye) or radial-tangential coefficients
        std::string distortion_model;
        std::string frame_id;
        bool has_intrinsics = false;
        bool is_fisheye = true;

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
        ViContainerKind container_kind = ViContainerKind::Mcap;
        size_t camera_count = 2; // 1 for monocular, 2 for dual-camera
        io::McapSummary summary;
        io::RosbagSummary rosbag_summary;
        std::array<ViCameraCalibration, 2> cameras{};
        std::array<io::McapChannelIndex, 2> cam_indices{};
        std::array<io::RosbagChannelIndex, 2> rosbag_cam_indices{};
        std::array<std::vector<uint64_t>, 2> cam_resolved_timestamps_ns{};
        std::array<bool, 2> cam_is_foxglove{true, true};
        std::array<ViImageEncoding, 2> cam_encodings{ViImageEncoding::FoxgloveProto, ViImageEncoding::FoxgloveProto};
        std::vector<ViMcapFramePair> pairs;
        std::vector<uint64_t> all_cam0_timestamps_ns;
        std::vector<ViImuSample> imu;
        std::vector<ViOdometrySample> odometry;
        std::optional<ViPoseStamped> floorplan_init_pose;
        uint64_t start_time_ns = 0;
        double duration_seconds = 0.0;
        double native_fps = 30.0;

        [[nodiscard]] bool isMonocular() const noexcept { return camera_count == 1; }
        [[nodiscard]] bool isDualCamera() const noexcept { return camera_count == 2; }
        [[nodiscard]] bool isRosbag() const noexcept { return container_kind == ViContainerKind::Rosbag; }
    };

    // Fast non-throwing check for a monocular or dual-camera visual/visual-inertial MCAP or ROS1 .bag
    // recording (without a LiDAR point cloud stream).
    [[nodiscard]] bool isViMcapCapture(const std::filesystem::path& path) noexcept;

    // Reads calibration, extrinsics, IMU, odometry, and camera frame indices from an MCAP or ROS1 .bag
    // recording without decoding all image payloads.
    [[nodiscard]] RecordingMetadata readViMcapMetadata(
        const std::filesystem::path& path,
        CameraVendor vendor = CameraVendor::Auto,
        std::stop_token stop = {});

    // Extracts native-resolution RGB frames for requested timestamps/PTS from one camera stream
    // of a visual/visual-inertial MCAP or ROS1 .bag (stream_index 0 = cam0, 1 = cam1).
    void extractNativeViMcapFrames(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb_cpu)>& on_frame,
        std::stop_token stop = {});

    // Decodes a single preview frame (downscaled to max_dim) from a ViMcapMetadata camera stream.
    [[nodiscard]] core::Tensor decodeViMcapPreviewFrame(
        const ViMcapMetadata& metadata,
        size_t lens,
        size_t frame_index,
        int max_dim = 364);

    // Synchronized dual-camera random-access reader backed directly by an MCAP or ROS1 .bag.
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

    // Monocular sequential/random-access reader backed directly by an MCAP or ROS1 .bag.
    class ViMcapMonoReader {
    public:
        ViMcapMonoReader(std::shared_ptr<const ViMcapMetadata> metadata,
                         size_t lens,
                         int max_width,
                         int preview_max_width,
                         bool retain_cpu_preview,
                         std::stop_token stop = {});
        ~ViMcapMonoReader();
        ViMcapMonoReader(const ViMcapMonoReader&) = delete;
        ViMcapMonoReader& operator=(const ViMcapMonoReader&) = delete;

        bool next(VideoFrame& output, double minimum_timestamp = 0.0);
        void seek(double timestamp);
        [[nodiscard]] int width() const noexcept;
        [[nodiscard]] int height() const noexcept;
        [[nodiscard]] double fps() const noexcept;
        [[nodiscard]] double duration() const noexcept;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::slam
