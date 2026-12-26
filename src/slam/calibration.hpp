/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Core>
#include <array>
#include <core/tensor.hpp>
#include <filesystem>
#include <glm/glm.hpp>
#include <optional>
#include <slam/recording.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::slam {
    namespace rig {
        struct RigFrontendCamera;
    }

    struct Calibration {
        enum class Model { Pinhole,
                           RadialTangential,
                           Fisheye };
        Model model = Model::Pinhole;
        int width = 0, height = 0;
        double fx = 0, fy = 0, cx = 0, cy = 0;
        std::array<double, 4> k{};
        double p1 = 0, p2 = 0;
        std::string source;
        std::string device_serial;
        bool centered_principal_point = false;
        double detected_cx = -1.0;
        double detected_cy = -1.0;

        Calibration scaled(int new_width, int new_height) const;
        std::optional<glm::dvec3> bearing(glm::dvec2 pixel) const;
        std::optional<glm::dvec2> project(glm::dvec3 point) const;
        [[nodiscard]] bool isAutoCircularFisheye() const {
            return model == Model::Fisheye &&
                   source.starts_with("Automatic circular fisheye");
        }
        [[nodiscard]] bool isAutoEstimated() const {
            return source.starts_with("Automatic pinhole") || isAutoCircularFisheye();
        }
        [[nodiscard]] bool isNominalEmbeddedFisheye() const {
            return model == Model::Fisheye &&
                   ((centered_principal_point && !device_serial.empty() && source.starts_with("Embedded ")) ||
                    source.starts_with("Embedded Insta360 single-lens fisheye"));
        }
        [[nodiscard]] bool supportsWideHemisphere() const {
            return isAutoCircularFisheye();
        }
    };

    struct CircularFisheyeDetection {
        bool detected = false;
        double cx = 0.0;
        double cy = 0.0;
        double radius = 0.0;
        double fit_median_residual_px = 0.0;
        size_t interior_boundary_points = 0;
    };

    // Inspects one or more RGB UInt8 HxWx3 CPU frames (using per-pixel temporal max) to detect a
    // single-lens circular fisheye aperture. Rejects rectilinear, letterboxed, pillarboxed, and
    // dark/low-signal frames via 4-quadrant interior rim circle-fit and exterior darkness checks.
    [[nodiscard]] CircularFisheyeDetection detectSingleLensCircularFisheye(
        const std::vector<core::Tensor>& rgb_frames);

    // Builds an immutable {height, width} UInt8 binary valid mask (255 inside, 0 outside) for a
    // circular fisheye aperture with optional inward inset_px to exclude dark bezel rims.
    [[nodiscard]] core::Tensor buildCircularApertureMask(
        int width, int height, double cx, double cy, double radius, double inset_px = 0.0);

    // Logical AND of two optional {H, W} UInt8 CPU masks without mutating either input.
    [[nodiscard]] core::Tensor composeBinaryValidMasks(const core::Tensor& a, const core::Tensor& b);

    // Constructs an initial equidistant OPENCV_FISHEYE Calibration at native resolution from a
    // circular aperture detected at probe resolution (probe_w x probe_h).
    [[nodiscard]] Calibration makeAutoCircularFisheyeCalibration(
        const CircularFisheyeDetection& det, int probe_w, int probe_h, int native_w, int native_h);

    // Single synchronized lens inside an arbitrary N-camera rigid rig.
    // Extrinsics map rig coordinates into sensor coordinates: p_sensor = R_sr * p_rig + t_sr.
    struct MultiCameraRigSensor {
        std::string name;
        int video_stream_index = -1;
        Calibration calibration;
        Eigen::Matrix3d R_sr = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_sr = Eigen::Vector3d::Zero();
        bool active = true;
    };

    struct MultiCameraRigOptions {
        std::vector<MultiCameraRigSensor> sensors;
        int single_lens = -1;
        std::string source;

        [[nodiscard]] bool uses_sensor(const unsigned s) const {
            return s < sensors.size() && sensors[s].active && (single_lens < 0 || unsigned(single_lens) == s);
        }
    };

    // Dimensions refer to the unrotated, uncropped decoded video.
    Calibration loadCalibration(const std::filesystem::path& video,
                                const std::filesystem::path& calibration,
                                int width, int height, CameraVendor vendor = CameraVendor::Auto,
                                std::stop_token stop = {});
    Calibration calibrationFromDjiPacket(std::string_view packet, int width, int height);

    // Returns true if `path` is a multi-camera rigid rig calibration JSON (containing a `cameras` or
    // `sensors` array with >= 2 lens entries and intrinsics/extrinsics).
    [[nodiscard]] bool isMultiCameraRigCalibrationJson(const std::filesystem::path& path);

    // Parses an arbitrary N-camera rigid rig calibration JSON file.
    [[nodiscard]] MultiCameraRigOptions loadMultiCameraRigCalibration(const std::filesystem::path& path);
    // Resolve named rig sensors in video order. If no names match, report
    // positional pairing so interactive callers can ask for confirmation.
    [[nodiscard]] std::optional<MultiCameraRigOptions> resolveMultiCameraRigCalibration(
        const std::filesystem::path& path, const std::vector<std::filesystem::path>& videos,
        bool* positional = nullptr);
} // namespace lfs::slam
