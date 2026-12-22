/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::slam {
    namespace rig {
        struct LensCalibration;
    }

    inline constexpr float kRecordingPreviewLensOverlap = 0.06f;

    struct RecordingPreviewLens {
        // Row-major transform from the viewer direction to lens coordinates.
        std::array<double, 9> lens_from_view;
        std::array<double, 13> distortion;
        double xi;
        double fx, fy, cx, cy; // Normalized to the decoded lens rectangle.
        // When set, the native theta model replaces the normalized unified model above.
        std::shared_ptr<const rig::LensCalibration> theta_calibration;

        [[nodiscard]] std::array<float, 2> project(const std::array<float, 3>& ray) const;
    };

    using RecordingPreviewCalibration = std::array<RecordingPreviewLens, 2>;

    struct RecordingPreviewInfo {
        std::string color;
        std::string hdr_type;
        bool assumed_sdr = false;
        std::string projection;
        std::shared_ptr<const RecordingPreviewCalibration> calibration;
        bool hdr_to_sdr_supported = false;
        std::string log_profile; // built-in Log profile recorded by the camera, or empty
    };

    enum class CameraVendor { Auto,
                              DJI,
                              Insta360 };
    CameraVendor cameraVendorFromString(std::string_view value);
    const char* cameraVendorName(CameraVendor vendor);

    enum class PackedFisheyeLayout { SideBySide,
                                     TopBottom };

    struct PackedFisheyeSource {
        PackedFisheyeLayout layout;
        bool reverse_lenses = false;
    };
    PackedFisheyeSource packedFisheyeFromString(std::string_view layout, bool reverse_lenses);
    size_t packedFisheyeLensSize(size_t width, size_t height, PackedFisheyeLayout layout);

    // Bounded metadata inspection, without video decoding or GPU work. The
    // report distinguishes supplied calibration from validated tracking input.
    std::string inspectRecordingMetadata(const std::filesystem::path& video,
                                         CameraVendor vendor = CameraVendor::Auto,
                                         std::stop_token stop = {});
    std::string inspectMultiVideoMetadata(const std::vector<std::filesystem::path>& videos,
                                          CameraVendor vendor = CameraVendor::Auto,
                                          std::stop_token stop = {});
} // namespace lfs::slam
