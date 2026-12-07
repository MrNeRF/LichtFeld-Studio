/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <filesystem>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::slam {
    enum class CameraVendor { Auto,
                              DJI,
                              Insta360 };
    CameraVendor cameraVendorFromString(std::string_view value);
    const char* cameraVendorName(CameraVendor vendor);

    // Bounded metadata inspection, without video decoding or GPU work. The
    // report distinguishes supplied calibration from validated tracking input.
    std::string inspectRecordingMetadata(const std::filesystem::path& video,
                                         CameraVendor vendor = CameraVendor::Auto,
                                         std::stop_token stop = {});
    std::string inspectMultiVideoMetadata(const std::vector<std::filesystem::path>& videos,
                                          CameraVendor vendor = CameraVendor::Auto,
                                          std::stop_token stop = {});
} // namespace lfs::slam
