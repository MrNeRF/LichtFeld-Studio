/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "calibration.hpp"
#include "insv_metadata.hpp"
#include "osmo_metadata.hpp"
#include <memory>
#include <nlohmann/json.hpp>
#include <slam/recording.hpp>
#include <vector>

namespace lfs::slam {
    struct RecordingMetadata {
        std::filesystem::path source;
        CameraVendor detected_vendor = CameraVendor::Auto;
        std::optional<Calibration> tracking_calibration;
        std::shared_ptr<const InsvMetadata> insta360;
        std::vector<osmo::OsmoMetadata> dji_osmo;
        nlohmann::json report;
    };

    RecordingMetadata readRecordingMetadata(const std::filesystem::path& video,
                                            CameraVendor vendor, std::stop_token stop = {});
    RecordingMetadata readMultiVideoMetadata(const std::vector<std::filesystem::path>& videos,
                                             CameraVendor vendor, std::stop_token stop = {});
} // namespace lfs::slam
