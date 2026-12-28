/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "io/pcd.hpp"

#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace lfs::io {

    // Z-up world (+X forward, +Y left, +Z up) to LichtFeld Y-down dataset (+X right, +Y down, +Z forward).
    inline constexpr std::array<float, 9> kZUpWorldToDatasetRotation = {
        0.0f,
        -1.0f,
        0.0f,
        0.0f,
        0.0f,
        -1.0f,
        1.0f,
        0.0f,
        0.0f,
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
        double time_s = 0.0;
        std::array<double, 3> pos_world{0.0, 0.0, 0.0};
        std::array<double, 3> pos_dataset{0.0, 0.0, 0.0};
        std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
        double yaw_rad = 0.0;
        double speed_mps = 0.0;
        int points = 0;
        int rtk_ppk_fix = 0;
        int ctrl_pt_idx = 0;
    };

    struct TersusControlPointVisit {
        int ctrl_pt_idx = 0;
        double start_time_s = 0.0;
        double end_time_s = 0.0;
        std::array<double, 3> pos_world{0.0, 0.0, 0.0};
        std::array<double, 3> pos_dataset{0.0, 0.0, 0.0};
        size_t sample_count = 0;
    };

    struct TersusOdometry {
        std::vector<TersusOdometrySample> samples;
        double path_length_m = 0.0;
        std::vector<std::pair<double, double>> at_rest_spans;
        size_t rtk_ppk_fixed_samples = 0;
        std::vector<TersusControlPointVisit> control_points;
    };

    [[nodiscard]] TersusMetadataYaml loadTersusMetadataYaml(const std::filesystem::path& path);

    [[nodiscard]] TersusOdometry loadTersusOdometry(const std::filesystem::path& csv_path,
                                                    uint64_t mcap_start_ns,
                                                    double at_rest_speed_mps = 0.08,
                                                    double at_rest_min_s = 2.0);

    // Parses SHARE C1 frame_pose.txt (# timestamp tx ty tz qx qy qz qw rtk_status in host seconds).
    // Preserves signed relative times (negative preroll before start_ns) and splits speed/rest at gaps.
    [[nodiscard]] TersusOdometry loadShareOdometry(const std::filesystem::path& txt_path,
                                                   uint64_t start_ns,
                                                   double at_rest_speed_mps = 0.08,
                                                   double at_rest_min_s = 2.0);

    [[nodiscard]] inline BinaryPcdCloud loadTersusPreviewCloud(const std::filesystem::path& path,
                                                               const int keep_every = 1) {
        std::error_code ec;
        if (core::native_fs::is_directory(path, ec))
            return loadBinaryPcdDirectory(path, keep_every, kZUpWorldToDatasetRotation);
        std::string ext = core::path_to_utf8(path.extension());
        for (char& c : ext) {
            if (c >= 'A' && c <= 'Z')
                c = static_cast<char>(c - 'A' + 'a');
        }
        if (ext == ".las")
            return loadBinaryLas(path, keep_every, kZUpWorldToDatasetRotation);
        return loadBinaryPcd(path, keep_every, kZUpWorldToDatasetRotation);
    }

} // namespace lfs::io
