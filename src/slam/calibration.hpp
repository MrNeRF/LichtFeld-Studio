/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <array>
#include <filesystem>
#include <glm/glm.hpp>
#include <optional>
#include <slam/recording.hpp>
#include <string>
#include <string_view>

namespace lfs::slam {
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
        bool centered_principal_point = false;

        Calibration scaled(int new_width, int new_height) const;
        std::optional<glm::dvec3> bearing(glm::dvec2 pixel) const;
        std::optional<glm::dvec2> project(glm::dvec3 point) const;
    };

    // Dimensions refer to the unrotated, uncropped decoded video.
    Calibration loadCalibration(const std::filesystem::path& video,
                                const std::filesystem::path& calibration,
                                int width, int height, CameraVendor vendor = CameraVendor::Auto,
                                std::stop_token stop = {});
    Calibration calibrationFromDjiPacket(std::string_view packet, int width, int height);
} // namespace lfs::slam
