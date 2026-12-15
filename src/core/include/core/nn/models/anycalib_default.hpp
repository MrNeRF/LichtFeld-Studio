/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/user_paths.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace lfs::core::nn::models {
    inline constexpr std::string_view kAnyCalibGenArchive = "anycalib-gen-v1.lfw";
    inline constexpr std::string_view kAnyCalibGenUrl =
        "https://github.com/MrNeRF/LichtFeld-Studio/releases/download/model-anycalib-gen-v1/anycalib-gen-v1.lfw";
    inline constexpr std::string_view kAnyCalibGenSha256 =
        "d6e5a433c640612afe26c46daa3c8191fd8d5e8d2807a5ea2c1e265e5f113fbf";

    inline std::filesystem::path defaultAnyCalibWeightsPath() {
        const auto paths = UserPaths::resolve();
        return paths ? paths->rootDir() / "onnx" / std::string(kAnyCalibGenArchive)
                     : std::filesystem::path{};
    }
} // namespace lfs::core::nn::models
