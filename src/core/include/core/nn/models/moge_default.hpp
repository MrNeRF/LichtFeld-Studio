/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/user_paths.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace lfs::core::nn::models {
    inline constexpr std::string_view kMogeProductionArchive = "moge-3-vitl-base-v1.lfw";
    inline constexpr int kMogeProductionTokens = 1800;

    inline std::filesystem::path defaultMogeWeightsPath() {
        const auto paths = UserPaths::resolve();
        return paths ? paths->rootDir() / "onnx" / std::string(kMogeProductionArchive)
                     : std::filesystem::path{};
    }
} // namespace lfs::core::nn::models
