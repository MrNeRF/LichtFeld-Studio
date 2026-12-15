/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/user_paths.hpp"

#include <filesystem>
#include <string>
#include <string_view>

namespace lfs::core::nn::models {
    inline constexpr std::string_view kDa3MetricArchive = "da3-metric-large-v1.lfw";
    inline constexpr std::string_view kDa3MetricUrl =
        "https://github.com/MrNeRF/LichtFeld-Studio/releases/download/model-da3-metric-large-v1/da3-metric-large-v1.lfw";
    inline constexpr std::string_view kDa3MetricSha256 =
        "b0b9dabc536f99ed8374b888d5b800177af8ea82cd47f5028294c65de91b411a";
    inline constexpr int kDa3ProductionTokens = 972;

    inline std::filesystem::path defaultDa3WeightsPath() {
        const auto paths = UserPaths::resolve();
        return paths ? paths->rootDir() / "onnx" / std::string(kDa3MetricArchive)
                     : std::filesystem::path{};
    }
} // namespace lfs::core::nn::models
