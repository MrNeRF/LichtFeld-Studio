/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdlib>
#include <filesystem>

namespace lfs::test {

    // LFS_LPIPS_WEIGHTS, else the weights the app downloads; empty without HOME.
    inline std::filesystem::path lpips_weights_path() {
        if (const char* env = std::getenv("LFS_LPIPS_WEIGHTS"); env && env[0])
            return env;
        if (const char* home = std::getenv("HOME"); home && home[0])
            return std::filesystem::path(home) / ".lichtfeld/onnx/lpips-vgg16-v0.1.lfw";
        return {};
    }

} // namespace lfs::test
