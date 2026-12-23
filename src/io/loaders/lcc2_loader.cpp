/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lcc2_loader.hpp"
#include "formats/lcc2.hpp"
#include <chrono>
namespace lfs::io {
    bool Lcc2Loader::canLoad(const std::filesystem::path& path) const {
        return is_lcc2_path(path);
    }
    Result<LoadResult> Lcc2Loader::load(const std::filesystem::path& path, const LoadOptions& options) {
        const auto start = std::chrono::steady_clock::now();
        if (options.progress)
            options.progress(0, "Loading LCC2");
        std::shared_ptr<SplatData> data, environment;
        if (options.validate_only) {
            if (auto result = validate_lcc2(path); !result)
                return std::unexpected(result.error());
        } else {
            auto result = load_lcc2(path);
            if (!result)
                return std::unexpected(result.error());
            data = std::make_shared<SplatData>(std::move(*result));
            if (auto env = load_lcc2_environment(path))
                environment = std::make_shared<SplatData>(std::move(*env));
        }
        if (options.progress)
            options.progress(100, "LCC2 complete");
        LoadResult result;
        result.data = std::move(data);
        result.environment = std::move(environment);
        result.scene_center = core::Tensor::zeros({3}, core::Device::CPU);
        result.loader_used = name();
        result.load_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
        return result;
    }
} // namespace lfs::io
