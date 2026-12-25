/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "animated_splat_loader.hpp"
#include "core/file_extensions.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "formats/asog.hpp"
#include "formats/trigsbin.hpp"
#include <fstream>

namespace lfs::io {
    bool AnimatedSplatLoader::canLoad(const std::filesystem::path& path) const {
        return core::has_extension(path, ".trigsbin") || core::has_extension(path, ".asog");
    }

    Result<LoadResult> AnimatedSplatLoader::load(const std::filesystem::path& path, const LoadOptions& options) {
        const auto start = std::chrono::steady_clock::now();
        std::ifstream input;
        if (!core::open_file_for_read(path, std::ios::binary, input))
            return make_error(ErrorCode::PERMISSION_DENIED, "Cannot open animated splat", path);
        try {
            auto model = core::has_extension(path, ".asog") ? asog::load(input, options) : trigsbin::load(input, options);
            return LoadResult{.data = std::move(model),
                              .scene_center = core::Tensor::zeros({3}, core::Device::CPU),
                              .loader_used = name(),
                              .load_time = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start)};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), path);
        } catch (const std::bad_alloc&) {
            return make_error(ErrorCode::RESOURCE_EXHAUSTED, "Not enough memory to load animated splat", path);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA, e.what(), path);
        }
    }
} // namespace lfs::io
