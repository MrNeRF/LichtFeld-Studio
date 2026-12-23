/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"
#include <filesystem>
#include <functional>
#include <memory>

namespace lfs::io::video {
    class CubeLut;
} // namespace lfs::io::video

namespace lfs::core {

    struct UndistortParams;

    struct ImageLoadParams {
        std::filesystem::path path;
        int resize_factor = 1;
        int max_width = 0;
        void* stream = nullptr;
        const UndistortParams* undistort = nullptr; // applied to RGB images ahead of input_lut
        bool output_uint8 = false;
        bool skip_blob_cache = false;
        bool mask_grayscale = false;
        // Color conversion of RGB images; opaque here and applied by the installed loader.
        std::shared_ptr<const lfs::io::video::CubeLut> input_lut;
    };

    using ImageLoadFunc = std::function<Tensor(const ImageLoadParams&)>;

    LFS_CORE_API void set_image_loader(ImageLoadFunc fn);
    [[nodiscard]] LFS_CORE_API bool has_image_loader() noexcept;
    LFS_CORE_API Tensor load_image_cached(const ImageLoadParams& params);

} // namespace lfs::core
