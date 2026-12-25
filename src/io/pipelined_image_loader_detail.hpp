/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/path_utils.hpp"
#include "io/cache_image_loader.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

// Rules the CUDA and the portable decode workers share with the loader's neutral part.
namespace lfs::io::loader_detail {

    // Time this thread has spent blocked on a full output queue, which is not decode time.
    inline thread_local std::chrono::steady_clock::duration output_queue_wait{};

    [[nodiscard]] inline bool load_params_need_processing(const LoadParams& params) {
        return params.resize_factor > 1 || params.max_width > 0 || params.undistort != nullptr ||
               params.input_lut != nullptr || params.sharpen.enabled();
    }

    // What to decode for a request with an input LUT: the image ahead of the LUT, at full precision.
    [[nodiscard]] inline LoadParams decode_params_for(LoadParams params) {
        if (params.input_lut) {
            params.input_lut.reset();
            params.output_uint8 = false;
            params.decode_16bit = true;
            params.decode_float = true;
        }
        return params;
    }

    // Mask formats the cold workers decode on the CPU, by content: a JPEG may carry a .png name.
    [[nodiscard]] inline bool is_png_or_webp(const std::span<const uint8_t> bytes) {
        const auto matches = [&](const size_t at, const std::string_view magic) {
            return bytes.size() >= at + magic.size() && std::memcmp(bytes.data() + at, magic.data(), magic.size()) == 0;
        };
        return matches(0, "\x89PNG") || (matches(0, "RIFF") && matches(8, "WEBP"));
    }

    [[nodiscard]] inline bool is_tiff_mask_path(const std::filesystem::path& path) {
        auto ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        return ext == ".tif" || ext == ".tiff";
    }

    // A depth (1 channel) or normal (3 channels) prior file on the host, interleaved and at the
    // file's own precision.
    struct PriorSamples {
        enum class Type : uint8_t {
            UInt8,
            UInt16,
            Float32, // integer files normalized to [0,1], float files as stored
        };
        std::shared_ptr<void> data;
        int width = 0;
        int height = 0;
        Type type = Type::UInt8;
    };

    // Throws with the reason of both decoders when the file cannot be read.
    [[nodiscard]] PriorSamples load_prior_samples(const std::filesystem::path& path, int channels);

} // namespace lfs::io::loader_detail
