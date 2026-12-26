/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/stb_file.hpp"
#include "pipelined_image_loader_detail.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace lfs::io::loader_detail {

    namespace {
        // Formats whose 8-bit normal maps libjpeg-turbo and libpng decode faster than stb.
        [[nodiscard]] bool is_jpeg_or_png(const std::filesystem::path& path) {
            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });
            return ext == ".jpg" || ext == ".jpeg" || ext == ".png";
        }
    } // namespace

    PriorSamples load_prior_samples(const std::filesystem::path& path, const int channels) {
        using Type = PriorSamples::Type;
        const char* const what = channels == 1 ? "depth" : "normal map";

        // One handle serves the bit-depth probe and the decode.
        errno = 0;
        std::optional<lfs::core::stb_file::StbFile> file(std::in_place, path);
        const int open_errno = file->get() ? 0 : errno;
        const bool sixteen_bit = file->get() && stbi_is_16_bit_from_file(file->get());

        PriorSamples result;
        if (channels == 3 && file->get() && sixteen_bit && is_jpeg_or_png(path)) {
            // Prefer streaming libpng via load_image_u16() over stb_image for 16-bit PNG priors,
            // falling back to stb_image if the primary codec cannot decode the file.
            try {
                int count = 0;
                uint16_t* samples = nullptr;
                std::tie(samples, result.width, result.height, count) = lfs::core::load_image_u16(path, 1, 0);
                result.type = Type::UInt16;
                result.data.reset(samples, lfs::core::free_image);
                if (result.data && result.width > 0 && result.height > 0 && count == channels)
                    return result;
            } catch (const std::exception& e) {
                LOG_DEBUG("[PipelinedImageLoader] Streaming 16-bit normal decode failed for {}, falling back to stb: {}",
                          lfs::core::path_to_utf8(path), e.what());
            }
            result = {};
        } else if (channels == 3 && file->get() && !sixteen_bit && is_jpeg_or_png(path)) {
            try {
                int count = 0;
                unsigned char* samples = nullptr;
                std::tie(samples, result.width, result.height, count) = lfs::core::load_image(path, 1, 0);
                result.type = Type::UInt8;
                result.data.reset(samples, lfs::core::free_image);
                if (result.data && result.width > 0 && result.height > 0 && count == channels)
                    return result;
            } catch (const std::exception& e) {
                LOG_DEBUG("[PipelinedImageLoader] Fast normal decode failed for {}, falling back to stb: {}",
                          lfs::core::path_to_utf8(path), e.what());
            }
            result = {};
        }

        int source_channels = 0;
        if (file->get()) {
            std::rewind(file->get());
            if (sixteen_bit) {
                result.type = Type::UInt16;
                result.data.reset(stbi_load_from_file_16(file->get(), &result.width, &result.height,
                                                         &source_channels, channels),
                                  stbi_image_free);
            } else {
                result.type = Type::UInt8;
                result.data.reset(stbi_load_from_file(file->get(), &result.width, &result.height,
                                                      &source_channels, channels),
                                  stbi_image_free);
            }
        }
        const char* const reason = open_errno ? std::strerror(open_errno) : stbi_failure_reason();
        const std::string stb_error = result.data ? "" : reason && *reason ? reason
                                                                           : "unknown stb error";
        file.reset();
        if (result.data)
            return result;

        // stb reads fewer PNG variants than libpng and no TIFF or EXR. The shared codecs keep the
        // file's precision, and their message says what is wrong with a damaged file.
        int count = channels;
        try {
            if (sixteen_bit && channels == 3) {
                uint16_t* samples = nullptr;
                std::tie(samples, result.width, result.height, count) = lfs::core::load_image_u16(path, 1, 0);
                result.type = Type::UInt16;
                result.data.reset(samples, lfs::core::free_image);
            } else {
                float* samples = nullptr;
                if (sixteen_bit)
                    std::tie(samples, result.width, result.height) = lfs::core::load_image_gray_high_bitdepth(path);
                else
                    std::tie(samples, result.width, result.height, count) = lfs::core::load_image_float(path);
                result.type = Type::Float32;
                result.data.reset(samples, [](float* const pixels) { lfs::core::free_image_float(pixels); });
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(std::format("Failed to decode {}{} (stb: {}; codec: {})",
                                                 sixteen_bit ? "16-bit " : "", what, stb_error, e.what()));
        }
        if (!result.data || result.width <= 0 || result.height <= 0 || count != channels)
            throw std::runtime_error(std::format("Failed to decode {}{} (stb: {})",
                                                 sixteen_bit ? "16-bit " : "", what, stb_error));
        return result;
    }

} // namespace lfs::io::loader_detail
