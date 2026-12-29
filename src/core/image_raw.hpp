/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "image_codecs.hpp"
#include <ctime>

namespace lfs::core::image_codecs {
    // Camera RAW through LibRaw: camera white balance, camera matrix to sRGB
    // primaries, sRGB transfer, UInt16 RGB. No automatic brightening. The 16-bit
    // sRGB curve is finer than a 14-bit linear sensor step everywhere, so tonal
    // steps survive; values above sensor white after white balance are clipped.
    // Pixels keep the sensor's row order. The crop the camera records for its own
    // JPEG is applied when LibRaw knows it; other cameras decode to the full active
    // area, a few pixels larger than that JPEG.
    // decode_raw_to_buffer may return a half-size image when target.max_width allows.
    LFS_IMAGE_CODECS_API bool probe_raw(const std::filesystem::path&, Probe&, std::string&);
    LFS_IMAGE_CODECS_API bool decode_raw(const std::filesystem::path&, Image&, std::string&);
    LFS_IMAGE_CODECS_API bool decode_raw_to_buffer(const std::filesystem::path&, DecodeTarget&, Probe&, std::string&);
    // The embedded JPEG preview, for thumbnails only. False when there is none.
    LFS_IMAGE_CODECS_API bool read_raw_preview_jpeg(const std::filesystem::path&, std::vector<std::uint8_t>&, std::string&);
    struct RawExposure {
        float shutter = 0; // seconds; zero when unknown, as for the other fields
        float aperture = 0;
        float iso = 0;
        std::time_t timestamp = 0; // Camera local time read as this machine's local time.
    };
    LFS_IMAGE_CODECS_API bool read_raw_exposure(const std::filesystem::path&, RawExposure&, std::string&);
} // namespace lfs::core::image_codecs
