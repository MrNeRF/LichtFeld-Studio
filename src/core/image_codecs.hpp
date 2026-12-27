/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lfs::core::image_codecs {

    enum class SampleType { UInt8,
                            UInt16,
                            Float32 };

    struct Image {
        int width = 0;
        int height = 0;
        int channels = 0;
        SampleType sample_type = SampleType::UInt8;
        std::vector<std::uint8_t> data;
    };

    struct Probe {
        int width = 0;
        int height = 0;
        int channels = 0;
        SampleType sample_type = SampleType::UInt8;
    };

    using DecodeAllocator = void* (*)(std::size_t bytes, void* user);

    // Full-resolution pixels one decoded pixel reads along an axis. A JPEG decoded at 1/scale reads the whole MCU
    // of `block` pixels holding it, and decoded pixels within `reach` of an MCU edge also read the neighboring MCU
    // when an interpolating upsampler bridges chroma across MCU boundaries.
    struct DecodeFootprint {
        int source = 0;
        int scale = 1;
        int block = 1;
        int reach = 0;
    };

    struct DecodeTarget {
        int channels = 0;
        SampleType sample_type = SampleType::UInt8;
        void* data = nullptr;
        DecodeAllocator allocate = nullptr;
        void* user = nullptr;
        // JPEG decoders may use DCT scaling before writing to the target. Other
        // codecs leave this at zero and the image I/O layer resamples afterward.
        int max_width = 0;
        // Optional caller-provided storage written by a DCT-scaled decode; null skips all footprint work.
        DecodeFootprint* footprint_x = nullptr;
        DecodeFootprint* footprint_y = nullptr;
    };

    /// libjpeg scale denominator for a decode that is resampled to max_width afterwards: the largest
    /// reduction that keeps at least max_width pixels along the longer side.
    [[nodiscard]] constexpr unsigned jpeg_scale_denominator(const unsigned max_dimension, const unsigned max_width) {
        for (const unsigned denominator : {8u, 4u, 2u}) {
            if ((max_dimension + denominator - 1) / denominator >= max_width)
                return denominator;
        }
        return 1;
    }

    bool probe(const std::filesystem::path& path, Probe& result, std::string& error);
    bool probe_bounded_header(const std::filesystem::path& path, std::string& error);
    // Walk Radiance RLE and flat scanlines. False when the file is missing or ends
    // before every scanline is present. Does not expand pixels or allocate an image.
    LFS_CORE_API bool radiance_scanlines_complete(const std::filesystem::path& path);
    bool decode(const std::filesystem::path& path, Image& result, std::string& error);
    bool decode_to_buffer(const std::filesystem::path& path, DecodeTarget& target, Probe& result, std::string& error);
    bool decode_memory(const std::uint8_t* data, size_t size, Image& result, std::string& error);
    bool decode_memory_to_buffer(const std::uint8_t* data, size_t size, DecodeTarget& target, Probe& result, std::string& error);
    bool decode_jpeg_memory(const std::uint8_t* data, size_t size, Image& result, std::string& error);

    // RGB uses 4:2:0 by default; full_chroma selects 4:4:4 for high-quality exports.
    LFS_CORE_API bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                                 int width, int height, int channels, int quality,
                                 const std::optional<std::string>& comment, std::string& error);
    LFS_CORE_API bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                                 int width, int height, int channels, int quality,
                                 const std::optional<std::string>& comment, std::string& error,
                                 bool full_chroma);
    LFS_CORE_API bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                                 int width, int height, int channels, int quality,
                                 const std::optional<std::string>& comment, std::string& error,
                                 bool full_chroma, std::span<const std::uint8_t> exif_app1);
    LFS_CORE_API bool encode_jpeg_memory(const std::uint8_t* data, int width, int height, int channels,
                                         int quality, std::vector<std::uint8_t>& out, std::string& error);
    LFS_CORE_API bool write_png(const std::filesystem::path& path, const void* data,
                                int width, int height, int channels, int bit_depth,
                                int compression_level, const std::optional<std::string>& comment,
                                std::string& error);
    LFS_CORE_API std::vector<std::byte> encode_png(std::span<const std::uint8_t> pixels,
                                                   int width, int height, int channels);
    bool write_tiff(const std::filesystem::path& path, const std::uint8_t* data,
                    int width, int height, int channels, std::string& error);

} // namespace lfs::core::image_codecs
