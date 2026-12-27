/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "image_codecs.hpp"
#include "color_profile.hpp"
#include "core/native_fs.hpp"
#include "image_exr.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <jpeglib.h>
#include <png.h>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <tiffio.h>
#include <webp/decode.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <csetjmp>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lfs::core::image_codecs {

    namespace {

        constexpr std::array<std::uint8_t, 8> kPngSignature{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
        constexpr std::uint64_t kMaxImageDimension = 65536u;
        constexpr std::uint64_t kMaxImageBufferBytes = std::uint64_t{1} << 30; // 1 GiB

        bool validate_image_dimensions(const std::uint64_t width, const std::uint64_t height,
                                       const std::uint64_t channels, const std::uint64_t sample_bytes,
                                       std::string& error) {
            if (width == 0 || height == 0 || channels == 0 || channels > 4 || sample_bytes == 0) {
                error = "Invalid image dimensions or channel count";
                return false;
            }
            if (width > kMaxImageDimension || height > kMaxImageDimension) {
                error = "Image dimensions exceed maximum supported limit (65536)";
                return false;
            }
            const std::uint64_t bytes = width * height * channels * sample_bytes;
            if (bytes > kMaxImageBufferBytes) {
                error = "Decoded image buffer exceeds maximum supported limit (1 GiB)";
                return false;
            }
            return true;
        }

        std::optional<color_profile::ColorTransform> extract_png_color_transform(png_structp png, png_infop info) {
            int srgb_intent = 0;
            if (png_get_sRGB(png, info, &srgb_intent) != 0)
                return std::nullopt;
            png_charp name = nullptr;
            int compression_type = 0;
            png_bytep profile = nullptr;
            png_uint_32 proflen = 0;
            if (png_get_iCCP(png, info, &name, &compression_type, &profile, &proflen) == PNG_INFO_iCCP &&
                profile && proflen > 0) {
                return color_profile::ColorTransform::fromIccProfile(
                    std::span<const std::uint8_t>(profile, static_cast<std::size_t>(proflen)));
            }
            double wx = 0, wy = 0, rx = 0, ry = 0, gx = 0, gy = 0, bx = 0, by = 0;
            if (png_get_cHRM(png, info, &wx, &wy, &rx, &ry, &gx, &gy, &bx, &by) == PNG_INFO_cHRM) {
                double file_gamma = 0.0;
                double encoding_gamma = 2.2;
                if (png_get_gAMA(png, info, &file_gamma) == PNG_INFO_gAMA && file_gamma > 0.05 && file_gamma < 10.0) {
                    encoding_gamma = 1.0 / file_gamma;
                }
                return color_profile::ColorTransform::fromChromaticities(
                    rx, ry, gx, gy, bx, by, wx, wy, encoding_gamma, false);
            }
            return std::nullopt;
        }

        struct JpegIccCollector {
            static constexpr std::size_t kSigLen = 12; // "ICC_PROFILE\0"
            static constexpr std::size_t kMaxIccBytes = 4u * 1024u * 1024u;
            static constexpr int kMaxApp2Markers = 256;

            std::array<std::vector<std::uint8_t>, 256> chunks{};
            std::array<bool, 256> seen{};
            int expected_total = 0;
            int marker_count = 0;
            std::size_t total_bytes = 0;
            bool failed = false;

            [[nodiscard]] std::optional<color_profile::ColorTransform> buildTransform() const {
                if (failed || expected_total <= 0 || total_bytes == 0)
                    return std::nullopt;
                std::vector<std::uint8_t> icc;
                icc.reserve(total_bytes);
                for (int i = 1; i <= expected_total; ++i) {
                    if (!seen[static_cast<std::size_t>(i)])
                        return std::nullopt;
                    const auto& c = chunks[static_cast<std::size_t>(i)];
                    icc.insert(icc.end(), c.begin(), c.end());
                }
                return color_profile::ColorTransform::fromIccProfile(icc);
            }
        };

        boolean jpeg_read_byte(j_decompress_ptr cinfo, std::uint8_t& out) {
            auto* src = cinfo->src;
            if (src->bytes_in_buffer == 0) {
                if (!(*src->fill_input_buffer)(cinfo))
                    return FALSE;
            }
            out = static_cast<std::uint8_t>(*src->next_input_byte++);
            --src->bytes_in_buffer;
            return TRUE;
        }

        boolean jpeg_skip_bytes(j_decompress_ptr cinfo, std::size_t count) {
            if (count == 0)
                return TRUE;
            auto* src = cinfo->src;
            while (count > 0) {
                if (src->bytes_in_buffer == 0) {
                    if (!(*src->fill_input_buffer)(cinfo))
                        return FALSE;
                }
                const std::size_t step = std::min(count, static_cast<std::size_t>(src->bytes_in_buffer));
                src->next_input_byte += step;
                src->bytes_in_buffer -= step;
                count -= step;
            }
            return TRUE;
        }

        boolean bounded_jpeg_app2_marker_handler(j_decompress_ptr cinfo) {
            std::uint8_t hi = 0, lo = 0;
            if (!jpeg_read_byte(cinfo, hi) || !jpeg_read_byte(cinfo, lo))
                return FALSE;
            const std::size_t length = (static_cast<std::size_t>(hi) << 8) | static_cast<std::size_t>(lo);
            if (length < 2)
                return FALSE;
            std::size_t remaining = length - 2;

            auto* collector = static_cast<JpegIccCollector*>(cinfo->client_data);
            if (!collector)
                return jpeg_skip_bytes(cinfo, remaining);

            if (++collector->marker_count > JpegIccCollector::kMaxApp2Markers) {
                collector->failed = true;
                return jpeg_skip_bytes(cinfo, remaining);
            }
            if (collector->failed || remaining <= JpegIccCollector::kSigLen + 2)
                return jpeg_skip_bytes(cinfo, remaining);

            std::array<std::uint8_t, JpegIccCollector::kSigLen + 2> header{};
            for (std::size_t i = 0; i < header.size(); ++i) {
                if (!jpeg_read_byte(cinfo, header[i]))
                    return FALSE;
            }
            remaining -= header.size();

            if (std::memcmp(header.data(), "ICC_PROFILE\0", JpegIccCollector::kSigLen) != 0)
                return jpeg_skip_bytes(cinfo, remaining);

            const int seq_no = static_cast<int>(header[JpegIccCollector::kSigLen]);
            const int num_markers = static_cast<int>(header[JpegIccCollector::kSigLen + 1]);
            if (seq_no < 1 || num_markers < 1 || seq_no > num_markers || num_markers > 255) {
                collector->failed = true;
                return jpeg_skip_bytes(cinfo, remaining);
            }
            if (collector->expected_total == 0) {
                collector->expected_total = num_markers;
            } else if (collector->expected_total != num_markers) {
                collector->failed = true;
                return jpeg_skip_bytes(cinfo, remaining);
            }
            // Reject duplicate sequence numbers rather than silently ignoring them.
            if (collector->seen[static_cast<std::size_t>(seq_no)]) {
                collector->failed = true;
                return jpeg_skip_bytes(cinfo, remaining);
            }
            if (remaining > JpegIccCollector::kMaxIccBytes - collector->total_bytes) {
                collector->failed = true;
                return jpeg_skip_bytes(cinfo, remaining);
            }
            auto& dst = collector->chunks[static_cast<std::size_t>(seq_no)];
            dst.resize(remaining);
            for (std::size_t i = 0; i < remaining; ++i) {
                if (!jpeg_read_byte(cinfo, dst[i]))
                    return FALSE;
            }
            collector->seen[static_cast<std::size_t>(seq_no)] = true;
            collector->total_bytes += remaining;
            return TRUE;
        }

        std::optional<color_profile::ColorTransform> extract_tiff_color_transform(TIFF* tiff) {
            std::uint32_t icc_len = 0;
            void* icc_data = nullptr;
            if (TIFFGetField(tiff, TIFFTAG_ICCPROFILE, &icc_len, &icc_data) == 1 && icc_data && icc_len > 0) {
                return color_profile::ColorTransform::fromIccProfile(
                    std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(icc_data),
                                                  static_cast<std::size_t>(icc_len)));
            }
            return std::nullopt;
        }

        void apply_color_transform(const std::optional<color_profile::ColorTransform>& xform,
                                   void* data, const std::size_t pixel_count, const int channels,
                                   const SampleType sample_type) {
            if (!xform || !data || pixel_count == 0 || (channels != 3 && channels != 4))
                return;
            if (sample_type == SampleType::UInt8)
                xform->convertU8(static_cast<std::uint8_t*>(data), pixel_count, channels);
            else if (sample_type == SampleType::UInt16)
                xform->convertU16(static_cast<std::uint16_t*>(data), pixel_count, channels);
            else if (sample_type == SampleType::Float32)
                xform->convertFloat(static_cast<float*>(data), pixel_count, channels);
        }

        std::string lower_extension(const std::filesystem::path& path) {
            auto extension = lfs::core::path_to_utf8(path.extension());
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return extension;
        }

        bool read_file(const std::filesystem::path& path, std::vector<std::uint8_t>& data, std::string& error) {
            std::ifstream file(native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            const auto end = file.tellg();
            if (end < 0) {
                error = "Could not determine file size for " + path_to_utf8(path);
                return false;
            }
            const auto size = static_cast<std::size_t>(end);
            file.seekg(0);
            data.resize(size);
            if (size != 0 && !file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))) {
                error = "Could not read file " + path_to_utf8(path);
                return false;
            }
            return true;
        }

        bool read_prefix(const std::filesystem::path& path, std::vector<std::uint8_t>& data, std::string& error,
                         const std::size_t limit = 32) {
            std::ifstream file(native_fs::native_path(path), std::ios::binary);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            data.resize(limit);
            file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
            data.resize(static_cast<std::size_t>(file.gcount()));
            if (file.bad()) {
                error = "Could not read file " + path_to_utf8(path);
                return false;
            }
            return true;
        }

        bool is_png(const std::vector<std::uint8_t>& data) {
            return data.size() >= kPngSignature.size() &&
                   std::equal(kPngSignature.begin(), kPngSignature.end(), data.begin());
        }

        bool is_jpeg(const std::vector<std::uint8_t>& data) {
            return data.size() >= 2 && data[0] == 0xff && data[1] == 0xd8;
        }

        bool is_webp(const std::vector<std::uint8_t>& data) {
            return data.size() >= 12 && std::memcmp(data.data(), "RIFF", 4) == 0 &&
                   std::memcmp(data.data() + 8, "WEBP", 4) == 0;
        }

        bool is_bmp(const std::vector<std::uint8_t>& data) {
            return data.size() >= 2 && data[0] == 'B' && data[1] == 'M';
        }

        bool is_tiff(const std::vector<std::uint8_t>& data) {
            return data.size() >= 4 && ((data[0] == 'I' && data[1] == 'I' && data[2] == 42 && data[3] == 0) ||
                                        (data[0] == 'M' && data[1] == 'M' && data[2] == 0 && data[3] == 42));
        }

        bool is_hdr(const std::vector<std::uint8_t>& data) {
            return data.size() >= 10 && (std::memcmp(data.data(), "#?RADIANCE", 10) == 0 ||
                                         std::memcmp(data.data(), "#?RGBE", 6) == 0);
        }

        bool is_exr(const std::vector<std::uint8_t>& data) {
            return data.size() >= 4 && data[0] == 0x76 && data[1] == 0x2f && data[2] == 0x31 && data[3] == 0x01;
        }

        void set_error(std::string& error, const char* prefix, const char* detail) {
            error = prefix;
            if (detail && *detail) {
                error += ": ";
                error += detail;
            }
        }

        void remove_partial_regular_file(const std::filesystem::path& path) {
            std::error_code ec;
            if (lfs::core::native_fs::is_regular_file(path, ec) && !ec) {
                lfs::core::native_fs::remove(path, ec);
            }
        }

        std::FILE* open_binary_file(const std::filesystem::path& path) {
            return open_file(path, "rb");
        }

        std::FILE* open_output_file(const std::filesystem::path& path) {
            return open_file(path, "wb");
        }

        void* allocate_target(DecodeTarget& target, const std::size_t bytes, std::string& error) {
            if (target.data)
                return target.data;
            target.data = target.allocate ? target.allocate(bytes, target.user) : std::malloc(bytes);
            if (!target.data)
                error = "Could not allocate image buffer";
            return target.data;
        }

        struct PngReadContext {
            const std::uint8_t* data = nullptr;
            std::size_t size = 0;
            std::size_t offset = 0;
        };

        void png_read_callback(png_structp png, png_bytep output, const png_size_t size) {
            auto* context = static_cast<PngReadContext*>(png_get_io_ptr(png));
            if (size > context->size - context->offset)
                png_error(png, "read failed");
            std::memcpy(output, context->data + context->offset, size);
            context->offset += size;
        }

        bool read_png_pixels(png_structp png, png_infop info, png_bytepp rows) {
            // Catch libpng errors in a frame with no C++ owners. Jumping to the
            // header reader's guard would bypass the caller's row-vector destructor.
            if (setjmp(png_jmpbuf(png)))
                return false;
            png_read_image(png, rows);
            png_read_end(png, info);
            return true;
        }

        struct PngMemoryWriter {
            std::vector<std::byte>* out = nullptr;
            bool failed = false;
        };

        void png_write_to_memory_cb(png_structp png, png_bytep data, png_size_t length) {
            auto* writer = static_cast<PngMemoryWriter*>(png_get_io_ptr(png));
            if (!writer || !writer->out) {
                png_error(png, "PNG memory writer unavailable");
                return;
            }
            try {
                const auto* bytes = reinterpret_cast<const std::byte*>(data);
                writer->out->insert(writer->out->end(), bytes, bytes + length);
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): libpng C callback boundary cannot propagate C++ exceptions; report via png_error.
                writer->failed = true;
                png_error(png, "PNG memory allocation failed");
            }
        }

        void png_flush_memory_cb(png_structp) {}

        bool write_png_to_memory_stream(png_structp png, png_infop info, PngMemoryWriter* writer,
                                        const int width, const int height, const int color_type,
                                        png_bytepp rows) {
            // Keep C++ owners outside the setjmp frame so longjmp on libpng error never skips destructors.
            if (setjmp(png_jmpbuf(png)))
                return false;
            png_set_write_fn(png, writer, png_write_to_memory_cb, png_flush_memory_cb);
            png_set_IHDR(png, info, static_cast<png_uint_32>(width), static_cast<png_uint_32>(height),
                         8, color_type, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
                         PNG_FILTER_TYPE_DEFAULT);
            png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_NONE);
            png_set_compression_level(png, Z_BEST_SPEED);
            png_write_info(png, info);
            png_write_image(png, rows);
            png_write_end(png, info);
            return true;
        }

        bool write_png_pixels(png_structp png, png_infop info, png_bytepp rows) {
            // Keep the caller's row buffer alive when libpng reports an I/O error.
            if (setjmp(png_jmpbuf(png)))
                return false;
            png_write_image(png, rows);
            png_write_end(png, info);
            return true;
        }

        bool configure_png_target(png_structp png, png_infop info, DecodeTarget& target,
                                  Probe& result, std::string& error) {
            png_uint_32 width = 0;
            png_uint_32 height = 0;
            int bit_depth = 0;
            int color_type = 0;
            png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
            const bool gray_alpha = color_type == PNG_COLOR_TYPE_GRAY_ALPHA ||
                                    (png_get_valid(png, info, PNG_INFO_tRNS) && color_type == PNG_COLOR_TYPE_GRAY);
            if (width == 0 || height == 0 || target.channels != 3 ||
                (target.sample_type != SampleType::UInt8 && target.sample_type != SampleType::UInt16) ||
                (bit_depth == 16 && target.sample_type == SampleType::UInt8) || gray_alpha) {
                error = "PNG layout requires conversion";
                return false;
            }
            if (color_type == PNG_COLOR_TYPE_PALETTE)
                png_set_palette_to_rgb(png);
            if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
                png_set_expand_gray_1_2_4_to_8(png);
            const bool compact_gray = color_type == PNG_COLOR_TYPE_GRAY && target.sample_type == SampleType::UInt16;
            if ((color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) && !compact_gray)
                png_set_gray_to_rgb(png);
            if (color_type == PNG_COLOR_TYPE_GRAY_ALPHA || color_type == PNG_COLOR_TYPE_RGBA)
                png_set_strip_alpha(png);
            if (bit_depth <= 8 && target.sample_type == SampleType::UInt16)
                png_set_expand_16(png);
            if constexpr (std::endian::native == std::endian::little) {
                if (target.sample_type == SampleType::UInt16)
                    png_set_swap(png);
            }
            png_read_update_info(png, info);
            const int output_channels = png_get_channels(png, info);
            const int output_bit_depth = png_get_bit_depth(png, info);
            const int expected_channels = compact_gray ? 1 : target.channels;
            const int expected_bit_depth = target.sample_type == SampleType::UInt16 ? 16 : 8;
            if (output_channels != expected_channels || output_bit_depth != expected_bit_depth) {
                error = "PNG target layout mismatch";
                return false;
            }
            const auto bytes_per_sample = static_cast<std::size_t>(output_bit_depth / 8);
            if (!validate_image_dimensions(width, height, static_cast<std::uint64_t>(target.channels), bytes_per_sample, error))
                return false;
            const auto color_xform = (color_type != PNG_COLOR_TYPE_GRAY && color_type != PNG_COLOR_TYPE_GRAY_ALPHA)
                                         ? extract_png_color_transform(png, info)
                                         : std::nullopt;
            const auto decoded_row_bytes = static_cast<std::size_t>(width) * (compact_gray ? 1 : target.channels) * bytes_per_sample;
            const auto output_row_bytes = static_cast<std::size_t>(width) * target.channels * bytes_per_sample;
            if (!allocate_target(target, output_row_bytes * height, error))
                return false;
            result = {static_cast<int>(width), static_cast<int>(height), target.channels, target.sample_type};
            std::vector<png_bytep> rows(height);
            for (png_uint_32 y = 0; y < height; ++y)
                rows[y] = static_cast<png_bytep>(target.data) + static_cast<std::size_t>(y) * decoded_row_bytes;
            if (!read_png_pixels(png, info, rows.data())) {
                error = "PNG decode failed";
                return false;
            }
            if (compact_gray) {
                auto* output = static_cast<std::uint16_t*>(target.data);
                const auto* gray = output;
                const auto pixels = static_cast<std::size_t>(width) * height;
                for (std::size_t pixel = pixels; pixel-- > 0;) {
                    const auto value = gray[pixel];
                    output[pixel * 3 + 0] = value;
                    output[pixel * 3 + 1] = value;
                    output[pixel * 3 + 2] = value;
                }
            }
            apply_color_transform(color_xform, target.data,
                                  static_cast<std::size_t>(width) * height,
                                  target.channels, target.sample_type);
            return true;
        }

        bool decode_png_memory_to_buffer(const std::uint8_t* data, std::size_t size,
                                         DecodeTarget& target, Probe& result, std::string& error);

        bool decode_png_file_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                                       Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "PNG decode failed";
                return false;
            }
            png_init_io(png, file);
            png_read_info(png, info);
            const bool success = configure_png_target(png, info, target, result, error);
            png_destroy_read_struct(&png, &info, nullptr);
            std::fclose(file);
            return success;
        }

        bool decode_png_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                         DecodeTarget& target, Probe& result, std::string& error) {
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "PNG decode failed";
                return false;
            }
            PngReadContext input{data, size, 0};
            png_set_read_fn(png, &input, png_read_callback);
            png_read_info(png, info);
            const bool success = configure_png_target(png, info, target, result, error);
            png_destroy_read_struct(&png, &info, nullptr);
            return success;
        }

        bool decode_png(const std::vector<std::uint8_t>& file_data, Image& result, std::string& error) {
            if (!is_png(file_data)) {
                error = "Invalid PNG signature";
                return false;
            }
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "PNG decode failed";
                return false;
            }

            PngReadContext input{file_data.data(), file_data.size(), 0};
            png_set_read_fn(png, &input, png_read_callback);
            png_read_info(png, info);
            png_uint_32 width = 0;
            png_uint_32 height = 0;
            int bit_depth = 0;
            int color_type = 0;
            png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
            if (color_type == PNG_COLOR_TYPE_PALETTE)
                png_set_palette_to_rgb(png);
            if (png_get_valid(png, info, PNG_INFO_tRNS))
                png_set_tRNS_to_alpha(png);
            if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
                png_set_expand_gray_1_2_4_to_8(png);
            png_read_update_info(png, info);
            const int channels = png_get_channels(png, info);
            bit_depth = png_get_bit_depth(png, info);
            if (width == 0 || height == 0 || channels < 1 || channels > 4 || (bit_depth != 8 && bit_depth != 16)) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "Unsupported PNG layout";
                return false;
            }
            if constexpr (std::endian::native == std::endian::little) {
                if (bit_depth == 16)
                    png_set_swap(png);
            }
            const std::size_t bytes_per_sample = static_cast<std::size_t>(bit_depth / 8);
            if (!validate_image_dimensions(width, height, static_cast<std::uint64_t>(channels), bytes_per_sample, error)) {
                png_destroy_read_struct(&png, &info, nullptr);
                return false;
            }
            const auto color_xform = (channels >= 3) ? extract_png_color_transform(png, info) : std::nullopt;
            const std::size_t row_bytes = static_cast<std::size_t>(width) * channels * bytes_per_sample;
            result.width = static_cast<int>(width);
            result.height = static_cast<int>(height);
            result.channels = channels;
            result.sample_type = bit_depth == 16 ? SampleType::UInt16 : SampleType::UInt8;
            result.data.resize(row_bytes * height);
            std::vector<png_bytep> rows(height);
            for (png_uint_32 y = 0; y < height; ++y)
                rows[y] = result.data.data() + static_cast<std::size_t>(y) * row_bytes;
            const bool success = read_png_pixels(png, info, rows.data());
            png_destroy_read_struct(&png, &info, nullptr);
            if (!success) {
                error = "PNG decode failed";
                return false;
            }
            apply_color_transform(color_xform, result.data.data(),
                                  static_cast<std::size_t>(width) * height,
                                  channels, result.sample_type);
            return true;
        }

        struct JpegError {
            jpeg_error_mgr base;
            jmp_buf jump;
            char message[JMSG_LENGTH_MAX]{};
        };

        void jpeg_error_exit(j_common_ptr common) {
            auto* error = reinterpret_cast<JpegError*>(common->err);
            (*common->err->format_message)(common, error->message);
            longjmp(error->jump, 1);
        }

        bool decode_jpeg_bytes(const std::uint8_t* bytes, std::size_t size, Image& result, std::string& error) {
            // Non-trivial C++ objects MUST live outside the setjmp-protected scope so libjpeg longjmp
            // never bypasses destructors (UB / leaked allocations on malformed JPEG errors).
            JpegIccCollector icc_collector;
            std::optional<color_profile::ColorTransform> color_xform;
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                set_error(error, "JPEG decode failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            cinfo.client_data = &icc_collector;
            jpeg_set_marker_processor(&cinfo, JPEG_APP0 + 2, bounded_jpeg_app2_marker_handler);
            jpeg_mem_src(&cinfo, const_cast<unsigned char*>(bytes), size);
            jpeg_read_header(&cinfo, TRUE);
            color_xform = icc_collector.buildTransform();
            jpeg_start_decompress(&cinfo);
            if (!validate_image_dimensions(cinfo.output_width, cinfo.output_height,
                                           static_cast<std::uint64_t>(cinfo.output_components), 1, error)) {
                jpeg_destroy_decompress(&cinfo);
                return false;
            }
            result.width = static_cast<int>(cinfo.output_width);
            result.height = static_cast<int>(cinfo.output_height);
            result.channels = cinfo.output_components;
            result.sample_type = SampleType::UInt8;
            result.data.resize(static_cast<std::size_t>(result.width) * result.height * result.channels);
            while (cinfo.output_scanline < cinfo.output_height) {
                auto* row = result.data.data() + static_cast<std::size_t>(cinfo.output_scanline) * result.width * result.channels;
                JSAMPROW rows[] = {row};
                jpeg_read_scanlines(&cinfo, rows, 1);
            }
            jpeg_finish_decompress(&cinfo);
            jpeg_destroy_decompress(&cinfo);
            apply_color_transform(color_xform, result.data.data(),
                                  static_cast<std::size_t>(result.width) * result.height,
                                  result.channels, SampleType::UInt8);
            return true;
        }

        // Caller must declare `icc_collector` and `color_xform` BEFORE setjmp so libjpeg longjmp
        // never bypasses any non-trivial C++ destructors inside this function.
        bool decode_jpeg_source(jpeg_decompress_struct& cinfo, DecodeTarget& target,
                                JpegIccCollector& icc_collector,
                                std::optional<color_profile::ColorTransform>& color_xform,
                                Probe& result, std::string& error) {
            cinfo.client_data = &icc_collector;
            jpeg_set_marker_processor(&cinfo, JPEG_APP0 + 2, bounded_jpeg_app2_marker_handler);
            jpeg_read_header(&cinfo, TRUE);
            color_xform = (target.channels == 3) ? icc_collector.buildTransform() : std::nullopt;
            if (target.sample_type != SampleType::UInt8 || (target.channels != 1 && target.channels != 3)) {
                error = "Unsupported JPEG target layout";
                return false;
            }
            cinfo.out_color_space = target.channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
            if (target.max_width > 0) {
                cinfo.scale_num = 1;
                cinfo.scale_denom = jpeg_scale_denominator(std::max(cinfo.image_width, cinfo.image_height),
                                                           static_cast<unsigned>(target.max_width));
            }
            jpeg_start_decompress(&cinfo);
            if (cinfo.output_components != target.channels) {
                error = "JPEG target channel mismatch";
                return false;
            }
            if (!validate_image_dimensions(cinfo.output_width, cinfo.output_height,
                                           static_cast<std::uint64_t>(target.channels), 1, error)) {
                return false;
            }
            if (target.footprint_x && target.footprint_y && cinfo.scale_denom > 1) {
                // A component whose scaled IDCT leaves it short of the MCU is upsampled; libjpeg fancy upsampling
                // reads the neighboring MCU only when enabled and the component's scaled DCT size exceeds 1 (1x1 uses
                // nearest replication), affecting decoded pixels within half a chroma stride of an MCU edge.
                int reach_x = 0;
                int reach_y = 0;
                if (cinfo.do_fancy_upsampling) {
                    for (int c = 0; c < cinfo.num_components; ++c) {
                        const auto& component = cinfo.comp_info[c];
#if JPEG_LIB_VERSION >= 70
                        const int scaled_x = component.DCT_h_scaled_size;
                        const int scaled_y = component.DCT_v_scaled_size;
                        const int min_x = cinfo.min_DCT_h_scaled_size;
                        const int min_y = cinfo.min_DCT_v_scaled_size;
#else
                        const int scaled_x = component.DCT_scaled_size;
                        const int scaled_y = component.DCT_scaled_size;
                        const int min_x = cinfo.min_DCT_scaled_size;
                        const int min_y = cinfo.min_DCT_scaled_size;
#endif
                        const int comp_x = component.h_samp_factor * scaled_x;
                        const int full_x = cinfo.max_h_samp_factor * min_x;
                        if (scaled_x > 1 && comp_x > 0 && comp_x < full_x)
                            reach_x = std::max(reach_x, std::max(1, (full_x + 2 * comp_x - 1) / (2 * comp_x)));
                        const int comp_y = component.v_samp_factor * scaled_y;
                        const int full_y = cinfo.max_v_samp_factor * min_y;
                        if (scaled_y > 1 && comp_y > 0 && comp_y < full_y)
                            reach_y = std::max(reach_y, std::max(1, (full_y + 2 * comp_y - 1) / (2 * comp_y)));
                    }
                }
                const auto scale = static_cast<int>(cinfo.scale_denom);
                const auto source_width = static_cast<int>(cinfo.image_width);
                const auto source_height = static_cast<int>(cinfo.image_height);
                *target.footprint_x = {source_width, scale, DCTSIZE * cinfo.max_h_samp_factor, reach_x};
                *target.footprint_y = {source_height, scale, DCTSIZE * cinfo.max_v_samp_factor, reach_y};
            }
            const auto width = static_cast<int>(cinfo.output_width);
            const auto height = static_cast<int>(cinfo.output_height);
            const auto row_bytes = static_cast<std::size_t>(width) * target.channels;
            if (!allocate_target(target, row_bytes * height, error))
                return false;
            result = {width, height, target.channels, SampleType::UInt8};
            while (cinfo.output_scanline < cinfo.output_height) {
                auto* row = static_cast<JSAMPLE*>(target.data) + static_cast<std::size_t>(cinfo.output_scanline) * row_bytes;
                JSAMPROW rows[] = {row};
                jpeg_read_scanlines(&cinfo, rows, 1);
            }
            jpeg_finish_decompress(&cinfo);
            apply_color_transform(color_xform, target.data,
                                  static_cast<std::size_t>(width) * height,
                                  target.channels, SampleType::UInt8);
            return true;
        }

        bool decode_jpeg_file_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                                        Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            JpegIccCollector icc_collector;
            std::optional<color_profile::ColorTransform> color_xform;
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                std::fclose(file);
                set_error(error, "JPEG decode failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_stdio_src(&cinfo, file);
            const bool success = decode_jpeg_source(cinfo, target, icc_collector, color_xform, result, error);
            jpeg_destroy_decompress(&cinfo);
            std::fclose(file);
            return success;
        }

        bool decode_jpeg_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                          DecodeTarget& target, Probe& result, std::string& error) {
            JpegIccCollector icc_collector;
            std::optional<color_profile::ColorTransform> color_xform;
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                set_error(error, "JPEG decode failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), size);
            const bool success = decode_jpeg_source(cinfo, target, icc_collector, color_xform, result, error);
            jpeg_destroy_decompress(&cinfo);
            return success;
        }

        bool probe_jpeg_file(const std::filesystem::path& path, Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                std::fclose(file);
                set_error(error, "JPEG header probe failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_stdio_src(&cinfo, file);
            jpeg_read_header(&cinfo, TRUE);
            result = {static_cast<int>(cinfo.image_width), static_cast<int>(cinfo.image_height),
                      cinfo.num_components == 1 ? 1 : 3, SampleType::UInt8};
            jpeg_destroy_decompress(&cinfo);
            std::fclose(file);
            return true;
        }

        bool probe_jpeg_bytes(const std::uint8_t* bytes, std::size_t size, Probe& result, std::string& error) {
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                set_error(error, "JPEG header probe failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_mem_src(&cinfo, const_cast<unsigned char*>(bytes), size);
            jpeg_read_header(&cinfo, TRUE);
            result = {static_cast<int>(cinfo.image_width), static_cast<int>(cinfo.image_height),
                      cinfo.num_components == 1 ? 1 : 3, SampleType::UInt8};
            jpeg_destroy_decompress(&cinfo);
            return true;
        }

        void tiff_quiet_handler(const char*, const char*, va_list) {}

        void install_tiff_quiet_handlers() {
            static const bool installed = [] {
                TIFFSetErrorHandler(tiff_quiet_handler);
                TIFFSetWarningHandler(tiff_quiet_handler);
                return true;
            }();
            (void)installed;
        }

        int tiff_error_handler_ext_r(TIFF*, void* user_data, const char* module,
                                     const char* format, va_list args) {
            auto& error = *static_cast<std::string*>(user_data);
            std::array<char, 512> message{};
            std::vsnprintf(message.data(), message.size(), format, args);
            if (!error.empty())
                error += "; ";
            if (module && *module) {
                // libtiff names the file it was given; show the caller's spelling, not the extended one.
                std::string_view name = module;
                if (name.starts_with(R"(\\?\UNC\)"))
                    error += R"(\\)" + std::string(name.substr(8)) + ": ";
                else
                    error += std::string(name.starts_with(R"(\\?\)") ? name.substr(4) : name) + ": ";
            }
            error += message.data();
            return 1;
        }

        int tiff_warning_handler_ext_r(TIFF*, void*, const char*, const char*, va_list) {
            return 1;
        }

        void invert_tiff_samples(std::uint8_t* samples, const std::size_t count,
                                 const std::uint16_t bits_per_sample) {
            const auto byte_count = count * (bits_per_sample / 8);
            for (std::size_t i = 0; i < byte_count; ++i)
                samples[i] = static_cast<std::uint8_t>(~samples[i]);
        }

        TIFF* open_tiff(const std::filesystem::path& path, const char* mode, std::string& error) {
            install_tiff_quiet_handlers();
            error.clear();
            auto* options = TIFFOpenOptionsAlloc();
            if (!options) {
                error = "TIFF open failed: could not allocate codec options";
                return nullptr;
            }
            TIFFOpenOptionsSetErrorHandlerExtR(options, tiff_error_handler_ext_r, &error);
            TIFFOpenOptionsSetWarningHandlerExtR(options, tiff_warning_handler_ext_r, nullptr);
#ifdef _WIN32
            TIFF* tiff = TIFFOpenWExt(native_fs::native_path(path).c_str(), mode, options);
#else
            const auto path_utf8 = path_to_utf8(path);
            TIFF* tiff = TIFFOpenExt(path_utf8.c_str(), mode, options);
#endif
            TIFFOpenOptionsFree(options);
            if (!tiff) {
                if (error.empty())
                    error = "TIFF open failed: invalid file structure or unsupported codec";
                else
                    error = "TIFF open failed: " + error;
            }
            return tiff;
        }

        bool tiff_photometric_is_raw(const std::uint16_t photometric) {
            return photometric == PHOTOMETRIC_MINISBLACK || photometric == PHOTOMETRIC_MINISWHITE ||
                   photometric == PHOTOMETRIC_RGB;
        }

        // Stored sample order for gray and RGB. The orientation tag is metadata for
        // viewers; camera poses are computed on the bytes in the file, so it is not applied.
        bool read_tiff_tiles(TIFF* tiff, std::uint8_t* dest, const std::uint32_t width, const std::uint32_t height,
                             const std::uint16_t channels, const std::size_t sample_size, const std::uint16_t planar,
                             std::string& error) {
            std::uint32_t tile_width = 0;
            std::uint32_t tile_height = 0;
            TIFFGetField(tiff, TIFFTAG_TILEWIDTH, &tile_width);
            TIFFGetField(tiff, TIFFTAG_TILELENGTH, &tile_height);
            const auto tile_bytes = TIFFTileSize(tiff);
            const auto tile_row = TIFFTileRowSize(tiff);
            if (tile_width == 0 || tile_height == 0 || tile_bytes <= 0 || tile_row <= 0) {
                error = "TIFF tile size is zero";
                return false;
            }
            const auto tile_row_bytes = static_cast<std::size_t>(tile_row);
            const auto pixel_bytes = static_cast<std::size_t>(channels) * sample_size;
            const bool separate = planar == PLANARCONFIG_SEPARATE;
            if (!separate && tile_width == width && tile_height == height &&
                static_cast<std::size_t>(tile_bytes) == static_cast<std::size_t>(width) * height * pixel_bytes) {
                if (TIFFReadTile(tiff, dest, 0, 0, 0, 0) < 0) {
                    error = error.empty() ? "TIFF tile read failed" : "TIFF tile read failed: " + error;
                    return false;
                }
                return true;
            }
            std::vector<std::uint8_t> tile(static_cast<std::size_t>(tile_bytes));
            const std::uint16_t planes = separate ? channels : static_cast<std::uint16_t>(1);
            for (std::uint16_t plane = 0; plane < planes; ++plane) {
                for (std::uint32_t y = 0; y < height;) {
                    const auto rows = std::min(tile_height, height - y);
                    for (std::uint32_t x = 0; x < width;) {
                        const auto cols = std::min(tile_width, width - x);
                        if (TIFFReadTile(tiff, tile.data(), x, y, 0, plane) < 0) {
                            error = error.empty() ? "TIFF tile read failed" : "TIFF tile read failed: " + error;
                            return false;
                        }
                        for (std::uint32_t row = 0; row < rows; ++row) {
                            const auto* src = tile.data() + static_cast<std::size_t>(row) * tile_row_bytes;
                            if (!separate) {
                                std::memcpy(dest + (static_cast<std::size_t>(y + row) * width + x) * pixel_bytes, src,
                                            static_cast<std::size_t>(cols) * pixel_bytes);
                            } else {
                                auto* dst = dest + ((static_cast<std::size_t>(y + row) * width + x) * channels + plane) * sample_size;
                                for (std::uint32_t col = 0; col < cols; ++col)
                                    std::memcpy(dst + static_cast<std::size_t>(col) * channels * sample_size,
                                                src + static_cast<std::size_t>(col) * sample_size, sample_size);
                            }
                        }
                        if (cols < tile_width)
                            break;
                        x += tile_width;
                    }
                    if (rows < tile_height)
                        break;
                    y += tile_height;
                }
            }
            return true;
        }

        // Palette, YCbCr and CMYK need the RGBA reader for their colour conversion.
        // Pass the file orientation so that conversion does not flip the stored layout.
        bool read_tiff_rgba_stored(TIFF* tiff, Image& result, const std::uint32_t width, const std::uint32_t height,
                                   std::string& error) {
            if (!validate_image_dimensions(width, height, 4, 1, error))
                return false;
            const auto color_xform = extract_tiff_color_transform(tiff);
            std::uint16_t orientation = ORIENTATION_TOPLEFT;
            TIFFGetFieldDefaulted(tiff, TIFFTAG_ORIENTATION, &orientation);
            std::vector<std::uint32_t> rgba(static_cast<std::size_t>(width) * height);
            if (!TIFFReadRGBAImageOriented(tiff, width, height, rgba.data(), orientation, 0)) {
                error = error.empty() ? "TIFF RGBA fallback failed" : "TIFF RGBA fallback failed: " + error;
                return false;
            }
            result.width = static_cast<int>(width);
            result.height = static_cast<int>(height);
            result.channels = 4;
            result.sample_type = SampleType::UInt8;
            result.data.resize(rgba.size() * 4);
            for (std::size_t i = 0; i < rgba.size(); ++i) {
                result.data[i * 4 + 0] = static_cast<std::uint8_t>(rgba[i] & 0xff);
                result.data[i * 4 + 1] = static_cast<std::uint8_t>((rgba[i] >> 8) & 0xff);
                result.data[i * 4 + 2] = static_cast<std::uint8_t>((rgba[i] >> 16) & 0xff);
                result.data[i * 4 + 3] = static_cast<std::uint8_t>((rgba[i] >> 24) & 0xff);
            }
            apply_color_transform(color_xform, result.data.data(),
                                  static_cast<std::size_t>(width) * height, 4, SampleType::UInt8);
            return true;
        }

        bool decode_tiff(const std::filesystem::path& path, Image& result, std::string& error) {
            TIFF* tiff = open_tiff(path, "r", error);
            if (!tiff)
                return false;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            std::uint16_t channels = 1;
            std::uint16_t bits = 8;
            std::uint16_t sample_format = SAMPLEFORMAT_UINT;
            std::uint16_t photometric = PHOTOMETRIC_MINISBLACK;
            std::uint16_t planar = PLANARCONFIG_CONTIG;
            TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &width);
            TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &height);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLESPERPIXEL, &channels);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_BITSPERSAMPLE, &bits);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_PHOTOMETRIC, &photometric);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLEFORMAT, &sample_format);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_PLANARCONFIG, &planar);
            if (width == 0 || height == 0 || channels < 1 || channels > 4) {
                TIFFClose(tiff);
                error = "Unsupported TIFF layout";
                return false;
            }
            if (TIFFIsTiled(tiff) && !tiff_photometric_is_raw(photometric)) {
                const bool read = read_tiff_rgba_stored(tiff, result, width, height, error);
                TIFFClose(tiff);
                return read;
            }
            if ((bits != 8 && bits != 16 && bits != 32) ||
                (sample_format != SAMPLEFORMAT_UINT && sample_format != SAMPLEFORMAT_IEEEFP) ||
                (sample_format == SAMPLEFORMAT_IEEEFP && bits != 32)) {
                TIFFClose(tiff);
                error = "Unsupported TIFF sample format";
                return false;
            }
            const std::size_t sample_size = bits / 8;
            if (!validate_image_dimensions(width, height, channels, sample_size, error)) {
                TIFFClose(tiff);
                return false;
            }
            const auto color_xform = (channels >= 3) ? extract_tiff_color_transform(tiff) : std::nullopt;
            result.width = static_cast<int>(width);
            result.height = static_cast<int>(height);
            result.channels = channels;
            result.sample_type = sample_format == SAMPLEFORMAT_IEEEFP ? SampleType::Float32 : bits == 16 ? SampleType::UInt16
                                                                                                         : SampleType::UInt8;
            result.data.resize(static_cast<std::size_t>(width) * height * channels * sample_size);
            const auto row_bytes = static_cast<std::size_t>(width) * channels * sample_size;
            if (TIFFIsTiled(tiff)) {
                if (!read_tiff_tiles(tiff, result.data.data(), width, height, channels, sample_size, planar, error)) {
                    TIFFClose(tiff);
                    return false;
                }
            } else {
                const tmsize_t scanline_size = TIFFScanlineSize(tiff);
                std::vector<std::uint8_t> row(static_cast<std::size_t>(std::max<tmsize_t>(scanline_size, 1)));
                for (std::uint32_t y = 0; y < height; ++y) {
                    if (planar == PLANARCONFIG_CONTIG) {
                        if (TIFFReadScanline(tiff, row.data(), y, 0) < 0) {
                            TIFFClose(tiff);
                            error = error.empty() ? "TIFF scanline read failed" : "TIFF scanline read failed: " + error;
                            return false;
                        }
                        std::memcpy(result.data.data() + static_cast<std::size_t>(y) * row_bytes, row.data(), row_bytes);
                    } else {
                        for (std::uint16_t channel = 0; channel < channels; ++channel) {
                            if (TIFFReadScanline(tiff, row.data(), y, channel) < 0) {
                                TIFFClose(tiff);
                                error = error.empty() ? "TIFF planar scanline read failed"
                                                      : "TIFF planar scanline read failed: " + error;
                                return false;
                            }
                            for (std::uint32_t x = 0; x < width; ++x) {
                                std::memcpy(result.data.data() + (static_cast<std::size_t>(y) * width * channels +
                                                                  static_cast<std::size_t>(x) * channels + channel) *
                                                                     sample_size,
                                            row.data() + static_cast<std::size_t>(x) * sample_size, sample_size);
                            }
                        }
                    }
                }
            }
            if (photometric == PHOTOMETRIC_MINISWHITE && channels == 1 && sample_format == SAMPLEFORMAT_UINT)
                invert_tiff_samples(result.data.data(), static_cast<std::size_t>(width) * height, bits);
            TIFFClose(tiff);
            apply_color_transform(color_xform, result.data.data(),
                                  static_cast<std::size_t>(width) * height, channels, result.sample_type);
            return true;
        }

        bool decode_tiff_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                                   Probe& result, std::string& error) {
            TIFF* tiff = open_tiff(path, "r", error);
            if (!tiff)
                return false;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            std::uint16_t channels = 1;
            std::uint16_t bits = 8;
            std::uint16_t sample_format = SAMPLEFORMAT_UINT;
            std::uint16_t photometric = PHOTOMETRIC_MINISBLACK;
            std::uint16_t planar = PLANARCONFIG_CONTIG;
            TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &width);
            TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &height);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLESPERPIXEL, &channels);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_BITSPERSAMPLE, &bits);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_PHOTOMETRIC, &photometric);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLEFORMAT, &sample_format);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_PLANARCONFIG, &planar);
            const auto source_type = sample_format == SAMPLEFORMAT_IEEEFP ? SampleType::Float32
                                     : bits == 16                         ? SampleType::UInt16
                                                                          : SampleType::UInt8;
            const auto sample_size = static_cast<std::size_t>(bits / 8);
            const auto row_bytes = static_cast<std::size_t>(width) * channels * sample_size;
            const bool raw_samples = tiff_photometric_is_raw(photometric);
            const bool direct = width > 0 && height > 0 && channels == target.channels && planar == PLANARCONFIG_CONTIG &&
                                source_type == target.sample_type &&
                                ((bits == 8 && target.sample_type == SampleType::UInt8) ||
                                 (bits == 16 && target.sample_type == SampleType::UInt16) ||
                                 (bits == 32 && target.sample_type == SampleType::Float32)) &&
                                (TIFFIsTiled(tiff) ? raw_samples : TIFFScanlineSize(tiff) == static_cast<tmsize_t>(row_bytes));
            if (!direct) {
                TIFFClose(tiff);
                error = "TIFF layout requires conversion";
                return false;
            }
            if (!validate_image_dimensions(width, height, channels, sample_size, error)) {
                TIFFClose(tiff);
                return false;
            }
            const auto color_xform = (channels >= 3) ? extract_tiff_color_transform(tiff) : std::nullopt;
            if (!allocate_target(target, row_bytes * height, error)) {
                TIFFClose(tiff);
                return false;
            }
            result = {static_cast<int>(width), static_cast<int>(height), target.channels, target.sample_type};
            if (TIFFIsTiled(tiff)) {
                if (!read_tiff_tiles(tiff, static_cast<std::uint8_t*>(target.data), width, height, channels, sample_size,
                                     planar, error)) {
                    TIFFClose(tiff);
                    return false;
                }
            } else {
                for (std::uint32_t y = 0; y < height; ++y) {
                    auto* row = static_cast<std::uint8_t*>(target.data) + static_cast<std::size_t>(y) * row_bytes;
                    if (TIFFReadScanline(tiff, row, y, 0) < 0) {
                        TIFFClose(tiff);
                        error = error.empty() ? "TIFF scanline read failed" : "TIFF scanline read failed: " + error;
                        return false;
                    }
                }
            }
            if (photometric == PHOTOMETRIC_MINISWHITE && channels == 1 && sample_format == SAMPLEFORMAT_UINT)
                invert_tiff_samples(static_cast<std::uint8_t*>(target.data),
                                    static_cast<std::size_t>(width) * height, bits);
            TIFFClose(tiff);
            apply_color_transform(color_xform, target.data,
                                  static_cast<std::size_t>(width) * height, target.channels, target.sample_type);
            return true;
        }

        bool decode_webp(const std::vector<std::uint8_t>& file_data, Image& result, std::string& error) {
            int width = 0;
            int height = 0;
            if (!WebPGetInfo(file_data.data(), file_data.size(), &width, &height)) {
                error = "Invalid WebP image";
                return false;
            }
            WebPBitstreamFeatures features{};
            if (WebPGetFeatures(file_data.data(), file_data.size(), &features) != VP8_STATUS_OK) {
                error = "Invalid WebP features";
                return false;
            }
            const int channels = features.has_alpha ? 4 : 3;
            if (width <= 0 || height <= 0 ||
                !validate_image_dimensions(static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(height),
                                           static_cast<std::uint64_t>(channels), 1, error)) {
                return false;
            }
            const auto icc = color_profile::extractWebpIccChunk(file_data);
            const auto color_xform = icc.empty() ? std::nullopt : color_profile::ColorTransform::fromIccProfile(icc);
            result.width = width;
            result.height = height;
            result.channels = channels;
            result.sample_type = SampleType::UInt8;
            result.data.resize(static_cast<std::size_t>(width) * height * channels);
            const auto decoded = channels == 4
                                     ? WebPDecodeRGBAInto(file_data.data(), file_data.size(), result.data.data(), result.data.size(), width * channels)
                                     : WebPDecodeRGBInto(file_data.data(), file_data.size(), result.data.data(), result.data.size(), width * channels);
            if (!decoded) {
                error = "WebP decode failed";
                return false;
            }
            apply_color_transform(color_xform, result.data.data(),
                                  static_cast<std::size_t>(width) * height, channels, SampleType::UInt8);
            return true;
        }

        bool hdr_payload_is_complete(stbi__context& context) {
            int width = 0;
            int height = 0;
            int channels = 0;
            if (!stbi__hdr_info(&context, &width, &height, &channels) || width <= 0 || height <= 0 ||
                !stbi__mad4sizes_valid(width, height, 3, sizeof(float), 0))
                return false;

            const auto read_byte = [&context](stbi_uc& value) {
                if (context.img_buffer >= context.img_buffer_end) {
                    if (!context.read_from_callbacks || stbi__at_eof(&context))
                        return false;
                    stbi__refill_buffer(&context);
                    if (context.img_buffer >= context.img_buffer_end)
                        return false;
                }
                value = stbi__get8(&context);
                return true;
            };
            const auto has_bytes_remaining = [&context](const std::uint64_t count) {
                const auto buffered = static_cast<std::uint64_t>(context.img_buffer_end - context.img_buffer);
                if (!context.read_from_callbacks)
                    return buffered >= count;

                auto* file = static_cast<std::FILE*>(context.io_user_data);
                const auto current = std::ftell(file);
                if (current < 0 || std::fseek(file, 0, SEEK_END) != 0)
                    return false;
                const auto end = std::ftell(file);
                const bool restored = std::fseek(file, current, SEEK_SET) == 0;
                return restored && end >= current &&
                       buffered + static_cast<std::uint64_t>(end - current) >= count;
            };

            const auto pixel_count = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
            const auto flat_payload_size = pixel_count * 4;
            if (width < 8 || width >= 32768)
                return has_bytes_remaining(flat_payload_size);

            stbi_uc marker[4]{};
            for (auto& value : marker)
                if (!read_byte(value))
                    return false;
            if (marker[0] != 2 || marker[1] != 2 || (marker[2] & 0x80) != 0)
                return has_bytes_remaining(flat_payload_size - sizeof(marker));
            if ((static_cast<int>(marker[2]) << 8 | marker[3]) != width)
                return false;

            for (int row = 0; row < height; ++row) {
                if (row != 0) {
                    for (auto& value : marker)
                        if (!read_byte(value))
                            return false;
                    if (marker[0] != 2 || marker[1] != 2 || (marker[2] & 0x80) != 0 ||
                        (static_cast<int>(marker[2]) << 8 | marker[3]) != width)
                        return false;
                }
                for (int channel = 0; channel < 4; ++channel) {
                    int decoded = 0;
                    while (decoded < width) {
                        stbi_uc count = 0;
                        if (!read_byte(count) || count == 0)
                            return false;
                        if (count > 128) {
                            stbi_uc value = 0;
                            const int run = count - 128;
                            if (run > width - decoded || !read_byte(value))
                                return false;
                            decoded += run;
                        } else {
                            if (count > width - decoded)
                                return false;
                            for (int i = 0; i < count; ++i) {
                                stbi_uc value = 0;
                                if (!read_byte(value))
                                    return false;
                            }
                            decoded += count;
                        }
                    }
                }
            }
            return true;
        }

        bool hdr_payload_is_complete(const stbi_uc* data, const std::size_t size) {
            if (!data || size == 0 || size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                return false;
            stbi__context context{};
            stbi__start_mem(&context, data, static_cast<int>(size));
            return hdr_payload_is_complete(context);
        }

        bool hdr_payload_is_complete(std::FILE* file) {
            stbi__context context{};
            stbi__start_file(&context, file);
            const bool complete = hdr_payload_is_complete(context);
            std::clearerr(file);
            return std::fseek(file, 0, SEEK_SET) == 0 && complete;
        }

        bool decode_stb(const std::vector<std::uint8_t>& file_data, bool hdr, Image& result, std::string& error) {
            if (hdr && !hdr_payload_is_complete(file_data.data(), file_data.size())) {
                error = "HDR pixel data is truncated or malformed";
                return false;
            }
            int width = 0;
            int height = 0;
            int channels = 0;
            if (file_data.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                !stbi_info_from_memory(file_data.data(), static_cast<int>(file_data.size()),
                                       &width, &height, &channels)) {
                error = hdr ? "Invalid HDR header" : "Invalid STB image header";
                return false;
            }
            if (width <= 0 || height <= 0 || channels <= 0 ||
                !validate_image_dimensions(static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(height),
                                           static_cast<std::uint64_t>(channels),
                                           hdr ? sizeof(float) : sizeof(std::uint8_t), error)) {
                return false;
            }
            if (hdr) {
                float* decoded = stbi_loadf_from_memory(file_data.data(), static_cast<int>(file_data.size()),
                                                        &width, &height, &channels, 0);
                if (!decoded) {
                    error = "HDR decode failed";
                    return false;
                }
                result.width = width;
                result.height = height;
                result.channels = channels;
                result.sample_type = SampleType::Float32;
                const auto bytes = static_cast<std::size_t>(width) * height * channels * sizeof(float);
                result.data.resize(bytes);
                std::memcpy(result.data.data(), decoded, bytes);
                stbi_image_free(decoded);
                return true;
            }
            stbi_uc* decoded = stbi_load_from_memory(file_data.data(), static_cast<int>(file_data.size()),
                                                     &width, &height, &channels, 0);
            if (!decoded) {
                error = "STB decode failed";
                return false;
            }
            result.width = width;
            result.height = height;
            result.channels = channels;
            result.sample_type = SampleType::UInt8;
            const auto bytes = static_cast<std::size_t>(width) * height * channels;
            result.data.assign(decoded, decoded + bytes);
            stbi_image_free(decoded);
            return true;
        }

        bool decode_webp_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                                   Probe& result, std::string& error) {
            std::vector<std::uint8_t> file_data;
            if (!read_file(path, file_data, error))
                return false;
            int width = 0;
            int height = 0;
            if (!WebPGetInfo(file_data.data(), file_data.size(), &width, &height)) {
                error = "Invalid WebP image";
                return false;
            }
            if (target.sample_type != SampleType::UInt8 || target.channels != 3) {
                error = "Unsupported WebP target layout";
                return false;
            }
            if (width <= 0 || height <= 0 ||
                !validate_image_dimensions(static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(height),
                                           static_cast<std::uint64_t>(target.channels), 1, error)) {
                return false;
            }
            const auto icc = color_profile::extractWebpIccChunk(file_data);
            const auto color_xform = icc.empty() ? std::nullopt : color_profile::ColorTransform::fromIccProfile(icc);
            const auto bytes = static_cast<std::size_t>(width) * height * target.channels;
            if (!allocate_target(target, bytes, error))
                return false;
            if (!WebPDecodeRGBInto(file_data.data(), file_data.size(), static_cast<std::uint8_t*>(target.data), bytes,
                                   width * target.channels)) {
                error = "WebP decode failed";
                return false;
            }
            apply_color_transform(color_xform, target.data,
                                  static_cast<std::size_t>(width) * height, target.channels, SampleType::UInt8);
            result = {width, height, target.channels, target.sample_type};
            return true;
        }

        bool decode_stb_to_buffer(const std::filesystem::path& path, const bool hdr,
                                  DecodeTarget& target, Probe& result, std::string& error) {
#ifndef _WIN32
            if (hdr && target.sample_type == SampleType::Float32) {
                const int descriptor = open(path.c_str(), O_RDONLY);
                struct stat file_status {};
                if (descriptor >= 0 && fstat(descriptor, &file_status) == 0 && file_status.st_size > 0 &&
                    file_status.st_size <= std::numeric_limits<int>::max()) {
                    const auto size = static_cast<std::size_t>(file_status.st_size);
                    void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, descriptor, 0);
                    if (mapped != MAP_FAILED) {
                        int width = 0;
                        int height = 0;
                        int source_channels = 0;
                        if (!hdr_payload_is_complete(static_cast<const stbi_uc*>(mapped), size)) {
                            munmap(mapped, size);
                            close(descriptor);
                            error = "HDR pixel data is truncated or malformed";
                            return false;
                        }
                        if (!stbi_info_from_memory(static_cast<const stbi_uc*>(mapped), static_cast<int>(size),
                                                   &width, &height, &source_channels) ||
                            width <= 0 || height <= 0 ||
                            !validate_image_dimensions(static_cast<std::uint64_t>(width),
                                                       static_cast<std::uint64_t>(height),
                                                       static_cast<std::uint64_t>(target.channels),
                                                       sizeof(float), error)) {
                            munmap(mapped, size);
                            close(descriptor);
                            if (error.empty())
                                error = "Invalid HDR header";
                            return false;
                        }
                        auto* decoded = stbi_loadf_from_memory(static_cast<const stbi_uc*>(mapped),
                                                               static_cast<int>(size), &width, &height,
                                                               &source_channels, target.channels);
                        munmap(mapped, size);
                        close(descriptor);
                        if (decoded) {
                            target.data = decoded;
                            result = {width, height, target.channels, target.sample_type};
                            return true;
                        }
                    } else {
                        close(descriptor);
                    }
                } else if (descriptor >= 0) {
                    close(descriptor);
                }
            }
#endif
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            int width = 0;
            int height = 0;
            int source_channels = 0;
            if (!stbi_info_from_file(file, &width, &height, &source_channels)) {
                std::fclose(file);
                error = hdr ? "Invalid HDR header" : "Invalid STB image header";
                return false;
            }
            std::clearerr(file);
            if (std::fseek(file, 0, SEEK_SET) != 0) {
                std::fclose(file);
                error = "Could not rewind image file";
                return false;
            }
            if (width <= 0 || height <= 0 ||
                !validate_image_dimensions(static_cast<std::uint64_t>(width),
                                           static_cast<std::uint64_t>(height),
                                           static_cast<std::uint64_t>(target.channels),
                                           hdr ? sizeof(float) : sizeof(std::uint8_t), error)) {
                std::fclose(file);
                return false;
            }
            if (hdr) {
                if (target.sample_type != SampleType::Float32) {
                    std::fclose(file);
                    error = "Unsupported HDR target layout";
                    return false;
                }
                if (!hdr_payload_is_complete(file)) {
                    std::fclose(file);
                    error = "HDR pixel data is truncated or malformed";
                    return false;
                }
                auto* decoded = stbi_loadf_from_file(file, &width, &height, &source_channels, target.channels);
                std::fclose(file);
                if (!decoded) {
                    error = "HDR decode failed";
                    return false;
                }
                target.data = decoded;
            } else {
                if (target.sample_type != SampleType::UInt8) {
                    std::fclose(file);
                    error = "Unsupported STB target layout";
                    return false;
                }
                auto* decoded = stbi_load_from_file(file, &width, &height, &source_channels, target.channels);
                std::fclose(file);
                if (!decoded) {
                    error = "STB decode failed";
                    return false;
                }
                target.data = decoded;
            }
            result = {width, height, target.channels, target.sample_type};
            return true;
        }

        bool png_has_iend_trailer(std::FILE* const file) {
            static constexpr std::array<std::uint8_t, 12> kPngIendChunk{
                0x00, 0x00, 0x00, 0x00, 'I', 'E', 'N', 'D', 0xAE, 0x42, 0x60, 0x82};
#ifdef _WIN32
            if (_fseeki64(file, 0, SEEK_END) != 0)
                return false;
            const std::int64_t file_size = _ftelli64(file);
#else
            if (fseeko(file, 0, SEEK_END) != 0)
                return false;
            const std::int64_t file_size = static_cast<std::int64_t>(ftello(file));
#endif
            // 8-byte PNG signature + 25-byte IHDR chunk + 12-byte IEND chunk.
            if (file_size < 45)
                return false;
            const std::size_t tail_len = static_cast<std::size_t>(std::min<std::int64_t>(file_size, 64));
#ifdef _WIN32
            if (_fseeki64(file, file_size - static_cast<std::int64_t>(tail_len), SEEK_SET) != 0)
                return false;
#else
            if (fseeko(file, static_cast<off_t>(file_size - static_cast<std::int64_t>(tail_len)), SEEK_SET) != 0)
                return false;
#endif
            std::array<std::uint8_t, 64> tail{};
            if (std::fread(tail.data(), 1, tail_len, file) != tail_len)
                return false;
            return std::search(tail.begin(), tail.begin() + static_cast<std::ptrdiff_t>(tail_len),
                               kPngIendChunk.begin(), kPngIendChunk.end()) !=
                   tail.begin() + static_cast<std::ptrdiff_t>(tail_len);
        }

        bool probe_png_file(const std::filesystem::path& path, Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "PNG header probe failed";
                return false;
            }
            png_init_io(png, file);
            png_read_info(png, info);
            png_uint_32 width = 0;
            png_uint_32 height = 0;
            int bit_depth = 0;
            int color_type = 0;
            png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
            const int channels = color_type == PNG_COLOR_TYPE_GRAY ? 1 : color_type == PNG_COLOR_TYPE_GRAY_ALPHA                                ? 2
                                                                     : color_type == PNG_COLOR_TYPE_PALETTE || color_type == PNG_COLOR_TYPE_RGB ? 3
                                                                                                                                                : 4;
            png_destroy_read_struct(&png, &info, nullptr);
            const bool has_iend = png_has_iend_trailer(file);
            std::fclose(file);
            if (!has_iend) {
                error = "PNG file is truncated (missing IEND chunk)";
                return false;
            }
            result = {static_cast<int>(width), static_cast<int>(height), channels,
                      bit_depth == 16 ? SampleType::UInt16 : SampleType::UInt8};
            return true;
        }

        bool probe_stb_file(const std::filesystem::path& path, const bool hdr,
                            Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            int width = 0;
            int height = 0;
            int channels = 0;
            const bool success = stbi_info_from_file(file, &width, &height, &channels) != 0;
            std::fclose(file);
            if (!success) {
                error = hdr ? "Invalid HDR header" : "Invalid STB image header";
                return false;
            }
            result = {width, height, channels, hdr ? SampleType::Float32 : SampleType::UInt8};
            return true;
        }

        bool probe_webp_file(const std::filesystem::path& path, Probe& result, std::string& error) {
            std::vector<std::uint8_t> header;
            if (!read_prefix(path, header, error))
                return false;
            if (!is_webp(header)) {
                error = "Invalid WebP header";
                return false;
            }
            int width = 0;
            int height = 0;
            if (!WebPGetInfo(header.data(), header.size(), &width, &height)) {
                error = "Invalid WebP header";
                return false;
            }
            WebPBitstreamFeatures features{};
            if (WebPGetFeatures(header.data(), header.size(), &features) != VP8_STATUS_OK) {
                error = "Invalid WebP features";
                return false;
            }
            result = {width, height, features.has_alpha ? 4 : 3, SampleType::UInt8};
            return true;
        }

    } // namespace

    bool radiance_scanlines_complete(const std::filesystem::path& path) {
        auto* file = open_binary_file(path);
        if (!file)
            return false;
        const bool complete = hdr_payload_is_complete(file);
        std::fclose(file);
        return complete;
    }

    bool decode_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                          Probe& result, std::string& error) {
        const auto extension = lower_extension(path);
        if (extension == ".jpg" || extension == ".jpeg")
            return decode_jpeg_file_to_buffer(path, target, result, error);
        if (extension == ".png")
            return decode_png_file_to_buffer(path, target, result, error);
        if (extension == ".webp")
            return decode_webp_to_buffer(path, target, result, error);
        if (extension == ".tif" || extension == ".tiff")
            return decode_tiff_to_buffer(path, target, result, error);
        if (extension == ".hdr")
            return decode_stb_to_buffer(path, true, target, result, error);
        if (extension == ".bmp" || extension == ".tga")
            return decode_stb_to_buffer(path, false, target, result, error);
        error = "Unsupported image extension: " + path_to_utf8(path);
        return false;
    }

    bool decode_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                 DecodeTarget& target, Probe& result, std::string& error) {
        if (!data || size == 0) {
            error = "Empty image buffer";
            return false;
        }
        if (size >= 2 && data[0] == 0xff && data[1] == 0xd8)
            return decode_jpeg_memory_to_buffer(data, size, target, result, error);
        if (size >= kPngSignature.size() && std::equal(kPngSignature.begin(), kPngSignature.end(), data))
            return decode_png_memory_to_buffer(data, size, target, result, error);
        error = "Unsupported image buffer format";
        return false;
    }

    bool probe_bounded_header(const std::filesystem::path& path, std::string& error) {
        constexpr std::size_t kReadLimit = 4096;
        std::vector<std::uint8_t> header;
        if (!read_prefix(path, header, error, kReadLimit))
            return false;

        if (is_png(header)) {
            if (header.size() >= 26 && std::memcmp(header.data() + 12, "IHDR", 4) == 0 &&
                std::any_of(header.begin() + 16, header.begin() + 20, [](auto byte) { return byte != 0; }) &&
                std::any_of(header.begin() + 20, header.begin() + 24, [](auto byte) { return byte != 0; }))
                return true;
            error = "Invalid PNG header";
            return false;
        }
        if (is_webp(header)) {
            int width = 0;
            int height = 0;
            if (WebPGetInfo(header.data(), header.size(), &width, &height))
                return true;
            error = "Invalid WebP header";
            return false;
        }
        if (is_tiff(header) || is_exr(header)) {
            if (header.size() >= 16)
                return true;
            error = "Incomplete image header";
            return false;
        }
        if (is_jpeg(header) || is_bmp(header) || is_hdr(header) || lower_extension(path) == ".tga") {
            int width = 0;
            int height = 0;
            int channels = 0;
            if (stbi_info_from_memory(header.data(), static_cast<int>(header.size()), &width, &height, &channels))
                return true;
            // Large metadata can put the dimensions beyond the prefix. Keep this advisory
            // check inconclusive so a valid image remains accepted for the later loader.
            if (header.size() == kReadLimit)
                return true;
        }
        error = "Unrecognized or incomplete image header";
        return false;
    }

    bool probe(const std::filesystem::path& path, Probe& result, std::string& error) {
        const auto extension = lower_extension(path);
        if (extension == ".exr")
            return probe_exr(path, result, error);
        if (extension == ".jpg" || extension == ".jpeg")
            return probe_jpeg_file(path, result, error);
        if (extension == ".png")
            return probe_png_file(path, result, error);
        if (extension == ".webp")
            return probe_webp_file(path, result, error);
        if (extension == ".bmp" || extension == ".tga")
            return probe_stb_file(path, false, result, error);
        if (extension == ".hdr")
            return probe_stb_file(path, true, result, error);
        if (extension == ".tif" || extension == ".tiff") {
            TIFF* tiff = open_tiff(path, "r", error);
            if (!tiff)
                return false;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            std::uint16_t channels = 1;
            std::uint16_t bits = 8;
            std::uint16_t sample_format = SAMPLEFORMAT_UINT;
            TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &width);
            TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &height);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLESPERPIXEL, &channels);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_BITSPERSAMPLE, &bits);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLEFORMAT, &sample_format);
            TIFFClose(tiff);
            result = {static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels),
                      sample_format == SAMPLEFORMAT_IEEEFP ? SampleType::Float32 : bits == 16 ? SampleType::UInt16
                                                                                              : SampleType::UInt8};
            return true;
        }

        std::vector<std::uint8_t> prefix;
        if (!read_prefix(path, prefix, error))
            return false;
        if (is_exr(prefix))
            return probe_exr(path, result, error);
        if (is_tiff(prefix) || extension == ".tif" || extension == ".tiff") {
            TIFF* tiff = open_tiff(path, "r", error);
            if (!tiff)
                return false;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            std::uint16_t channels = 1;
            std::uint16_t bits = 8;
            std::uint16_t sample_format = SAMPLEFORMAT_UINT;
            TIFFGetField(tiff, TIFFTAG_IMAGEWIDTH, &width);
            TIFFGetField(tiff, TIFFTAG_IMAGELENGTH, &height);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLESPERPIXEL, &channels);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_BITSPERSAMPLE, &bits);
            TIFFGetFieldDefaulted(tiff, TIFFTAG_SAMPLEFORMAT, &sample_format);
            TIFFClose(tiff);
            result = {static_cast<int>(width), static_cast<int>(height), static_cast<int>(channels),
                      sample_format == SAMPLEFORMAT_IEEEFP ? SampleType::Float32 : bits == 16 ? SampleType::UInt16
                                                                                              : SampleType::UInt8};
            return true;
        }
        std::vector<std::uint8_t> data;
        if (!read_file(path, data, error))
            return false;
        if (is_png(data)) {
            if (data.size() < 26 || std::memcmp(data.data() + 12, "IHDR", 4) != 0) {
                error = "Invalid PNG header";
                return false;
            }
            const auto read_be32 = [&data](std::size_t offset) {
                return (static_cast<std::uint32_t>(data[offset]) << 24) |
                       (static_cast<std::uint32_t>(data[offset + 1]) << 16) |
                       (static_cast<std::uint32_t>(data[offset + 2]) << 8) |
                       static_cast<std::uint32_t>(data[offset + 3]);
            };
            result.width = static_cast<int>(read_be32(16));
            result.height = static_cast<int>(read_be32(20));
            const int bit_depth = data[24];
            const int color_type = data[25];
            result.channels = color_type == 0 ? 1 : color_type == 2 ? 3
                                                : color_type == 3   ? 3
                                                : color_type == 4   ? 2
                                                                    : 4;
            result.sample_type = bit_depth == 16 ? SampleType::UInt16 : SampleType::UInt8;
            return true;
        }
        if (is_jpeg(data)) {
            return probe_jpeg_bytes(data.data(), data.size(), result, error);
        }
        if (is_webp(data)) {
            int width = 0;
            int height = 0;
            if (!WebPGetInfo(data.data(), data.size(), &width, &height)) {
                error = "Invalid WebP header";
                return false;
            }
            WebPBitstreamFeatures features{};
            if (WebPGetFeatures(data.data(), data.size(), &features) != VP8_STATUS_OK) {
                error = "Invalid WebP features";
                return false;
            }
            result = Probe{width, height, features.has_alpha ? 4 : 3, SampleType::UInt8};
            return true;
        }
        if (is_bmp(data)) {
            int width = 0;
            int height = 0;
            int channels = 0;
            if (!stbi_info_from_memory(data.data(), static_cast<int>(data.size()), &width, &height, &channels)) {
                error = "Invalid BMP header";
                return false;
            }
            result = {width, height, channels, SampleType::UInt8};
            return true;
        }
        if (extension == ".tga") {
            int width = 0;
            int height = 0;
            int channels = 0;
            if (!stbi_info_from_memory(data.data(), static_cast<int>(data.size()), &width, &height, &channels)) {
                error = "Invalid TGA header";
                return false;
            }
            result = {width, height, channels, SampleType::UInt8};
            return true;
        }
        if (is_hdr(data) || extension == ".hdr") {
            int width = 0;
            int height = 0;
            int channels = 0;
            if (!stbi_info_from_memory(data.data(), static_cast<int>(data.size()), &width, &height, &channels)) {
                error = "Invalid HDR header";
                return false;
            }
            result = {width, height, channels, SampleType::Float32};
            return true;
        }
        error = "Unsupported image format: " + path_to_utf8(path);
        return false;
    }

    bool decode(const std::filesystem::path& path, Image& result, std::string& error) {
        const auto extension = lower_extension(path);
        if (extension == ".tif" || extension == ".tiff")
            return decode_tiff(path, result, error);
        if (extension == ".exr")
            return decode_exr(path, result, error);
        std::vector<std::uint8_t> data;
        if (!read_file(path, data, error))
            return false;
        if (is_tiff(data))
            return decode_tiff(path, result, error);
        if (is_exr(data))
            return decode_exr(path, result, error);
        if (is_jpeg(data))
            return decode_jpeg_bytes(data.data(), data.size(), result, error);
        if (is_png(data))
            return decode_png(data, result, error);
        if (is_webp(data))
            return decode_webp(data, result, error);
        if (is_hdr(data) || extension == ".hdr")
            return decode_stb(data, true, result, error);
        if (is_bmp(data))
            return decode_stb(data, false, result, error);
        if (extension == ".tga")
            return decode_stb(data, false, result, error);
        error = "Unsupported image format: " + path_to_utf8(path);
        return false;
    }

    bool decode_memory(const std::uint8_t* data, const size_t size, Image& result, std::string& error) {
        if (!data || size == 0) {
            error = "Empty image buffer";
            return false;
        }
        if (size >= 2 && data[0] == 0xff && data[1] == 0xd8)
            return decode_jpeg_bytes(data, size, result, error);
        if (size >= kPngSignature.size() && std::equal(kPngSignature.begin(), kPngSignature.end(), data)) {
            std::vector<std::uint8_t> image_data(data, data + size);
            return decode_png(image_data, result, error);
        }
        std::vector<std::uint8_t> image_data(data, data + size);
        return decode_stb(image_data, false, result, error);
    }

    bool decode_jpeg_memory(const std::uint8_t* data, const size_t size, Image& result, std::string& error) {
        if (!data || size == 0) {
            error = "Empty JPEG buffer";
            return false;
        }
        return decode_jpeg_bytes(data, size, result, error);
    }

    namespace {
        struct JpegEncodeState {
            jpeg_compress_struct codec{};
            JpegError error{};
            std::FILE* file = nullptr;
            bool created = false;
            ~JpegEncodeState() {
                if (created)
                    jpeg_destroy_compress(&codec);
                if (file)
                    std::fclose(file);
            }
        };

        // The jump stays inside a scalar-only frame; ownership lives in the caller.
        bool encode_jpeg(JpegEncodeState* state, const std::uint8_t* data,
                         int width, int height, int channels, int quality,
                         const char* comment, std::size_t comment_size, bool full_chroma,
                         std::span<const std::uint8_t> exif_app1) {
            state->codec.err = jpeg_std_error(&state->error.base);
            state->error.base.error_exit = jpeg_error_exit;
            if (setjmp(state->error.jump)) {
                return false;
            }
            state->created = true;
            jpeg_create_compress(&state->codec);
            jpeg_stdio_dest(&state->codec, state->file);
            state->codec.image_width = width;
            state->codec.image_height = height;
            state->codec.input_components = channels;
            state->codec.in_color_space = channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
            jpeg_set_defaults(&state->codec);
            if (full_chroma && channels == 3) {
                state->codec.comp_info[0].h_samp_factor = 1;
                state->codec.comp_info[0].v_samp_factor = 1;
            }
            jpeg_set_quality(&state->codec, std::clamp(quality, 1, 100), TRUE);
            jpeg_start_compress(&state->codec, TRUE);
            // libjpeg supplies the marker and big-endian length from the payload size.
            if (exif_app1.size() >= 12 && exif_app1[0] == 0xFF && exif_app1[1] == 0xE1 &&
                ((std::uint16_t(exif_app1[2]) << 8) | exif_app1[3]) + 2u == exif_app1.size()) {
                jpeg_write_marker(&state->codec, JPEG_APP0 + 1,
                                  reinterpret_cast<const JOCTET*>(exif_app1.data() + 4),
                                  static_cast<unsigned int>(exif_app1.size() - 4));
            }
            if (comment_size != 0) {
                jpeg_write_marker(&state->codec, JPEG_COM, reinterpret_cast<const JOCTET*>(comment),
                                  static_cast<unsigned int>(std::min<std::size_t>(comment_size, 65533)));
            }
            std::array<JSAMPROW, 16> rows{};
            const std::size_t row_stride = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
            while (state->codec.next_scanline < state->codec.image_height) {
                const JDIMENSION remaining = state->codec.image_height - state->codec.next_scanline;
                const JDIMENSION batch = std::min<JDIMENSION>(remaining, static_cast<JDIMENSION>(rows.size()));
                for (JDIMENSION i = 0; i < batch; ++i) {
                    rows[i] = const_cast<JSAMPROW>(
                        data + static_cast<std::size_t>(state->codec.next_scanline + i) * row_stride);
                }
                jpeg_write_scanlines(&state->codec, rows.data(), batch);
            }
            jpeg_finish_compress(&state->codec);
            return true;
        }
    } // namespace

    bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                    const int width, const int height, const int channels, const int quality,
                    const std::optional<std::string>& comment, std::string& error) {
        return write_jpeg(path, data, width, height, channels, quality, comment, error, false);
    }

    bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                    const int width, const int height, const int channels, const int quality,
                    const std::optional<std::string>& comment, std::string& error, const bool full_chroma) {
        return write_jpeg(path, data, width, height, channels, quality, comment, error, full_chroma, {});
    }

    bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                    const int width, const int height, const int channels, const int quality,
                    const std::optional<std::string>& comment, std::string& error, const bool full_chroma,
                    std::span<const std::uint8_t> exif_app1) {
        if (!data || width <= 0 || height <= 0 || width > JPEG_MAX_DIMENSION || height > JPEG_MAX_DIMENSION ||
            (channels != 1 && channels != 3)) {
            error = "Unsupported JPEG layout";
            return false;
        }
        auto state = std::make_unique<JpegEncodeState>();
        state->file = open_output_file(path);
        if (!state->file) {
            error = "Could not open JPEG output " + path_to_utf8(path);
            return false;
        }
        std::setvbuf(state->file, nullptr, _IOFBF, 256 * 1024);
        if (!encode_jpeg(state.get(), data, width, height, channels, quality,
                         comment ? comment->data() : nullptr, comment ? comment->size() : 0, full_chroma, exif_app1)) {
            set_error(error, "JPEG encode failed", state->error.message);
            return false;
        }
        const bool success = std::fclose(state->file) == 0;
        state->file = nullptr;
        if (!success)
            error = "Could not write JPEG output " + path_to_utf8(path);
        return success;
    }

    namespace {
        struct JpegMemEncodeState {
            jpeg_compress_struct codec{};
            JpegError error;
            bool created = false;
            unsigned char* mem_buf = nullptr;
            unsigned long mem_size = 0;

            ~JpegMemEncodeState() {
                if (created)
                    jpeg_destroy_compress(&codec);
                if (mem_buf)
                    std::free(mem_buf);
            }
        };

        bool encode_jpeg_mem(JpegMemEncodeState* state, const std::uint8_t* data,
                             const int width, const int height, const int channels, const int quality) {
            state->codec.err = jpeg_std_error(&state->error.base);
            state->error.base.error_exit = jpeg_error_exit;
            if (setjmp(state->error.jump))
                return false;
            state->created = true;
            jpeg_create_compress(&state->codec);
            jpeg_mem_dest(&state->codec, &state->mem_buf, &state->mem_size);
            state->codec.image_width = width;
            state->codec.image_height = height;
            state->codec.input_components = channels;
            state->codec.in_color_space = channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
            jpeg_set_defaults(&state->codec);
            jpeg_set_quality(&state->codec, std::clamp(quality, 1, 100), TRUE);
            jpeg_start_compress(&state->codec, TRUE);
            while (state->codec.next_scanline < state->codec.image_height) {
                JSAMPROW row = const_cast<JSAMPROW>(
                    data + static_cast<std::size_t>(state->codec.next_scanline) *
                               static_cast<std::size_t>(width) * static_cast<std::size_t>(channels));
                jpeg_write_scanlines(&state->codec, &row, 1);
            }
            jpeg_finish_compress(&state->codec);
            return true;
        }
    } // namespace

    bool encode_jpeg_memory(const std::uint8_t* data, const int width, const int height,
                            const int channels, const int quality,
                            std::vector<std::uint8_t>& out, std::string& error) {
        out.clear();
        if (!data || width <= 0 || height <= 0 || width > JPEG_MAX_DIMENSION || height > JPEG_MAX_DIMENSION ||
            (channels != 1 && channels != 3)) {
            error = "Unsupported JPEG layout";
            return false;
        }
        auto state = std::make_unique<JpegMemEncodeState>();
        if (!encode_jpeg_mem(state.get(), data, width, height, channels, quality)) {
            set_error(error, "JPEG memory encode failed", state->error.message);
            return false;
        }
        if (!state->mem_buf || state->mem_size == 0) {
            error = "JPEG memory encode produced empty buffer";
            return false;
        }
        out.assign(state->mem_buf, state->mem_buf + state->mem_size);
        return true;
    }

    namespace {
        // Large 8-bit images: filter and deflate horizontal stripes on all cores. Each stripe ends
        // on a byte-aligned sync flush, so the stripes concatenate into one zlib stream (as pigz does).
        constexpr std::size_t kParallelPngMinBytes = std::size_t{2} << 20;

        void append_u32(std::vector<std::uint8_t>& out, const std::uint32_t value) {
            out.push_back(static_cast<std::uint8_t>(value >> 24));
            out.push_back(static_cast<std::uint8_t>(value >> 16));
            out.push_back(static_cast<std::uint8_t>(value >> 8));
            out.push_back(static_cast<std::uint8_t>(value));
        }

        bool write_png_chunk(std::FILE* file, const char* type, const std::uint8_t* data, const std::size_t size) {
            std::vector<std::uint8_t> header;
            append_u32(header, static_cast<std::uint32_t>(size));
            header.insert(header.end(), type, type + 4);
            uLong crc = crc32(0L, reinterpret_cast<const Bytef*>(type), 4);
            if (size > 0)
                crc = crc32_z(crc, data, size);
            std::vector<std::uint8_t> trailer;
            append_u32(trailer, static_cast<std::uint32_t>(crc));
            return std::fwrite(header.data(), 1, header.size(), file) == header.size() &&
                   (size == 0 || std::fwrite(data, 1, size, file) == size) &&
                   std::fwrite(trailer.data(), 1, trailer.size(), file) == trailer.size();
        }

        std::uint8_t paeth_predictor(const int a, const int b, const int c) {
            const int p = a + b - c;
            const int pa = std::abs(p - a);
            const int pb = std::abs(p - b);
            const int pc = std::abs(p - c);
            if (pa <= pb && pa <= pc)
                return static_cast<std::uint8_t>(a);
            return static_cast<std::uint8_t>(pb <= pc ? b : c);
        }

        // libpng's default choice: the filter whose residuals have the smallest absolute sum.
        void filter_png_row(const std::uint8_t* row, const std::uint8_t* prev, const std::size_t row_bytes,
                            const std::size_t bpp, std::uint8_t* out,
                            std::array<std::vector<std::uint8_t>, 5>& candidates) {
            std::array<std::uint64_t, 5> sums{};
            for (std::size_t i = 0; i < row_bytes; ++i) {
                const int x = row[i];
                const int a = i >= bpp ? row[i - bpp] : 0;
                const int b = prev ? prev[i] : 0;
                const int c = prev && i >= bpp ? prev[i - bpp] : 0;
                const std::array<std::uint8_t, 5> residual = {
                    static_cast<std::uint8_t>(x),
                    static_cast<std::uint8_t>(x - a),
                    static_cast<std::uint8_t>(x - b),
                    static_cast<std::uint8_t>(x - ((a + b) >> 1)),
                    static_cast<std::uint8_t>(x - paeth_predictor(a, b, c)),
                };
                for (std::size_t f = 0; f < residual.size(); ++f) {
                    candidates[f][i] = residual[f];
                    sums[f] += static_cast<std::uint64_t>(std::abs(static_cast<int>(static_cast<std::int8_t>(residual[f]))));
                }
            }
            const auto best = static_cast<std::size_t>(std::min_element(sums.begin(), sums.end()) - sums.begin());
            out[0] = static_cast<std::uint8_t>(best);
            std::memcpy(out + 1, candidates[best].data(), row_bytes);
        }

        void filter_png_row_sub(const std::uint8_t* row, const std::size_t row_bytes,
                                const std::size_t bpp, std::uint8_t* out) {
            out[0] = 1;
            std::size_t i = 0;
            for (; i < bpp && i < row_bytes; ++i)
                out[1 + i] = row[i];
            for (; i < row_bytes; ++i)
                out[1 + i] = static_cast<std::uint8_t>(row[i] - row[i - bpp]);
        }

        void swap_u16_row_to_be(const std::uint8_t* src, std::uint8_t* dst, const std::size_t row_bytes) {
            for (std::size_t i = 0; i < row_bytes; i += 2) {
                dst[i] = src[i + 1];
                dst[i + 1] = src[i];
            }
        }

        struct PngStripe {
            std::vector<std::uint8_t> deflated;
            uLong adler = 1;
            std::size_t filtered_bytes = 0;
            bool ok = false;
        };

        void encode_png_stripe(const std::uint8_t* pixels, const int width, const int channels,
                               const int bit_depth, const int y_begin, const int y_end,
                               const bool last, const int level, PngStripe& stripe) {
            const auto bytes_per_sample = static_cast<std::size_t>(bit_depth / 8);
            const auto bpp = static_cast<std::size_t>(channels) * bytes_per_sample;
            const auto row_bytes = static_cast<std::size_t>(width) * bpp;
            const auto rows = static_cast<std::size_t>(y_end - y_begin);
            const bool swap_16 = (bit_depth == 16) && (std::endian::native == std::endian::little);
            const bool fast_filter = (level <= 2);

            std::vector<std::uint8_t> filtered(rows * (row_bytes + 1));
            std::array<std::vector<std::uint8_t>, 5> candidates;
            if (!fast_filter) {
                for (auto& candidate : candidates)
                    candidate.resize(row_bytes);
            }
            std::vector<std::uint8_t> cur_be;
            std::vector<std::uint8_t> prev_be;
            if (swap_16) {
                cur_be.resize(row_bytes);
                if (!fast_filter) {
                    prev_be.resize(row_bytes);
                    if (y_begin > 0) {
                        swap_u16_row_to_be(pixels + static_cast<std::size_t>(y_begin - 1) * row_bytes,
                                           prev_be.data(), row_bytes);
                    }
                }
            }

            for (int y = y_begin; y < y_end; ++y) {
                const auto* raw_row = pixels + static_cast<std::size_t>(y) * row_bytes;
                const auto* row = raw_row;
                if (swap_16) {
                    swap_u16_row_to_be(raw_row, cur_be.data(), row_bytes);
                    row = cur_be.data();
                }
                auto* dst = filtered.data() + static_cast<std::size_t>(y - y_begin) * (row_bytes + 1);
                if (level == 0) {
                    dst[0] = 0;
                    std::memcpy(dst + 1, row, row_bytes);
                } else if (fast_filter) {
                    filter_png_row_sub(row, row_bytes, bpp, dst);
                } else {
                    const std::uint8_t* prev = nullptr;
                    if (y > 0) {
                        prev = swap_16 ? prev_be.data() : (raw_row - row_bytes);
                    }
                    filter_png_row(row, prev, row_bytes, bpp, dst, candidates);
                    if (swap_16) {
                        cur_be.swap(prev_be);
                    }
                }
            }

            z_stream stream{};
            if (deflateInit2(&stream, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK)
                return;
            stripe.deflated.resize(deflateBound(&stream, static_cast<uLong>(filtered.size())) + 64);
            stream.next_in = filtered.data();
            stream.avail_in = static_cast<uInt>(filtered.size());
            stream.next_out = stripe.deflated.data();
            stream.avail_out = static_cast<uInt>(stripe.deflated.size());
            const int status = deflate(&stream, last ? Z_FINISH : Z_SYNC_FLUSH);
            const bool done = last ? status == Z_STREAM_END : (status == Z_OK && stream.avail_in == 0);
            stripe.deflated.resize(stream.total_out);
            deflateEnd(&stream);
            stripe.adler = adler32_z(1L, filtered.data(), filtered.size());
            stripe.filtered_bytes = filtered.size();
            stripe.ok = done;
        }

        bool write_png_parallel(const std::filesystem::path& path, const std::uint8_t* pixels, const int width,
                                const int height, const int channels, const int bit_depth,
                                const int compression_level, const std::optional<std::string>& comment,
                                std::string& error) {
            const auto row_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels) *
                                   static_cast<std::size_t>(bit_depth / 8);
            const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
            // Batch exporters already parallelize across images. Share the stripe budget.
            static std::atomic<unsigned> active_parallel_png_writers{0};
            struct WriterGuard {
                const unsigned active_writers = active_parallel_png_writers.fetch_add(1, std::memory_order_relaxed) + 1;
                ~WriterGuard() { active_parallel_png_writers.fetch_sub(1, std::memory_order_relaxed); }
            } guard;
            const unsigned available_threads = std::max(1u, threads / std::max(1u, guard.active_writers));
            // About 4-8 MiB of pixels per stripe keeps every core busy without hurting the ratio.
            const std::size_t total_bytes = row_bytes * static_cast<std::size_t>(height);
            const std::size_t target_stripe_bytes =
                std::clamp<std::size_t>(total_bytes / std::max<std::size_t>(threads, 1),
                                        std::size_t{512} << 10, std::size_t{8} << 20);
            const int stripe_rows = std::max(16, static_cast<int>(target_stripe_bytes / std::max<std::size_t>(row_bytes, 1)));
            // Each stripe uses one zlib buffer and one IDAT chunk (31-bit length).
            const auto filtered_bytes = total_bytes + static_cast<std::size_t>(height);
            const bool single_stripe = available_threads == 1 && filtered_bytes <= PNG_UINT_31_MAX &&
                                       compressBound(static_cast<uLong>(filtered_bytes)) <= PNG_UINT_31_MAX;
            const int stripe_count = single_stripe ? 1 : 1 + (height - 1) / stripe_rows;
            const unsigned pool_size = std::min<unsigned>(available_threads, static_cast<unsigned>(stripe_count));
            const int level = std::clamp(compression_level, 0, 9);

            std::vector<PngStripe> stripes(static_cast<std::size_t>(stripe_count));
            if (stripe_count == 1) {
                encode_png_stripe(pixels, width, channels, bit_depth, 0, height, true, level, stripes.front());
            } else {
                std::atomic<int> next{0};
                const auto worker = [&] {
                    for (int s = next.fetch_add(1); s < stripe_count; s = next.fetch_add(1)) {
                        const int y_begin = s * stripe_rows;
                        const int y_end = std::min(height, y_begin + stripe_rows);
                        encode_png_stripe(pixels, width, channels, bit_depth, y_begin, y_end,
                                          s == stripe_count - 1, level,
                                          stripes[static_cast<std::size_t>(s)]);
                    }
                };
                std::vector<std::thread> pool;
                pool.reserve(pool_size - 1);
                for (unsigned t = 1; t < pool_size; ++t)
                    pool.emplace_back(worker);
                worker();
                for (auto& thread : pool)
                    thread.join();
            }
            if (std::any_of(stripes.begin(), stripes.end(), [](const PngStripe& stripe) { return !stripe.ok; })) {
                error = "PNG deflate failed";
                return false;
            }

            uLong adler = stripes.front().adler;
            for (std::size_t s = 1; s < stripes.size(); ++s)
                adler = adler32_combine(adler, stripes[s].adler, static_cast<z_off_t>(stripes[s].filtered_bytes));

            std::FILE* file = open_output_file(path);
            if (!file) {
                error = "Could not open PNG output " + path_to_utf8(path);
                return false;
            }
            static constexpr std::array<std::uint8_t, 8> signature = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
            std::vector<std::uint8_t> ihdr;
            append_u32(ihdr, static_cast<std::uint32_t>(width));
            append_u32(ihdr, static_cast<std::uint32_t>(height));
            const std::uint8_t color_type = channels == 1 ? 0 : channels == 2 ? 4
                                                            : channels == 3   ? 2
                                                                              : 6;
            ihdr.insert(ihdr.end(), {static_cast<std::uint8_t>(bit_depth), color_type, 0, 0, 0});
            bool ok = std::fwrite(signature.data(), 1, signature.size(), file) == signature.size() &&
                      write_png_chunk(file, "IHDR", ihdr.data(), ihdr.size());
            if (ok && comment && !comment->empty()) {
                std::vector<std::uint8_t> text = {'C', 'o', 'm', 'm', 'e', 'n', 't', 0};
                text.insert(text.end(), comment->begin(), comment->end());
                ok = write_png_chunk(file, "tEXt", text.data(), text.size());
            }
            const std::uint8_t level_bits = level < 2 ? 0 : level < 6 ? 1
                                                        : level == 6  ? 2
                                                                      : 3;
            std::uint8_t zlib_header[2] = {0x78, static_cast<std::uint8_t>(level_bits << 6)};
            zlib_header[1] = static_cast<std::uint8_t>(zlib_header[1] + (31 - (zlib_header[0] * 256 + zlib_header[1]) % 31));
            ok = ok && write_png_chunk(file, "IDAT", zlib_header, sizeof(zlib_header));
            for (const auto& stripe : stripes) {
                if (!ok)
                    break;
                ok = write_png_chunk(file, "IDAT", stripe.deflated.data(), stripe.deflated.size());
            }
            std::vector<std::uint8_t> checksum;
            append_u32(checksum, static_cast<std::uint32_t>(adler));
            ok = ok && write_png_chunk(file, "IDAT", checksum.data(), checksum.size()) &&
                 write_png_chunk(file, "IEND", nullptr, 0);
            const bool closed = std::fclose(file) == 0;
            if (!ok || !closed) {
                remove_partial_regular_file(path);
                error = "Could not write PNG output " + path_to_utf8(path);
            }
            return ok && closed;
        }
    } // namespace

    std::vector<std::byte> encode_png(std::span<const std::uint8_t> pixels,
                                      const int width, const int height, const int channels) {
        if (width <= 0 || height <= 0 || channels < 1 || channels > 4 ||
            std::uint64_t(width) * height * channels != pixels.size())
            return {};
        png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        png_infop info = png ? png_create_info_struct(png) : nullptr;
        if (!png || !info) {
            png_destroy_write_struct(&png, &info);
            return {};
        }
        const int color_type = channels == 1 ? PNG_COLOR_TYPE_GRAY : channels == 2 ? PNG_COLOR_TYPE_GRAY_ALPHA
                                                                 : channels == 3   ? PNG_COLOR_TYPE_RGB
                                                                                   : PNG_COLOR_TYPE_RGBA;
        const auto row_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
        std::vector<png_bytep> rows(static_cast<std::size_t>(height));
        for (int y = 0; y < height; ++y)
            rows[static_cast<std::size_t>(y)] = const_cast<png_bytep>(pixels.data() + static_cast<std::size_t>(y) * row_bytes);

        std::vector<std::byte> encoded;
        encoded.reserve(std::min<std::size_t>(pixels.size() / 4 + 1024, std::size_t{4} << 20));
        PngMemoryWriter writer{&encoded, false};
        const bool ok = write_png_to_memory_stream(png, info, &writer, width, height, color_type, rows.data());
        png_destroy_write_struct(&png, &info);
        if (!ok || writer.failed)
            return {};
        return encoded;
    }

    bool write_png(const std::filesystem::path& path, const void* data,
                   const int width, const int height, const int channels, const int bit_depth,
                   const int compression_level, const std::optional<std::string>& comment,
                   std::string& error) {
        if (!data || width <= 0 || height <= 0 || channels < 1 || channels > 4 || (bit_depth != 8 && bit_depth != 16)) {
            error = "Unsupported PNG layout";
            return false;
        }
        const std::size_t raw_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                                      static_cast<std::size_t>(channels) * static_cast<std::size_t>(bit_depth / 8);
        // Mask exports already run across images. Stream rows through libpng
        // without allocating full-image stripe buffers or spawning nested pools.
        const bool fast_gray = channels == 1 && bit_depth == 8 && compression_level <= 1;
        if (!fast_gray && raw_bytes >= kParallelPngMinBytes) {
            return write_png_parallel(path, static_cast<const std::uint8_t*>(data), width, height, channels,
                                      bit_depth, compression_level, comment, error);
        }
        png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        png_infop info = png ? png_create_info_struct(png) : nullptr;
        if (!png || !info) {
            png_destroy_write_struct(&png, &info);
            error = "Could not allocate PNG encoder";
            return false;
        }
        std::FILE* file = open_output_file(path);
        if (!file) {
            png_destroy_write_struct(&png, &info);
            error = "Could not open PNG output " + path_to_utf8(path);
            return false;
        }
        if (setjmp(png_jmpbuf(png))) {
            std::fclose(file);
            png_destroy_write_struct(&png, &info);
            remove_partial_regular_file(path);
            error = "PNG encode failed";
            return false;
        }
        png_init_io(png, file);
        const int color_type = channels == 1 ? PNG_COLOR_TYPE_GRAY : channels == 2 ? PNG_COLOR_TYPE_GRAY_ALPHA
                                                                 : channels == 3   ? PNG_COLOR_TYPE_RGB
                                                                                   : PNG_COLOR_TYPE_RGBA;
        png_set_IHDR(png, info, width, height, bit_depth, color_type, PNG_INTERLACE_NONE,
                     PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
        png_set_compression_level(png, std::clamp(compression_level, 0, 9));
        png_set_compression_strategy(png, fast_gray ? Z_RLE : Z_DEFAULT_STRATEGY);
        if (fast_gray)
            png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_NONE);
        png_text text{};
        if (comment && !comment->empty()) {
            text.compression = PNG_TEXT_COMPRESSION_NONE;
            text.key = const_cast<png_charp>("Comment");
            text.text = const_cast<png_charp>(comment->c_str());
            png_set_text(png, info, &text, 1);
        }
        png_write_info(png, info);
        if constexpr (std::endian::native == std::endian::little) {
            if (bit_depth == 16)
                png_set_swap(png);
        }
        const auto row_bytes = static_cast<std::size_t>(width) * channels * (bit_depth / 8);
        std::vector<png_bytep> rows(height);
        auto* bytes = static_cast<png_bytep>(const_cast<void*>(data));
        for (int y = 0; y < height; ++y)
            rows[y] = bytes + static_cast<std::size_t>(y) * row_bytes;
        const bool encoded = write_png_pixels(png, info, rows.data());
        png_destroy_write_struct(&png, &info);
        const bool closed = std::fclose(file) == 0;
        if (!encoded || !closed) {
            remove_partial_regular_file(path);
        }
        if (!encoded)
            error = "PNG encode failed";
        else if (!closed)
            error = "Could not write PNG output " + path_to_utf8(path);
        return encoded && closed;
    }

    bool write_tiff(const std::filesystem::path& path, const std::uint8_t* data,
                    const int width, const int height, const int channels, std::string& error) {
        if (!data || width <= 0 || height <= 0 || channels < 1 || channels > 4) {
            error = "Unsupported TIFF layout";
            return false;
        }
        TIFF* tiff = open_tiff(path, "w", error);
        if (!tiff)
            return false;
        TIFFSetField(tiff, TIFFTAG_IMAGEWIDTH, width);
        TIFFSetField(tiff, TIFFTAG_IMAGELENGTH, height);
        TIFFSetField(tiff, TIFFTAG_SAMPLESPERPIXEL, channels);
        TIFFSetField(tiff, TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tiff, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
        TIFFSetField(tiff, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tiff, TIFFTAG_PHOTOMETRIC, channels == 1 ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB);
        TIFFSetField(tiff, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
        std::uint16_t extra_sample = EXTRASAMPLE_UNASSALPHA;
        if (channels == 4)
            TIFFSetField(tiff, TIFFTAG_EXTRASAMPLES, 1, &extra_sample);
        const auto row_bytes = static_cast<std::size_t>(width) * channels;
        bool success = true;
        for (int y = 0; y < height; ++y) {
            if (TIFFWriteScanline(tiff, const_cast<std::uint8_t*>(data) + static_cast<std::size_t>(y) * row_bytes, y, 0) < 0) {
                success = false;
                break;
            }
        }
        TIFFClose(tiff);
        if (!success)
            error = "TIFF scanline write failed";
        return success;
    }

} // namespace lfs::core::image_codecs
