/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_io.hpp"
#include "core/camera_raw.hpp"
#include "core/color_transfer.h"
#include "core/native_fs.hpp"

#include "image_codecs.hpp"
#include "image_raw.hpp"

#if LFS_HAS_CUDA
#include "core/cuda/image_quantize.hpp"
#endif
#include "core/gpu_backend_fwd.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <nlohmann/json.hpp>
#include <optional>
#include <queue>
#include <set>
#include <stdexcept>
#include <string>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <thread>
#include <type_traits>
#include <vector>

namespace image_codecs = lfs::core::image_codecs;

namespace {

    struct TiffDisplayEncoding {
        std::string transfer;
        bool bt2020 = false;
    };

    std::optional<TiffDisplayEncoding> tiff_display_encoding(const std::filesystem::path& path) {
        auto extension = lfs::core::path_to_utf8(path.extension());
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return std::tolower(c); });
        if (extension != ".tif" && extension != ".tiff")
            return {};
        image_codecs::TiffMetadata tags;
        std::string error;
        if (!image_codecs::read_tiff_metadata(path, tags, error))
            return {};
        if (!tags.description)
            return {};
        bool duplicate = false;
        std::set<std::string> keys;
        const auto metadata = nlohmann::json::parse(*tags.description, [&](int depth, auto event, auto& parsed) {
            if (depth == 1 && event == nlohmann::json::parse_event_t::key && !keys.insert(parsed.template get<std::string>()).second)
                duplicate = true;
            return true; }, false);
        if (!metadata.is_object())
            return {};
        const auto text = [&](const char* key) -> std::string {
            const auto field = metadata.find(key);
            return field != metadata.end() && field->is_string() ? field->get<std::string>() : std::string{};
        };
        if (text("lfsEncoding") != image_codecs::tiff_sdr_encoding)
            return {};
        const auto transfer = text("lfsTransfer");
        const auto primaries = text("lfsPrimaries");
        if (duplicate || text("lfsEncoding") != image_codecs::tiff_sdr_encoding || text("lfsUnits") != "relative" ||
            (transfer != "linear" && transfer != "srgb" && transfer != "bt709") ||
            (primaries != "bt709" && primaries != "bt2020"))
            throw std::runtime_error("Unsupported LichtFeld TIFF16 color encoding");
        if (tags.bits != 16 || !tags.unsigned_integer ||
            (tags.channels != 3 && tags.channels != 4) || !tags.chromaticities ||
            !tags.matching_rgb_transfer ||
            (tags.channels == 4 ? text("lfsAlpha") != "independent" || !tags.straight_alpha : text("lfsAlpha") != "none" || tags.straight_alpha))
            throw std::runtime_error("LichtFeld TIFF16 metadata contradicts TIFF sample or alpha tags");
        const std::array<float, 8> expected = primaries == "bt709" ? std::array<float, 8>{.64f, .33f, .30f, .60f, .15f, .06f, .3127f, .3290f}
                                                                   : std::array<float, 8>{.708f, .292f, .170f, .797f, .131f, .046f, .3127f, .3290f};
        for (size_t i = 0; i < expected.size(); ++i)
            if (!std::isfinite((*tags.chromaticities)[i]) || std::abs((*tags.chromaticities)[i] - expected[i]) > 1e-5f)
                throw std::runtime_error("LichtFeld TIFF16 primaries contradict TIFF chromaticities");
        return TiffDisplayEncoding{transfer, primaries == "bt2020"};
    }

    void tiff_to_display_rgb(image_codecs::Image& image, const TiffDisplayEncoding& encoding) {
        if (image.sample_type != image_codecs::SampleType::UInt16 || (image.channels != 3 && image.channels != 4))
            throw std::runtime_error("LichtFeld TIFF16 metadata does not match the image layout");
        if (encoding.transfer == "srgb" && !encoding.bt2020)
            return;
        const size_t count = static_cast<size_t>(image.width) * image.height;
        for (size_t pixel = 0; pixel < count; ++pixel) {
            std::array<float, 3> linear{};
            for (size_t channel = 0; channel < 3; ++channel) {
                uint16_t sample;
                std::memcpy(&sample, image.data.data() + (pixel * image.channels + channel) * 2, 2);
                const float v = sample / 65535.f;
                linear[channel] = encoding.transfer == "linear" ? v : encoding.transfer == "srgb" ? lfs::core::color::srgbToLinear(v)
                                                                                                  : lfs::core::color::bt709ToLinear(v);
            }
            if (encoding.bt2020) {
                // D65 BT.2020 -> D65 BT.709 in linear light. The existing
                // display/training RGB contract is bounded sRGB/BT.709.
                const auto rgb = linear;
                linear = {1.660491f * rgb[0] - .587641f * rgb[1] - .072850f * rgb[2],
                          -.124550f * rgb[0] + 1.132900f * rgb[1] - .008349f * rgb[2],
                          -.018151f * rgb[0] - .100579f * rgb[1] + 1.118730f * rgb[2]};
            }
            for (size_t channel = 0; channel < 3; ++channel) {
                const float encoded = lfs::core::color::linearToSrgb(std::clamp(linear[channel], 0.f, 1.f));
                const auto sample = static_cast<uint16_t>(std::floor(std::clamp(double(encoded), 0., 1.) * 65535. + .5));
                std::memcpy(image.data.data() + (pixel * image.channels + channel) * 2, &sample, 2);
            }
        }
    }

    constexpr int DEFAULT_JPEG_QUALITY = 95;
    constexpr std::size_t kJpegExifReadLimit = 64u * 1024u;
    std::atomic<std::uint64_t> image_info_full_decode_count{0};

    struct JpegExifData {
        std::vector<std::uint8_t> thumbnail;
    };

    bool read_file_range(const std::filesystem::path& path,
                         const std::uint64_t offset,
                         const std::size_t size,
                         std::vector<std::uint8_t>& data) {
        std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!file)
            return false;
        file.seekg(static_cast<std::streamoff>(offset));
        if (!file)
            return false;
        data.resize(size);
        if (size != 0 && !file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size)))
            return false;
        return true;
    }

    bool read_file_prefix(const std::filesystem::path& path,
                          const std::size_t max_size,
                          std::vector<std::uint8_t>& data) {
        std::ifstream file(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!file)
            return false;
        data.resize(max_size);
        file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        data.resize(static_cast<std::size_t>(file.gcount()));
        return !file.bad();
    }

    std::optional<JpegExifData> read_jpeg_exif(const std::filesystem::path& path) {
        std::vector<std::uint8_t> prefix;
        if (!read_file_prefix(path, kJpegExifReadLimit, prefix) || prefix.size() < 2 ||
            prefix[0] != 0xff || prefix[1] != 0xd8) {
            return std::nullopt;
        }

        for (std::size_t marker_offset = 2; marker_offset + 4 <= prefix.size();) {
            if (prefix[marker_offset] != 0xff)
                break;
            while (marker_offset < prefix.size() && prefix[marker_offset] == 0xff)
                ++marker_offset;
            if (marker_offset >= prefix.size())
                break;
            const std::uint8_t marker = prefix[marker_offset++];
            if (marker == 0xda || marker == 0xd9)
                break;
            if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd7))
                continue;
            if (marker_offset + 2 > prefix.size())
                break;
            const std::size_t segment_length = (static_cast<std::size_t>(prefix[marker_offset]) << 8) |
                                               prefix[marker_offset + 1];
            if (segment_length < 2 || marker_offset + segment_length > prefix.size())
                break;

            const std::size_t segment_data = marker_offset + 2;
            const std::size_t segment_size = segment_length - 2;
            if (marker == 0xe1 && segment_size >= 8 &&
                std::memcmp(prefix.data() + segment_data, "Exif\0\0", 6) == 0) {
                const std::size_t tiff_offset = segment_data + 6;
                const std::size_t tiff_size = segment_size - 6;
                const auto* const tiff = prefix.data() + tiff_offset;
                const bool little_endian = tiff[0] == 'I' && tiff[1] == 'I';
                const bool big_endian = tiff[0] == 'M' && tiff[1] == 'M';
                if (!little_endian && !big_endian)
                    return JpegExifData{};

                const auto read_u16 = [&](const std::size_t offset) -> std::optional<std::uint16_t> {
                    if (offset > tiff_size || tiff_size - offset < 2)
                        return std::nullopt;
                    if (little_endian)
                        return static_cast<std::uint16_t>(tiff[offset] | (tiff[offset + 1] << 8));
                    return static_cast<std::uint16_t>((tiff[offset] << 8) | tiff[offset + 1]);
                };
                const auto read_u32 = [&](const std::size_t offset) -> std::optional<std::uint32_t> {
                    if (offset > tiff_size || tiff_size - offset < 4)
                        return std::nullopt;
                    if (little_endian) {
                        return static_cast<std::uint32_t>(tiff[offset]) |
                               (static_cast<std::uint32_t>(tiff[offset + 1]) << 8) |
                               (static_cast<std::uint32_t>(tiff[offset + 2]) << 16) |
                               (static_cast<std::uint32_t>(tiff[offset + 3]) << 24);
                    }
                    return (static_cast<std::uint32_t>(tiff[offset]) << 24) |
                           (static_cast<std::uint32_t>(tiff[offset + 1]) << 16) |
                           (static_cast<std::uint32_t>(tiff[offset + 2]) << 8) |
                           static_cast<std::uint32_t>(tiff[offset + 3]);
                };

                const auto ifd0_offset = read_u32(4);
                if (!ifd0_offset || *ifd0_offset > tiff_size || tiff_size - *ifd0_offset < 2)
                    return JpegExifData{};

                JpegExifData result;
                std::optional<std::uint32_t> ifd1_offset;
                const auto parse_ifd = [&](const std::size_t ifd_offset,
                                           std::optional<std::uint32_t>* const next_ifd) {
                    const auto count = read_u16(ifd_offset);
                    if (!count)
                        return false;
                    const std::size_t entries_offset = ifd_offset + 2;
                    const std::size_t entries_size = static_cast<std::size_t>(*count) * 12u;
                    if (entries_offset > tiff_size || entries_size > tiff_size - entries_offset)
                        return false;
                    const auto next_offset = read_u32(entries_offset + entries_size);
                    if (!next_offset)
                        return false;
                    if (next_ifd)
                        *next_ifd = *next_offset;
                    return true;
                };

                if (!parse_ifd(*ifd0_offset, &ifd1_offset) || !ifd1_offset ||
                    *ifd1_offset == 0 || *ifd1_offset > tiff_size ||
                    !parse_ifd(*ifd1_offset, nullptr)) {
                    result.thumbnail.clear();
                    return result;
                }

                // Re-read IFD1's two offset tags without retaining pointers into the
                // temporary prefix. The embedded JPEG offset is relative to TIFF.
                std::optional<std::uint32_t> jpeg_offset;
                std::optional<std::uint32_t> jpeg_length;
                const auto count = read_u16(*ifd1_offset);
                const std::size_t entries_offset = *ifd1_offset + 2;
                if (!count || entries_offset > tiff_size ||
                    static_cast<std::size_t>(*count) * 12u > tiff_size - entries_offset)
                    return result;
                for (std::size_t entry = 0; entry < *count; ++entry) {
                    const std::size_t offset = entries_offset + entry * 12u;
                    const auto tag = read_u16(offset);
                    const auto type = read_u16(offset + 2);
                    const auto value = read_u32(offset + 8);
                    if (!tag || !type || !value || *type != 4)
                        continue;
                    if (*tag == 0x0201)
                        jpeg_offset = *value;
                    else if (*tag == 0x0202)
                        jpeg_length = *value;
                }
                if (!jpeg_offset || !jpeg_length || *jpeg_length == 0 ||
                    *jpeg_offset > tiff_size || *jpeg_length > tiff_size - *jpeg_offset)
                    return result;

                const std::uint64_t file_offset = static_cast<std::uint64_t>(tiff_offset) + *jpeg_offset;
                std::vector<std::uint8_t> thumbnail;
                if (file_offset <= prefix.size() && *jpeg_length <= prefix.size() - file_offset) {
                    thumbnail.assign(prefix.begin() + static_cast<std::ptrdiff_t>(file_offset),
                                     prefix.begin() + static_cast<std::ptrdiff_t>(file_offset + *jpeg_length));
                } else if (*jpeg_length <= kJpegExifReadLimit &&
                           read_file_range(path, file_offset, *jpeg_length, thumbnail)) {
                    // A non-conforming writer may place the IFD1 payload after the
                    // initial 64 KiB. Read only the referenced thumbnail, never the
                    // multi-megabyte primary JPEG.
                }
                if (thumbnail.size() >= 2 && thumbnail[0] == 0xff && thumbnail[1] == 0xd8)
                    result.thumbnail = std::move(thumbnail);
                else
                    result.thumbnail.clear();
                return result;
            }
            marker_offset += segment_length;
        }
        return std::nullopt;
    }

    // Equals static_cast<T>(std::lround(value)) for value in [0, max of T], without a libm call per sample.
    template <typename T>
    T round_half_up(const double value) {
        const auto whole = static_cast<std::uint32_t>(value);
        return static_cast<T>(whole + (value - static_cast<double>(whole) >= 0.5 ? 1u : 0u));
    }

    // Center-aligned bilinear taps of output pixel `index` when `source` pixels resample to `target`.
    struct BilinearTaps {
        int first;
        int second;
        float weight;
    };

    BilinearTaps bilinear_taps(const int index, const int source, const int target) {
        const float s = (static_cast<float>(index) + 0.5f) * static_cast<float>(source) / target - 0.5f;
        const int first = std::clamp(static_cast<int>(std::floor(s)), 0, source - 1);
        return {first, std::min(first + 1, source - 1), s - std::floor(s)};
    }

    // Full-resolution range each of `target` preview pixels reads along one axis of a `decoded` image.
    std::vector<std::array<int, 2>> preview_source_ranges(const int target, const int decoded,
                                                          const image_codecs::DecodeFootprint& decode) {
        const int source = decode.source > 0 ? decode.source : decoded;
        std::vector<std::array<int, 2>> ranges(static_cast<size_t>(target));
        const int out_mcu = (decode.scale > 1) ? std::max(1, decode.block / decode.scale) : 1;
        for (int i = 0; i < target; ++i) {
            const auto taps = target == decoded ? BilinearTaps{i, i, 0.0f} : bilinear_taps(i, decoded, target);
            const int t0 = taps.first;
            const int t1 = (taps.weight > 0.0f) ? taps.second : taps.first;
            int first = t0 * decode.scale;
            int last = t1 * decode.scale + decode.scale - 1;
            if (decode.scale > 1) {
                const int mcu0 = t0 / out_mcu - (decode.reach > 0 && (t0 % out_mcu) < decode.reach ? 1 : 0);
                const int mcu1 = t1 / out_mcu + (decode.reach > 0 && (t1 % out_mcu) >= out_mcu - decode.reach ? 1 : 0);
                first = mcu0 * decode.block;
                last = (mcu1 + 1) * decode.block - 1;
            }
            ranges[static_cast<size_t>(i)] = {std::max(first, 0), std::min(last, source - 1)};
        }
        return ranges;
    }

    template <typename T>
    T* downscale_resample_nch(const T* src,
                              int w, int h, int nw, int nh,
                              int channels) {
        const size_t outbytes = static_cast<size_t>(nw) * nh * channels * sizeof(T);
        auto* out = static_cast<T*>(std::malloc(outbytes));
        if (!out)
            throw std::bad_alloc();
        tbb::parallel_for(tbb::blocked_range<int>(0, nh), [&](const tbb::blocked_range<int>& rows) {
            for (int y = rows.begin(); y < rows.end(); ++y) {
                const auto [y0, y1, fy] = bilinear_taps(y, h, nh);
                for (int x = 0; x < nw; ++x) {
                    const auto [x0, x1, fx] = bilinear_taps(x, w, nw);
                    for (int c = 0; c < channels; ++c) {
                        const float top = static_cast<float>(src[(static_cast<size_t>(y0) * w + x0) * channels + c]) * (1.0f - fx) +
                                          static_cast<float>(src[(static_cast<size_t>(y0) * w + x1) * channels + c]) * fx;
                        const float bottom = static_cast<float>(src[(static_cast<size_t>(y1) * w + x0) * channels + c]) * (1.0f - fx) +
                                             static_cast<float>(src[(static_cast<size_t>(y1) * w + x1) * channels + c]) * fx;
                        const float value = top * (1.0f - fy) + bottom * fy;
                        if constexpr (std::is_floating_point_v<T>)
                            out[(static_cast<size_t>(y) * nw + x) * channels + c] = static_cast<T>(value);
                        else
                            out[(static_cast<size_t>(y) * nw + x) * channels + c] = round_half_up<T>(
                                std::clamp(value, 0.0f, static_cast<float>(std::numeric_limits<T>::max())));
                    }
                }
            }
        });
        return out;
    }

    template <typename T>
    T* downscale_resample_direct(const T* src_rgb,
                                 int w, int h, int nw, int nh,
                                 int) {
        return downscale_resample_nch<T>(src_rgb, w, h, nw, nh, 3);
    }

    template <typename T>
    void expand_pixel_to_rgb(T* destination, const int channels, const T red, const T green, const T blue) {
        destination[0] = red;
        destination[1] = channels > 1 ? green : red;
        destination[2] = channels > 2 ? blue
                         : channels == 2
                             ? static_cast<T>((static_cast<unsigned long long>(red) + green) / 2)
                             : red;
    }

    lfs::core::Tensor prepare_image_for_write(lfs::core::Tensor image) {
        if (image.ndim() == 4)
            image = image.squeeze(0); // [B,C,H,W] -> [C,H,W]
#if LFS_HAS_CUDA
        // A CUDA image is quantized where it lives and downloads as bytes.
        if (lfs::core::gpu_backend_of(image) == lfs::core::GpuBackend::CUDA && image.dtype() == lfs::core::DataType::Float32 &&
            image.ndim() == 3 && image.shape()[0] <= 4)
            return lfs::core::cuda::quantize_to_interleaved_bytes(image).to(lfs::core::Device::CPU);
#endif
        // Any other image is quantized where it lives and downloads as bytes.
        if (image.ndim() == 3 && image.shape()[0] <= 4)
            image = image.permute({1, 2, 0}); // [C,H,W] -> [H,W,C]
        return (image.to(lfs::core::DataType::Float32).clamp(0, 1) * 255.0f + 0.5f)
            .to(lfs::core::DataType::UInt8)
            .contiguous()
            .to(lfs::core::Device::CPU);
    }

    lfs::core::Tensor prepare_image_grid_for_write(const std::vector<lfs::core::Tensor>& images,
                                                   bool horizontal,
                                                   int separator_width) {
        if (images.empty())
            throw std::runtime_error("No images provided");
        if (images.size() == 1)
            return prepare_image_for_write(images[0]);

        std::vector<lfs::core::Tensor> xs;
        xs.reserve(images.size());
        for (const auto& image : images)
            xs.push_back(prepare_image_for_write(image));

        lfs::core::Tensor sep;
        if (separator_width > 0) {
            const auto& ref = xs[0];
            const auto sep_shape = horizontal
                                       ? lfs::core::TensorShape({ref.shape()[0], static_cast<size_t>(separator_width), ref.shape()[2]})
                                       : lfs::core::TensorShape({static_cast<size_t>(separator_width), ref.shape()[1], ref.shape()[2]});
            sep = lfs::core::Tensor::full(sep_shape, 255.0f, ref.device(), ref.dtype());
        }

        lfs::core::Tensor combo = xs[0];
        for (size_t i = 1; i < xs.size(); ++i) {
            combo = (separator_width > 0)
                        ? lfs::core::Tensor::cat({combo, sep, xs[i]}, horizontal ? 1 : 0)
                        : lfs::core::Tensor::cat({combo, xs[i]}, horizontal ? 1 : 0);
        }
        return combo.contiguous();
    }

    void write_prepared_image(const std::filesystem::path& path,
                              const lfs::core::Tensor& image,
                              const int jpeg_quality,
                              const std::optional<std::string>& metadata_comment = {}) {
        if (image.ndim() != 3)
            throw std::runtime_error("save_image: expected a 3D HxWxC tensor");
        if (image.device() != lfs::core::Device::CPU)
            throw std::runtime_error("save_image: expected CPU tensor");
        if (image.dtype() != lfs::core::DataType::UInt8)
            throw std::runtime_error("save_image: expected uint8 tensor");

        const auto prepared = image.contiguous();
        const int height = static_cast<int>(prepared.shape()[0]);
        const int width = static_cast<int>(prepared.shape()[1]);
        int channels = static_cast<int>(prepared.shape()[2]);
        if (channels < 1 || channels > 4)
            throw std::runtime_error("save_image: channels must be in [1..4]");

        const std::string path_utf8 = lfs::core::path_to_utf8(path);
        LOG_DEBUG("Saving image: {} shape: [{}, {}, {}]", path_utf8, height, width, channels);
        auto ext = lfs::core::path_to_utf8(path.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".tif" && ext != ".tiff" && ext != ".jxl" && ext != ".avif")
            throw std::runtime_error("Unsupported image extension: " + ext);
        if ((ext == ".jpg" || ext == ".jpeg") && channels == 2)
            throw std::runtime_error("save_image: unsupported JPEG channel count");
        std::string error;
        const bool success = image_codecs::write_image_u8(path, prepared.ptr<uint8_t>(), width, height, channels,
                                                          jpeg_quality, metadata_comment, error);
        if (!success)
            throw std::runtime_error("Failed to save " + path_utf8 + (error.empty() ? "" : ": " + error));
    }

    template <typename T>
    T* convert_to_rgb(const image_codecs::Image& decoded) {
        const size_t pixels = static_cast<size_t>(decoded.width) * decoded.height;
        auto* base = static_cast<T*>(std::malloc(pixels * 3 * sizeof(T)));
        if (!base)
            throw std::bad_alloc();
        if constexpr (std::is_same_v<T, uint8_t>) {
            if (decoded.sample_type == image_codecs::SampleType::UInt8) {
                const auto* source = decoded.data.data();
                if (decoded.channels == 3) {
                    std::copy_n(source, pixels * 3, base);
                } else {
                    for (size_t pixel = 0; pixel < pixels; ++pixel) {
                        const size_t index = pixel * decoded.channels;
                        expand_pixel_to_rgb(base + pixel * 3, decoded.channels, source[index],
                                            decoded.channels > 1 ? source[index + 1] : source[index],
                                            decoded.channels > 2 ? source[index + 2] : source[index]);
                    }
                }
            } else if (decoded.sample_type == image_codecs::SampleType::UInt16) {
                const auto* source = reinterpret_cast<const uint16_t*>(decoded.data.data());
                for (size_t pixel = 0; pixel < pixels; ++pixel) {
                    const size_t index = pixel * decoded.channels;
                    const auto convert = [&](const size_t channel) {
                        return static_cast<uint8_t>(std::lround(static_cast<double>(source[index + channel]) / 257.0));
                    };
                    const T first = convert(0);
                    expand_pixel_to_rgb(base + pixel * 3, decoded.channels, first,
                                        decoded.channels > 1 ? convert(1) : first,
                                        decoded.channels > 2 ? convert(2) : first);
                }
            } else {
                const auto* source = reinterpret_cast<const float*>(decoded.data.data());
                const auto convert = [&](const size_t index) {
                    return round_half_up<uint8_t>(std::clamp(static_cast<double>(source[index]), 0.0, 1.0) * 255.0);
                };
                tbb::parallel_for(tbb::blocked_range<size_t>(0, pixels), [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t pixel = range.begin(); pixel < range.end(); ++pixel) {
                        const size_t index = pixel * decoded.channels;
                        const T first = convert(index);
                        expand_pixel_to_rgb(base + pixel * 3, decoded.channels, first,
                                            decoded.channels > 1 ? convert(index + 1) : first,
                                            decoded.channels > 2 ? convert(index + 2) : first);
                    }
                });
            }
        } else {
            if (decoded.sample_type == image_codecs::SampleType::UInt16) {
                const auto* source = reinterpret_cast<const uint16_t*>(decoded.data.data());
                if (decoded.channels == 3) {
                    std::copy_n(source, pixels * 3, base);
                } else {
                    for (size_t pixel = 0; pixel < pixels; ++pixel) {
                        const size_t index = pixel * decoded.channels;
                        expand_pixel_to_rgb(base + pixel * 3, decoded.channels, source[index],
                                            decoded.channels > 1 ? source[index + 1] : source[index],
                                            decoded.channels > 2 ? source[index + 2] : source[index]);
                    }
                }
            } else if (decoded.sample_type == image_codecs::SampleType::UInt8) {
                const auto* source = decoded.data.data();
                for (size_t pixel = 0; pixel < pixels; ++pixel) {
                    const size_t index = pixel * decoded.channels;
                    const auto convert = [&](const size_t channel) {
                        return static_cast<uint16_t>(static_cast<uint16_t>(source[index + channel]) * 257u);
                    };
                    const T first = convert(0);
                    expand_pixel_to_rgb(base + pixel * 3, decoded.channels, first,
                                        decoded.channels > 1 ? convert(1) : first,
                                        decoded.channels > 2 ? convert(2) : first);
                }
            } else {
                const auto* source = reinterpret_cast<const float*>(decoded.data.data());
                const auto convert = [&](const size_t index) {
                    return round_half_up<uint16_t>(std::clamp(static_cast<double>(source[index]), 0.0, 1.0) * 65535.0);
                };
                tbb::parallel_for(tbb::blocked_range<size_t>(0, pixels), [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t pixel = range.begin(); pixel < range.end(); ++pixel) {
                        const size_t index = pixel * decoded.channels;
                        const T first = convert(index);
                        expand_pixel_to_rgb(base + pixel * 3, decoded.channels, first,
                                            decoded.channels > 1 ? convert(index + 1) : first,
                                            decoded.channels > 2 ? convert(index + 2) : first);
                    }
                });
            }
        }
        return base;
    }

    template <typename T>
    T rgba_sample_as(const image_codecs::Image& decoded, const size_t index) {
        if (decoded.sample_type == image_codecs::SampleType::UInt8) {
            const auto value = decoded.data[index];
            return std::is_same_v<T, uint16_t> ? static_cast<T>(value * 257) : value;
        }
        if (decoded.sample_type == image_codecs::SampleType::UInt16) {
            const auto value = reinterpret_cast<const uint16_t*>(decoded.data.data())[index];
            return std::is_same_v<T, uint16_t> ? value : static_cast<T>(std::lround(value / 257.0));
        }
        const float value = std::clamp(reinterpret_cast<const float*>(decoded.data.data())[index], 0.0f, 1.0f);
        return static_cast<T>(std::lround(value * static_cast<float>(std::numeric_limits<T>::max())));
    }

    template <typename T>
    std::tuple<T*, int, int, int>
    load_image_with_alpha_t(const std::filesystem::path& p, const int res_div, const int max_width) {
        const auto encoding = tiff_display_encoding(p);
        image_codecs::Image decoded;
        std::string error;
        if (!image_codecs::decode(p, decoded, error, true))
            throw std::runtime_error("Load failed: " + lfs::core::path_to_utf8(p) + (error.empty() ? "" : " : " + error));
        if (encoding)
            tiff_to_display_rgb(decoded, *encoding);
        if (decoded.channels != 4) {
            LOG_ERROR("load_image_with_alpha: expected 4 channels, got {}", decoded.channels);
            return std::make_tuple(nullptr, 0, 0, 0);
        }
        const size_t pixel_count = static_cast<size_t>(decoded.width) * decoded.height;
        auto* out = static_cast<T*>(std::malloc(pixel_count * 4 * sizeof(T)));
        if (!out) {
            throw std::bad_alloc();
        }
        for (size_t i = 0; i < pixel_count * 4; ++i)
            out[i] = rgba_sample_as<T>(decoded, i);

        const auto [nw, nh] = lfs::core::resized_image_dimensions(decoded.width, decoded.height, res_div, max_width);
        if (nw != decoded.width || nh != decoded.height) {
            T* resized = nullptr;
            try {
                resized = downscale_resample_nch<T>(out, decoded.width, decoded.height, nw, nh, 4);
            } catch (...) {
                std::free(out);
                throw;
            }
            std::free(out);
            return {resized, nw, nh, 4};
        }

        return {out, decoded.width, decoded.height, 4};
    }

    void* allocate_image_buffer(const std::size_t bytes, void*) {
        return std::malloc(bytes);
    }

    // Applies load_image's res_div and max_width to decoded RGB samples; takes
    // ownership of `base`.
    template <typename T>
    std::tuple<T*, int, int, int> resize_loaded_rgb(T* base, const int source_width, const int source_height,
                                                    const int res_div, const int max_width) {
        const auto [target_width, target_height] =
            lfs::core::resized_image_dimensions(source_width, source_height, res_div, max_width);
        if (target_width == source_width && target_height == source_height)
            return {base, source_width, source_height, 3};
        T* resized = nullptr;
        try {
            resized = downscale_resample_direct<T>(base, source_width, source_height,
                                                   target_width, target_height, 0);
        } catch (...) {
            std::free(base);
            throw;
        }
        std::free(base);
        return {resized, target_width, target_height, 3};
    }

    struct EmptyFootprint {};

    template <typename T, bool RecordFootprint = false>
    std::tuple<T*, int, int, int>
    load_image_t(std::filesystem::path p, int res_div, int max_width,
                 const bool prefer_embedded_thumbnail = false,
                 bool* used_embedded_thumbnail = nullptr,
                 const bool allow_jpeg_dct_scale = false,
                 lfs::core::PreviewFootprint* footprint = nullptr) {
        LOG_TIMER("load_image total");
        if (used_embedded_thumbnail)
            *used_embedded_thumbnail = false;
        const std::string path_utf8 = lfs::core::path_to_utf8(p);
        const auto encoding = tiff_display_encoding(p);
        constexpr auto sample_type = std::is_same_v<T, uint8_t> ? image_codecs::SampleType::UInt8
                                                                : image_codecs::SampleType::UInt16;
        const int dct_target_width =
            prefer_embedded_thumbnail ? max_width : (allow_jpeg_dct_scale ? max_width * 2 : 0);
        using FootprintStorage =
            std::conditional_t<RecordFootprint,
                               std::pair<image_codecs::DecodeFootprint, image_codecs::DecodeFootprint>,
                               EmptyFootprint>;
        FootprintStorage decode_footprint{};
        image_codecs::DecodeTarget target{3, sample_type, nullptr, allocate_image_buffer, nullptr,
                                          dct_target_width};
        if constexpr (RecordFootprint) {
            target.footprint_x = &decode_footprint.first;
            target.footprint_y = &decode_footprint.second;
        }
        image_codecs::Probe direct_info;
        std::string error;
        int source_width = 0;
        int source_height = 0;
        T* base = nullptr;
        std::optional<JpegExifData> exif;
        if (prefer_embedded_thumbnail && max_width > 0) {
            auto extension = lfs::core::path_to_utf8(p.extension());
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (extension == ".jpg" || extension == ".jpeg")
                exif = read_jpeg_exif(p);
            else if (lfs::core::is_camera_raw_file(p)) {
                // A thumbnail does not justify a full demosaic.
                std::vector<std::uint8_t> preview;
                std::string preview_error;
                if (image_codecs::read_raw_preview_jpeg(p, preview, preview_error)) {
                    exif.emplace();
                    exif->thumbnail = std::move(preview);
                }
            }
        }
        bool decoded_embedded = false;
        if (prefer_embedded_thumbnail && exif && !exif->thumbnail.empty()) {
            image_codecs::DecodeTarget embedded_target = target;
            embedded_target.data = nullptr;
            embedded_target.max_width = 0;
            if (image_codecs::decode_memory_to_buffer(exif->thumbnail.data(),
                                                      exif->thumbnail.size(),
                                                      embedded_target,
                                                      direct_info,
                                                      error) &&
                std::max(direct_info.width, direct_info.height) >= max_width) {
                target.data = embedded_target.data;
                source_width = direct_info.width;
                source_height = direct_info.height;
                base = static_cast<T*>(target.data);
                decoded_embedded = true;
            } else if (embedded_target.data) {
                std::free(embedded_target.data);
                error.clear();
            }
        }
        if (!decoded_embedded && !encoding && image_codecs::decode_to_buffer(p, target, direct_info, error, true)) {
            source_width = direct_info.width;
            source_height = direct_info.height;
            base = static_cast<T*>(target.data);
        } else if (!decoded_embedded) {
            if (target.data)
                std::free(target.data);
            image_codecs::Image decoded;
            if (!image_codecs::decode(p, decoded, error, true))
                throw std::runtime_error("Load failed: " + path_utf8 + (error.empty() ? "" : " : " + error));
            if (decoded.width <= 0 || decoded.height <= 0 || decoded.channels <= 0)
                throw std::runtime_error("Invalid image dimensions: " + path_utf8);
            if (encoding)
                tiff_to_display_rgb(decoded, *encoding);
            source_width = decoded.width;
            source_height = decoded.height;
            base = convert_to_rgb<T>(decoded);
        }

        if (used_embedded_thumbnail)
            *used_embedded_thumbnail = decoded_embedded;

        if constexpr (RecordFootprint) {
            const auto [target_width, target_height] =
                lfs::core::resized_image_dimensions(source_width, source_height, res_div, max_width);
            const auto& [decode_footprint_x, decode_footprint_y] = decode_footprint;
            *footprint = {
                .source_width = decode_footprint_x.source > 0 ? decode_footprint_x.source : source_width,
                .source_height = decode_footprint_y.source > 0 ? decode_footprint_y.source : source_height,
                .columns = preview_source_ranges(target_width, source_width, decode_footprint_x),
                .rows = preview_source_ranges(target_height, source_height, decode_footprint_y)};
        } else {
            (void)footprint;
        }
        return resize_loaded_rgb<T>(base, source_width, source_height, res_div, max_width);
    }

} // namespace

namespace lfs::core {

    std::pair<int, int> resized_image_dimensions(const int source_width, const int source_height,
                                                 const int resize_factor, const int max_width) {
        int target_width = source_width;
        int target_height = source_height;
        if (resize_factor == 2 || resize_factor == 4 || resize_factor == 8) {
            target_width = (std::max)(1, target_width / resize_factor);
            target_height = (std::max)(1, target_height / resize_factor);
        } else if (resize_factor > 1) {
            LOG_ERROR("load_image: unsupported resize factor {}", resize_factor);
        }
        if (max_width > 0 && (target_width > max_width || target_height > max_width)) {
            if (target_width > target_height) {
                target_height = (std::max)(
                    1, static_cast<int>(static_cast<std::int64_t>(max_width) * target_height / target_width));
                target_width = max_width;
            } else {
                target_width = (std::max)(
                    1, static_cast<int>(static_cast<std::int64_t>(max_width) * target_width / target_height));
                target_height = max_width;
            }
        }
        return {target_width, target_height};
    }

    std::tuple<int, int, int> probe_image_info(const std::filesystem::path& p) {
        image_codecs::Probe probe;
        std::string error;
        if (!image_codecs::probe(p, probe, error))
            throw std::runtime_error("Image probe failed: " + lfs::core::path_to_utf8(p) + (error.empty() ? "" : " : " + error));
        return {probe.width, probe.height, probe.channels};
    }

    std::tuple<int, int, int> get_image_info(std::filesystem::path p) {
        image_codecs::Probe probe;
        std::string error;
        if (!image_codecs::probe(p, probe, error)) {
            image_codecs::Image decoded;
            image_info_full_decode_count.fetch_add(1, std::memory_order_relaxed);
            if (!image_codecs::decode(p, decoded, error))
                throw std::runtime_error("Image probe failed: " + lfs::core::path_to_utf8(p) + (error.empty() ? "" : " : " + error));
            return {decoded.width, decoded.height, decoded.channels};
        }
        return {probe.width, probe.height, probe.channels};
    }

    std::uint64_t image_info_full_decode_count_for_testing() noexcept {
        return image_info_full_decode_count.load(std::memory_order_relaxed);
    }

    bool probe_image_header_bounded(const std::filesystem::path& p, std::string& error) {
        return image_codecs::probe_bounded_header(p, error);
    }

    std::tuple<unsigned char*, int, int, int>
    load_image_with_alpha(std::filesystem::path p, int res_div, int max_width) {
        return ::load_image_with_alpha_t<unsigned char>(p, res_div, max_width);
    }

    std::tuple<uint16_t*, int, int, int>
    load_image_with_alpha_u16(std::filesystem::path p, int res_div, int max_width) {
        return ::load_image_with_alpha_t<uint16_t>(p, res_div, max_width);
    }

    std::tuple<unsigned char*, int, int, int>
    load_image_from_memory(const uint8_t* const data, const size_t size, const int res_div, const int max_width) {
        image_codecs::DecodeTarget target{3, image_codecs::SampleType::UInt8, nullptr, allocate_image_buffer, nullptr};
        image_codecs::Probe direct_info;
        std::string direct_error;
        const bool direct = image_codecs::decode_memory_to_buffer(data, size, target, direct_info, direct_error, true);
        if (direct)
            return ::resize_loaded_rgb(static_cast<unsigned char*>(target.data), direct_info.width,
                                       direct_info.height, res_div, max_width);
        if (target.data)
            std::free(target.data);
        image_codecs::Image decoded;
        std::string error;
        const bool success = image_codecs::decode_memory(data, size, decoded, error, true);
        if (!success)
            throw std::runtime_error("Load from memory failed: " + error);
        const size_t pixel_count = static_cast<size_t>(decoded.width) * decoded.height;
        auto* out = static_cast<unsigned char*>(std::malloc(pixel_count * 3));
        if (!out) {
            throw std::bad_alloc();
        }
        const auto sample_to_u8 = [&](const size_t index) {
            if (decoded.sample_type == image_codecs::SampleType::UInt16) {
                const auto value = reinterpret_cast<const uint16_t*>(decoded.data.data())[index];
                return static_cast<unsigned char>(std::lround(value / 257.0));
            }
            if (decoded.sample_type == image_codecs::SampleType::Float32) {
                const auto value = reinterpret_cast<const float*>(decoded.data.data())[index];
                return static_cast<unsigned char>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
            }
            return decoded.data[index];
        };
        for (size_t i = 0; i < pixel_count; ++i) {
            const size_t src = i * decoded.channels;
            const auto first = sample_to_u8(src);
            expand_pixel_to_rgb(out + i * 3, decoded.channels, first,
                                decoded.channels > 1 ? sample_to_u8(src + 1) : first,
                                decoded.channels > 2 ? sample_to_u8(src + 2) : first);
        }
        return ::resize_loaded_rgb(out, decoded.width, decoded.height, res_div, max_width);
    }

    bool encode_jpeg_memory(const uint8_t* data, const int width, const int height,
                            const int channels, const int quality, std::vector<uint8_t>& out) {
        out.clear();
        if (!data || width <= 0 || height <= 0 || channels <= 0)
            return false;
        const size_t row_bytes = static_cast<size_t>(width) * static_cast<size_t>(channels);
        return image_codecs::encode_jpeg_memory({data, row_bytes * static_cast<size_t>(height)}, width, height,
                                                channels, row_bytes, out, {.quality = quality})
            .has_value();
    }

    std::tuple<unsigned char*, int, int>
    load_image_grayscale_from_memory(const uint8_t* const data, const size_t size) {
        image_codecs::DecodeTarget target{1, image_codecs::SampleType::UInt8, nullptr, allocate_image_buffer, nullptr};
        image_codecs::Probe direct_info;
        std::string direct_error;
        if (image_codecs::decode_memory_to_buffer(data, size, target, direct_info, direct_error) &&
            target.data && direct_info.width > 0 && direct_info.height > 0 && direct_info.channels == 1) {
            return {static_cast<unsigned char*>(target.data), direct_info.width, direct_info.height};
        }
        if (target.data)
            std::free(target.data);
        image_codecs::Image decoded;
        std::string error;
        if (!image_codecs::decode_memory(data, size, decoded, error))
            throw std::runtime_error("Load grayscale from memory failed: " + error);
        if (decoded.width <= 0 || decoded.height <= 0 || decoded.channels <= 0)
            throw std::runtime_error("Invalid grayscale image dimensions");
        const size_t pixel_count = static_cast<size_t>(decoded.width) * decoded.height;
        auto* out = static_cast<unsigned char*>(std::malloc(pixel_count));
        if (!out)
            throw std::bad_alloc();
        if (decoded.sample_type == image_codecs::SampleType::UInt8) {
            if (decoded.channels == 1) {
                std::memcpy(out, decoded.data.data(), pixel_count);
            } else {
                const auto* src = decoded.data.data();
                const size_t stride = static_cast<size_t>(decoded.channels);
                for (size_t i = 0; i < pixel_count; ++i)
                    out[i] = src[i * stride];
            }
        } else if (decoded.sample_type == image_codecs::SampleType::UInt16) {
            const auto* src = reinterpret_cast<const uint16_t*>(decoded.data.data());
            const size_t stride = static_cast<size_t>(decoded.channels);
            for (size_t i = 0; i < pixel_count; ++i)
                out[i] = static_cast<unsigned char>(std::lround(src[i * stride] / 257.0));
        } else {
            const auto* src = reinterpret_cast<const float*>(decoded.data.data());
            const size_t stride = static_cast<size_t>(decoded.channels);
            for (size_t i = 0; i < pixel_count; ++i)
                out[i] = static_cast<unsigned char>(std::lround(std::clamp(src[i * stride], 0.0f, 1.0f) * 255.0f));
        }
        return {out, decoded.width, decoded.height};
    }

    std::tuple<unsigned char*, int, int, int>
    load_image(std::filesystem::path p, int res_div, int max_width) {
        return ::load_image_t<unsigned char>(p, res_div, max_width);
    }

    std::tuple<unsigned char*, int, int, int>
    load_image_thumbnail(std::filesystem::path p, const int max_width, bool* used_exif_thumbnail) {
        if (max_width <= 0)
            throw std::invalid_argument("load_image_thumbnail: max_width must be positive");
        return ::load_image_t<unsigned char>(std::move(p), -1, max_width, true, used_exif_thumbnail);
    }

    Tensor load_image_rgb8_chw_native_resolution(const std::filesystem::path& path) {
        const std::string path_utf8 = path_to_utf8(path);
        auto [pixels, width, height, channels] = [&] {
            LOG_TIMER("GT native RGB read/decode");
            return load_image(path, 1, 0);
        }();
        if (!pixels || width <= 0 || height <= 0 || channels != 3) {
            if (pixels) {
                free_image(pixels);
            }
            throw std::runtime_error("Invalid decoded RGB image: " + path_utf8);
        }

        std::unique_ptr<unsigned char, decltype(&free_image)> decoded(pixels, &free_image);
        const size_t image_width = static_cast<size_t>(width);
        const size_t image_height = static_cast<size_t>(height);
        if (image_width > std::numeric_limits<size_t>::max() / image_height ||
            image_width * image_height > std::numeric_limits<size_t>::max() / 3) {
            throw std::overflow_error("RGB image size overflow");
        }
        const size_t pixel_count = image_width * image_height;

        LOG_TIMER("GT native RGB layout conversion");
        std::shared_ptr<void> owner(std::malloc(pixel_count * 3), &free_image);
        if (!owner) {
            throw std::bad_alloc();
        }
        auto* const planar = static_cast<unsigned char*>(owner.get());
        auto* const red = planar;
        auto* const green = planar + pixel_count;
        auto* const blue = planar + 2 * pixel_count;
        for (size_t index = 0; index < pixel_count; ++index) {
            red[index] = pixels[3 * index];
            green[index] = pixels[3 * index + 1];
            blue[index] = pixels[3 * index + 2];
        }
        decoded.reset();
        return Tensor::from_external_owner(
            planar,
            {3, image_height, image_width},
            Device::CPU,
            DataType::UInt8,
            std::move(owner));
    }

    std::tuple<unsigned char*, int, int, int>
    load_image_dct_preview(std::filesystem::path p, const int max_width, PreviewFootprint* const footprint) {
        if (max_width <= 0)
            throw std::invalid_argument("load_image_dct_preview: max_width must be positive");
        return footprint
                   ? ::load_image_t<unsigned char, true>(std::move(p), -1, max_width, false, nullptr, true, footprint)
                   : ::load_image_t<unsigned char, false>(std::move(p), -1, max_width, false, nullptr, true, nullptr);
    }

    std::tuple<unsigned char*, int, int, int>
    load_image_dct_preview_from_memory(const uint8_t* data, const size_t size, const int max_width) {
        if (!data || size == 0)
            throw std::invalid_argument("load_image_dct_preview_from_memory: empty buffer");
        if (max_width <= 0)
            throw std::invalid_argument("load_image_dct_preview_from_memory: max_width must be positive");

        image_codecs::DecodeTarget target{3, image_codecs::SampleType::UInt8, nullptr,
                                          ::allocate_image_buffer, nullptr, max_width * 2};
        image_codecs::Probe direct_info;
        std::string error;
        unsigned char* base = nullptr;
        int source_width = 0;
        int source_height = 0;

        if (image_codecs::decode_memory_to_buffer(data, size, target, direct_info, error) &&
            target.data && direct_info.width > 0 && direct_info.height > 0) {
            base = static_cast<unsigned char*>(target.data);
            source_width = direct_info.width;
            source_height = direct_info.height;
        } else {
            if (target.data)
                std::free(target.data);
            image_codecs::Image decoded;
            if (!image_codecs::decode_memory(data, size, decoded, error) ||
                decoded.width <= 0 || decoded.height <= 0 || decoded.channels <= 0) {
                throw std::runtime_error("load_image_dct_preview_from_memory failed" +
                                         (error.empty() ? std::string{} : (": " + error)));
            }
            source_width = decoded.width;
            source_height = decoded.height;
            base = ::convert_to_rgb<unsigned char>(decoded);
        }

        return ::resize_loaded_rgb(base, source_width, source_height, -1, max_width);
    }

    std::tuple<uint16_t*, int, int, int>
    load_image_u16(std::filesystem::path p, int res_div, int max_width) {
        return ::load_image_t<uint16_t>(p, res_div, max_width);
    }

    void save_image(const std::filesystem::path& path, lfs::core::Tensor image,
                    const std::optional<std::string>& metadata_comment) {
        write_prepared_image(path,
                             prepare_image_for_write(std::move(image)),
                             DEFAULT_JPEG_QUALITY,
                             metadata_comment);
    }

    void save_image_u8(const std::filesystem::path& path,
                       lfs::core::Tensor image,
                       const int jpeg_quality,
                       const std::optional<std::string>& metadata_comment) {
        if (image.ndim() == 4)
            image = image.squeeze(0);
        if (image.ndim() == 3 && image.shape()[0] <= 4 && image.shape()[2] > 4)
            image = image.permute({1, 2, 0});
        // to() clones even when already on the target device/dtype; guard to avoid
        // duplicating gigapixel exports.
        if (image.device() != lfs::core::Device::CPU)
            image = image.to(lfs::core::Device::CPU);
        if (image.dtype() != lfs::core::DataType::UInt8)
            image = image.to(lfs::core::DataType::UInt8);
        image = image.contiguous();
        write_prepared_image(path, image, jpeg_quality, metadata_comment);
    }

    void save_image(const std::filesystem::path& path,
                    const std::vector<lfs::core::Tensor>& images,
                    bool horizontal,
                    int separator_width,
                    const std::optional<std::string>& metadata_comment) {
        if (images.empty())
            throw std::runtime_error("No images provided");
        write_prepared_image(path,
                             prepare_image_grid_for_write(images, horizontal, separator_width),
                             DEFAULT_JPEG_QUALITY,
                             metadata_comment);
    }

    void free_image(void* img) { std::free(img); }

    std::tuple<float*, int, int> load_image_gray_high_bitdepth(std::filesystem::path p) {
        image_codecs::Probe probe;
        std::string error;
        if (!image_codecs::probe(p, probe, error) || probe.sample_type == image_codecs::SampleType::UInt8)
            return {nullptr, 0, 0};
        if (probe.channels == 1) {
            image_codecs::DecodeTarget target{1, image_codecs::SampleType::Float32, nullptr, allocate_image_buffer, nullptr};
            image_codecs::Probe decoded;
            if (image_codecs::decode_to_buffer(p, target, decoded, error))
                return {static_cast<float*>(target.data), decoded.width, decoded.height};
            if (target.data)
                std::free(target.data);
        }
        auto [decoded, width, height, channels] = load_image_float(p);
        if (!decoded || channels < 1) {
            return {nullptr, 0, 0};
        }
        auto* out = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(width) * height));
        if (!out) {
            free_image_float(decoded);
            throw std::bad_alloc();
        }
        for (size_t i = 0, n = static_cast<size_t>(width) * height; i < n; ++i)
            out[i] = decoded[i * channels];
        free_image_float(decoded);
        return {out, width, height};
    }

    std::tuple<float*, int, int> load_image_rgb_high_bitdepth(std::filesystem::path p) {
        image_codecs::Probe probe;
        std::string error;
        if (!image_codecs::probe(p, probe, error) || probe.sample_type == image_codecs::SampleType::UInt8 || probe.channels < 3)
            return {nullptr, 0, 0};
        if (probe.channels == 3) {
            image_codecs::DecodeTarget target{3, image_codecs::SampleType::Float32, nullptr, allocate_image_buffer, nullptr};
            image_codecs::Probe decoded;
            if (image_codecs::decode_to_buffer(p, target, decoded, error))
                return {static_cast<float*>(target.data), decoded.width, decoded.height};
            if (target.data)
                std::free(target.data);
        }
        auto [decoded, width, height, channels] = load_image_float(p);
        if (!decoded || channels < 3) {
            return {nullptr, 0, 0};
        }
        auto* out = static_cast<float*>(std::malloc(sizeof(float) * static_cast<size_t>(width) * height * 3));
        if (!out) {
            free_image_float(decoded);
            throw std::bad_alloc();
        }
        for (size_t i = 0, n = static_cast<size_t>(width) * height; i < n; ++i) {
            out[i * 3 + 0] = decoded[i * channels + 0];
            out[i * 3 + 1] = decoded[i * channels + 1];
            out[i * 3 + 2] = decoded[i * channels + 2];
        }
        free_image_float(decoded);
        return {out, width, height};
    }

    void free_image_float(float* img) { std::free(img); }

    std::tuple<float*, int, int, int> load_image_float(const std::filesystem::path& p) {
        if (p.extension() == ".lfsenv") {
            // Canonical gallery background: magic, little-endian width/height,
            // then top-to-bottom RGB float32. No filenames or image metadata.
            static_assert(std::endian::native == std::endian::little);
            std::ifstream input(lfs::core::native_fs::native_path(p), std::ios::binary | std::ios::ate);
            const auto size = input.tellg();
            input.seekg(0);
            std::array<char, 8> magic{};
            uint32_t width = 0, height = 0;
            input.read(magic.data(), magic.size());
            input.read(reinterpret_cast<char*>(&width), sizeof(width));
            input.read(reinterpret_cast<char*>(&height), sizeof(height));
            const uint64_t pixels = uint64_t(width) * height;
            if (!input || std::memcmp(magic.data(), "LFSENV1\0", 8) != 0 ||
                width == 0 || height == 0 || width > 8192 || height > 8192 ||
                pixels > 8'388'608 || size != static_cast<std::streamoff>(16 + pixels * 12))
                return {nullptr, 0, 0, 0};
            auto* data = static_cast<float*>(std::malloc(pixels * 12));
            if (!data)
                throw std::bad_alloc();
            input.read(reinterpret_cast<char*>(data), pixels * 12);
            if (!input || !std::all_of(data, data + pixels * 3, [](float x) { return std::isfinite(x); })) {
                std::free(data);
                return {nullptr, 0, 0, 0};
            }
            return {data, static_cast<int>(width), static_cast<int>(height), 3};
        }
        if (p.extension() == ".hdr") {
            image_codecs::DecodeTarget target{3, image_codecs::SampleType::Float32,
                                              nullptr, allocate_image_buffer, nullptr};
            image_codecs::Probe decoded;
            std::string error;
            if (image_codecs::decode_to_buffer(p, target, decoded, error))
                return {static_cast<float*>(target.data), decoded.width, decoded.height, decoded.channels};
            if (target.data)
                std::free(target.data);
        }
        image_codecs::Probe probe;
        std::string error;
        if (image_codecs::probe(p, probe, error) && probe.channels > 0) {
            image_codecs::DecodeTarget target{probe.channels, image_codecs::SampleType::Float32,
                                              nullptr, allocate_image_buffer, nullptr};
            image_codecs::Probe decoded;
            if (image_codecs::decode_to_buffer(p, target, decoded, error))
                return {static_cast<float*>(target.data), decoded.width, decoded.height, decoded.channels};
            if (target.data)
                std::free(target.data);
        }
        image_codecs::Image decoded;
        if (!image_codecs::decode(p, decoded, error)) {
            LOG_ERROR("load_image_float: failed to read {}{}", lfs::core::path_to_utf8(p),
                      error.empty() ? "" : ": " + error);
            return {nullptr, 0, 0, 0};
        }
        const size_t values = static_cast<size_t>(decoded.width) * decoded.height * decoded.channels;
        auto* output = static_cast<float*>(std::malloc(values * sizeof(float)));
        if (!output)
            throw std::bad_alloc();
        if (decoded.sample_type == image_codecs::SampleType::Float32) {
            std::memcpy(output, decoded.data.data(), values * sizeof(float));
        } else if (decoded.sample_type == image_codecs::SampleType::UInt16) {
            const auto* input = reinterpret_cast<const uint16_t*>(decoded.data.data());
            for (size_t i = 0; i < values; ++i)
                output[i] = static_cast<float>(input[i]) / 65535.0f;
        } else {
            for (size_t i = 0; i < values; ++i)
                output[i] = static_cast<float>(decoded.data[i]) / 255.0f;
        }
        return {output, decoded.width, decoded.height, decoded.channels};
    }

    void resample_bilinear_f32(const float* src, const int sw, const int sh, const int channels,
                               float* dst, const int dw, const int dh) {
        if (!src || !dst || sw <= 0 || sh <= 0 || channels <= 0 || dw <= 0 || dh <= 0)
            return;
        for (int y = 0; y < dh; ++y) {
            const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(sh) / dh - 0.5f;
            const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, sh - 1);
            const int y1 = std::min(y0 + 1, sh - 1);
            const float fy = sy - std::floor(sy);
            for (int x = 0; x < dw; ++x) {
                const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(sw) / dw - 0.5f;
                const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, sw - 1);
                const int x1 = std::min(x0 + 1, sw - 1);
                const float fx = sx - std::floor(sx);
                for (int c = 0; c < channels; ++c) {
                    const float top = src[(static_cast<size_t>(y0) * sw + x0) * channels + c] * (1.0f - fx) +
                                      src[(static_cast<size_t>(y0) * sw + x1) * channels + c] * fx;
                    const float bottom = src[(static_cast<size_t>(y1) * sw + x0) * channels + c] * (1.0f - fx) +
                                         src[(static_cast<size_t>(y1) * sw + x1) * channels + c] * fx;
                    dst[(static_cast<size_t>(y) * dw + x) * channels + c] = top * (1.0f - fy) + bottom * fy;
                }
            }
        }
    }

    bool save_png(const std::filesystem::path& p, const void* data, const int w, const int h,
                  const int channels, const int bit_depth, const int compression_level) {
        std::string error;
        return image_codecs::write_png(p, data, w, h, channels, bit_depth, compression_level, {}, error);
    }

    bool save_jpeg(const std::filesystem::path& p, const uint8_t* data, const int w, const int h,
                   const int channels, const int quality, const bool full_chroma) {
        std::string error;
        return image_codecs::write_jpeg(p, data, w, h, channels, quality, {}, error, full_chroma);
    }

    float image_quantization_step(const std::filesystem::path& p) {
        image_codecs::Probe probe;
        std::string error;
        if (!image_codecs::probe(p, probe, error))
            return 0.0f;
        if (probe.sample_type == image_codecs::SampleType::UInt16)
            return 1.0f / 65535.0f;
        if (probe.sample_type == image_codecs::SampleType::UInt8)
            return 1.0f / 255.0f;
        return 0.0f;
    }

    namespace {
        void flip_normal_prior_yz(float* ys, float* zs,
                                  const size_t pixel_count, const size_t stride) {
            for (size_t i = 0; i < pixel_count; ++i) {
                ys[i * stride] = -ys[i * stride];
                zs[i * stride] = -zs[i * stride];
            }
        }

        void transform_normal_world_to_camera(float& x, float& y, float& z, const std::array<float, 9>& w2c) {
            const float wx = x;
            const float wy = y;
            const float wz = z;
            x = w2c[0] * wx + w2c[1] * wy + w2c[2] * wz;
            y = w2c[3] * wx + w2c[4] * wy + w2c[5] * wz;
            z = w2c[6] * wx + w2c[7] * wy + w2c[8] * wz;
        }
    } // namespace

    void flip_normal_prior_yz_chw(float* data, const size_t pixel_count) {
        flip_normal_prior_yz(data + pixel_count, data + 2 * pixel_count, pixel_count, 1);
    }

    void transform_normal_prior_world_to_camera_chw(
        float* data, const size_t pixel_count, const std::array<float, 9>& w2c) {
        float* const xs = data;
        float* const ys = data + pixel_count;
        float* const zs = data + 2 * pixel_count;
        for (size_t i = 0; i < pixel_count; ++i) {
            transform_normal_world_to_camera(xs[i], ys[i], zs[i], w2c);
        }
    }

    float srgb_encoding_to_linear(const float v) {
        return color::srgbToLinear(v);
    }

    void srgb_normal_prior_to_linear_chw(float* data, const size_t value_count) {
        for (size_t i = 0; i < value_count; ++i) {
            const float encoded = data[i] * 0.5f + 0.5f;
            data[i] = srgb_encoding_to_linear(encoded) * 2.0f - 1.0f;
        }
    }

    std::vector<NormalPriorSample> sample_normal_prior_pixels(
        const std::filesystem::path& p, const size_t max_samples) {
        auto [pixels, width, height, channels] = load_image_float(p);
        if (!pixels || channels < 3 || width <= 0 || height <= 0 || max_samples == 0) {
            free_image_float(pixels);
            return {};
        }
        const size_t pixel_count = static_cast<size_t>(width) * height;
        const size_t stride = std::max<size_t>(1, pixel_count / max_samples);
        const float inv_width = 1.0f / static_cast<float>(width);
        const float inv_height = 1.0f / static_cast<float>(height);
        std::vector<NormalPriorSample> samples;
        samples.reserve(pixel_count / stride + 1);
        for (size_t i = 0; i < pixel_count; i += stride) {
            const size_t x = i % static_cast<size_t>(width);
            const size_t y = i / static_cast<size_t>(width);
            samples.push_back(NormalPriorSample{
                (static_cast<float>(x) + 0.5f) * inv_width,
                (static_cast<float>(y) + 0.5f) * inv_height,
                pixels[i * channels],
                pixels[i * channels + 1],
                pixels[i * channels + 2]});
        }
        free_image_float(pixels);
        return samples;
    }

    bool save_img_data(const std::filesystem::path& p, const std::tuple<unsigned char*, int, int, int>& image_data) {
        auto [data, width, height, channels] = image_data;

        if (!data || width <= 0 || height <= 0 || channels <= 0) {
            return false;
        }

        std::string error;
        return image_codecs::write_image_u8(p, data, width, height, channels, 95, {}, error);
    }

} // namespace lfs::core

namespace lfs::core::image_io {

    namespace {
        std::atomic<BatchImageSaver*> g_batch_image_saver{nullptr};
    }

    BatchImageSaver& BatchImageSaver::instance() {
        static BatchImageSaver instance;
        return instance;
    }

    BatchImageSaver* BatchImageSaver::try_instance() {
        return g_batch_image_saver.load(std::memory_order_acquire);
    }

    void BatchImageSaver::wait_all_if_initialized() {
        if (auto* saver = try_instance()) {
            saver->wait_all();
        }
    }

    BatchImageSaver::BatchImageSaver(size_t num_workers)
        : num_workers_(std::max(size_t(1), std::min(num_workers, std::min(size_t(8), size_t(std::thread::hardware_concurrency()))))),
          max_pending_tasks_(num_workers_) {

        g_batch_image_saver.store(this, std::memory_order_release);
        LOG_INFO("[BatchImageSaver] Starting with {} worker threads (max pending tasks: {})", num_workers_, max_pending_tasks_);
        for (size_t i = 0; i < num_workers_; ++i) {
            workers_.emplace_back(&BatchImageSaver::worker_thread, this);
        }
    }

    BatchImageSaver::~BatchImageSaver() {
        shutdown();
        g_batch_image_saver.store(nullptr, std::memory_order_release);
    }

    void BatchImageSaver::shutdown() {
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            if (stop_)
                return;
            stop_ = true;
            LOG_INFO("[BatchImageSaver] Shutting down...");
        }
        cv_.notify_all();
        cv_space_.notify_all();

        for (auto& w : workers_)
            if (w.joinable())
                w.join();

        while (!task_queue_.empty()) {
            process_task(task_queue_.front());
            task_queue_.pop();
        }
        LOG_INFO("[BatchImageSaver] Shutdown complete");
    }

    void BatchImageSaver::queue_save(const std::filesystem::path& path, lfs::core::Tensor image,
                                     const std::optional<std::string>& metadata_comment) {
        if (!enabled_) {
            lfs::core::save_image(path, image, metadata_comment);
            return;
        }
        SaveTask t;
        t.path = path;
        t.images.push_back(prepare_image_for_write(std::move(image)));
        t.metadata_comment = metadata_comment;
        enqueue_task(std::move(t));
    }

    void BatchImageSaver::queue_save_multiple(const std::filesystem::path& path,
                                              const std::vector<lfs::core::Tensor>& images,
                                              bool horizontal,
                                              int separator_width,
                                              const std::optional<std::string>& metadata_comment) {
        if (!enabled_) {
            lfs::core::save_image(path, images, horizontal, separator_width, metadata_comment);
            return;
        }
        SaveTask t;
        t.path = path;
        t.images.push_back(prepare_image_grid_for_write(images, horizontal, separator_width));
        t.metadata_comment = metadata_comment;
        enqueue_task(std::move(t));
    }

    void BatchImageSaver::wait_all() {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        cv_finished_.wait(lock, [this] { return task_queue_.empty() && active_tasks_ == 0; });
    }

    void BatchImageSaver::worker_thread() {
        while (true) {
            SaveTask t;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                cv_.wait(lock, [this] { return stop_ || !task_queue_.empty(); });
                if (stop_ && task_queue_.empty())
                    break;
                if (task_queue_.empty())
                    continue;
                t = std::move(task_queue_.front());
                task_queue_.pop();
            }
            process_task(t);
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                active_tasks_--;
            }
            cv_space_.notify_all();
            cv_finished_.notify_all();
        }
    }

    void BatchImageSaver::process_task(const SaveTask& t) {
        try {
            assert(!t.images.empty());
            write_prepared_image(t.path, t.images[0], DEFAULT_JPEG_QUALITY, t.metadata_comment);
        } catch (const std::exception& e) {
            LOG_ERROR("[BatchImageSaver] Error saving {}: {}", lfs::core::path_to_utf8(t.path), e.what());
        }
    }

    void BatchImageSaver::enqueue_task(SaveTask task) {
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            cv_space_.wait(lock, [this] {
                return stop_ || (task_queue_.size() + active_tasks_) < max_pending_tasks_;
            });
            if (stop_) {
                assert(!task.images.empty());
                write_prepared_image(task.path, task.images[0], DEFAULT_JPEG_QUALITY, task.metadata_comment);
                return;
            }
            task_queue_.push(std::move(task));
            active_tasks_++;
        }
        cv_.notify_one();
    }
} // namespace lfs::core::image_io
