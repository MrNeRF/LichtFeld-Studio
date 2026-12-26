/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "sogs.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/error_reporter.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/sh_value_quant_kernels.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#include "core/tensor_export.hpp"
#include "core/tensor_sh.hpp"
#include "cuda/emeans.hpp"
#if LFS_HAS_CUDA
#include "core/tensor_cuda_interop.hpp"
#include "cuda/sog_pack.hpp"
#endif
#include "formats/archive_member_names.hpp"
#include "io/atomic_output.hpp"
#include "io/error.hpp"
#include "sog_quantization.hpp"
#include <algorithm>
#include <archive.h>
#include <archive_entry.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>
#include <tbb/parallel_for.h>
#include <tbb/task_group.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <webp/decode.h>
#include <webp/encode.h>

namespace lfs::io {

    // Import types from lfs::core for convenience
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::SplatData;
    using lfs::core::Tensor;

    namespace {

#ifdef _WIN32
        using ssize_t = std::ptrdiff_t;
#endif

        // Identity layout matching the exporter
        int identity_layout(int index, [[maybe_unused]] int width) {
            return index;
        }

        // SH coefficient counts per degree (degree 4 supported on v3 read via truncation to SH3)
        constexpr int SH_COEFFS[] = {0, 3, 8, 15, 24};
        constexpr int MAX_SH_PALETTE_V2 = 65'536;
        constexpr int MAX_SH_PALETTE_V3 = 262'144; // 64 * 4096 (24-bit labels)

        // Bound allocations derived from untrusted SOG metadata.
        constexpr size_t MAX_SOG_SPLATS = 100'000'000;
        constexpr size_t MAX_DECODED_IMAGE_BYTES = 2ULL * 1024 * 1024 * 1024;
        constexpr size_t MAX_TOTAL_DECODED_BYTES = 8ULL * 1024 * 1024 * 1024;
        constexpr size_t MAX_RECONSTRUCTION_BYTES = 8ULL * 1024 * 1024 * 1024;
        constexpr size_t MAX_ARCHIVE_ENTRIES = 128;
        constexpr size_t MAX_CODEBOOK_SIZE = 256;

        struct DecodedImage {
            std::unique_ptr<uint8_t[]> rgba;
            size_t rgba_size = 0;
            int width = 0;
            int height = 0;
        };

        struct EncodedImage {
            std::unique_ptr<uint8_t[]> data;
            size_t size = 0;
        };

        using DecodedImages = std::unordered_map<std::string, DecodedImage>;
        using EncodedImages = std::unordered_map<std::string, EncodedImage>;

        std::expected<size_t, std::string> checked_product(
            const size_t lhs,
            const size_t rhs,
            const std::string_view description) {
            if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
                return std::unexpected(std::format("SOG {} size overflows", description));
            }
            return lhs * rhs;
        }

        using sog::inverse_log_transform;
        using sog::unpack_quaternion;

        std::expected<DecodedImage, std::string> decode_webp(
            const uint8_t* data, const size_t size) {

            if (!data || size == 0) {
                return std::unexpected("Invalid WebP data");
            }
            if (size > MAX_ENCODED_IMAGE_BYTES) {
                return std::unexpected(std::format(
                    "Encoded WebP exceeds the {} byte SOG limit", MAX_ENCODED_IMAGE_BYTES));
            }

            // Get image info
            int width = 0;
            int height = 0;
            if (!WebPGetInfo(data, size, &width, &height)) {
                return std::unexpected("Failed to get WebP info");
            }
            if (width <= 0 || height <= 0) {
                return std::unexpected("WebP has invalid dimensions");
            }

            const auto pixel_count = checked_product(
                static_cast<size_t>(width), static_cast<size_t>(height), "image pixel");
            if (!pixel_count) {
                return std::unexpected(pixel_count.error());
            }
            const auto decoded_bytes = checked_product(*pixel_count, 4, "decoded image");
            if (!decoded_bytes) {
                return std::unexpected(decoded_bytes.error());
            }
            if (*decoded_bytes > MAX_DECODED_IMAGE_BYTES) {
                return std::unexpected(std::format(
                    "Decoded WebP exceeds the {} byte SOG limit", MAX_DECODED_IMAGE_BYTES));
            }

            DecodedImage image{
                .rgba = std::make_unique_for_overwrite<uint8_t[]>(*decoded_bytes),
                .rgba_size = *decoded_bytes,
                .width = width,
                .height = height};
            if (!WebPDecodeRGBAInto(data,
                                    size,
                                    image.rgba.get(),
                                    image.rgba_size,
                                    width * 4)) {
                return std::unexpected("Failed to decode WebP image");
            }

            return image;
        }

        struct SogMetadata {
            int version = 0;
            int count = 0;
            int width = 0;
            int height = 0;
            bool antialiased = false;

            // Position bounds
            std::vector<float> means_mins;
            std::vector<float> means_maxs;
            std::vector<std::string> means_files;

            // Scale codebook
            std::vector<float> scales_codebook;
            std::vector<std::string> scales_files;

            // Quaternion files
            std::vector<std::string> quats_files;

            // Color codebook
            std::vector<float> sh0_codebook;
            std::vector<std::string> sh0_files;

            // Optional spherical harmonics
            struct SHData {
                std::vector<float> codebook;
                int palette_size = 0;
                int bands = 0;
                int coeffs = 0;
                int source_bands = 0;
                int source_coeffs = 0;
                std::vector<std::string> files;
            };
            std::optional<SHData> shN;
            std::optional<float> opacity_max;
        };

        bool parse_strict_int(
            const nlohmann::json& j,
            const std::string_view field_name,
            int& out,
            std::string& error_out) {
            if (j.is_boolean() || !(j.is_number_integer() || j.is_number_unsigned())) {
                error_out = std::format("SOG field '{}' must be an integer", field_name);
                return false;
            }
            if (j.is_number_unsigned()) {
                const uint64_t val = j.get<uint64_t>();
                if (val > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                    error_out = std::format("SOG field '{}' overflows int32", field_name);
                    return false;
                }
                out = static_cast<int>(val);
                return true;
            }
            const int64_t val = j.get<int64_t>();
            if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max()) {
                error_out = std::format("SOG field '{}' overflows int32", field_name);
                return false;
            }
            out = static_cast<int>(val);
            return true;
        }

        bool parse_float_array(
            const nlohmann::json& j,
            const std::string_view field_name,
            std::vector<float>& out,
            std::string& error_out) {
            if (!j.is_array()) {
                error_out = std::format("SOG field '{}' must be an array", field_name);
                return false;
            }
            out.clear();
            out.reserve(j.size());
            for (const auto& elem : j) {
                if (elem.is_boolean() || !elem.is_number()) {
                    error_out = std::format("SOG field '{}' must contain only numbers", field_name);
                    return false;
                }
                const double val = elem.get<double>();
                if (!std::isfinite(val) || std::abs(val) > static_cast<double>(std::numeric_limits<float>::max())) {
                    error_out = std::format("SOG field '{}' contains a non-finite number", field_name);
                    return false;
                }
                out.push_back(static_cast<float>(val));
            }
            return true;
        }

        std::expected<SogMetadata, std::string> parse_metadata(
            const std::string& json_str) {

            try {
                auto json = nlohmann::json::parse(json_str);
                if (!json.is_object()) {
                    return std::unexpected("SOG metadata root must be a JSON object");
                }
                SogMetadata meta;
                std::string err;

                // Basic fields (strict exact integer parsing)
                if (!parse_strict_int(json.at("version"), "version", meta.version, err))
                    return std::unexpected(err);
                if (!parse_strict_int(json.at("count"), "count", meta.count, err))
                    return std::unexpected(err);

                // Width and height might not be in meta.json (calculated from texture)
                if (json.contains("width") && !parse_strict_int(json["width"], "width", meta.width, err))
                    return std::unexpected(err);
                if (json.contains("height") && !parse_strict_int(json["height"], "height", meta.height, err))
                    return std::unexpected(err);
                if (json.contains("model") && json["model"].is_string()) {
                    const std::string model = json["model"].get<std::string>();
                    std::string lower;
                    lower.reserve(model.size());
                    for (const unsigned char c : model) {
                        lower.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c));
                    }
                    meta.antialiased = (lower == "antialiased");
                }

                // Position bounds
                const auto& means = json.at("means");
                if (!means.is_object())
                    return std::unexpected("SOG 'means' must be an object");
                if (!parse_float_array(means.at("mins"), "means.mins", meta.means_mins, err))
                    return std::unexpected(err);
                if (!parse_float_array(means.at("maxs"), "means.maxs", meta.means_maxs, err))
                    return std::unexpected(err);
                meta.means_files = means.at("files").get<std::vector<std::string>>();

                // Scales
                const auto& scales = json.at("scales");
                if (!scales.is_object())
                    return std::unexpected("SOG 'scales' must be an object");
                if (!parse_float_array(scales.at("codebook"), "scales.codebook", meta.scales_codebook, err))
                    return std::unexpected(err);
                meta.scales_files = scales.at("files").get<std::vector<std::string>>();

                // Quaternions
                const auto& quats = json.at("quats");
                if (!quats.is_object())
                    return std::unexpected("SOG 'quats' must be an object");
                meta.quats_files = quats.at("files").get<std::vector<std::string>>();

                // Colors
                const auto& sh0 = json.at("sh0");
                if (!sh0.is_object())
                    return std::unexpected("SOG 'sh0' must be an object");
                if (!parse_float_array(sh0.at("codebook"), "sh0.codebook", meta.sh0_codebook, err))
                    return std::unexpected(err);
                meta.sh0_files = sh0.at("files").get<std::vector<std::string>>();

                // Optional v3 opacity metadata (strictly validated)
                if (json.contains("opacity")) {
                    if (meta.version < 3 || !json["opacity"].is_object() ||
                        !json["opacity"].contains("max") ||
                        json["opacity"]["max"].is_boolean() ||
                        !json["opacity"]["max"].is_number()) {
                        return std::unexpected("SOG 'opacity' metadata is invalid");
                    }
                    const double op_max = json["opacity"]["max"].get<double>();
                    if (!std::isfinite(op_max) || op_max <= 1.0 ||
                        op_max > static_cast<double>(sog::OPACITY_MAX_V3) + 1e-6) {
                        return std::unexpected("SOG 'opacity.max' must be in (1.0, 1.5625]");
                    }
                    meta.opacity_max = static_cast<float>(op_max);
                }

                // Optional spherical harmonics
                if (json.contains("shN")) {
                    const auto& shN = json.at("shN");
                    if (!shN.is_object())
                        return std::unexpected("SOG 'shN' must be an object");
                    SogMetadata::SHData sh_data;
                    if (!parse_float_array(shN.at("codebook"), "shN.codebook", sh_data.codebook, err))
                        return std::unexpected(err);
                    sh_data.files = shN.at("files").get<std::vector<std::string>>();

                    if (shN.contains("count")) {
                        if (!parse_strict_int(shN["count"], "shN.count", sh_data.palette_size, err))
                            return std::unexpected(err);
                    } else if (meta.version < 3 && shN.contains("palette_size")) {
                        if (!parse_strict_int(shN["palette_size"], "shN.palette_size", sh_data.palette_size, err))
                            return std::unexpected(err);
                    }
                    if (shN.contains("bands") && !parse_strict_int(shN["bands"], "shN.bands", sh_data.bands, err))
                        return std::unexpected(err);
                    if (shN.contains("coeffs") && !parse_strict_int(shN["coeffs"], "shN.coeffs", sh_data.coeffs, err))
                        return std::unexpected(err);

                    meta.shN = sh_data;
                }

                return meta;

            } catch (const std::exception& e) {
                return std::unexpected(std::format("Failed to parse metadata: {}", e.what()));
            }
        }

        std::expected<int, std::string> resolve_sh_degree(
            const SogMetadata::SHData& sh_data,
            const int sog_version) {
            int degree = sh_data.bands;
            if (degree == 0) {
                degree = sh_data.coeffs == 3 ? 1 : sh_data.coeffs == 8 ? 2
                                               : sh_data.coeffs == 15  ? 3
                                               : sh_data.coeffs == 24  ? 4
                                                                       : 0;
            }
            const int max_supported_bands = (sog_version >= 3) ? 4 : 3;
            if (degree < 1 || degree > max_supported_bands) {
                return std::unexpected(std::format(
                    "Unsupported SOG SH degree {} (supported range is 1..{})",
                    degree, max_supported_bands));
            }
            if (sh_data.coeffs != 0 && sh_data.coeffs != SH_COEFFS[degree]) {
                return std::unexpected(std::format(
                    "SOG SH coeff count {} does not match degree {}",
                    sh_data.coeffs,
                    degree));
            }
            return degree;
        }

        std::expected<void, std::string> validate_files(
            const std::vector<std::string>& actual,
            const std::initializer_list<std::string_view> expected,
            const std::string_view field) {
            if (actual.size() != expected.size()) {
                return std::unexpected(std::format(
                    "SOG {} must list exactly {} texture(s)", field, expected.size()));
            }
            size_t index = 0;
            for (const auto name : expected) {
                if (actual[index] != name) {
                    return std::unexpected(std::format(
                        "SOG {} texture {} must be '{}'", field, index, name));
                }
                ++index;
            }
            return {};
        }

        std::expected<void, std::string> validate_codebook(
            const std::vector<float>& codebook,
            const std::string_view field) {
            if (codebook.empty() || codebook.size() > MAX_CODEBOOK_SIZE) {
                return std::unexpected(std::format(
                    "SOG {} codebook must contain 1..{} entries",
                    field,
                    MAX_CODEBOOK_SIZE));
            }
            if (!std::ranges::all_of(codebook, [](const float value) {
                    return std::isfinite(value);
                })) {
                return std::unexpected(std::format(
                    "SOG {} codebook contains a non-finite value", field));
            }
            return {};
        }

        std::expected<void, std::string> validate_metadata(SogMetadata& meta) {
            if (meta.version != 2 && meta.version != 3) {
                return std::unexpected(std::format(
                    "Unsupported SOG version {} (supported versions are 2 and 3)", meta.version));
            }
            if (meta.count <= 0 || static_cast<size_t>(meta.count) > MAX_SOG_SPLATS) {
                return std::unexpected(std::format(
                    "SOG splat count must be in the range 1..{}", MAX_SOG_SPLATS));
            }

            if ((meta.width == 0) != (meta.height == 0) ||
                meta.width < 0 || meta.height < 0) {
                return std::unexpected(
                    "SOG width and height must both be omitted or both be positive");
            }
            if (meta.width == 0) {
                const double count = static_cast<double>(meta.count);
                meta.width = static_cast<int>(std::ceil(std::sqrt(count) / 4.0)) * 4;
                meta.height = static_cast<int>(
                                  std::ceil(count / static_cast<double>(meta.width) / 4.0)) *
                              4;
            }

            const auto pixel_count = checked_product(
                static_cast<size_t>(meta.width),
                static_cast<size_t>(meta.height),
                "texture pixel");
            if (!pixel_count || *pixel_count < static_cast<size_t>(meta.count)) {
                return std::unexpected(pixel_count
                                           ? "SOG texture dimensions cannot hold the declared splat count"
                                           : pixel_count.error());
            }
            const auto texture_bytes = checked_product(*pixel_count, 4, "texture");
            if (!texture_bytes) {
                return std::unexpected(texture_bytes.error());
            }
            if (*texture_bytes > MAX_DECODED_IMAGE_BYTES) {
                return std::unexpected("SOG texture dimensions exceed the decoded image limit");
            }

            if (meta.means_mins.size() != 3 || meta.means_maxs.size() != 3) {
                return std::unexpected("SOG means mins and maxs must each contain three values");
            }
            const float max_finite_log_coordinate =
                std::log(std::numeric_limits<float>::max());
            for (size_t axis = 0; axis < 3; ++axis) {
                const float min_value = meta.means_mins[axis];
                const float max_value = meta.means_maxs[axis];
                if (!std::isfinite(min_value) || !std::isfinite(max_value) ||
                    min_value > max_value ||
                    std::abs(min_value) > max_finite_log_coordinate ||
                    std::abs(max_value) > max_finite_log_coordinate) {
                    return std::unexpected(std::format(
                        "SOG means bounds for axis {} are invalid", axis));
                }
            }

            if (auto result = validate_files(
                    meta.means_files, {"means_l.webp", "means_u.webp"}, "means");
                !result) {
                return result;
            }
            if (auto result = validate_files(
                    meta.scales_files, {"scales.webp"}, "scales");
                !result) {
                return result;
            }
            if (auto result = validate_files(
                    meta.quats_files, {"quats.webp"}, "quats");
                !result) {
                return result;
            }
            if (auto result = validate_files(meta.sh0_files, {"sh0.webp"}, "sh0");
                !result) {
                return result;
            }
            if (auto result = validate_codebook(meta.scales_codebook, "scales"); !result) {
                return result;
            }
            if (auto result = validate_codebook(meta.sh0_codebook, "sh0"); !result) {
                return result;
            }

            if (meta.shN) {
                auto& sh_data = *meta.shN;
                const auto degree = resolve_sh_degree(sh_data, meta.version);
                if (!degree) {
                    return std::unexpected(degree.error());
                }
                sh_data.source_bands = *degree;
                sh_data.source_coeffs = SH_COEFFS[*degree];
                if (*degree == 4) {
                    LOG_WARN("SOG v3 SH degree 4 (24 coeffs) exceeds SH3; truncating higher band to degree 3");
                    sh_data.bands = 3;
                    sh_data.coeffs = SH_COEFFS[3];
                } else {
                    sh_data.bands = *degree;
                    sh_data.coeffs = SH_COEFFS[*degree];
                }

                if (auto result = validate_files(
                        sh_data.files,
                        {"shN_centroids.webp", "shN_labels.webp"},
                        "shN");
                    !result) {
                    return result;
                }
                if (auto result = validate_codebook(sh_data.codebook, "shN"); !result) {
                    return result;
                }
                const int max_palette = (meta.version >= 3) ? MAX_SH_PALETTE_V3 : MAX_SH_PALETTE_V2;
                if (sh_data.palette_size <= 0 || sh_data.palette_size > max_palette ||
                    sh_data.palette_size > meta.count) {
                    return std::unexpected(std::format(
                        "SOG SH palette size must be in 1..{} and not exceed the splat count",
                        max_palette));
                }
            }

            const size_t floats_per_splat =
                14 + (meta.shN ? static_cast<size_t>(meta.shN->coeffs) * 3 : 0);
            const auto reconstruction_floats = checked_product(
                static_cast<size_t>(meta.count),
                floats_per_splat,
                "reconstruction buffer");
            if (!reconstruction_floats) {
                return std::unexpected(reconstruction_floats.error());
            }
            const auto reconstruction_bytes = checked_product(
                *reconstruction_floats,
                sizeof(float),
                "reconstruction buffer");
            if (!reconstruction_bytes ||
                *reconstruction_bytes > MAX_RECONSTRUCTION_BYTES) {
                return std::unexpected(std::format(
                    "SOG reconstruction exceeds the {} byte host-buffer limit",
                    MAX_RECONSTRUCTION_BYTES));
            }

            return {};
        }

        std::expected<const DecodedImage*, std::string> require_image(
            const DecodedImages& images,
            const std::string_view name,
            const int expected_width,
            const int expected_height) {
            const auto it = images.find(std::string(name));
            if (it == images.end()) {
                return std::unexpected(std::format("Missing SOG texture '{}'", name));
            }
            const auto& image = it->second;
            if (image.width != expected_width || image.height != expected_height) {
                return std::unexpected(std::format(
                    "SOG texture '{}' is {}x{}, expected {}x{}",
                    name,
                    image.width,
                    image.height,
                    expected_width,
                    expected_height));
            }
            const auto pixel_count = checked_product(
                static_cast<size_t>(expected_width),
                static_cast<size_t>(expected_height),
                "decoded texture pixel");
            if (!pixel_count) {
                return std::unexpected(pixel_count.error());
            }
            const auto byte_count = checked_product(*pixel_count, 4, "decoded texture");
            if (!byte_count || image.rgba_size != *byte_count) {
                return std::unexpected(std::format(
                    "SOG texture '{}' has an invalid decoded byte count", name));
            }
            return &image;
        }

        std::expected<void, std::string> validate_decoded_payload(
            const SogMetadata& meta,
            const DecodedImages& images) {
            for (const std::string_view name : {
                     "means_l.webp",
                     "means_u.webp",
                     "quats.webp",
                     "scales.webp",
                     "sh0.webp"}) {
                if (auto result = require_image(images, name, meta.width, meta.height); !result) {
                    return std::unexpected(result.error());
                }
            }

            const auto& scales = images.at("scales.webp").rgba;
            const auto& sh0 = images.at("sh0.webp").rgba;
            for (size_t i = 0; i < static_cast<size_t>(meta.count); ++i) {
                const size_t offset = i * 4;
                for (size_t channel = 0; channel < 3; ++channel) {
                    if (scales[offset + channel] >= meta.scales_codebook.size()) {
                        return std::unexpected("SOG scale texture contains an invalid codebook index");
                    }
                    if (sh0[offset + channel] >= meta.sh0_codebook.size()) {
                        return std::unexpected("SOG sh0 texture contains an invalid codebook index");
                    }
                }
            }

            if (meta.shN) {
                const auto& sh_data = *meta.shN;
                const int src_coefficients = sh_data.source_coeffs > 0 ? sh_data.source_coeffs : SH_COEFFS[sh_data.bands];
                const int centroid_width = 64 * src_coefficients;
                const int centroid_height = (sh_data.palette_size + 63) / 64;
                const auto centroids = require_image(
                    images, "shN_centroids.webp", centroid_width, centroid_height);
                if (!centroids) {
                    return std::unexpected(centroids.error());
                }
                const auto labels = require_image(
                    images, "shN_labels.webp", meta.width, meta.height);
                if (!labels) {
                    return std::unexpected(labels.error());
                }

                const auto& centroid_bytes = (*centroids)->rgba;
                for (size_t pixel = 0;
                     pixel < static_cast<size_t>(sh_data.palette_size) * src_coefficients;
                     ++pixel) {
                    for (size_t channel = 0; channel < 3; ++channel) {
                        if (centroid_bytes[pixel * 4 + channel] >= sh_data.codebook.size()) {
                            return std::unexpected(
                                "SOG SH centroid texture contains an invalid codebook index");
                        }
                    }
                }

                const auto& label_bytes = (*labels)->rgba;
                const bool labels_24bit = meta.version >= 3;
                for (size_t i = 0; i < static_cast<size_t>(meta.count); ++i) {
                    const size_t offset = i * 4;
                    const uint32_t label = static_cast<uint32_t>(label_bytes[offset]) |
                                           (static_cast<uint32_t>(label_bytes[offset + 1]) << 8) |
                                           (labels_24bit ? (static_cast<uint32_t>(label_bytes[offset + 2]) << 16) : 0u);
                    if (label >= static_cast<uint32_t>(sh_data.palette_size)) {
                        return std::unexpected("SOG SH label is outside the declared palette");
                    }
                }
            }

            return {};
        }

        Result<DecodedImages> decode_sog_images(
            const SogMetadata& meta,
            const EncodedImages& encoded_images) {
            const std::array<std::string_view, 7> image_names{
                "means_l.webp",
                "means_u.webp",
                "quats.webp",
                "scales.webp",
                "sh0.webp",
                "shN_centroids.webp",
                "shN_labels.webp"};
            const size_t image_count = meta.shN.has_value() ? image_names.size() : 5;
            const bool debug_logging_enabled =
                lfs::core::Logger::get().is_enabled(lfs::core::LogLevel::Debug);
            std::array<std::optional<DecodedImage>, 7> decoded;
            std::array<std::string, 7> errors;
            std::array<double, 7> timings{};

            {
                LOG_TIMER_DEBUG("SOG load: webp decode");
                tbb::task_group tasks;
                for (size_t i = 0; i < image_count; ++i) {
                    tasks.run([&, i] {
                        const auto started = std::chrono::steady_clock::now();
                        const std::string filename(image_names[i]);
                        const auto it = encoded_images.find(filename);
                        if (it == encoded_images.end()) {
                            errors[i] = std::format("Missing SOG texture '{}'", filename);
                        } else {
                            auto result = decode_webp(it->second.data.get(), it->second.size);
                            if (!result) {
                                errors[i] = std::format(
                                    "Failed to decode '{}': {}", filename, result.error());
                            } else {
                                decoded[i] = std::move(*result);
                            }
                        }
                        timings[i] = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - started)
                                         .count();
                    });
                }
                tasks.wait();

                for (size_t i = 0; i < image_count; ++i) {
                    if (!errors[i].empty()) {
                        return make_error(ErrorCode::DECODING_FAILED, errors[i]);
                    }
                }
            }

            if (debug_logging_enabled) {
                std::string timing_fields;
                for (size_t i = 0; i < image_count; ++i) {
                    if (!timing_fields.empty()) {
                        timing_fields += ' ';
                    }
                    timing_fields += std::format(
                        "{}={:.3f}ms", image_names[i], timings[i]);
                }
                LOG_DEBUG("SOG load WebP timings: {}", timing_fields);
            }

            size_t total_decoded_bytes = 0;
            DecodedImages images;
            images.reserve(image_count);
            for (size_t i = 0; i < image_count; ++i) {
                const auto& image = *decoded[i];
                if (total_decoded_bytes > MAX_TOTAL_DECODED_BYTES - image.rgba_size) {
                    return make_error(ErrorCode::RESOURCE_EXHAUSTED, std::format(
                                                                         "Decoded SOG textures exceed the {} byte total limit",
                                                                         MAX_TOTAL_DECODED_BYTES));
                }
                total_decoded_bytes += image.rgba_size;
                images.emplace(std::string(image_names[i]), std::move(*decoded[i]));
            }
            return images;
        }

        std::expected<SplatData, std::string> reconstruct_splat_data(
            const SogMetadata& meta,
            const DecodedImages& images) {

            if (auto result = validate_decoded_payload(meta, images); !result) {
                return std::unexpected(result.error());
            }

            const int num_splats = meta.count;
            const int width = meta.width;
            const int height = meta.height;

            LOG_DEBUG("Reconstructing {} splats from {}x{} textures", num_splats, width, height);

            Tensor host_means;
            Tensor host_scales;
            Tensor host_rotations;
            Tensor host_opacity;
            Tensor host_opacity_linear;
            Tensor host_sh0;
            Tensor host_shN;
            int sh0_dim1 = 1;
            int sh0_dim2 = 3;
            int shN_dim1 = 0;
            int shN_dim2 = 3;

            {
                LOG_TIMER_DEBUG("SOG load: dequant");

                // Create pageable host tensors. They are filled directly by the dequantizer
                // and uploaded once below; this avoids the pinned host allocator for SH3.
                const size_t splat_count = static_cast<size_t>(num_splats);
                host_means = Tensor::empty_pageable_host({splat_count, 3}, DataType::Float32);
                host_scales = Tensor::empty_pageable_host({splat_count, 3}, DataType::Float32);
                host_rotations = Tensor::empty_pageable_host({splat_count, 4}, DataType::Float32);
                host_opacity = Tensor::empty_pageable_host({splat_count, 1}, DataType::Float32);
                float* opacity_linear_ptr = nullptr;
                if (meta.version >= 3) {
                    host_opacity_linear = Tensor::empty_pageable_host({splat_count, 1}, DataType::Float32);
                    opacity_linear_ptr = host_opacity_linear.ptr<float>();
                }

                if (meta.shN.has_value()) {
                    const auto& sh_meta = meta.shN.value();
                    shN_dim1 = SH_COEFFS[sh_meta.bands];
                }

                host_sh0 = Tensor::empty_pageable_host(
                    {splat_count, static_cast<size_t>(sh0_dim1), static_cast<size_t>(sh0_dim2)},
                    DataType::Float32);
                host_shN = Tensor::empty_pageable_host(
                    {splat_count, static_cast<size_t>(shN_dim1), static_cast<size_t>(shN_dim2)},
                    DataType::Float32);

                auto* means_ptr = host_means.ptr<float>();
                auto* scales_ptr = host_scales.ptr<float>();
                auto* rotations_ptr = host_rotations.ptr<float>();
                auto* opacity_ptr = host_opacity.ptr<float>();
                auto* sh0_ptr = host_sh0.ptr<float>();
                auto* shN_ptr = host_shN.ptr<float>();

                // 1. Decode positions from means_l and means_u
                {
                    auto it_l = images.find("means_l.webp");
                    auto it_u = images.find("means_u.webp");

                    if (it_l == images.end() || it_u == images.end()) {
                        return std::unexpected("Missing position textures");
                    }

                    const auto& means_l = it_l->second.rgba;
                    const auto& means_u = it_u->second.rgba;

                    tbb::parallel_for(size_t{0}, splat_count, [&](const size_t index) {
                        const int i = static_cast<int>(index);
                        int ti = identity_layout(i, width) * 4;

                        // Reconstruct 16-bit values
                        uint16_t x16 = means_l[ti + 0] | (means_u[ti + 0] << 8);
                        uint16_t y16 = means_l[ti + 1] | (means_u[ti + 1] << 8);
                        uint16_t z16 = means_l[ti + 2] | (means_u[ti + 2] << 8);

                        // Normalize and inverse transform
                        float x_norm = x16 / 65535.0f;
                        float y_norm = y16 / 65535.0f;
                        float z_norm = z16 / 65535.0f;

                        float x_log = x_norm * (meta.means_maxs[0] - meta.means_mins[0]) + meta.means_mins[0];
                        float y_log = y_norm * (meta.means_maxs[1] - meta.means_mins[1]) + meta.means_mins[1];
                        float z_log = z_norm * (meta.means_maxs[2] - meta.means_mins[2]) + meta.means_mins[2];

                        means_ptr[i * 3 + 0] = inverse_log_transform(x_log);
                        means_ptr[i * 3 + 1] = inverse_log_transform(y_log);
                        means_ptr[i * 3 + 2] = inverse_log_transform(z_log);
                    });
                }

                // 2. Decode quaternions
                {
                    auto it = images.find("quats.webp");
                    if (it == images.end()) {
                        return std::unexpected("Missing quaternion texture");
                    }

                    const auto& quats = it->second.rgba;
                    const bool expmap_quats = meta.version >= 3;

                    tbb::parallel_for(size_t{0}, splat_count, [&](const size_t index) {
                        const int i = static_cast<int>(index);
                        int ti = identity_layout(i, width) * 4;

                        const auto quat = expmap_quats
                                              ? sog::decode_quat_expmap(
                                                    quats[ti + 0], quats[ti + 1], quats[ti + 2])
                                              : unpack_quaternion(
                                                    quats[ti + 0], quats[ti + 1], quats[ti + 2], quats[ti + 3]);

                        // Both decoders return [x, y, z, w]
                        // Store as [w, x, y, z] for SplatData format
                        rotations_ptr[i * 4 + 0] = quat[3]; // w
                        rotations_ptr[i * 4 + 1] = quat[0]; // x
                        rotations_ptr[i * 4 + 2] = quat[1]; // y
                        rotations_ptr[i * 4 + 3] = quat[2]; // z
                    });
                }

                // 3. Decode scales
                {
                    auto it = images.find("scales.webp");
                    if (it == images.end()) {
                        return std::unexpected("Missing scales texture");
                    }

                    const auto& scales_img = it->second.rgba;

                    tbb::parallel_for(size_t{0}, splat_count, [&](const size_t index) {
                        const int i = static_cast<int>(index);
                        int ti = identity_layout(i, width) * 4;

                        // Get indices and validate
                        uint8_t idx0 = scales_img[ti + 0];
                        uint8_t idx1 = scales_img[ti + 1];
                        uint8_t idx2 = scales_img[ti + 2];

                        // Look up from codebook (already in log space)
                        scales_ptr[i * 3 + 0] = meta.scales_codebook[idx0];
                        scales_ptr[i * 3 + 1] = meta.scales_codebook[idx1];
                        scales_ptr[i * 3 + 2] = meta.scales_codebook[idx2];
                    });
                }

                // 4. Decode colors and opacity
                {
                    auto it = images.find("sh0.webp");
                    if (it == images.end()) {
                        return std::unexpected("Missing color texture");
                    }

                    const auto& sh0_img = it->second.rgba;

                    tbb::parallel_for(size_t{0}, splat_count, [&](const size_t index) {
                        const int i = static_cast<int>(index);
                        int ti = identity_layout(i, width) * 4;

                        // Get indices and validate
                        uint8_t idx0 = sh0_img[ti + 0];
                        uint8_t idx1 = sh0_img[ti + 1];
                        uint8_t idx2 = sh0_img[ti + 2];

                        // Look up colors from codebook
                        sh0_ptr[i * sh0_dim1 * sh0_dim2 + 0] = meta.sh0_codebook[idx0];
                        sh0_ptr[i * sh0_dim1 * sh0_dim2 + 1] = meta.sh0_codebook[idx1];
                        sh0_ptr[i * sh0_dim1 * sh0_dim2 + 2] = meta.sh0_codebook[idx2];

                        // Decode opacity (inverse sigmoid for training/rendering + true linear for v3 round-trip)
                        const uint8_t alpha = sh0_img[ti + 3];
                        float opacity_norm = 0.0f;
                        if (meta.version >= 3) {
                            opacity_norm = sog::decode_opacity_v3(alpha);
                            if (opacity_linear_ptr != nullptr) {
                                opacity_linear_ptr[i] = opacity_norm;
                            }
                        } else {
                            // Alpha=1 encodes opacity=0 in legacy v2 (prevents WebP discarding RGB)
                            opacity_norm = (alpha <= 1) ? 1e-5f : alpha / 255.0f;
                        }
                        opacity_norm = std::clamp(opacity_norm, 1e-5f, 1.0f - 1e-5f);
                        opacity_ptr[i] = std::log(opacity_norm / (1.0f - opacity_norm));
                    });
                }

                // 5. Decode spherical harmonics if present
                if (meta.shN.has_value() && shN_dim1 > 0) {
                    const auto& sh_meta = meta.shN.value();

                    auto it_centroids = images.find("shN_centroids.webp");
                    auto it_labels = images.find("shN_labels.webp");

                    if (it_centroids != images.end() && it_labels != images.end()) {
                        const auto& centroids_img = it_centroids->second.rgba;
                        const auto& labels_img = it_labels->second.rgba;

                        // Determine SH configuration (source_coeffs may be 24 for v3 band-4 truncated to 15)
                        const int dst_coeffs = SH_COEFFS[sh_meta.bands];
                        const int src_coeffs = sh_meta.source_coeffs > 0 ? sh_meta.source_coeffs : dst_coeffs;
                        const int palette_size = sh_meta.palette_size;
                        const bool labels_24bit = meta.version >= 3;

                        LOG_DEBUG("Decoding SH: degree={}, dst_coeffs={}, src_coeffs={}, palette_size={}",
                                  sh_meta.bands, dst_coeffs, src_coeffs, palette_size);

                        // Decode centroids from texture (copy first dst_coeffs out of src_coeffs per palette entry)
                        auto centroids = std::make_unique_for_overwrite<float[]>(
                            static_cast<size_t>(palette_size) * dst_coeffs * 3);
                        for (int i = 0; i < palette_size; ++i) {
                            for (int j = 0; j < dst_coeffs; ++j) {
                                const size_t pixel_idx = static_cast<size_t>(i) * src_coeffs + j;

                                for (int c = 0; c < 3; ++c) {
                                    uint8_t idx = centroids_img[pixel_idx * 4 + c];

                                    if (idx >= sh_meta.codebook.size()) {
                                        LOG_ERROR("SH codebook index out of bounds: {} (codebook size: {})",
                                                  idx, sh_meta.codebook.size());
                                        return std::unexpected("Invalid SH codebook index");
                                    }

                                    const int coeff_idx = j + c * dst_coeffs;
                                    centroids[(static_cast<size_t>(i) * dst_coeffs * 3) + coeff_idx] =
                                        sh_meta.codebook[idx];
                                }
                            }
                        }

                        // Apply labels (24-bit in v3, 16-bit in v2)
                        tbb::parallel_for(size_t{0}, splat_count, [&](const size_t index) {
                            const int i = static_cast<int>(index);
                            int ti = identity_layout(i, width) * 4;

                            const uint32_t label = static_cast<uint32_t>(labels_img[ti + 0]) |
                                                   (static_cast<uint32_t>(labels_img[ti + 1]) << 8) |
                                                   (labels_24bit ? (static_cast<uint32_t>(labels_img[ti + 2]) << 16) : 0u);

                            if (label < static_cast<uint32_t>(palette_size)) {
                                for (int c = 0; c < 3; ++c) {
                                    for (int j = 0; j < dst_coeffs; ++j) {
                                        shN_ptr[i * shN_dim1 * shN_dim2 + j * shN_dim2 + c] =
                                            centroids[(static_cast<size_t>(label) * dst_coeffs * 3) +
                                                      j + c * dst_coeffs];
                                    }
                                }
                            }
                        });
                    }
                }
            }

            Tensor means;
            Tensor scales;
            Tensor rotations;
            Tensor opacity;
            Tensor opacity_linear;
            Tensor sh0;
            Tensor shN;

            {
                LOG_TIMER_DEBUG("SOG load: upload");
                means = host_means.gpu();
                scales = host_scales.gpu();
                rotations = host_rotations.gpu();
                opacity = host_opacity.gpu();
                if (host_opacity_linear.is_valid()) {
                    opacity_linear = host_opacity_linear.gpu();
                }
                sh0 = host_sh0.gpu();
                shN = host_shN.gpu();
            }

            // Calculate SH degree
            int sh_degree = meta.shN.has_value() ? meta.shN->bands : 0;

            std::optional<SplatData> splat_data;
            {
                LOG_TIMER_DEBUG("SOG load: splat build");
                splat_data.emplace(
                    sh_degree,
                    std::move(means),
                    std::move(sh0),
                    std::move(shN),
                    std::move(scales),
                    std::move(rotations),
                    std::move(opacity),
                    1.0f); // scene_scale
                if (opacity_linear.is_valid()) {
                    splat_data->set_opacity_linear(std::move(opacity_linear));
                }
                splat_data->set_antialiased(meta.antialiased);
            }

            LOG_INFO("Successfully reconstructed {} splats", num_splats);

            return std::move(*splat_data);
        }

        std::expected<SplatData, std::string> read_sog_bundle(
            const std::filesystem::path& path,
            std::optional<std::vector<uint8_t>>* license_bytes) {

            LOG_INFO("Reading SOG bundle: {}", lfs::core::path_to_utf8(path));

            std::string metadata_json;
            EncodedImages encoded_images;
            std::unordered_set<std::string> seen_entries;
            {
                LOG_TIMER_DEBUG("SOG load: archive read");

                std::error_code file_error;
                const uintmax_t archive_size = lfs::core::native_fs::file_size(path, file_error);
                if (file_error) {
                    return std::unexpected(std::format(
                        "Failed to inspect SOG archive: {}", file_error.message()));
                }
                if (archive_size > MAX_ARCHIVE_BYTES ||
                    archive_size > std::numeric_limits<size_t>::max()) {
                    return std::unexpected(std::format(
                        "SOG archive exceeds the {} byte limit", MAX_ARCHIVE_BYTES));
                }

                std::ifstream archive_file;
                if (!lfs::core::open_file_for_read(path, std::ios::binary, archive_file)) {
                    return std::unexpected("Failed to open SOG archive");
                }
                auto archive_data = std::make_unique_for_overwrite<uint8_t[]>(
                    static_cast<size_t>(archive_size));
                if (!archive_file.read(
                        reinterpret_cast<char*>(archive_data.get()),
                        static_cast<std::streamsize>(archive_size))) {
                    return std::unexpected("Failed to read complete SOG archive");
                }

                struct ArchiveReadDeleter {
                    void operator()(struct archive* value) const {
                        if (value) {
                            archive_read_free(value);
                        }
                    }
                };
                std::unique_ptr<struct archive, ArchiveReadDeleter> archive_reader(
                    archive_read_new());
                if (!archive_reader) {
                    return std::unexpected("Failed to allocate SOG archive reader");
                }
                struct archive* const a = archive_reader.get();
                if (archive_read_support_format_zip(a) != ARCHIVE_OK ||
                    archive_read_support_filter_all(a) != ARCHIVE_OK) {
                    const char* detail = archive_error_string(a);
                    return std::unexpected(std::format(
                        "Failed to configure SOG archive reader: {}",
                        detail ? detail : "unknown error"));
                }

                const int result = archive_read_open_memory(
                    a, archive_data.get(), static_cast<size_t>(archive_size));
                if (result != ARCHIVE_OK) {
                    const char* detail = archive_error_string(a);
                    return std::unexpected(std::format(
                        "Failed to open archive: {}",
                        detail ? detail : "unknown error"));
                }

                struct archive_entry* entry;
                size_t entry_count = 0;
                size_t total_entry_bytes = 0;
                int header_result = ARCHIVE_OK;
                while ((header_result = archive_read_next_header(a, &entry)) == ARCHIVE_OK) {
                    if (++entry_count > MAX_ARCHIVE_ENTRIES) {
                        return std::unexpected(std::format(
                            "SOG archive contains more than {} entries", MAX_ARCHIVE_ENTRIES));
                    }
                    const char* const pathname = archive_member_name(entry);
                    if (!pathname) {
                        return std::unexpected("SOG archive entry has no valid pathname");
                    }
                    const std::string filename(pathname);

                    if (!archive_entry_size_is_set(entry)) {
                        return std::unexpected(std::format(
                            "SOG archive entry '{}' has no declared size", filename));
                    }
                    const la_int64_t signed_size = archive_entry_size(entry);
                    if (signed_size < 0 ||
                        static_cast<uint64_t>(signed_size) > std::numeric_limits<size_t>::max()) {
                        return std::unexpected(std::format(
                            "SOG archive entry '{}' has an invalid size", filename));
                    }
                    const size_t size = static_cast<size_t>(signed_size);
                    if (size > MAX_ENCODED_IMAGE_BYTES) {
                        return std::unexpected(std::format(
                            "SOG archive entry '{}' exceeds the {} byte limit",
                            filename,
                            MAX_ENCODED_IMAGE_BYTES));
                    }
                    if (total_entry_bytes > MAX_ARCHIVE_BYTES - size) {
                        return std::unexpected(std::format(
                            "SOG archive entries exceed the {} byte limit",
                            MAX_ARCHIVE_BYTES));
                    }
                    total_entry_bytes += size;

                    const bool is_metadata = filename == "meta.json";
                    const bool is_image = filename == "means_l.webp" ||
                                          filename == "means_u.webp" ||
                                          filename == "scales.webp" ||
                                          filename == "quats.webp" ||
                                          filename == "sh0.webp" ||
                                          filename == "shN_centroids.webp" ||
                                          filename == "shN_labels.webp";
                    const bool is_license = license_bytes && !license_bytes->has_value() &&
                                            is_sog_license_member(filename) && size <= 64 * 1024;
                    if (!is_metadata && !is_image && !is_license) {
                        if (archive_read_data_skip(a) != ARCHIVE_OK) {
                            const char* detail = archive_error_string(a);
                            return std::unexpected(std::format(
                                "Failed to skip SOG archive entry '{}': {}",
                                filename,
                                detail ? detail : "unknown error"));
                        }
                        continue;
                    }
                    if (!seen_entries.emplace(filename).second) {
                        return std::unexpected(std::format(
                            "SOG archive contains duplicate entry '{}'", filename));
                    }
                    if (is_metadata && size > MAX_METADATA_BYTES) {
                        return std::unexpected(std::format(
                            "SOG metadata exceeds the {} byte limit", MAX_METADATA_BYTES));
                    }

                    LOG_DEBUG("Reading {} ({} bytes)", filename, size);
                    auto data = std::make_unique_for_overwrite<uint8_t[]>(size);
                    size_t offset = 0;
                    while (offset < size) {
                        const ssize_t bytes_read = archive_read_data(
                            a, data.get() + offset, size - offset);
                        if (bytes_read <= 0) {
                            const char* detail = archive_error_string(a);
                            return std::unexpected(std::format(
                                "Failed to read '{}' from SOG archive: {}",
                                filename,
                                detail ? detail : "truncated entry"));
                        }
                        offset += static_cast<size_t>(bytes_read);
                    }

                    if (is_metadata) {
                        metadata_json.assign(reinterpret_cast<const char*>(data.get()), size);
                    } else if (is_license) {
                        license_bytes->emplace();
                        if (size)
                            license_bytes->value().assign(data.get(), data.get() + size);
                    } else {
                        encoded_images.emplace(
                            filename, EncodedImage{std::move(data), size});
                    }
                }
                if (header_result != ARCHIVE_EOF) {
                    const char* detail = archive_error_string(a);
                    return std::unexpected(std::format(
                        "Failed while reading SOG archive headers: {}",
                        detail ? detail : "unknown error"));
                }
            }

            if (metadata_json.empty()) {
                return std::unexpected("Missing meta.json in archive");
            }

            SogMetadata meta;
            {
                LOG_TIMER_DEBUG("SOG load: meta");
                auto meta_result = parse_metadata(metadata_json);
                if (!meta_result) {
                    return std::unexpected(meta_result.error());
                }
                if (auto validation = validate_metadata(*meta_result); !validation) {
                    return std::unexpected(validation.error());
                }
                meta = std::move(*meta_result);
            }

            auto images = decode_sog_images(meta, encoded_images);
            if (!images) {
                return std::unexpected(images.error().message);
            }
            return reconstruct_splat_data(meta, *images);
        }

    } // anonymous namespace

    Result<SogDirectoryReconstruct> prepare_sog_entries(const SogEntryReader& read, const std::string& prefix) {
        try {
            auto metadata = read(prefix + "meta.json", MAX_METADATA_BYTES);
            if (!metadata)
                return std::unexpected(metadata.error());
            const std::string metadata_json(metadata->begin(), metadata->end());
            SogMetadata meta;
            {
                LOG_TIMER_DEBUG("SOG load: meta");
                auto meta_result = parse_metadata(metadata_json);
                if (!meta_result) {
                    return make_error(ErrorCode::INVALID_HEADER, meta_result.error());
                }
                if (auto validation = validate_metadata(*meta_result); !validation) {
                    return make_error(ErrorCode::INVALID_HEADER, validation.error());
                }
                meta = std::move(*meta_result);
            }

            EncodedImages encoded_images;

            auto read_webp = [&](const std::string& filename)
                -> Result<void> {
                if (encoded_images.contains(filename)) {
                    return make_error(ErrorCode::INVALID_HEADER, std::format(
                                                                     "SOG metadata references duplicate texture '{}'", filename));
                }
                auto bytes = read(prefix + filename, MAX_ENCODED_IMAGE_BYTES);
                if (!bytes)
                    return std::unexpected(bytes.error());
                const size_t size = bytes->size();
                auto data = std::make_unique_for_overwrite<uint8_t[]>(size);
                std::copy(bytes->begin(), bytes->end(), data.get());
                encoded_images.emplace(filename, EncodedImage{std::move(data), size});
                return {};
            };

            for (const auto& file : meta.means_files) {
                if (auto result = read_webp(file); !result)
                    return std::unexpected(result.error());
            }
            for (const auto& file : meta.scales_files) {
                if (auto result = read_webp(file); !result)
                    return std::unexpected(result.error());
            }
            for (const auto& file : meta.quats_files) {
                if (auto result = read_webp(file); !result)
                    return std::unexpected(result.error());
            }
            for (const auto& file : meta.sh0_files) {
                if (auto result = read_webp(file); !result)
                    return std::unexpected(result.error());
            }

            if (meta.shN.has_value()) {
                for (const auto& file : meta.shN->files) {
                    if (auto result = read_webp(file); !result)
                        return std::unexpected(result.error());
                }
            }

            auto images = decode_sog_images(meta, encoded_images);
            if (!images) {
                return std::unexpected(images.error());
            }
            auto shared_images = std::make_shared<DecodedImages>(std::move(*images));
            return SogDirectoryReconstruct([meta = std::move(meta), images = std::move(shared_images)]() -> Result<SplatData> {
                auto result = reconstruct_splat_data(meta, *images);
                if (!result)
                    return make_error(ErrorCode::DECODING_FAILED, result.error());
                return Result<SplatData>(std::move(*result));
            });
        } catch (const std::exception& e) {
            return make_error(ErrorCode::READ_FAILURE, e.what());
        }
    }

    static Result<SplatData> read_sog_directory(
        const std::filesystem::path& path,
        std::optional<std::vector<uint8_t>>* license_bytes) {
        if (license_bytes) {
            std::vector<std::filesystem::path> candidates;
            for (const auto& entry : lfs::core::native_fs::directory_iterator(path)) {
                if (is_sog_license_member(core::path_to_utf8(entry.path().filename())) &&
                    lfs::core::native_fs::is_regular_file(lfs::core::native_fs::entry_symlink_status(path, entry)))
                    candidates.push_back(lfs::core::native_fs::entry_path(path, entry.path()));
            }
            std::sort(candidates.begin(), candidates.end());
            for (const auto& candidate : candidates) {
                const auto size = lfs::core::native_fs::file_size(candidate);
                if (size > 64 * 1024)
                    continue;
                std::vector<uint8_t> bytes(static_cast<size_t>(size));
                std::ifstream file(lfs::core::native_fs::native_path(candidate), std::ios::binary);
                if (size && !file.read(reinterpret_cast<char*>(bytes.data()),
                                       static_cast<std::streamsize>(size)))
                    return make_error(ErrorCode::READ_FAILURE, "Cannot read complete SOG license", candidate);
                *license_bytes = std::move(bytes);
                break;
            }
        }
        auto ready = prepare_sog_entries([&](const std::string& name, size_t limit) -> Result<std::vector<uint8_t>> {
            const auto file_path = path / core::utf8_to_path(name);
            std::error_code ec;
            const auto size = lfs::core::native_fs::file_size(file_path, ec);
            if (ec)
                return make_error(ErrorCode::READ_FAILURE, ec.message(), file_path);
            if (!size || size > limit)
                return make_error(ErrorCode::CORRUPTED_DATA, "Invalid SOG entry size", file_path);
            std::ifstream file(lfs::core::native_fs::native_path(file_path), std::ios::binary);
            std::vector<uint8_t> bytes(static_cast<size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)))
                return make_error(ErrorCode::READ_FAILURE, "Cannot read complete SOG entry", file_path);
            return bytes;
        },
                                         "");
        if (!ready)
            return std::unexpected(ready.error());
        return (*ready)();
    }

    Result<SplatData> load_sog(const std::filesystem::path& path,
                               std::optional<std::vector<uint8_t>>* license_bytes) {
        try {
            if (license_bytes)
                license_bytes->reset();
            if (!lfs::core::native_fs::exists(path))
                return make_error(ErrorCode::PATH_NOT_FOUND, "SOG file/directory does not exist", path);
            if (core::has_extension(path, ".sog") && !lfs::core::native_fs::is_directory(path)) {
                auto result = read_sog_bundle(path, license_bytes);
                if (!result)
                    return make_error(ErrorCode::DECODING_FAILED, result.error(), path);
                return std::move(*result);
            }
            if (path.filename() == "meta.json")
                return read_sog_directory(path.parent_path(), license_bytes);
            if (lfs::core::native_fs::is_directory(path))
                return read_sog_directory(path, license_bytes);
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, "Unknown SOG format", path);
        } catch (const std::bad_alloc&) {
            return make_error(ErrorCode::RESOURCE_EXHAUSTED, "SOG input exceeds available memory", path);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::READ_FAILURE, e.what(), path);
        }
    }

    // ============================================================================
    // SOG Save Implementation
    // ============================================================================

    namespace {

        double log_transform(double value) {
            return std::copysign(std::log1p(std::abs(value)), value);
        }

        double sigmoid(double x) {
            return 1.0 / (1.0 + std::exp(-x));
        }

        Tensor as_gpu_contiguous(const Tensor& tensor) {
            if (tensor.device() == Device::GPU) {
                return tensor.is_contiguous() ? tensor : tensor.contiguous();
            }
            return tensor.gpu().contiguous();
        }

        Tensor as_gpu_float32_contiguous(const Tensor& tensor) {
            Tensor result = tensor;
            if (result.device() != Device::GPU)
                result = result.gpu();
            if (result.dtype() != DataType::Float32)
                result = result.to(DataType::Float32);
            return result.is_contiguous() ? result : result.contiguous();
        }

        int nearest_centroid_1d(const std::vector<float>& centroids, float value, int hint = -1) {
            auto it = centroids.begin();
            if (hint < 0 || !std::isfinite(value)) {
                it = std::lower_bound(centroids.begin(), centroids.end(), value);
            } else {
                // Lloyd updates usually move a label only a few bins. Recover
                // the same lower_bound (including duplicate-centroid ties)
                // from its previous label instead of restarting binary search.
                it += hint;
                while (it != centroids.begin() && *(it - 1) >= value)
                    --it;
                while (it != centroids.end() && *it < value)
                    ++it;
            }
            int best = static_cast<int>(std::distance(centroids.begin(), it));
            if (best >= static_cast<int>(centroids.size())) {
                best = static_cast<int>(centroids.size()) - 1;
            }

            float best_dist = std::abs(value - centroids[best]);
            if (best > 0) {
                const float prev_dist = std::abs(value - centroids[best - 1]);
                if (prev_dist < best_dist) {
                    best = best - 1;
                    best_dist = prev_dist;
                }
            }
            if (best + 1 < static_cast<int>(centroids.size())) {
                const float next_dist = std::abs(value - centroids[best + 1]);
                if (next_dist < best_dist) {
                    best = best + 1;
                }
            }
            return best;
        }

        class SogArchive final : public SogSink {
            struct archive* a_ = nullptr;
            std::filesystem::path output_path_;
            bool store_every_member_ = false;
            bool valid_ = false;

        public:
            explicit SogArchive(const std::filesystem::path& output_path, const bool store_every_member = false)
                : output_path_(output_path),
                  store_every_member_(store_every_member) {}

            Result<void> open() override {
                a_ = archive_write_new();
                if (!a_) {
                    return make_error(ErrorCode::ARCHIVE_CREATION_FAILED, "Failed to allocate archive structure", output_path_);
                }

                if (archive_write_set_format_zip(a_) != ARCHIVE_OK ||
                    !use_utf8_zip_member_names(a_)) {
                    return make_error(ErrorCode::ARCHIVE_CREATION_FAILED,
                                      std::format("Failed to set ZIP format: {}", archive_error_string(a_) ? archive_error_string(a_) : "unknown error"), output_path_);
                }

                // Use wide-character API on Windows for proper Unicode path handling
                int result;
#ifdef _WIN32
                result = archive_write_open_filename_w(a_, lfs::core::native_fs::native_path(output_path_).c_str());
#else
                result = archive_write_open_filename(a_, output_path_.c_str());
#endif
                if (result != ARCHIVE_OK) {
                    return make_error(ErrorCode::ARCHIVE_CREATION_FAILED,
                                      std::format("Failed to create archive: {}", archive_error_string(a_) ? archive_error_string(a_) : "unknown error"), output_path_);
                }

                valid_ = true;
                return {};
            }

            ~SogArchive() override {
                if (a_) {
                    if (valid_) {
                        archive_write_close(a_);
                    }
                    archive_write_free(a_);
                }
            }

            // Non-copyable, non-movable
            SogArchive(const SogArchive&) = delete;
            SogArchive& operator=(const SogArchive&) = delete;
            SogArchive(SogArchive&&) = delete;
            SogArchive& operator=(SogArchive&&) = delete;

            [[nodiscard]] Result<void> close() override {
                if (!a_ || !valid_) {
                    return {};
                }

                const int result = archive_write_close(a_);
                valid_ = false;

                if (result != ARCHIVE_OK) {
                    return make_error(ErrorCode::ARCHIVE_CREATION_FAILED,
                                      std::format("Failed to close SOG archive '{}': {}",
                                                  lfs::core::path_to_utf8(output_path_),
                                                  archive_error_string(a_) ? archive_error_string(a_) : "unknown error"),
                                      output_path_);
                }

                return {};
            }

            [[nodiscard]] Result<void> add_file(const std::string& filename, const void* data, size_t size) override {
                auto* entry = archive_entry_new();
                if (!entry) {
                    return make_error(ErrorCode::INTERNAL_ERROR,
                                      std::format("Failed to create archive entry for '{}'", filename), output_path_);
                }

                const auto now = std::chrono::system_clock::now();
                const auto time_t = std::chrono::system_clock::to_time_t(now);

                set_archive_member_name(entry, filename.c_str());
                archive_entry_set_size(entry, static_cast<la_int64_t>(size));
                archive_entry_set_filetype(entry, AE_IFREG);
                archive_entry_set_perm(entry, 0644);
                archive_entry_set_mtime(entry, time_t, 0);

                const bool is_webp = filename.size() >= 5 && filename.compare(filename.size() - 5, 5, ".webp") == 0;
                const int compression_result = is_webp || store_every_member_
                                                   ? archive_write_zip_set_compression_store(a_)
                                                   : archive_write_zip_set_compression_deflate(a_);
                if (compression_result != ARCHIVE_OK) {
                    const char* err = archive_error_string(a_);
                    archive_entry_free(entry);
                    return make_error(ErrorCode::WRITE_FAILURE,
                                      std::format("Failed to configure compression for '{}': {}",
                                                  filename, err ? err : "unknown error"),
                                      output_path_);
                }

                if (archive_write_header(a_, entry) != ARCHIVE_OK) {
                    const char* err = archive_error_string(a_);
                    archive_entry_free(entry);
                    return make_error(ErrorCode::WRITE_FAILURE,
                                      std::format("Failed to write header for '{}': {}",
                                                  filename, err ? err : "unknown error"),
                                      output_path_);
                }

                const ssize_t written = archive_write_data(a_, data, size);
                archive_entry_free(entry);

                if (written != static_cast<ssize_t>(size)) {
                    const char* err = archive_error_string(a_);
                    // Check if this might be a disk space issue
                    if (written < 0) {
                        return make_error(ErrorCode::WRITE_FAILURE,
                                          std::format("Failed to write '{}': {} (wrote {} of {} bytes)",
                                                      filename, err ? err : "write error", written, size),
                                          output_path_);
                    }
                    return make_error(ErrorCode::INSUFFICIENT_DISK_SPACE,
                                      std::format("Partial write for '{}': wrote {} of {} bytes (disk full?)",
                                                  filename, written, size),
                                      output_path_);
                }

                return {};
            }
        };

        struct Cluster1dResult {
            std::vector<float> centroids;
            std::vector<uint8_t> labels;
        };

        Cluster1dResult cluster1d(const float* data, int num_rows, int num_columns, int iterations,
                                  bool pooled = false, float importance_exponent = 0.0f) {
            constexpr int K = 256;
            const size_t total_points = static_cast<size_t>(num_rows) * static_cast<size_t>(num_columns);

            float min_val = std::numeric_limits<float>::infinity();
            float max_val = -std::numeric_limits<float>::infinity();
            for (int col = 0; col < num_columns; ++col) {
                for (int row = 0; row < num_rows; ++row) {
                    const float value = data[row * num_columns + col];
                    min_val = std::min(min_val, value);
                    max_val = std::max(max_val, value);
                }
            }

            std::vector<float> centroid_vals(K);
            const float step = (K > 1) ? (max_val - min_val) / (K - 1) : 0.0f;
            for (int i = 0; i < K; ++i) {
                centroid_vals[i] = min_val + i * step;
            }

            Cluster1dResult result;
            result.labels.assign(total_points, 0);

            struct LocalAccum {
                std::array<double, K> sums{};
                std::array<double, K> weights{};
            };

            const unsigned int hw_threads = std::max(1u, std::thread::hardware_concurrency());
            const size_t worker_count = std::max<size_t>(
                1, std::min<size_t>(hw_threads, (total_points + 65535) / 65536));

            bool use_hints = false;
            auto accumulate_range = [&](size_t begin, size_t end, const bool write_labels, LocalAccum& accum) {
                for (size_t linear = begin; linear < end; ++linear) {
                    const int col = static_cast<int>(linear / static_cast<size_t>(num_rows));
                    const int row = static_cast<int>(linear - static_cast<size_t>(col) * static_cast<size_t>(num_rows));
                    const float value = data[row * num_columns + col];
                    const int label = nearest_centroid_1d(centroid_vals, value,
                                                          use_hints ? result.labels[linear] : -1);

                    if (write_labels || pooled) {
                        result.labels[linear] = static_cast<uint8_t>(label);
                    }
                    double w = 1.0;
                    if (importance_exponent > 0.0f && std::isfinite(value)) {
                        const double exponent = std::clamp(
                            static_cast<double>(importance_exponent) * static_cast<double>(value - max_val),
                            -20.0, 0.0);
                        w = std::exp(exponent);
                    }
                    accum.sums[label] += w * static_cast<double>(value);
                    accum.weights[label] += w;
                }
            };

            const int effective_iterations = std::max(0, iterations);
            for (int iter = 0; iter < effective_iterations; ++iter) {
                std::vector<LocalAccum> accumulators(worker_count);
                const bool write_labels = (iter == effective_iterations - 1);

                if (worker_count == 1) {
                    accumulate_range(0, total_points, write_labels, accumulators[0]);
                } else if (pooled) {
                    // Preserve the reference reduction ranges and order, while
                    // sharing existing workers across simultaneous SSOG units.
                    tbb::parallel_for(size_t{0}, worker_count, [&](size_t worker) {
                        accumulate_range(total_points * worker / worker_count,
                                         total_points * (worker + 1) / worker_count,
                                         write_labels, accumulators[worker]);
                    });
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve(worker_count);
                    for (size_t worker = 0; worker < worker_count; ++worker) {
                        const size_t begin = total_points * worker / worker_count;
                        const size_t end = total_points * (worker + 1) / worker_count;
                        workers.emplace_back(accumulate_range, begin, end, write_labels, std::ref(accumulators[worker]));
                    }
                    for (auto& worker : workers) {
                        worker.join();
                    }
                }

                for (int c = 0; c < K; ++c) {
                    double sum = 0.0;
                    double weight = 0.0;
                    for (const auto& accum : accumulators) {
                        sum += accum.sums[c];
                        weight += accum.weights[c];
                    }
                    if (weight > 0.0) {
                        centroid_vals[c] = static_cast<float>(sum / weight);
                    }
                }
                use_hints = pooled && std::is_sorted(centroid_vals.begin(), centroid_vals.end()) &&
                            std::all_of(centroid_vals.begin(), centroid_vals.end(), [](float v) { return std::isfinite(v); });
            }

            std::vector<int> order(K);
            for (int i = 0; i < K; ++i)
                order[i] = i;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return centroid_vals[a] < centroid_vals[b];
            });

            std::vector<float> ordered_centroids(K);
            for (int i = 0; i < K; ++i) {
                ordered_centroids[i] = centroid_vals[order[i]];
            }

            std::vector<int> inv_order(K);
            for (int i = 0; i < K; ++i) {
                inv_order[order[i]] = i;
            }

            result.centroids = ordered_centroids;
            for (uint8_t& label : result.labels) {
                label = static_cast<uint8_t>(inv_order[label]);
            }

            return result;
        }
    } // anonymous namespace

    std::vector<float> sog::cluster_codebook(const float* values, size_t count) {
        if (count == 0 || count > INT32_MAX)
            throw std::runtime_error("SOG codebook input exceeds the supported size");
        return lfs::core::cluster_scalar(values, static_cast<int>(count), 1, 10, true).centroids;
    }

    Result<void> encode_sog(const SplatData& splat_data, const SogEncodeOptions& options_in, SogSink& archive) {
        if (splat_data.temporal_time_range.has_value())
            return make_error(ErrorCode::UNSUPPORTED_FORMAT, "This format cannot preserve temporal splat motion", options_in.output_path);
        // The SOG reader refuses more splats than MAX_SOG_SPLATS, so the export refuses them before writing anything.
        const auto export_count = splat_data.has_deleted_mask() ? static_cast<size_t>(splat_data.visible_count())
                                                                : splat_data.size();
        if (export_count > MAX_SOG_SPLATS) {
            return make_error(ErrorCode::INVALID_DATASET,
                              std::format("SOG export supports at most {} visible splats (got {})", MAX_SOG_SPLATS,
                                          export_count),
                              options_in.output_path);
        }
        if (splat_data.has_deleted_mask()) {
            if (export_count == 0) {
                return make_error(ErrorCode::EMPTY_DATASET, "No visible splats to write", options_in.output_path);
            }
            if (export_count < splat_data.size()) {
                auto compacted = splat_data.clone();
                compacted.apply_deleted();
                if (compacted.size() != export_count) {
                    return make_error(ErrorCode::INVALID_DATASET,
                                      "Failed to prepare visible splats for SOG export",
                                      options_in.output_path);
                }
                return encode_sog(compacted, options_in, archive);
            }
        }

        SogEncodeOptions options = options_in;
        if (options.version != 2 && options.version != 3) {
            return make_error(
                ErrorCode::INVALID_DATASET,
                std::format("Unsupported SOG export version {} (expected 2 or 3)", options.version),
                options.output_path);
        }
        if (!options.provenance) {
            options.provenance = core::make_minimal_provenance_stamp();
        }

        try {
            const lfs::core::GpuBackendScope backend_scope(
                lfs::core::gpu_backend_of(splat_data.means_raw()).value_or(lfs::core::default_gpu_backend()));
            const auto export_started = std::chrono::steady_clock::now();
            const bool debug_logging_enabled =
                lfs::core::Logger::get().is_enabled(lfs::core::LogLevel::Debug);
            const auto milliseconds = [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(end - begin).count();
            };

            LOG_INFO("SOG write: {}", lfs::core::path_to_utf8(options.output_path));

            const auto report_progress = [&](float progress, const std::string& stage) -> bool {
                return !options.progress_callback || options.progress_callback(progress, stage);
            };

            if (!report_progress(0.0f, "Initializing")) {
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
            }

            const int64_t num_rows = splat_data.size();
            if (num_rows == 0) {
                return make_error(ErrorCode::EMPTY_DATASET, "No splats to write", options.output_path);
            }

            // Estimate output size: 5 base textures + optional SH, ~40% compression
            const int width = static_cast<int>(std::ceil(std::sqrt(num_rows) / 4.0)) * 4;
            const int height = static_cast<int>(std::ceil(static_cast<double>(num_rows) / width / 4.0)) * 4;
            constexpr int CHANNELS = 4;
            constexpr double COMPRESSION_RATIO = 0.4;
            constexpr size_t OVERHEAD = 4096;
            const int sh_degree = splat_data.get_max_sh_degree();
            if (sh_degree < 0 || sh_degree > 3) {
                return make_error(
                    ErrorCode::INVALID_DATASET,
                    std::format("SOG export supports SH degree 0..3 (got {})", sh_degree),
                    options.output_path);
            }

            struct ShKmeansResult {
                Tensor centroids;
                Tensor labels;
                double milliseconds = 0.0;
                double done_ms = 0.0;
            };
            std::future<ShKmeansResult> sh_kmeans_future;
            std::optional<ShKmeansResult> sh_kmeans_result;
            int sh_coeffs = 0;
            int sh_dims = 0;
            int palette_size = 0;
            Tensor shN_float_swizzled;
            double t_kmeans_launch_ms = 0.0;
            double t_kmeans_done_ms = 0.0;
            double t_join_ms = 0.0;
            double t_labels_encoded_ms = 0.0;
            double t_webp5_archived_ms = 0.0;
            double t_archive_done_ms = 0.0;

            const auto join_sh_kmeans_if_started = [&]() {
                // The e-means kernel has no cancellation token, so cancellation checkpoints must join it.
                if (sh_kmeans_future.valid() && !sh_kmeans_result) {
                    sh_kmeans_result.emplace(sh_kmeans_future.get());
                }
            };

            const size_t texture_size = static_cast<size_t>(width) * height * CHANNELS;

            size_t estimated_size = texture_size * 5;
            if (sh_degree > 0) {
                estimated_size += texture_size * 2;
            }
            estimated_size = static_cast<size_t>(estimated_size * COMPRESSION_RATIO) + OVERHEAD;

            if (auto result = check_disk_space(options.output_path, estimated_size); !result) {
                return std::unexpected(result.error());
            }

            if (auto result = verify_writable(options.output_path); !result) {
                return std::unexpected(result.error());
            }

            if (num_rows > static_cast<int64_t>(std::numeric_limits<int>::max())) {
                return make_error(ErrorCode::INVALID_DATASET,
                                  "SOG export supports at most INT_MAX splats",
                                  options.output_path);
            }
            const int num_rows_int = static_cast<int>(num_rows);

            if (sh_degree > 0) {
                static const int SH_COEFFS_TABLE[] = {0, 3, 8, 15};
                sh_coeffs = SH_COEFFS_TABLE[sh_degree];
                sh_dims = sh_coeffs * 3;

                const double palette_scale = std::min(
                    64.0,
                    std::pow(2.0, std::floor(std::log2(static_cast<double>(num_rows) / 1024.0))));
                palette_size = std::clamp(
                    static_cast<int>(std::lround(palette_scale * 1024.0)),
                    1, num_rows_int);

                // e-means expects 1D float32 swizzled layout. Resident shN may be:
                //  - Float32 swizzled
                //  - Float16 pad-dropped q16 — must dequant+reswizzle first
                //  - any other dtype/layout is rejected
                const auto& shN_raw = splat_data.shN_raw();
                if (!shN_raw.is_valid() || shN_raw.numel() == 0) {
                    return make_error(ErrorCode::INVALID_DATASET,
                                      "Invalid SH tensor for SOG export",
                                      options.output_path);
                }

                if (shN_raw.ndim() == 1 && shN_raw.dtype() == lfs::core::DataType::Float32) {
                    shN_float_swizzled = as_gpu_contiguous(shN_raw);
                } else if (shN_raw.dtype() == lfs::core::DataType::Float16 &&
                           splat_data.shN_value_quantized() &&
                           splat_data.shN_value_bounds().is_valid() &&
                           splat_data.shN_value_bounds().numel() > 0) {
                    const size_t n = static_cast<size_t>(num_rows);
                    const uint32_t k = static_cast<uint32_t>(splat_data.max_sh_coeffs_rest());
                    const size_t float_count = lfs::core::sh_swizzled_float_count(n, k);
                    // Managed exports can own packed SH on the host. Keep the
                    // codes packed and upload only the decoder inputs.
                    const Tensor codes = as_gpu_contiguous(shN_raw);
                    const Tensor bounds = as_gpu_contiguous(splat_data.shN_value_bounds());
                    const lfs::core::GpuBackendScope scope(*lfs::core::gpu_backend_of(codes));
                    shN_float_swizzled = Tensor::empty(
                        {float_count}, Device::GPU, lfs::core::DataType::Float32);
                    lfs::core::sh_codec(codes, shN_float_swizzled,
                                        {.source_format = lfs::core::ShFormat::Q16, .source_rows = n, .destination_rows = n, .count = n, .source_rest = k, .destination_rest = k}, nullptr, &bounds);
                    lfs::core::TensorCompletion completion;
                    completion.include(shN_float_swizzled);
                    completion.wait();
                } else {
                    // Fallback for IEEE-f16 without q16 bounds and any other layout:
                    // materialise canonical [N,K,3], then re-swizzle to float1D.
                    Tensor shN_canon = splat_data.shN_canonical();
                    if (!shN_canon.is_valid() || shN_canon.ndim() != 3 ||
                        shN_canon.dtype() != lfs::core::DataType::Float32) {
                        return make_error(ErrorCode::INVALID_DATASET,
                                          "Failed to materialise float SH for SOG export",
                                          options.output_path);
                    }
                    if (shN_canon.device() != Device::GPU) {
                        shN_canon = shN_canon.gpu();
                    }
                    const size_t n = static_cast<size_t>(num_rows);
                    const uint32_t k = static_cast<uint32_t>(shN_canon.size(1));
                    const size_t float_count = lfs::core::sh_swizzled_float_count(n, k);
                    const lfs::core::GpuBackendScope scope(*lfs::core::gpu_backend_of(shN_canon));
                    shN_float_swizzled = Tensor::empty({float_count}, Device::GPU, lfs::core::DataType::Float32);
                    lfs::core::sh_codec(shN_canon, shN_float_swizzled,
                                        {.source_format = lfs::core::ShFormat::Canonical,
                                         .destination_format = lfs::core::ShFormat::Float32,
                                         .source_rows = n,
                                         .destination_rows = n,
                                         .count = n,
                                         .source_rest = k,
                                         .destination_rest = k});
                }
            }

            const auto start_sh_kmeans = [&]() {
                if (sh_degree == 0)
                    return;
                sh_kmeans_future = std::async(
                    std::launch::async,
                    [shN_float_swizzled, num_rows, sh_coeffs, palette_size,
                     fast = options.fast_webp, export_started]() mutable {
                        const lfs::core::GpuBackendScope backend_scope(
                            *lfs::core::gpu_backend_of(shN_float_swizzled));
                        const auto started = std::chrono::steady_clock::now();
                        auto [centroids, labels] = lfs::io::emeans_sh_swizzled(
                            shN_float_swizzled, static_cast<int>(num_rows), sh_coeffs,
                            palette_size);
                        if (fast) {
                            // Deliver CPU inputs with the future so packing can
                            // proceed without a later default-stream readback.
                            centroids = centroids.to_pageable_host();
                            labels = labels.to_pageable_host();
                        }
                        const auto finished = std::chrono::steady_clock::now();
                        return ShKmeansResult{
                            std::move(centroids),
                            std::move(labels),
                            std::chrono::duration<double, std::milli>(finished - started).count(),
                            std::chrono::duration<double, std::milli>(finished - export_started).count()};
                    });
                t_kmeans_launch_ms = milliseconds(export_started, std::chrono::steady_clock::now());
            };
            if (options.presorted)
                start_sh_kmeans();

            const auto morton_started = std::chrono::steady_clock::now();
            auto means_gpu = as_gpu_float32_contiguous(splat_data.means_raw());
            auto sort_indices_tensor = options.presorted ? Tensor{} : core::morton_sort_indices(means_gpu);
            if (!options.presorted && !sort_indices_tensor.is_valid()) {
                join_sh_kmeans_if_started();
                return make_error(ErrorCode::ENCODING_FAILED,
                                  "Failed to compute Morton order for SOG export",
                                  options.output_path);
            }
            const auto morton_finished = std::chrono::steady_clock::now();

            if (auto result = archive.open(); !result) {
                join_sh_kmeans_if_started();
                return result;
            }

            struct PendingWebp {
                std::string filename;
                std::shared_ptr<const std::vector<uint8_t>> buffer;
                int width;
                int height;
                int method;
                float quality;
                bool preserve_transparent_rgb;
            };
            using EncodedWebp = std::vector<uint8_t>;
            struct EncodedWebpResult {
                EncodedWebp bytes;
                double milliseconds = 0.0;
                double finished_ms = 0.0;
            };
            struct WebpTiming {
                std::string filename;
                double milliseconds = 0.0;
            };
            std::vector<WebpTiming> webp_timings;
            webp_timings.reserve(sh_degree > 0 ? 7 : 5);
            std::vector<std::future<Result<EncodedWebpResult>>> webp_futures;
            webp_futures.reserve(sh_degree > 0 ? 7 : 5);
            // RAII barrier guarantees all async tasks (WebP + SH k-means) are drained on any exit/exception.
            struct AsyncTaskDrainGuard {
                std::vector<std::future<Result<EncodedWebpResult>>>& webps;
                std::future<ShKmeansResult>& kmeans;
                std::optional<ShKmeansResult>& kmeans_result;
                ~AsyncTaskDrainGuard() noexcept {
                    for (auto& f : webps) {
                        if (f.valid()) {
                            try {
                                f.wait();
                            } catch (...) {
                                // LFS-CENSUS-OK(empty-catch): noexcept destructor drains async tasks during stack unwinding
                            }
                        }
                    }
                    if (kmeans.valid() && !kmeans_result) {
                        try {
                            kmeans.wait();
                        } catch (...) {
                            // LFS-CENSUS-OK(empty-catch): noexcept destructor drains async tasks during stack unwinding
                        }
                    }
                }
            } async_drain_guard{webp_futures, sh_kmeans_future, sh_kmeans_result};
            auto webp_started = std::chrono::steady_clock::time_point::max();

            const auto encode_webp = [&options, milliseconds, export_started](PendingWebp image) -> Result<EncodedWebpResult> {
                const auto encode_started = std::chrono::steady_clock::now();

                WebPConfig config;
                if (!WebPConfigInit(&config) || !WebPConfigLosslessPreset(&config, 0)) {
                    return make_error(ErrorCode::ENCODING_FAILED,
                                      std::format("Invalid WebP configuration for '{}'", image.filename),
                                      options.output_path);
                }
                // Fast lossless WebP: 100% bit-exact pixels at ~10x lower encode latency.
                // exact=1 is only required on textures with varying/zero alpha (sh0.webp).
                config.method = image.method;
                config.quality = image.quality;
                config.exact = image.preserve_transparent_rgb ? 1 : 0;
                if (!WebPValidateConfig(&config)) {
                    return make_error(ErrorCode::ENCODING_FAILED,
                                      std::format("Invalid WebP configuration for '{}'", image.filename),
                                      options.output_path);
                }

                WebPPicture picture;
                if (!WebPPictureInit(&picture)) {
                    return make_error(ErrorCode::ENCODING_FAILED,
                                      std::format("WebP encoding failed for '{}' ({}x{} image)",
                                                  image.filename, image.width, image.height),
                                      options.output_path);
                }

                picture.width = image.width;
                picture.height = image.height;
                picture.use_argb = 1;
                if (!image.buffer || !WebPPictureImportRGBA(&picture, image.buffer->data(), image.width * 4)) {
                    WebPPictureFree(&picture);
                    return make_error(ErrorCode::ENCODING_FAILED,
                                      std::format("WebP encoding failed for '{}' ({}x{} image)",
                                                  image.filename, image.width, image.height),
                                      options.output_path);
                }

                WebPMemoryWriter writer;
                WebPMemoryWriterInit(&writer);
                picture.writer = WebPMemoryWrite;
                picture.custom_ptr = &writer;
                if (!WebPEncode(&config, &picture)) {
                    WebPMemoryWriterClear(&writer);
                    WebPPictureFree(&picture);
                    return make_error(ErrorCode::ENCODING_FAILED,
                                      std::format("WebP encoding failed for '{}' ({}x{} image)",
                                                  image.filename, image.width, image.height),
                                      options.output_path);
                }

                const auto encode_finished = std::chrono::steady_clock::now();
                EncodedWebpResult encoded{
                    EncodedWebp(writer.mem, writer.mem + writer.size),
                    milliseconds(encode_started, encode_finished),
                    milliseconds(export_started, encode_finished)};
                WebPMemoryWriterClear(&writer);
                WebPPictureFree(&picture);
                return encoded;
            };
            std::vector<PendingWebp> pending_webps;
            pending_webps.reserve(sh_degree > 0 ? 7 : 5);
            const auto queue_webp = [&](const char* filename, std::vector<uint8_t>&& data,
                                        const int image_width, const int image_height,
                                        const int method, const float quality,
                                        const bool preserve_transparent_rgb = false) {
                auto owned_buf = std::make_shared<std::vector<uint8_t>>(std::move(data));
                pending_webps.push_back({filename, owned_buf, image_width, image_height,
                                         method, quality, preserve_transparent_rgb});
                if (webp_started == std::chrono::steady_clock::time_point::max()) {
                    webp_started = std::chrono::steady_clock::now();
                }
                webp_futures.emplace_back(std::async(std::launch::async, encode_webp, pending_webps.back()));
            };
            const auto wait_for_webp_encodes = [&]() {
                for (auto& future : webp_futures) {
                    if (future.valid()) {
                        future.wait();
                    }
                }
            };

            constexpr size_t PACK_CHUNK_SIZE = 65'536;
            const auto chunk_count = [num_rows]() {
                return (static_cast<size_t>(num_rows) + PACK_CHUNK_SIZE - 1) / PACK_CHUNK_SIZE;
            };

            if (!report_progress(0.10f, "Positions")) {
                join_sh_kmeans_if_started();
                wait_for_webp_encodes();
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
            }

            const auto join_sh_kmeans = [&]() -> ShKmeansResult& {
                if (!sh_kmeans_result) {
                    sh_kmeans_result.emplace(sh_kmeans_future.get());
                }
                return *sh_kmeans_result;
            };
            const auto join_sh_kmeans_and_wait_for_webp_encodes = [&]() {
                if (sh_degree > 0) {
                    try {
                        (void)join_sh_kmeans();
                    } catch (...) {
                        wait_for_webp_encodes();
                        throw;
                    }
                }
                wait_for_webp_encodes();
            };

            constexpr size_t OVERLAPPED_WEBP_COUNT = 5;
            size_t archived_webps = 0;
            const auto archive_ready_webps = [&]() -> Result<void> {
                while (archived_webps < std::min(OVERLAPPED_WEBP_COUNT, webp_futures.size())) {
                    auto& future = webp_futures[archived_webps];
                    if (future.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
                        break;
                    }

                    Result<EncodedWebpResult> encoded;
                    try {
                        encoded = future.get();
                    } catch (...) {
                        join_sh_kmeans_and_wait_for_webp_encodes();
                        throw;
                    }
                    if (!encoded) {
                        join_sh_kmeans_and_wait_for_webp_encodes();
                        return std::unexpected(encoded.error());
                    }
                    if (debug_logging_enabled) {
                        webp_timings.push_back({pending_webps[archived_webps].filename, encoded->milliseconds});
                    }
                    if (pending_webps[archived_webps].filename == "shN_labels.webp") {
                        t_labels_encoded_ms = encoded->finished_ms;
                    }
                    auto result = archive.add_file(
                        pending_webps[archived_webps].filename,
                        encoded->bytes.data(), encoded->bytes.size());
                    if (!result) {
                        join_sh_kmeans_and_wait_for_webp_encodes();
                        return std::unexpected(result.error());
                    }
                    ++archived_webps;
                    if (archived_webps == OVERLAPPED_WEBP_COUNT) {
                        t_webp5_archived_ms = milliseconds(export_started, std::chrono::steady_clock::now());
                    }
                }
                return {};
            };

            double pack_ms = 0.0;
            double cluster_scales_ms = 0.0;
            double cluster_sh0_ms = 0.0;
            double kmeans_sh_ms = 0.0;
            double kmeans_sh_wait_ms = 0.0;

            std::array<std::array<double, 2>, 3> means_min_max = {{{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()},
                                                                   {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()},
                                                                   {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}}};
            std::vector<float> scales_codebook;
            std::vector<float> sh0_codebook;
            std::vector<uint8_t> means_l;
            std::vector<uint8_t> means_u;
            std::vector<uint8_t> quats;
            std::vector<uint8_t> scales_data;
            std::vector<uint8_t> sh0_data;
            uint8_t max_opacity_byte = 0;

            constexpr int FAST_WEBP_METHOD = 0;
            constexpr float FAST_WEBP_QUALITY = 0.0f;
            const bool has_linear_opacity = splat_data.has_linear_opacity();

            bool gpu_packed_base = false;
#if LFS_HAS_CUDA
            const bool cuda_pack_available =
                options.use_gpu && lfs::core::gpu_backend_of(means_gpu) == lfs::core::GpuBackend::CUDA;
            if (cuda_pack_available) {
                const auto gpu_pack_started = std::chrono::steady_clock::now();
                const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
                auto rotations_cuda = as_gpu_float32_contiguous(splat_data.rotation_raw());
                auto scales_cuda = as_gpu_float32_contiguous(splat_data.scaling_raw());
                auto sh0_cuda = as_gpu_float32_contiguous(splat_data.sh0_raw());
                auto opacity_cuda = as_gpu_float32_contiguous(splat_data.opacity_raw());
                Tensor opacity_linear_cuda;
                if (has_linear_opacity) {
                    opacity_linear_cuda = as_gpu_float32_contiguous(splat_data.opacity_linear_raw());
                }

                lfs::core::prepare_inputs_for_stream(
                    {&means_gpu, &rotations_cuda, &scales_cuda, &sh0_cuda, &opacity_cuda},
                    stream);
                if (has_linear_opacity) {
                    lfs::core::prepare_inputs_for_stream({&opacity_linear_cuda}, stream);
                }
                if (!options.presorted && sort_indices_tensor.is_valid()) {
                    lfs::core::prepare_inputs_for_stream({&sort_indices_tensor}, stream);
                }

                SogGpuBasePackInput pack_in{
                    .d_means = means_gpu.ptr<float>(),
                    .d_rotations = rotations_cuda.ptr<float>(),
                    .d_scales = scales_cuda.ptr<float>(),
                    .d_sh0 = sh0_cuda.ptr<float>(),
                    .d_opacity = opacity_cuda.ptr<float>(),
                    .d_opacity_linear = has_linear_opacity ? opacity_linear_cuda.ptr<float>() : nullptr,
                    .d_indices = options.presorted ? nullptr : sort_indices_tensor.ptr<int32_t>(),
                    .num_rows = num_rows,
                    .width = width,
                    .height = height,
                    .version = options.version,
                    .kmeans_iterations = options.kmeans_iterations,
                    .stream = stream,
                };
                SogGpuBasePackOutput pack_out;
                if (pack_sog_base_textures_cuda(pack_in, pack_out)) {
                    gpu_packed_base = true;
                    means_min_max = pack_out.means_min_max;
                    scales_codebook = std::move(pack_out.scales_codebook);
                    sh0_codebook = std::move(pack_out.sh0_codebook);
                    means_l = std::move(pack_out.means_l);
                    means_u = std::move(pack_out.means_u);
                    quats = std::move(pack_out.quats);
                    scales_data = std::move(pack_out.scales);
                    sh0_data = std::move(pack_out.sh0);
                    max_opacity_byte = pack_out.max_opacity_byte;
                    pack_ms += milliseconds(gpu_pack_started, std::chrono::steady_clock::now());

                    // Launch all 5 lossless WebP encodes concurrently right away, transferring buffer ownership.
                    queue_webp("means_l.webp", std::move(means_l), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);
                    queue_webp("means_u.webp", std::move(means_u), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);
                    queue_webp("quats.webp", std::move(quats), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);
                    queue_webp("scales.webp", std::move(scales_data), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);
                    queue_webp("sh0.webp", std::move(sh0_data), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, true);
                    if (!options.presorted)
                        start_sh_kmeans();
                }
            }
#endif

            Tensor sort_indices_cpu;
            const int32_t* indices = nullptr;
            const auto ensure_cpu_indices = [&]() {
                if (!options.presorted && !indices) {
                    sort_indices_cpu = sort_indices_tensor.to_pageable_host();
                    indices = sort_indices_cpu.ptr<int32_t>();
                }
            };
            const auto source_index = [&](int64_t sorted_index) -> int64_t {
                return options.presorted ? sorted_index : static_cast<int64_t>(indices[sorted_index]);
            };

            if (!gpu_packed_base) {
                ensure_cpu_indices();
                auto means_cpu = means_gpu.to_pageable_host();
                const auto* means_ptr = means_cpu.ptr<float>();
                auto rotations = splat_data.rotation_raw().to(DataType::Float32).to_pageable_host();
                const auto* rot_ptr = rotations.ptr<float>();
                auto scales = splat_data.scaling_raw().to(DataType::Float32).to_pageable_host();
                const auto* scales_ptr = scales.ptr<float>();
                auto sh0 = splat_data.sh0_raw().to(DataType::Float32).to_pageable_host();
                const auto* sh0_ptr = sh0.ptr<float>();
                auto opacity = splat_data.opacity_raw().to(DataType::Float32).to_pageable_host();
                const auto* opacity_ptr = opacity.ptr<float>();
                Tensor opacity_linear_cpu;
                const float* opacity_linear_ptr = nullptr;
                if (has_linear_opacity) {
                    opacity_linear_cpu = splat_data.opacity_linear_raw().to(DataType::Float32).to_pageable_host();
                    opacity_linear_ptr = opacity_linear_cpu.ptr<float>();
                }
                // Single-file host inputs precede palette submissions on the compute queue.
                if (!options.presorted)
                    start_sh_kmeans();

                // Unified non-finite policy with CUDA packing: skip non-finite samples during
                // bounds reduction (fallback [0, 0] if all non-finite) and sanitize to 0 during pack.
                using MeansBounds = std::array<std::array<double, 2>, 3>;
                const auto initial_bounds = [] {
                    return MeansBounds{{{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()},
                                        {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()},
                                        {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}}};
                };
                const auto means_bounds_started = std::chrono::steady_clock::now();
                std::vector<MeansBounds> chunk_bounds(chunk_count());
                tbb::parallel_for(size_t{0}, chunk_bounds.size(), [&](const size_t chunk) {
                    auto& bounds = chunk_bounds[chunk];
                    bounds = initial_bounds();
                    const size_t begin = chunk * PACK_CHUNK_SIZE;
                    const size_t end = std::min(begin + PACK_CHUNK_SIZE, static_cast<size_t>(num_rows));
                    for (size_t i = begin; i < end; ++i) {
                        const int64_t idx = source_index(static_cast<int64_t>(i));
                        for (int d = 0; d < 3; ++d) {
                            const double raw = static_cast<double>(means_ptr[idx * 3 + d]);
                            if (!std::isfinite(raw))
                                continue;
                            const double v = log_transform(raw);
                            if (!std::isfinite(v))
                                continue;
                            bounds[d][0] = std::min(bounds[d][0], v);
                            bounds[d][1] = std::max(bounds[d][1], v);
                        }
                    }
                });
                for (const auto& bounds : chunk_bounds) {
                    for (int d = 0; d < 3; ++d) {
                        means_min_max[d][0] = std::min(means_min_max[d][0], bounds[d][0]);
                        means_min_max[d][1] = std::max(means_min_max[d][1], bounds[d][1]);
                    }
                }
                for (int d = 0; d < 3; ++d) {
                    if (!std::isfinite(means_min_max[d][0]) || !std::isfinite(means_min_max[d][1]) ||
                        means_min_max[d][0] > means_min_max[d][1]) {
                        means_min_max[d][0] = 0.0;
                        means_min_max[d][1] = 0.0;
                    }
                }
                pack_ms += milliseconds(means_bounds_started, std::chrono::steady_clock::now());

                const size_t total_px = static_cast<size_t>(width) * height;
                means_l.assign(total_px * CHANNELS, 0);
                means_u.assign(total_px * CHANNELS, 0);
                for (size_t i = static_cast<size_t>(num_rows); i < total_px; ++i) {
                    means_l[i * 4 + 3] = 0xff;
                    means_u[i * 4 + 3] = 0xff;
                }

                const auto means_pack_started = std::chrono::steady_clock::now();
                const auto safe_scale = [](double lo, double hi) -> double {
                    const double span = hi - lo;
                    return (span > 1e-12) ? (65535.0 / span) : 0.0;
                };
                const double sx = safe_scale(means_min_max[0][0], means_min_max[0][1]);
                const double sy = safe_scale(means_min_max[1][0], means_min_max[1][1]);
                const double sz = safe_scale(means_min_max[2][0], means_min_max[2][1]);
                tbb::parallel_for(size_t{0}, chunk_count(), [&](const size_t chunk) {
                    const size_t begin = chunk * PACK_CHUNK_SIZE;
                    const size_t end = std::min(begin + PACK_CHUNK_SIZE, static_cast<size_t>(num_rows));
                    for (size_t i = begin; i < end; ++i) {
                        const int64_t idx = source_index(static_cast<int64_t>(i));
                        const auto safe_log = [](float v) -> double {
                            return std::isfinite(v) ? log_transform(static_cast<double>(v)) : 0.0;
                        };
                        const double x = (safe_log(means_ptr[idx * 3 + 0]) - means_min_max[0][0]) * sx;
                        const double y = (safe_log(means_ptr[idx * 3 + 1]) - means_min_max[1][0]) * sy;
                        const double z = (safe_log(means_ptr[idx * 3 + 2]) - means_min_max[2][0]) * sz;

                        const auto quant16 = [](double v) -> uint16_t {
                            if (!std::isfinite(v))
                                return 0u;
                            return static_cast<uint16_t>(std::clamp(std::floor(v + 0.5), 0.0, 65535.0));
                        };
                        const uint16_t x16 = quant16(x);
                        const uint16_t y16 = quant16(y);
                        const uint16_t z16 = quant16(z);

                        means_l[i * 4 + 0] = x16 & 0xff;
                        means_l[i * 4 + 1] = y16 & 0xff;
                        means_l[i * 4 + 2] = z16 & 0xff;
                        means_l[i * 4 + 3] = 0xff;

                        means_u[i * 4 + 0] = (x16 >> 8) & 0xff;
                        means_u[i * 4 + 1] = (y16 >> 8) & 0xff;
                        means_u[i * 4 + 2] = (z16 >> 8) & 0xff;
                        means_u[i * 4 + 3] = 0xff;
                    }
                });
                pack_ms += milliseconds(means_pack_started, std::chrono::steady_clock::now());

                queue_webp("means_l.webp", std::move(means_l), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);
                queue_webp("means_u.webp", std::move(means_u), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);

                if (!report_progress(0.20f, "Rotations")) {
                    join_sh_kmeans_and_wait_for_webp_encodes();
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
                }

                quats.assign(total_px * CHANNELS, 0);
                for (size_t i = static_cast<size_t>(num_rows); i < total_px; ++i) {
                    quats[i * 4 + 0] = 128;
                    quats[i * 4 + 1] = 128;
                    quats[i * 4 + 2] = 128;
                    quats[i * 4 + 3] = (options.version >= 3) ? 255 : 252;
                }

                const auto quats_pack_started = std::chrono::steady_clock::now();
                tbb::parallel_for(size_t{0}, chunk_count(), [&](const size_t chunk) {
                    const size_t begin = chunk * PACK_CHUNK_SIZE;
                    const size_t end = std::min(begin + PACK_CHUNK_SIZE, static_cast<size_t>(num_rows));
                    for (size_t i = begin; i < end; ++i) {
                        const int64_t idx = source_index(static_cast<int64_t>(i));
                        const auto packed = (options.version >= 3)
                                                ? sog::encode_quat_expmap(
                                                      rot_ptr[idx * 4 + 0], rot_ptr[idx * 4 + 1],
                                                      rot_ptr[idx * 4 + 2], rot_ptr[idx * 4 + 3])
                                                : sog::pack_quaternion_v2(
                                                      rot_ptr[idx * 4 + 0], rot_ptr[idx * 4 + 1],
                                                      rot_ptr[idx * 4 + 2], rot_ptr[idx * 4 + 3]);
                        quats[i * 4 + 0] = packed[0];
                        quats[i * 4 + 1] = packed[1];
                        quats[i * 4 + 2] = packed[2];
                        quats[i * 4 + 3] = packed[3];
                    }
                });
                pack_ms += milliseconds(quats_pack_started, std::chrono::steady_clock::now());
                queue_webp("quats.webp", std::move(quats), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);

                if (!report_progress(0.30f, "Scales k-means")) {
                    join_sh_kmeans_and_wait_for_webp_encodes();
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
                }

                const auto cluster_scales_started = std::chrono::steady_clock::now();
                const float scale_importance = (options.version >= 3) ? sog::SCALE_IMPORTANCE_V3 : 0.0f;
                auto scale_result = cluster1d(scales_ptr, static_cast<int>(num_rows), 3,
                                              options.kmeans_iterations, options.fast_webp, scale_importance);
                cluster_scales_ms = milliseconds(cluster_scales_started, std::chrono::steady_clock::now());
                scales_codebook = std::move(scale_result.centroids);
                scales_data.assign(total_px * CHANNELS, 0);
                for (size_t i = static_cast<size_t>(num_rows); i < total_px; ++i) {
                    scales_data[i * 4 + 3] = 0xff;
                }
                const auto scales_pack_started = std::chrono::steady_clock::now();
                tbb::parallel_for(size_t{0}, chunk_count(), [&](const size_t chunk) {
                    const size_t begin = chunk * PACK_CHUNK_SIZE;
                    const size_t end = std::min(begin + PACK_CHUNK_SIZE, static_cast<size_t>(num_rows));
                    for (size_t i = begin; i < end; ++i) {
                        const int64_t idx = source_index(static_cast<int64_t>(i));
                        scales_data[i * 4 + 0] = scale_result.labels[0 * num_rows + idx];
                        scales_data[i * 4 + 1] = scale_result.labels[1 * num_rows + idx];
                        scales_data[i * 4 + 2] = scale_result.labels[2 * num_rows + idx];
                        scales_data[i * 4 + 3] = 0xff;
                    }
                });
                pack_ms += milliseconds(scales_pack_started, std::chrono::steady_clock::now());
                queue_webp("scales.webp", std::move(scales_data), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);

                if (!report_progress(0.45f, "Colors k-means")) {
                    join_sh_kmeans_and_wait_for_webp_encodes();
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
                }

                const auto cluster_sh0_started = std::chrono::steady_clock::now();
                auto color_result = cluster1d(sh0_ptr, static_cast<int>(num_rows), 3,
                                              options.kmeans_iterations, options.fast_webp);
                cluster_sh0_ms = milliseconds(cluster_sh0_started, std::chrono::steady_clock::now());
                sh0_codebook = std::move(color_result.centroids);

                sh0_data.assign(total_px * CHANNELS, 0);
                const auto sh0_pack_started = std::chrono::steady_clock::now();
                std::atomic<uint8_t> max_op_atomic{0};
                std::atomic<bool> clamped_over_unity{false};
                tbb::parallel_for(size_t{0}, chunk_count(), [&](const size_t chunk) {
                    const size_t begin = chunk * PACK_CHUNK_SIZE;
                    const size_t end = std::min(begin + PACK_CHUNK_SIZE, static_cast<size_t>(num_rows));
                    uint8_t local_max = 0;
                    bool local_clamped = false;
                    for (size_t i = begin; i < end; ++i) {
                        const int64_t idx = source_index(static_cast<int64_t>(i));
                        sh0_data[i * 4 + 0] = color_result.labels[0 * num_rows + idx];
                        sh0_data[i * 4 + 1] = color_result.labels[1 * num_rows + idx];
                        sh0_data[i * 4 + 2] = color_result.labels[2 * num_rows + idx];
                        float alpha = 0.0f;
                        if (opacity_linear_ptr != nullptr) {
                            const float raw_lin = opacity_linear_ptr[idx];
                            alpha = std::isfinite(raw_lin) ? std::max(0.0f, raw_lin) : 0.0f;
                        } else {
                            const float raw_logit = opacity_ptr[idx];
                            alpha = std::isfinite(raw_logit)
                                        ? static_cast<float>(sigmoid(static_cast<double>(raw_logit)))
                                        : 0.0f;
                        }
                        if (options.version < 3 && alpha > 1.0f) {
                            alpha = 1.0f;
                            local_clamped = true;
                        }
                        const uint8_t op_byte = (options.version >= 3)
                                                    ? sog::encode_opacity_v3(alpha)
                                                    : static_cast<uint8_t>(std::clamp(
                                                          std::floor(static_cast<double>(alpha) * 255.0 + 0.5),
                                                          0.0, 255.0));
                        sh0_data[i * 4 + 3] = op_byte;
                        if (op_byte > local_max)
                            local_max = op_byte;
                    }
                    if (local_clamped)
                        clamped_over_unity.store(true, std::memory_order_relaxed);
                    uint8_t cur = max_op_atomic.load(std::memory_order_relaxed);
                    while (local_max > cur && !max_op_atomic.compare_exchange_weak(cur, local_max, std::memory_order_relaxed)) {}
                });
                if (clamped_over_unity.load(std::memory_order_relaxed)) {
                    LOG_WARN("SOG v2 clamped over-unity linear opacity (> 1.0) to 1.0");
                }
                max_opacity_byte = max_op_atomic.load(std::memory_order_relaxed);
                pack_ms += milliseconds(sh0_pack_started, std::chrono::steady_clock::now());
                queue_webp("sh0.webp", std::move(sh0_data), width, height, FAST_WEBP_METHOD, FAST_WEBP_QUALITY, true);
            }

            if (auto result = archive_ready_webps(); !result) {
                return std::unexpected(result.error());
            }

            nlohmann::json sh_n_meta;
            std::vector<uint8_t> sh_centroids_buf;
            std::vector<uint8_t> sh_labels_buf;

            if (sh_degree > 0) {
                if (!report_progress(0.60f, "SH e-means")) {
                    join_sh_kmeans_and_wait_for_webp_encodes();
                    return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
                }

                const auto kmeans_sh_join_started = std::chrono::steady_clock::now();
                while (sh_kmeans_future.wait_for(std::chrono::milliseconds(5)) !=
                       std::future_status::ready) {
                    if (auto result = archive_ready_webps(); !result) {
                        return std::unexpected(result.error());
                    }
                }
                if (auto result = archive_ready_webps(); !result) {
                    return std::unexpected(result.error());
                }
                auto& sh_kmeans_data = join_sh_kmeans();
                kmeans_sh_wait_ms = milliseconds(
                    kmeans_sh_join_started, std::chrono::steady_clock::now());
                t_join_ms = milliseconds(export_started, std::chrono::steady_clock::now());
                t_kmeans_done_ms = sh_kmeans_data.done_ms;
                auto sh_centroids = std::move(sh_kmeans_data.centroids);
                auto sh_labels = std::move(sh_kmeans_data.labels);
                if (!sh_centroids.is_valid() || !sh_labels.is_valid()) {
                    wait_for_webp_encodes();
                    return make_error(ErrorCode::ENCODING_FAILED,
                                      "Failed to cluster swizzled SH tensor for SOG export",
                                      options.output_path);
                }

                auto sh_centroids_cpu = sh_centroids.to_pageable_host();
                const auto* sh_centroids_ptr = static_cast<const float*>(sh_centroids_cpu.data_ptr());
                const int actual_palette_size = static_cast<int>(sh_centroids.size(0));

                std::vector<float> sh_centroids_grouped(actual_palette_size * sh_dims);
                for (int i = 0; i < actual_palette_size; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        for (int j = 0; j < sh_coeffs; ++j) {
                            sh_centroids_grouped[i * sh_dims + c * sh_coeffs + j] =
                                sh_centroids_ptr[i * sh_dims + j * 3 + c];
                        }
                    }
                }

                const auto codebook_started = std::chrono::steady_clock::now();
                auto codebook_result = lfs::core::cluster_scalar(sh_centroids_grouped.data(), actual_palette_size, sh_dims,
                                                                 options.kmeans_iterations, options.fast_webp);
                kmeans_sh_ms = sh_kmeans_data.milliseconds +
                               milliseconds(codebook_started, std::chrono::steady_clock::now());

                const int centroids_width = 64 * sh_coeffs;
                const int centroids_height = (actual_palette_size + 63) / 64;

                sh_centroids_buf.assign(static_cast<size_t>(centroids_width) * centroids_height * CHANNELS, 0);
                for (size_t px = 0; px < static_cast<size_t>(centroids_width) * centroids_height; ++px) {
                    sh_centroids_buf[px * 4 + 3] = 0xff;
                }

                for (int i = 0; i < actual_palette_size; ++i) {
                    for (int j = 0; j < sh_coeffs; ++j) {
                        const int pixel_idx = i * sh_coeffs + j;
                        for (int c = 0; c < 3; ++c) {
                            const int col_idx = sh_coeffs * c + j;
                            const int label_idx = col_idx * actual_palette_size + i;
                            sh_centroids_buf[pixel_idx * 4 + c] = codebook_result.labels[label_idx];
                        }
                        sh_centroids_buf[pixel_idx * 4 + 3] = 0xff;
                    }
                }

                queue_webp("shN_centroids.webp", std::move(sh_centroids_buf), centroids_width, centroids_height,
                           FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);

                const auto sh_labels_pack_started = std::chrono::steady_clock::now();
                bool gpu_packed_labels = false;
#if LFS_HAS_CUDA
                if (options.use_gpu && sh_labels.device() == Device::GPU &&
                    lfs::core::gpu_backend_of(sh_labels) == lfs::core::GpuBackend::CUDA) {
                    const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
                    if (!options.presorted && sort_indices_tensor.is_valid()) {
                        lfs::core::prepare_inputs_for_stream({&sh_labels, &sort_indices_tensor}, stream);
                    } else {
                        lfs::core::prepare_inputs_for_stream({&sh_labels}, stream);
                    }
                    gpu_packed_labels = pack_sog_sh_labels_cuda(
                        sh_labels.ptr<int32_t>(),
                        options.presorted ? nullptr : sort_indices_tensor.ptr<int32_t>(),
                        num_rows, width, height, options.version, sh_labels_buf, stream);
                }
#endif
                if (!gpu_packed_labels) {
                    ensure_cpu_indices();
                    auto sh_labels_cpu = sh_labels.to_pageable_host();
                    const auto* sh_labels_ptr = static_cast<const int32_t*>(sh_labels_cpu.data_ptr());

                    const size_t total_px = static_cast<size_t>(width) * height;
                    sh_labels_buf.assign(total_px * CHANNELS, 0);
                    for (size_t i = static_cast<size_t>(num_rows); i < total_px; ++i) {
                        sh_labels_buf[i * 4 + 3] = 0xff;
                    }
                    tbb::parallel_for(size_t{0}, chunk_count(), [&](const size_t chunk) {
                        const size_t begin = chunk * PACK_CHUNK_SIZE;
                        const size_t end = std::min(begin + PACK_CHUNK_SIZE, static_cast<size_t>(num_rows));
                        for (size_t i = begin; i < end; ++i) {
                            const int64_t idx = source_index(static_cast<int64_t>(i));
                            const uint32_t label = static_cast<uint32_t>(std::max<int32_t>(0, sh_labels_ptr[idx]));

                            sh_labels_buf[i * 4 + 0] = static_cast<uint8_t>(label & 0xffu);
                            sh_labels_buf[i * 4 + 1] = static_cast<uint8_t>((label >> 8) & 0xffu);
                            sh_labels_buf[i * 4 + 2] = options.version >= 3
                                                           ? static_cast<uint8_t>((label >> 16) & 0xffu)
                                                           : 0u;
                            sh_labels_buf[i * 4 + 3] = 0xff;
                        }
                    });
                }
                pack_ms += milliseconds(sh_labels_pack_started, std::chrono::steady_clock::now());

                queue_webp("shN_labels.webp", std::move(sh_labels_buf), width, height,
                           FAST_WEBP_METHOD, FAST_WEBP_QUALITY, false);

                sh_n_meta["count"] = actual_palette_size;
                sh_n_meta["bands"] = sh_degree;
                sh_n_meta["codebook"] = codebook_result.centroids;
                sh_n_meta["files"] = {"shN_centroids.webp", "shN_labels.webp"};
            }

            // The non-SH encodes started as their buffers were queued above, and the SH
            // encodes started after their buffers were completed. Consume and archive all
            // remaining results in archive order below, releasing each encoded buffer immediately.
            const auto archive_started = std::chrono::steady_clock::now();
            for (size_t i = archived_webps; i < webp_futures.size(); ++i) {
                auto encoded = [&]() -> Result<EncodedWebpResult> {
                    try {
                        return webp_futures[i].get();
                    } catch (...) {
                        wait_for_webp_encodes();
                        throw;
                    }
                }();
                if (!encoded) {
                    wait_for_webp_encodes();
                    return std::unexpected(encoded.error());
                }
                if (debug_logging_enabled) {
                    webp_timings.push_back({pending_webps[i].filename, encoded->milliseconds});
                }
                if (pending_webps[i].filename == "shN_labels.webp") {
                    t_labels_encoded_ms = encoded->finished_ms;
                }
                auto result = archive.add_file(
                    pending_webps[i].filename, encoded->bytes.data(), encoded->bytes.size());
                if (!result) {
                    wait_for_webp_encodes();
                    return std::unexpected(result.error());
                }
                archived_webps = i + 1;
                if (archived_webps == OVERLAPPED_WEBP_COUNT) {
                    t_webp5_archived_ms = milliseconds(export_started, std::chrono::steady_clock::now());
                }
            }
            const auto webp_finished = std::chrono::steady_clock::now();
            if (!report_progress(0.90f, "Writing meta")) {
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
            }

            nlohmann::json meta;
            meta["version"] = options.version;
            meta["asset"]["generator"] = "LichtFeld Studio";
            if (options.provenance) {
                meta["asset"]["lichtfeld_provenance"] =
                    nlohmann::json::parse(core::provenance_to_json(*options.provenance));
            }
            meta["count"] = num_rows;
            if (splat_data.is_antialiased()) {
                meta["model"] = "antialiased";
            }

            meta["means"]["mins"] = {means_min_max[0][0], means_min_max[1][0], means_min_max[2][0]};
            meta["means"]["maxs"] = {means_min_max[0][1], means_min_max[1][1], means_min_max[2][1]};
            meta["means"]["files"] = {"means_l.webp", "means_u.webp"};

            meta["scales"]["codebook"] = scales_codebook;
            meta["scales"]["files"] = {"scales.webp"};

            meta["quats"]["files"] = {"quats.webp"};

            meta["sh0"]["codebook"] = sh0_codebook;
            meta["sh0"]["files"] = {"sh0.webp"};

            if (options.version >= 3) {
                const float opacity_max = sog::decode_opacity_v3(max_opacity_byte);
                if (opacity_max > 1.0f) {
                    meta["opacity"]["max"] = opacity_max;
                }
            }

            if (sh_degree > 0) {
                meta["shN"] = sh_n_meta;
            }

            std::string meta_json = meta.dump();
            if (auto result = archive.add_file("meta.json", meta_json.c_str(), meta_json.size()); !result) {
                return std::unexpected(result.error());
            }

            if (auto result = archive.close(); !result) {
                return std::unexpected(result.error());
            }
            const auto archive_finished = std::chrono::steady_clock::now();
            t_archive_done_ms = milliseconds(export_started, archive_finished);

            if (!report_progress(1.0f, "Complete")) {
                return make_error(ErrorCode::CANCELLED, "Export cancelled by user");
            }

            const auto export_finished = std::chrono::steady_clock::now();
            if (debug_logging_enabled) {
                std::string webp_timing_fields;
                for (const auto& timing : webp_timings) {
                    if (!webp_timing_fields.empty()) {
                        webp_timing_fields += ' ';
                    }
                    webp_timing_fields += std::format("{}={:.3f}ms", timing.filename, timing.milliseconds);
                }
                LOG_DEBUG(
                    "SOG export stages: path={} rows={} presorted={} fast_webp={} webp_threads=1 prepare_ms={:.3f} morton_ms={:.3f} pack_ms={:.3f} cluster_scales_ms={:.3f} "
                    "cluster_sh0_ms={:.3f} kmeans_sh_ms={:.3f} kmeans_sh_wait_ms={:.3f} "
                    "t_kmeans_launch_ms={:.3f} t_join_ms={:.3f} t_kmeans_done_ms={:.3f} "
                    "t_labels_encoded_ms={:.3f} t_webp5_archived_ms={:.3f} "
                    "t_archive_done_ms={:.3f} webp_total_ms={:.3f} "
                    "{} archive_ms={:.3f} total_ms={:.3f}",
                    core::path_to_utf8(options.output_path), num_rows, options.presorted, options.fast_webp,
                    milliseconds(export_started, morton_started),
                    milliseconds(morton_started, morton_finished),
                    pack_ms,
                    cluster_scales_ms,
                    cluster_sh0_ms,
                    kmeans_sh_ms,
                    kmeans_sh_wait_ms,
                    t_kmeans_launch_ms,
                    t_join_ms,
                    t_kmeans_done_ms,
                    t_labels_encoded_ms,
                    t_webp5_archived_ms,
                    t_archive_done_ms,
                    milliseconds(webp_started, webp_finished),
                    webp_timing_fields,
                    milliseconds(archive_started, archive_finished),
                    milliseconds(export_started, export_finished));
            }
            LOG_INFO("SOG export complete: {} splats", num_rows);
            return {};
        } catch (const lfs::Exception& e) {
            lfs::Error error = lfs::Error(e.error())
                                   .with_context("save SOG", LFS_SOURCE_SITE_CURRENT(),
                                                 lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(options.output_path)));
            lfs::core::ErrorReporter::get().report(error, lfs::core::ReportChannel::OwnerLog);
            return std::unexpected(from_lfs_error(error));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::ENCODING_FAILED,
                              std::format("Failed to save SOG: {}", e.what()),
                              options.output_path);
        }
    }

    std::unique_ptr<SogSink> make_sog_archive(const std::filesystem::path& path, const bool store_every_member) {
        return std::make_unique<SogArchive>(path, store_every_member);
    }

    Result<void> save_sog(const SplatData& data, const SogSaveOptions& options) {
        try {
            ScopedAtomicOutputFile output(options.output_path);
            SogArchive sink(output.temp_path());
            SogEncodeOptions encode_options;
            static_cast<SogSaveOptions&>(encode_options) = options;
            if (auto result = encode_sog(data, encode_options, sink); !result)
                return result;
            return output.commit();
        } catch (const std::exception& e) {
            return make_error(ErrorCode::ENCODING_FAILED, e.what(), options.output_path);
        }
    }

    Result<void> encode_sog_directory(const SplatData& data, const SogEncodeOptions& options) {
        class DirectorySink final : public SogSink {
            std::filesystem::path directory_;

        public:
            explicit DirectorySink(std::filesystem::path directory) : directory_(std::move(directory)) {}
            Result<void> add_file(const std::string& name, const void* bytes, size_t size) override {
                std::ofstream file(lfs::core::native_fs::native_path(directory_ / name), std::ios::binary | std::ios::trunc);
                file.write(static_cast<const char*>(bytes), static_cast<std::streamsize>(size));
                file.close();
                if (!file)
                    return make_error(ErrorCode::WRITE_FAILURE, "Failed to write SOG unit file", directory_ / name);
                return {};
            }
        };
        try {
            lfs::core::native_fs::create_directories(options.output_path);
            DirectorySink sink(options.output_path);
            return encode_sog(data, options, sink);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::WRITE_FAILURE, e.what(), options.output_path);
        }
    }

} // namespace lfs::io
