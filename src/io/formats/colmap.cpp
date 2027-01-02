/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "colmap.hpp"
#include "core/assert.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/atomic_output.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/colmap_writer.hpp"
#include "io/filesystem_utils.hpp"
#include "io/loaders/invalid_dataset_cameras.hpp"
#include "io/loaders/loader_utils.hpp"
#include "io/loaders/missing_dataset_images.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tbb/parallel_for.h>
#include <tbb/task_group.h>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

#ifdef __linux__
#include <sys/syscall.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace lfs::io {

    // Import types from lfs::core for convenience
    using lfs::core::Camera;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::PointCloud;
    using lfs::core::Tensor;

    namespace fs = lfs::core::native_fs;

    namespace {
        [[noreturn]] void throw_colmap_error(
            const lfs::ErrorCode code,
            std::string detail,
            lfs::SmallFields fields = {},
            std::optional<lfs::NativeError> native = std::nullopt,
            const lfs::core::SourceSite site = LFS_SOURCE_SITE_CURRENT()) {
            throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::IO,
                .detail = std::move(detail),
                .detection = site,
                .fields = std::move(fields),
                .native = std::move(native),
            }));
        }

        constexpr size_t kMaxSkipSamples = 8;

        class SkipTally {
        public:
            void record(std::string sample) {
                ++skipped_;
                if (samples_.size() < kMaxSkipSamples) {
                    samples_.push_back(std::move(sample));
                }
            }

            [[nodiscard]] bool empty() const { return skipped_ == 0; }
            [[nodiscard]] size_t count() const { return skipped_; }

            void merge(const SkipTally& other) {
                skipped_ += other.skipped_;
                for (const auto& sample : other.samples_) {
                    if (samples_.size() >= kMaxSkipSamples) {
                        break;
                    }
                    samples_.push_back(sample);
                }
            }

            [[nodiscard]] std::optional<Diagnostic> to_diagnostic(
                const lfs::ErrorCode code,
                const std::string_view noun,
                const std::string_view localized_key = {}) const {
                if (empty()) {
                    return std::nullopt;
                }
                std::string joined;
                for (size_t i = 0; i < samples_.size(); ++i) {
                    if (i != 0) {
                        joined += ", ";
                    }
                    joined += samples_[i];
                }
                const std::string message = !localized_key.empty() &&
                                                    lfs::event::LocalizationManager::getInstance().hasKey(localized_key)
                                                ? LOCF(localized_key, skipped_, samples_.size(), joined)
                                                : std::format("COLMAP import skipped {} {} ({} sampled: {})",
                                                              skipped_, noun, samples_.size(), joined);
                return Diagnostic{
                    .code = code,
                    .message = message,
                    .fields = lfs::SmallFields{}
                                  .add("skipped_count", static_cast<std::int64_t>(skipped_))
                                  .add("sample_ids", joined),
                };
            }

        private:
            size_t skipped_ = 0;
            std::vector<std::string> samples_;
        };

        void append_invalid_pose_warning(const SkipTally& tally, std::vector<Diagnostic>& warnings) {
            if (auto diagnostic = tally.to_diagnostic(
                    lfs::ErrorCode::DataLoss, "image(s) with an invalid pose",
                    "io.colmap_skipped_invalid_pose")) {
                LOG_WARN("{}", diagnostic->message);
                warnings.push_back(std::move(*diagnostic));
            }
        }

        constexpr size_t CANCEL_POLL_INTERVAL = 64;
        constexpr size_t IMAGE_METADATA_PROBE_LIMIT = 8192;
        constexpr size_t POINTS3D_PARALLEL_MIN_BYTES = 16ull * 1024ull * 1024ull;
        constexpr size_t POINTS3D_TARGET_CHUNK_BYTES = 8ull * 1024ull * 1024ull;

        class ScopedStagingDirectory {
        public:
            explicit ScopedStagingDirectory(fs::path path)
                : path_(std::move(path)) {}

            ~ScopedStagingDirectory() {
                std::error_code ec;
                lfs::core::native_fs::remove_all(path_, ec);
            }

            ScopedStagingDirectory(const ScopedStagingDirectory&) = delete;
            ScopedStagingDirectory& operator=(const ScopedStagingDirectory&) = delete;

        private:
            fs::path path_;
        };

        void clone_sparse_directory_for_staging(const fs::path& source, const fs::path& staging) {
            std::error_code ec;
            lfs::core::native_fs::create_directory(staging, ec);
            if (ec) {
                throw std::runtime_error(std::format(
                    "Failed to create COLMAP staging directory '{}': {}",
                    lfs::core::path_to_utf8(staging), ec.message()));
            }

            if (!lfs::core::native_fs::exists(source)) {
                return;
            }
            if (!lfs::core::native_fs::is_directory(source)) {
                throw std::runtime_error("COLMAP output path is not a directory: " +
                                         lfs::core::path_to_utf8(source));
            }

            constexpr auto copy_options = fs::copy_options::recursive |
                                          fs::copy_options::copy_symlinks |
                                          fs::copy_options::overwrite_existing;
            for (const auto& entry : lfs::core::native_fs::directory_iterator(source)) {
                fs::copy(entry.path(), lfs::core::native_fs::traversal_path(staging) / entry.path().filename(), copy_options, ec);
                if (ec) {
                    throw std::runtime_error(std::format(
                        "Failed to stage COLMAP entry '{}': {}",
                        lfs::core::path_to_utf8(lfs::core::native_fs::entry_path(source, entry.path())), ec.message()));
                }
            }
        }

        void sync_colmap_generation(const fs::path& staging, const bool binary) {
            const std::array<const char*, 3> names = binary
                                                         ? std::array{"cameras.bin", "images.bin", "points3D.bin"}
                                                         : std::array{"cameras.txt", "images.txt", "points3D.txt"};
            for (const char* name : names) {
                if (auto result = detail::sync_file_for_durable_replace(staging / name); !result) {
                    throw std::runtime_error(result.error().format());
                }
            }
            if (auto result = detail::sync_parent_directory(staging / names.front()); !result) {
                throw std::runtime_error(result.error().format());
            }
        }

        void publish_staged_colmap_generation(const fs::path& staging, const fs::path& output) {
            const bool replacing = lfs::core::native_fs::exists(output);
            std::error_code ec;

            if (!replacing) {
                lfs::core::native_fs::rename(staging, output, ec);
                if (ec) {
                    throw std::runtime_error(std::format(
                        "Failed to publish COLMAP staging directory '{}': {}",
                        lfs::core::path_to_utf8(staging), ec.message()));
                }
            } else {
#ifdef __linux__
                // renameat2(RENAME_EXCHANGE) is the only Linux namespace operation
                // that swaps two non-empty directories atomically. After it returns,
                // readers see the complete old or complete new reconstruction; the
                // old generation is left at `staging` for post-commit cleanup.
                if (::syscall(SYS_renameat2,
                              AT_FDCWD,
                              staging.c_str(),
                              AT_FDCWD,
                              output.c_str(),
                              RENAME_EXCHANGE) != 0) {
                    throw std::runtime_error(std::format(
                        "Failed to atomically exchange COLMAP generation '{}': {}",
                        lfs::core::path_to_utf8(output), std::strerror(errno)));
                }
#else
                // Standard C++ and Win32 do not expose a non-empty directory
                // exchange primitive. Keep rollback ownership explicit rather than
                // truncating live files; a durable manifest indirection is required
                // to make this fallback power-loss atomic on those platforms.
                const auto backup = make_atomic_temp_output_path(output);
                lfs::core::native_fs::rename(output, backup, ec);
                if (ec) {
                    throw std::runtime_error(std::format(
                        "Failed to preserve previous COLMAP generation '{}': {}",
                        lfs::core::path_to_utf8(output), ec.message()));
                }
                lfs::core::native_fs::rename(staging, output, ec);
                if (ec) {
                    std::error_code rollback_ec;
                    lfs::core::native_fs::rename(backup, output, rollback_ec);
                    throw std::runtime_error(std::format(
                        "Failed to publish COLMAP generation '{}': {}{}",
                        lfs::core::path_to_utf8(output), ec.message(),
                        rollback_ec ? std::format("; rollback failed: {}", rollback_ec.message()) : ""));
                }
                lfs::core::native_fs::remove_all(backup, ec);
                if (ec) {
                    LOG_WARN("Failed to remove previous COLMAP generation '{}': {}",
                             lfs::core::path_to_utf8(backup), ec.message());
                }
#endif
            }

            if (auto result = detail::sync_parent_directory(output); !result) {
                throw std::runtime_error(result.error().format());
            }

#ifdef __linux__
            if (replacing) {
                lfs::core::native_fs::remove_all(staging, ec);
                if (ec) {
                    LOG_WARN("Failed to remove previous COLMAP generation '{}': {}",
                             lfs::core::path_to_utf8(staging), ec.message());
                } else if (auto result = detail::sync_parent_directory(output); !result) {
                    LOG_WARN("Failed to durably record COLMAP generation cleanup: {}",
                             result.error().format());
                }
            }
#endif
        }

        [[nodiscard]] bool should_poll_cancel(const size_t index) {
            return (index % CANCEL_POLL_INTERVAL) == 0;
        }

        [[nodiscard]] double elapsed_ms(const std::chrono::high_resolution_clock::time_point start) {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::high_resolution_clock::now() - start)
                .count();
        }

        void skip_ascii_spaces(const char*& cur, const char* end) {
            while (cur < end && (*cur == ' ' || *cur == '\t')) {
                ++cur;
            }
        }

        template <typename T>
        bool parse_next_number(const char*& cur, const char* end, T& value) {
            skip_ascii_spaces(cur, end);
            if (cur >= end) {
                return false;
            }

            const auto parsed = std::from_chars(cur, end, value);
            if (parsed.ec != std::errc{}) {
                return false;
            }

            cur = parsed.ptr;
            return true;
        }

        enum class TrackParseMode {
            None,
            CountOnly,
            Full
        };

        std::optional<size_t> count_remaining_track_pairs(const char* cur, const char* end) {
            size_t pairs = 0;
            while (true) {
                skip_ascii_spaces(cur, end);
                if (cur == end) {
                    return pairs;
                }

                uint32_t image_id = 0;
                uint32_t point2D_idx = 0;
                if (!parse_next_number(cur, end, image_id) ||
                    !parse_next_number(cur, end, point2D_idx)) {
                    return std::nullopt;
                }
                (void)point2D_idx;
                ++pairs;
            }
        }

        struct TextChunk {
            const char* begin = nullptr;
            const char* end = nullptr;
        };

        std::vector<TextChunk> split_line_aligned_chunks(std::span<const char> buffer,
                                                         const size_t target_chunk_bytes = POINTS3D_TARGET_CHUNK_BYTES) {
            std::vector<TextChunk> chunks;
            if (buffer.empty()) {
                return chunks;
            }

            const char* base = buffer.data();
            const char* end = base + buffer.size();
            const size_t nominal_chunks = std::max<size_t>(1, buffer.size() / std::max<size_t>(target_chunk_bytes, 1));
            chunks.reserve(nominal_chunks + 1);

            const char* chunk_begin = base;
            while (chunk_begin < end) {
                const char* nominal_end = chunk_begin + std::min<size_t>(target_chunk_bytes, static_cast<size_t>(end - chunk_begin));
                const char* chunk_end = end;
                if (nominal_end < end) {
                    const void* newline = std::memchr(nominal_end, '\n', static_cast<size_t>(end - nominal_end));
                    chunk_end = newline ? static_cast<const char*>(newline) + 1 : end;
                }

                chunks.push_back(TextChunk{.begin = chunk_begin, .end = chunk_end});
                chunk_begin = chunk_end;
            }

            return chunks;
        }

        template <typename LineFn>
        size_t for_each_data_line(std::span<const char> buffer,
                                  const LoadOptions& options,
                                  const char* cancel_msg,
                                  LineFn&& fn) {
            const char* cur = buffer.data();
            const char* end = cur + buffer.size();
            size_t line_count = 0;

            while (cur < end) {
                if (should_poll_cancel(line_count)) {
                    throw_if_load_cancel_requested(options, cancel_msg);
                }

                const char* line_begin = cur;
                const void* newline = std::memchr(cur, '\n', static_cast<size_t>(end - cur));
                const char* line_end = newline ? static_cast<const char*>(newline) : end;
                cur = newline ? line_end + 1 : end;
                ++line_count;

                if (line_end > line_begin && *(line_end - 1) == '\r') {
                    --line_end;
                }
                if (line_begin == line_end || *line_begin == '#') {
                    continue;
                }

                fn(std::string_view(line_begin, static_cast<size_t>(line_end - line_begin)), line_count);
            }

            return line_count;
        }
    } // namespace

    // -----------------------------------------------------------------------------
    //  Quaternion to rotation matrix (torch-free)
    // -----------------------------------------------------------------------------
    inline std::array<float, 9> qvec2rotmat_values(const std::vector<float>& q_raw) {
        LFS_ASSERT_MSG(q_raw.size() == 4,
                       std::format("quaternion must have four elements "
                                   "(component_count={})",
                                   q_raw.size()));
        LFS_ASSERT_MSG(std::ranges::all_of(q_raw, [](const float value) {
                           return std::isfinite(value);
                       }),
                       std::format("quaternion components must be finite "
                                   "(q=[{},{},{},{}])",
                                   q_raw[0], q_raw[1], q_raw[2], q_raw[3]));

        // Normalize quaternion
        float len = std::sqrt(q_raw[0] * q_raw[0] + q_raw[1] * q_raw[1] +
                              q_raw[2] * q_raw[2] + q_raw[3] * q_raw[3]);
        LFS_ASSERT_MSG(std::isfinite(len) && len >= 1e-8f,
                       std::format("quaternion must have finite non-zero length "
                                   "(norm={}, q=[{},{},{},{}])",
                                   len, q_raw[0], q_raw[1], q_raw[2], q_raw[3]));

        float w = q_raw[0] / len;
        float x = q_raw[1] / len;
        float y = q_raw[2] / len;
        float z = q_raw[3] / len;

        // Build rotation matrix [3, 3]
        return {
            1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - z * w), 2.0f * (x * z + y * w),
            2.0f * (x * y + z * w), 1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - x * w),
            2.0f * (x * z - y * w), 2.0f * (y * z + x * w), 1.0f - 2.0f * (x * x + y * y)};
    }

    inline Tensor qvec2rotmat(const std::vector<float>& q_raw) {
        const auto values = qvec2rotmat_values(q_raw);
        return Tensor::from_vector(std::vector<float>(values.begin(), values.end()), {3, 3}, Device::CPU);
    }

    namespace {
        struct Point3DTextPointCloudData {
            std::vector<float> positions;
            std::vector<std::uint8_t> colors;
            std::vector<std::uint64_t> point_ids;
            std::size_t point_count = 0;
            std::size_t track_elements = 0;
            std::size_t file_lines = 0;
            std::uintmax_t byte_size = 0;
        };

        bool parse_point3D_header(const std::string_view line,
                                  Point3DData& point,
                                  const char*& cur,
                                  const char*& end) {
            cur = line.data();
            end = cur + line.size();
            int red = 255;
            int green = 255;
            int blue = 255;
            if (!parse_next_number(cur, end, point.point3D_id) ||
                !parse_next_number(cur, end, point.xyz[0]) ||
                !parse_next_number(cur, end, point.xyz[1]) ||
                !parse_next_number(cur, end, point.xyz[2]) ||
                !parse_next_number(cur, end, red) ||
                !parse_next_number(cur, end, green) ||
                !parse_next_number(cur, end, blue) ||
                !parse_next_number(cur, end, point.error)) {
                return false;
            }

            if (!std::ranges::all_of(point.xyz, [](const double value) { return std::isfinite(value); }) ||
                red < 0 || red > 255 || green < 0 || green > 255 || blue < 0 || blue > 255 ||
                !std::isfinite(point.error)) {
                return false;
            }

            point.color[0] = static_cast<uint8_t>(red);
            point.color[1] = static_cast<uint8_t>(green);
            point.color[2] = static_cast<uint8_t>(blue);
            return true;
        }

        bool parse_point3D_record_line(const std::string_view line,
                                       const TrackParseMode track_mode,
                                       Point3DData& point) {
            const char* cur = nullptr;
            const char* end = nullptr;
            if (!parse_point3D_header(line, point, cur, end)) {
                return false;
            }

            if (track_mode == TrackParseMode::CountOnly) {
                const auto count = count_remaining_track_pairs(cur, end);
                if (!count) {
                    return false;
                }
                point.track_count = *count;
            } else if (track_mode == TrackParseMode::Full) {
                const size_t estimated_pairs = static_cast<size_t>(std::max<std::ptrdiff_t>((end - cur) / 12, 0));
                point.track.reserve(estimated_pairs);
                while (true) {
                    skip_ascii_spaces(cur, end);
                    if (cur == end) {
                        break;
                    }
                    Point3DTrackElement track;
                    if (!parse_next_number(cur, end, track.image_id) ||
                        !parse_next_number(cur, end, track.point2D_idx)) {
                        return false;
                    }
                    point.track.push_back(track);
                }
                point.track_count = point.track.size();
            }
            return true;
        }

        bool parse_point3D_point_cloud_line(const std::string_view line,
                                            std::vector<float>& positions,
                                            std::vector<uint8_t>& colors,
                                            std::vector<uint64_t>& point_ids,
                                            size_t& point_count,
                                            size_t& total_track_elements) {
            const char* cur = line.data();
            const char* end = cur + line.size();
            uint64_t point_id = 0;
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
            int red = 255;
            int green = 255;
            int blue = 255;
            double error = 0.0;
            if (!parse_next_number(cur, end, point_id) ||
                !parse_next_number(cur, end, x) ||
                !parse_next_number(cur, end, y) ||
                !parse_next_number(cur, end, z) ||
                !parse_next_number(cur, end, red) ||
                !parse_next_number(cur, end, green) ||
                !parse_next_number(cur, end, blue) ||
                !parse_next_number(cur, end, error)) {
                return false;
            }
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
                red < 0 || red > 255 || green < 0 || green > 255 || blue < 0 || blue > 255 ||
                !std::isfinite(error)) {
                return false;
            }

            // Even the point-cloud-only fast path must validate the complete record;
            // otherwise malformed tracks silently survive when filtering is disabled.
            const auto track_count = count_remaining_track_pairs(cur, end);
            if (!track_count) {
                return false;
            }

            positions.push_back(x);
            positions.push_back(y);
            positions.push_back(z);
            colors.push_back(static_cast<uint8_t>(red));
            colors.push_back(static_cast<uint8_t>(green));
            colors.push_back(static_cast<uint8_t>(blue));
            point_ids.push_back(point_id);
            ++point_count;
            total_track_elements += *track_count;
            return true;
        }
    } // namespace

    // -----------------------------------------------------------------------------
    //  Camera data structure (intermediate)
    // -----------------------------------------------------------------------------
    struct CameraDataIntermediate {
        uint32_t camera_id = 0;
        int model_id = 0;
        int width = 0;
        int height = 0;
        // Keep the dimensions recorded by COLMAP so sidecars can be validated
        // before the requested image-folder scale is applied.
        int original_width = 0;
        int original_height = 0;
        std::vector<float> params;
    };

    // -----------------------------------------------------------------------------
    //  POD read helpers
    // -----------------------------------------------------------------------------
    template <typename T>
    static T read_binary_pod(const char*& p, const char* end, const std::string_view field) {
        if (p > end || static_cast<size_t>(end - p) < sizeof(T)) {
            throw_colmap_error(
                lfs::ErrorCode::DataLoss,
                std::format("Truncated COLMAP binary while reading {}", field),
                lfs::SmallFields{}
                    .add("required_bytes", static_cast<std::int64_t>(sizeof(T)))
                    .add("remaining_bytes", p <= end ? static_cast<std::int64_t>(end - p) : 0));
        }
        T value{};
        std::memcpy(&value, p, sizeof(T));
        p += sizeof(T);
        return value;
    }

    static inline uint64_t read_u64(const char*& p, const char* end, const std::string_view field) {
        return read_binary_pod<uint64_t>(p, end, field);
    }
    static inline uint32_t read_u32(const char*& p, const char* end, const std::string_view field) {
        return read_binary_pod<uint32_t>(p, end, field);
    }
    static inline int32_t read_i32(const char*& p, const char* end, const std::string_view field) {
        return read_binary_pod<int32_t>(p, end, field);
    }
    static inline double read_f64(const char*& p, const char* end, const std::string_view field) {
        return read_binary_pod<double>(p, end, field);
    }

    template <typename T>
    static inline void write_pod(std::ostream& stream, const T& value) {
        stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
        if (!stream.good()) {
            throw std::runtime_error("Failed to write COLMAP binary data");
        }
    }

    // -----------------------------------------------------------------------------
    //  COLMAP camera-model map
    // -----------------------------------------------------------------------------
    enum class CAMERA_MODEL {
        SIMPLE_PINHOLE = 0,
        PINHOLE = 1,
        SIMPLE_RADIAL = 2,
        RADIAL = 3,
        OPENCV = 4,
        OPENCV_FISHEYE = 5,
        FULL_OPENCV = 6,
        FOV = 7,
        SIMPLE_RADIAL_FISHEYE = 8,
        RADIAL_FISHEYE = 9,
        THIN_PRISM_FISHEYE = 10,
        UNDEFINED = 11,
        // Equirectangular 360 panorama model (COLMAP model id 17, params
        // [width, height], no intrinsics). Mapped to
        // CameraModelType::EQUIRECTANGULAR, which the rasterizer handles
        // natively. Upstream COLMAP names this model "EQUIRECTANGULAR"
        // (colmap/colmap#4441); the legacy "SPHERICAL" name written by the
        // original equirectangular fork is still accepted on read.
        EQUIRECTANGULAR = 17
    };

    static const std::unordered_map<int, std::pair<CAMERA_MODEL, int32_t>> camera_model_ids = {
        {0, {CAMERA_MODEL::SIMPLE_PINHOLE, 3}},
        {1, {CAMERA_MODEL::PINHOLE, 4}},
        {2, {CAMERA_MODEL::SIMPLE_RADIAL, 4}},
        {3, {CAMERA_MODEL::RADIAL, 5}},
        {4, {CAMERA_MODEL::OPENCV, 8}},
        {5, {CAMERA_MODEL::OPENCV_FISHEYE, 8}},
        {6, {CAMERA_MODEL::FULL_OPENCV, 12}},
        {7, {CAMERA_MODEL::FOV, 5}},
        {8, {CAMERA_MODEL::SIMPLE_RADIAL_FISHEYE, 4}},
        {9, {CAMERA_MODEL::RADIAL_FISHEYE, 5}},
        {10, {CAMERA_MODEL::THIN_PRISM_FISHEYE, 12}},
        {11, {CAMERA_MODEL::UNDEFINED, -1}},
        {17, {CAMERA_MODEL::EQUIRECTANGULAR, 2}}};

    [[nodiscard]] std::pair<size_t, size_t> focal_parameter_indices(const CAMERA_MODEL model) {
        switch (model) {
        case CAMERA_MODEL::SIMPLE_PINHOLE:
        case CAMERA_MODEL::SIMPLE_RADIAL:
        case CAMERA_MODEL::RADIAL:
        case CAMERA_MODEL::SIMPLE_RADIAL_FISHEYE:
        case CAMERA_MODEL::RADIAL_FISHEYE:
            return {0, 0};
        case CAMERA_MODEL::PINHOLE:
        case CAMERA_MODEL::OPENCV:
        case CAMERA_MODEL::OPENCV_FISHEYE:
        case CAMERA_MODEL::FULL_OPENCV:
        case CAMERA_MODEL::FOV:
        case CAMERA_MODEL::THIN_PRISM_FISHEYE:
            return {0, 1};
        default:
            return {std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max()};
        }
    }

    static bool has_invalid_focal_length(const CameraDataIntermediate& camera) {
        const auto model_it = camera_model_ids.find(camera.model_id);
        if (model_it == camera_model_ids.end() ||
            model_it->second.first == CAMERA_MODEL::EQUIRECTANGULAR) {
            return false;
        }

        const auto [focal_x_index, focal_y_index] = focal_parameter_indices(model_it->second.first);
        if (focal_x_index >= camera.params.size() || focal_y_index >= camera.params.size()) {
            return false;
        }

        const float focal_x = camera.params[focal_x_index];
        const float focal_y = camera.params[focal_y_index];
        return !std::isfinite(focal_x) || !std::isfinite(focal_y) || focal_x <= 0.0f || focal_y <= 0.0f;
    }

    static std::unordered_set<uint32_t> invalid_focal_camera_ids(
        const std::unordered_map<uint32_t, CameraDataIntermediate>& cameras) {
        std::unordered_set<uint32_t> invalid_ids;
        for (const auto& [camera_id, camera] : cameras) {
            if (has_invalid_focal_length(camera)) {
                invalid_ids.insert(camera_id);
            }
        }
        return invalid_ids;
    }

    static const std::unordered_map<std::string, CAMERA_MODEL> camera_model_names = {
        {"SIMPLE_PINHOLE", CAMERA_MODEL::SIMPLE_PINHOLE},
        {"PINHOLE", CAMERA_MODEL::PINHOLE},
        {"SIMPLE_RADIAL", CAMERA_MODEL::SIMPLE_RADIAL},
        {"RADIAL", CAMERA_MODEL::RADIAL},
        {"OPENCV", CAMERA_MODEL::OPENCV},
        {"OPENCV_FISHEYE", CAMERA_MODEL::OPENCV_FISHEYE},
        {"FULL_OPENCV", CAMERA_MODEL::FULL_OPENCV},
        {"FOV", CAMERA_MODEL::FOV},
        {"SIMPLE_RADIAL_FISHEYE", CAMERA_MODEL::SIMPLE_RADIAL_FISHEYE},
        {"RADIAL_FISHEYE", CAMERA_MODEL::RADIAL_FISHEYE},
        {"THIN_PRISM_FISHEYE", CAMERA_MODEL::THIN_PRISM_FISHEYE},
        {"EQUIRECTANGULAR", CAMERA_MODEL::EQUIRECTANGULAR},
        // Accept the legacy "SPHERICAL" name (written by the original
        // equirectangular COLMAP fork) as an alias for the same model.
        {"SPHERICAL", CAMERA_MODEL::EQUIRECTANGULAR}};

    // Placeholder focal length for equirectangular/spherical cameras. They carry
    // no real intrinsics; the rasterizer reinterprets K for EQUIRECTANGULAR
    // (focal := full image dimensions, principal point := tile offsets). This
    // value only keeps the FoV/intrinsics bookkeeping non-degenerate and mirrors
    // the convention used by the transforms.json loader.
    static constexpr float EQUIRECTANGULAR_DUMMY_FOCAL = 20.0f;

    static const char* camera_model_name(const int model_id) {
        switch (static_cast<CAMERA_MODEL>(model_id)) {
        case CAMERA_MODEL::SIMPLE_PINHOLE: return "SIMPLE_PINHOLE";
        case CAMERA_MODEL::PINHOLE: return "PINHOLE";
        case CAMERA_MODEL::SIMPLE_RADIAL: return "SIMPLE_RADIAL";
        case CAMERA_MODEL::RADIAL: return "RADIAL";
        case CAMERA_MODEL::OPENCV: return "OPENCV";
        case CAMERA_MODEL::OPENCV_FISHEYE: return "OPENCV_FISHEYE";
        case CAMERA_MODEL::FULL_OPENCV: return "FULL_OPENCV";
        case CAMERA_MODEL::FOV: return "FOV";
        case CAMERA_MODEL::SIMPLE_RADIAL_FISHEYE: return "SIMPLE_RADIAL_FISHEYE";
        case CAMERA_MODEL::RADIAL_FISHEYE: return "RADIAL_FISHEYE";
        case CAMERA_MODEL::THIN_PRISM_FISHEYE: return "THIN_PRISM_FISHEYE";
        // Write the canonical upstream name so exported reconstructions round-
        // trip with current COLMAP (which no longer accepts "SPHERICAL").
        case CAMERA_MODEL::EQUIRECTANGULAR: return "EQUIRECTANGULAR";
        default: return "UNDEFINED";
        }
    }

    constexpr float DISTORTION_ZERO_EPSILON = 1e-8f;

    static bool is_effectively_zero(const float value) {
        return std::abs(value) <= DISTORTION_ZERO_EPSILON;
    }

    static Tensor make_distortion_tensor(std::initializer_list<float> values) {
        const bool all_zero = std::all_of(values.begin(), values.end(), [](const float value) {
            return is_effectively_zero(value);
        });
        if (all_zero) {
            return Tensor::empty({0}, Device::CPU);
        }
        return Tensor::from_vector(std::vector<float>(values), {values.size()}, Device::CPU);
    }

    static std::unexpected<Error> make_ambiguous_image_reference_error(
        const fs::path& images_path,
        const std::string& image_name) {

        const fs::path image_rel_path = lfs::core::utf8_to_path(image_name);
        const std::string basename = lfs::core::path_to_utf8(image_rel_path.filename());

        return make_error(
            ErrorCode::INVALID_DATASET,
            std::format("COLMAP dataset contract violation: image '{}' is ambiguous under '{}': "
                        "multiple files share that basename in subdirectories. "
                        "Preserve the relative image path in COLMAP metadata, for example 'cam_a/{}' instead of '{}'.",
                        image_name,
                        lfs::core::path_to_utf8(images_path),
                        basename,
                        basename),
            images_path);
    }

    static std::unexpected<Error> make_ambiguous_mask_reference_error(
        const fs::path& base_path,
        const std::string& image_name) {

        return make_error(
            ErrorCode::INVALID_DATASET,
            std::format("COLMAP dataset contract violation: mask for image '{}' is ambiguous across the dataset "
                        "mask folders. Keep masks in the same relative subdirectories as the images, for example "
                        "'masks/{}', or rename them uniquely.",
                        image_name,
                        image_name),
            base_path);
    }

    struct BasenameLayoutInfo {
        size_t file_count = 0;
        std::vector<fs::path> sample_relative_paths;
    };

    static std::string format_relative_path_examples(const std::vector<fs::path>& relative_paths) {
        std::string formatted;
        for (size_t i = 0; i < relative_paths.size(); ++i) {
            if (i > 0) {
                formatted += ", ";
            }
            formatted += std::format("'{}'", lfs::core::path_to_utf8(relative_paths[i]));
        }
        return formatted;
    }

    static std::unexpected<Error> make_nested_image_contract_error(
        const fs::path& images_path,
        const std::string& image_name,
        const BasenameLayoutInfo& basename_layout,
        const size_t metadata_reference_count) {

        const fs::path image_rel_path = lfs::core::utf8_to_path(image_name);
        const std::string basename = lfs::core::path_to_utf8(image_rel_path.filename());
        const std::string examples = format_relative_path_examples(basename_layout.sample_relative_paths);
        const std::string example_path = basename_layout.sample_relative_paths.empty()
                                             ? basename
                                             : lfs::core::path_to_utf8(basename_layout.sample_relative_paths.front());

        std::string message = std::format(
            "COLMAP dataset contract violation: image '{}' is referenced by basename only, but {} files with that "
            "basename exist under '{}': {}. Preserve the relative image path in COLMAP metadata, for example '{}' "
            "instead of '{}'.",
            image_name,
            basename_layout.file_count,
            lfs::core::path_to_utf8(images_path),
            examples,
            example_path,
            basename);

        if (metadata_reference_count != basename_layout.file_count) {
            message += std::format(
                " Metadata contains {} record(s) named '{}' while the dataset contains {} file(s) with that "
                "basename, so the export likely flattened or dropped subdirectory images.",
                metadata_reference_count,
                basename,
                basename_layout.file_count);
        }

        return make_error(ErrorCode::INVALID_DATASET, std::move(message), images_path);
    }

    static bool has_any_sidecar_directory(const fs::path& base,
                                          const std::span<const char* const> folders) {
        for (const char* folder : folders) {
            if (safe_is_directory(base / folder)) {
                return true;
            }
        }
        return false;
    }

    static void log_unused_sidecars(const fs::path& base, const LoadOptions& options) {
        if (!options.load_depths && has_any_sidecar_directory(base, DEPTH_SEARCH_FOLDERS)) {
            LOG_INFO("depth maps present but unused (depth loss disabled)");
        }
        if (!options.load_normals && has_any_sidecar_directory(base, NORMAL_SEARCH_FOLDERS)) {
            LOG_INFO("normal maps present but unused (normal loss disabled)");
        }
        if (!options.load_masks && has_any_sidecar_directory(base, MASK_SEARCH_FOLDERS)) {
            LOG_INFO("mask maps present but unused (mask usage disabled)");
        }
    }

    struct ColmapDatasetCaches {
        std::unique_ptr<RecursiveFileCache> images;
        std::unique_ptr<MaskDirCache> masks;
        std::unique_ptr<DepthDirCache> depths;
        std::unique_ptr<NormalDirCache> normals;
    };

    static ColmapDatasetCaches build_colmap_dataset_caches(
        const fs::path& base,
        const fs::path& images_path,
        const LoadOptions& options,
        std::unordered_map<std::string, BasenameLayoutInfo>& basename_layout) {
        ColmapDatasetCaches caches;
        tbb::task_group tasks;
        tasks.run([&] {
            caches.images = std::make_unique<RecursiveFileCache>(
                images_path, options.cancel_requested, [&](const fs::path& relative_path) {
                    if (!is_image_file(relative_path)) {
                        return;
                    }
                    const std::string basename_key = detail::normalize_lookup_key(relative_path.filename());
                    auto& info = basename_layout[basename_key];
                    ++info.file_count;
                    if (info.sample_relative_paths.size() < 2) {
                        info.sample_relative_paths.push_back(relative_path);
                    }
                });
        });
        tasks.run([&] {
            caches.masks = std::make_unique<MaskDirCache>(base, options.cancel_requested);
        });
        tasks.run([&] {
            caches.depths = std::make_unique<DepthDirCache>(base, options.cancel_requested);
        });
        tasks.run([&] {
            caches.normals = std::make_unique<NormalDirCache>(base, options.cancel_requested);
        });
        tasks.wait();

        return caches;
    }

    static CameraMaskLayoutEntry camera_mask_layout_entry(
        const ImageData& image,
        const FileLookupResult& image_file,
        const fs::path& norm_base,
        const fs::path& norm_images) {
        return {
            .lookup_name = image_file.found()
                               ? dataset_mask_lookup_name(image_file.path, image.name, norm_base, norm_images)
                               : image.name,
            .camera_id = static_cast<int>(image.camera_id),
            .image_path = image_file.found() ? image_file.path : fs::path{},
        };
    }

    static Result<ColmapDatasetCaches> validate_colmap_dataset_layout_impl(
        const fs::path& base,
        const std::string& images_folder,
        const std::vector<ImageData>& images,
        const std::unordered_map<uint32_t, CameraDataIntermediate>& cameras,
        const LoadOptions& options = {}) {

        LOG_TIMER_DEBUG("COLMAP validate dataset layout");
        const fs::path images_path = base / lfs::core::utf8_to_path(images_folder);
        if (!safe_is_directory(images_path)) {
            return make_error(ErrorCode::PATH_NOT_FOUND, "Images folder does not exist", images_path);
        }

        log_unused_sidecars(base, options);
        std::unordered_map<std::string, BasenameLayoutInfo> basename_layout;
        ColmapDatasetCaches caches;
        {
            LOG_TIMER_DEBUG("COLMAP assemble: caches");
            caches = build_colmap_dataset_caches(base, images_path, options, basename_layout);
        }

        std::unordered_map<std::string, size_t> basename_only_metadata_counts;
        basename_only_metadata_counts.reserve(images.size());
        const auto invalid_camera_ids = invalid_focal_camera_ids(cameras);
        std::vector<std::string> missing_images;

        for (size_t i = 0; i < images.size(); ++i) {
            if (should_poll_cancel(i)) {
                throw_if_load_cancel_requested(options, "COLMAP metadata validation cancelled");
            }
            const auto& image = images[i];
            if (invalid_camera_ids.contains(image.camera_id)) {
                continue;
            }
            const fs::path image_rel_path = lfs::core::utf8_to_path(image.name).lexically_normal();
            if (image_rel_path.parent_path().empty()) {
                const std::string basename_key = detail::normalize_lookup_key(image_rel_path.filename());
                ++basename_only_metadata_counts[basename_key];
            }
        }

        const auto norm_base = normalize_absolute_dir_path(base);
        const auto norm_images = normalize_absolute_dir_path(images_path);
        std::vector<CameraMaskLayoutEntry> camera_mask_layout_entries;
        if (!options.camera_masks.empty()) {
            camera_mask_layout_entries.reserve(images.size());
        }

        for (size_t i = 0; i < images.size(); ++i) {
            if (should_poll_cancel(i)) {
                throw_if_load_cancel_requested(options, "COLMAP dataset validation cancelled");
            }
            const auto& image = images[i];
            if (invalid_camera_ids.contains(image.camera_id)) {
                continue;
            }
            const fs::path image_rel_path = lfs::core::utf8_to_path(image.name).lexically_normal();
            const std::string basename_key = detail::normalize_lookup_key(image_rel_path.filename());

            if (image_rel_path.parent_path().empty()) {
                if (auto it = basename_layout.find(basename_key);
                    it != basename_layout.end() && it->second.file_count > 1) {
                    return make_nested_image_contract_error(
                        images_path,
                        image.name,
                        it->second,
                        basename_only_metadata_counts[basename_key]);
                }
            }

            const auto image_lookup = caches.images->lookup(image_rel_path);
            if (!options.camera_masks.empty()) {
                camera_mask_layout_entries.push_back(
                    camera_mask_layout_entry(image, image_lookup, norm_base, norm_images));
            }
            if (image_lookup.found()) {
                if (options.load_masks && caches.masks->lookup(image.name).ambiguous()) {
                    return make_ambiguous_mask_reference_error(base, image.name);
                }
                if (options.load_depths && caches.depths->lookup(image.name).ambiguous()) {
                    return make_error(
                        ErrorCode::INVALID_DATASET,
                        std::format("Depth map for image '{}' is ambiguous across the dataset depth folders. "
                                    "Keep depth maps in the same relative subdirectories as the images or rename them uniquely.",
                                    image.name),
                        base);
                }
            } else if (image_lookup.ambiguous()) {
                return make_ambiguous_image_reference_error(images_path, image.name);
            } else {
                missing_images.push_back(image.name);
            }
        }

        if (!images.empty() && missing_images.size() == images.size()) {
            return make_error(
                ErrorCode::EMPTY_DATASET,
                format_all_dataset_images_missing_message(
                    missing_images,
                    lfs::core::path_to_utf8(images_path)),
                images_path);
        }

        if (!options.camera_masks.empty()) {
            if (auto valid = validate_camera_masks_for_layout(
                    camera_mask_layout_entries, options.camera_masks, base, options.load_masks);
                !valid) {
                return std::unexpected(valid.error());
            }
        }

        return caches;
    }

    // -----------------------------------------------------------------------------
    //  Binary-file loader
    // -----------------------------------------------------------------------------
    struct BinaryBuffer {
        std::unique_ptr<char[]> storage;
        size_t byte_size = 0;

        [[nodiscard]] char* data() noexcept { return storage.get(); }
        [[nodiscard]] const char* data() const noexcept { return storage.get(); }
        [[nodiscard]] size_t size() const noexcept { return byte_size; }
        [[nodiscard]] const char* begin() const noexcept { return data(); }
        [[nodiscard]] const char* end() const noexcept { return data() + size(); }
    };

    static std::unique_ptr<BinaryBuffer>
    read_binary(const std::filesystem::path& p) {
        LOG_TRACE("Reading binary file: {}", lfs::core::path_to_utf8(p));
        std::ifstream f;
        if (!lfs::core::open_file_for_read(p, std::ios::binary | std::ios::ate, f)) {
            throw_colmap_error(lfs::ErrorCode::Internal,
                               "Failed to open " + lfs::core::path_to_utf8(p));
        }

        const std::streampos end_position = f.tellg();
        if (end_position == std::streampos{-1}) {
            throw_colmap_error(lfs::ErrorCode::Internal,
                               std::format("Could not determine binary file size for {}",
                                           lfs::core::path_to_utf8(p)));
        }
        const auto file_size = static_cast<std::streamoff>(end_position);
        if (file_size < 0) {
            throw_colmap_error(lfs::ErrorCode::Internal,
                               std::format("Binary file has a negative size: {}",
                                           lfs::core::path_to_utf8(p)));
        }
        if (static_cast<uintmax_t>(file_size) >
            static_cast<uintmax_t>(std::numeric_limits<size_t>::max())) {
            throw_colmap_error(
                lfs::ErrorCode::Internal,
                std::format("binary file size must fit in size_t "
                            "(path='{}', file_bytes={}, size_t_max={})",
                            lfs::core::path_to_utf8(p), file_size,
                            std::numeric_limits<size_t>::max()),
                lfs::SmallFields{}.add("file_bytes", static_cast<std::uint64_t>(file_size)));
        }
        if (static_cast<uintmax_t>(file_size) >
            static_cast<uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
            throw_colmap_error(
                lfs::ErrorCode::Internal,
                std::format("binary file size must fit in one stream read "
                            "(path='{}', file_bytes={}, streamsize_max={})",
                            lfs::core::path_to_utf8(p), file_size,
                            std::numeric_limits<std::streamsize>::max()),
                lfs::SmallFields{}.add("file_bytes", static_cast<std::uint64_t>(file_size)));
        }

        const auto sz = static_cast<std::streamsize>(file_size);
        auto buf = std::make_unique<BinaryBuffer>();
        buf->byte_size = static_cast<size_t>(file_size);
        buf->storage = std::make_unique_for_overwrite<char[]>(buf->byte_size);

        constexpr size_t READ_CHUNK_BYTES = 64ull * 1024ull * 1024ull;
        if (sz > 0) {
            const size_t byte_count = static_cast<size_t>(sz);
            const size_t chunk_count = byte_count / READ_CHUNK_BYTES +
                                       (byte_count % READ_CHUNK_BYTES != 0 ? 1 : 0);
            std::vector<size_t> chunk_actual(chunk_count, 0);
            std::vector<uint8_t> chunk_failed(chunk_count, 0);

#if defined(_WIN32)
            f.close();
            HANDLE handle = CreateFileW(lfs::core::native_fs::native_path(p).c_str(), GENERIC_READ,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
            if (handle == INVALID_HANDLE_VALUE) {
                throw_colmap_error(lfs::ErrorCode::Internal,
                                   "Failed to open " + lfs::core::path_to_utf8(p));
            }
            tbb::parallel_for(size_t{0}, chunk_count, [&](const size_t chunk) {
                const size_t offset = chunk * READ_CHUNK_BYTES;
                const DWORD request = static_cast<DWORD>(
                    std::min(READ_CHUNK_BYTES, byte_count - offset));
                OVERLAPPED operation{};
                operation.Offset = static_cast<DWORD>(offset);
                operation.OffsetHigh = static_cast<DWORD>(offset >> 32);
                operation.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (operation.hEvent == nullptr) {
                    chunk_failed[chunk] = 1;
                    return;
                }
                DWORD transferred = 0;
                const BOOL immediate = ReadFile(handle, buf->data() + offset, request,
                                                nullptr, &operation);
                if (!immediate) {
                    if (GetLastError() != ERROR_IO_PENDING ||
                        !GetOverlappedResult(handle, &operation, &transferred, TRUE)) {
                        CloseHandle(operation.hEvent);
                        chunk_failed[chunk] = 1;
                        return;
                    }
                } else {
                    transferred = request;
                }
                CloseHandle(operation.hEvent);
                chunk_actual[chunk] = static_cast<size_t>(transferred);
                if (transferred != request) {
                    chunk_failed[chunk] = 1;
                }
            });
            CloseHandle(handle);
#elif defined(__unix__) || defined(__APPLE__)
            f.close();
            const int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) {
                throw_colmap_error(lfs::ErrorCode::Internal,
                                   "Failed to open " + lfs::core::path_to_utf8(p));
            }
            tbb::parallel_for(size_t{0}, chunk_count, [&](const size_t chunk) {
                const size_t offset = chunk * READ_CHUNK_BYTES;
                const size_t request = std::min(READ_CHUNK_BYTES, byte_count - offset);
                size_t completed = 0;
                while (completed < request) {
                    const ssize_t count = ::pread(fd, buf->data() + offset + completed,
                                                  request - completed,
                                                  static_cast<off_t>(offset + completed));
                    if (count < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        chunk_failed[chunk] = 1;
                        break;
                    }
                    if (count == 0) {
                        chunk_failed[chunk] = 1;
                        break;
                    }
                    completed += static_cast<size_t>(count);
                }
                chunk_actual[chunk] = completed;
                if (completed != request) {
                    chunk_failed[chunk] = 1;
                }
            });
            ::close(fd);
#else
            f.seekg(0, std::ios::beg);
            if (!f.good()) {
                throw_colmap_error(lfs::ErrorCode::Internal,
                                   std::format("Could not seek binary file: {}",
                                               lfs::core::path_to_utf8(p)));
            }
            f.read(buf->data(), sz);
            chunk_actual[0] = static_cast<size_t>(f.gcount());
            if (!f || f.gcount() != sz) {
                chunk_failed[0] = 1;
            }
#endif

            for (size_t chunk = 0; chunk < chunk_count; ++chunk) {
                if (chunk_failed[chunk]) {
#if defined(_WIN32) || defined(__unix__) || defined(__APPLE__)
                    const size_t expected = std::min(READ_CHUNK_BYTES,
                                                     byte_count - chunk * READ_CHUNK_BYTES);
#else
                    const size_t expected = byte_count;
#endif
                    throw_colmap_error(
                        lfs::ErrorCode::DataLoss,
                        "Short read on " + lfs::core::path_to_utf8(p),
                        lfs::SmallFields{}
                            .add("expected_bytes", static_cast<std::int64_t>(expected))
                            .add("actual_bytes", static_cast<std::int64_t>(chunk_actual[chunk])));
                }
            }
        }
        LOG_TRACE("Read {} bytes from {}", sz, lfs::core::path_to_utf8(p));
        return buf;
    }

    // -----------------------------------------------------------------------------
    //  Helper to extract scale factor from folder name
    // -----------------------------------------------------------------------------
    static float extract_scale_from_folder(const std::string& images_folder) {
        auto folder_path = lfs::core::utf8_to_path(images_folder);
        if (!folder_path.has_filename()) {
            folder_path = folder_path.parent_path();
        }
        const std::string folder_name = lfs::core::path_to_utf8(folder_path.filename());
        size_t underscore_pos = folder_name.rfind('_');
        if (underscore_pos != std::string::npos) {
            std::string suffix = folder_name.substr(underscore_pos + 1);
            try {
                float factor = std::stof(suffix);
                if (factor > 0 && factor <= 16) {
                    LOG_DEBUG("Extracted scale factor {} from folder name", factor);
                    return factor;
                }
            } catch (...) {
            }
        }
        return 1.0f;
    }

    // -----------------------------------------------------------------------------
    //  images.bin
    // -----------------------------------------------------------------------------
    std::vector<ImageData> read_images_binary(const std::filesystem::path& file_path,
                                              const LoadOptions& options = {},
                                              SkipTally* pose_tally = nullptr,
                                              SkipTally* point2d_tally = nullptr) {
        LOG_TIMER_TRACE("Read images.bin");
        std::unique_ptr<BinaryBuffer> buf_owner;
        {
            LOG_TIMER_DEBUG("COLMAP images.bin read");
            buf_owner = read_binary(file_path);
        }
        const char* cur = buf_owner->data();
        const char* end = cur + buf_owner->size();

        const uint64_t n_images = read_u64(cur, end, "images.bin image count");
        constexpr size_t MIN_IMAGE_RECORD_BYTES = sizeof(uint32_t) + 7 * sizeof(double) +
                                                  sizeof(uint32_t) + 1 + sizeof(uint64_t);
        if (n_images == 0) {
            throw_colmap_error(lfs::ErrorCode::DataLoss,
                               std::format("images.bin must declare at least one image (image_count={})", n_images),
                               lfs::SmallFields{}.add("image_count", n_images));
        }
        if (n_images > static_cast<uint64_t>(end - cur) / MIN_IMAGE_RECORD_BYTES) {
            throw_colmap_error(
                lfs::ErrorCode::DataLoss,
                std::format("images.bin image count exceeds the remaining payload "
                            "(image_count={}, remaining_bytes={}, minimum_record_bytes={})",
                            n_images, static_cast<size_t>(end - cur), MIN_IMAGE_RECORD_BYTES),
                lfs::SmallFields{}
                    .add("image_count", n_images)
                    .add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
        }
        struct ImageRecordSpan {
            const char* begin = nullptr;
            const char* end = nullptr;
        };
        std::vector<ImageRecordSpan> records(n_images);

        // The offset pass performs every structural read in record order. It
        // therefore retains the old first-error taxonomy while making the
        // independent record bodies available to the parallel parser.
        for (uint64_t i = 0; i < n_images; ++i) {
            if (should_poll_cancel(static_cast<size_t>(i))) {
                throw_if_load_cancel_requested(options, "COLMAP image metadata load cancelled");
            }
            records[i].begin = cur;
            const uint32_t image_id = read_u32(cur, end, "images.bin image id");
            for (int k = 0; k < 7; ++k) {
                (void)read_f64(cur, end, k < 4 ? "images.bin quaternion" : "images.bin translation");
            }
            (void)read_u32(cur, end, "images.bin camera id");
            const void* terminator = std::memchr(cur, '\0', static_cast<size_t>(end - cur));
            if (terminator == nullptr) {
                throw_colmap_error(
                    lfs::ErrorCode::DataLoss,
                    std::format("images.bin image name must be null-terminated "
                                "(record_index={}, image_id={}, remaining_bytes={})",
                                i, image_id, static_cast<size_t>(end - cur)),
                    lfs::SmallFields{}.add("record_index", i));
            }
            cur = static_cast<const char*>(terminator) + 1;
            const uint64_t npts = read_u64(cur, end, "images.bin point2D count");
            constexpr size_t POINT2D_RECORD_BYTES = 2 * sizeof(double) + sizeof(uint64_t);
            if (npts > static_cast<uint64_t>(end - cur) / POINT2D_RECORD_BYTES) {
                throw_colmap_error(
                    lfs::ErrorCode::DataLoss,
                    std::format("images.bin point2D count exceeds the remaining payload "
                                "(image_id={}, point_count={}, remaining_bytes={}, record_bytes={})",
                                image_id, npts, static_cast<size_t>(end - cur), POINT2D_RECORD_BYTES),
                    lfs::SmallFields{}
                        .add("point_count", npts)
                        .add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
            }
            cur += static_cast<size_t>(npts) * POINT2D_RECORD_BYTES;
            records[i].end = cur;
        }

        LOG_DEBUG("Reading {} images from binary file", n_images);
        std::vector<ImageData> parsed(n_images);
        std::vector<uint8_t> valid(n_images, 0);
        std::vector<SkipTally> point2d_tallies(point2d_tally ? n_images : 0);
        std::atomic<bool> cancelled = false;
        {
            LOG_TIMER_DEBUG("COLMAP images.bin parse");
            tbb::parallel_for(size_t{0}, static_cast<size_t>(n_images), [&](const size_t i) {
                if (should_poll_cancel(i) && is_load_cancel_requested(options)) {
                    cancelled.store(true, std::memory_order_relaxed);
                    return;
                }
                const char* record_cur = records[i].begin;
                const char* record_end = records[i].end;
                auto& img = parsed[i];
                img.image_id = read_u32(record_cur, record_end, "images.bin image id");
                for (int k = 0; k < 4; ++k) {
                    img.qvec[k] = static_cast<float>(read_f64(record_cur, record_end, "images.bin quaternion"));
                }
                for (int k = 0; k < 3; ++k) {
                    img.tvec[k] = static_cast<float>(read_f64(record_cur, record_end, "images.bin translation"));
                }
                img.camera_id = read_u32(record_cur, record_end, "images.bin camera id");
                const char* name_end = static_cast<const char*>(
                    std::memchr(record_cur, '\0', static_cast<size_t>(record_end - record_cur)));
                img.name.assign(record_cur, name_end);
                record_cur = name_end + 1;
                bool image_valid = !img.name.empty();
                const uint64_t npts = read_u64(record_cur, record_end, "images.bin point2D count");
                img.points2D.reserve(npts);
                auto* local_point2d_tally = point2d_tally ? &point2d_tallies[i] : nullptr;
                for (uint64_t j = 0; j < npts; ++j) {
                    ImagePoint2D point;
                    point.x = read_f64(record_cur, record_end, "images.bin point2D x");
                    point.y = read_f64(record_cur, record_end, "images.bin point2D y");
                    point.point3D_id = read_u64(record_cur, record_end, "images.bin point3D id");
                    if (std::isfinite(point.x) && std::isfinite(point.y)) {
                        img.points2D.push_back(point);
                    } else if (local_point2d_tally) {
                        local_point2d_tally->record(std::format("image_id={},point_index={}", img.image_id, j));
                    }
                }
                const double qnorm = std::sqrt(
                    static_cast<double>(img.qvec[0]) * img.qvec[0] +
                    static_cast<double>(img.qvec[1]) * img.qvec[1] +
                    static_cast<double>(img.qvec[2]) * img.qvec[2] +
                    static_cast<double>(img.qvec[3]) * img.qvec[3]);
                image_valid = image_valid && std::isfinite(qnorm) && std::abs(qnorm - 1.0) <= 1e-4 &&
                              std::ranges::all_of(img.tvec, [](const float value) { return std::isfinite(value); });
                valid[i] = image_valid ? 1 : 0;
            });
        }
        if (cancelled.load(std::memory_order_relaxed)) {
            throw_if_load_cancel_requested(options, "COLMAP image metadata load cancelled");
        }

        std::vector<ImageData> images;
        images.reserve(n_images);
        std::unordered_set<uint32_t> image_ids;
        std::unordered_set<std::string> image_names;
        for (size_t i = 0; i < parsed.size(); ++i) {
            if (point2d_tally) {
                point2d_tally->merge(point2d_tallies[i]);
            }
            auto& img = parsed[i];
            if (!valid[i]) {
                if (pose_tally) {
                    pose_tally->record(std::format("image_id={}", img.image_id));
                }
                continue;
            }
            if (!image_ids.insert(img.image_id).second) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("images.bin image ids must be unique among kept images "
                                               "(record_index={}, image_id={})",
                                               i, img.image_id),
                                   lfs::SmallFields{}.add("image_id", static_cast<uint64_t>(img.image_id)));
            }
            if (!image_names.insert(img.name).second) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("images.bin image names must be unique among kept images "
                                               "(record_index={}, image_id={}, name='{}')",
                                               i, img.image_id, img.name),
                                   lfs::SmallFields{}.add("name", img.name));
            }
            images.push_back(std::move(img));
        }
        if (cur != end) {
            throw_colmap_error(lfs::ErrorCode::DataLoss,
                               "images.bin: trailing bytes",
                               lfs::SmallFields{}.add("images_read", images.size()));
        }
        if (images.empty()) {
            throw_colmap_error(
                lfs::ErrorCode::DataLoss,
                "images.bin contains no usable images",
                lfs::SmallFields{}
                    .add("declared_count", n_images)
                    .add("skipped_count", pose_tally ? pose_tally->count() : 0));
        }
        return images;
    }

    // -----------------------------------------------------------------------------
    //  cameras.bin
    // -----------------------------------------------------------------------------
    std::unordered_map<uint32_t, CameraDataIntermediate>
    read_cameras_binary(const std::filesystem::path& file_path,
                        float scale_factor = 1.0f,
                        const LoadOptions& options = {},
                        SkipTally* tally = nullptr) {
        LOG_TIMER_TRACE("Read cameras.bin");
        LFS_ASSERT_MSG(std::isfinite(scale_factor) && scale_factor > 0.0f,
                       std::format("COLMAP camera scale factor must be finite and positive "
                                   "(scale_factor={}, path='{}')",
                                   scale_factor, lfs::core::path_to_utf8(file_path)));
        auto buf_owner = read_binary(file_path);
        const char* cur = buf_owner->data();
        const char* end = cur + buf_owner->size();

        const uint64_t n_cams = read_u64(cur, end, "cameras.bin camera count");
        constexpr size_t MIN_CAMERA_RECORD_BYTES = 2 * sizeof(uint32_t) +
                                                   2 * sizeof(uint64_t);
        if (n_cams == 0) {
            throw_colmap_error(lfs::ErrorCode::DataLoss,
                               std::format("cameras.bin must declare at least one camera "
                                           "(camera_count={}, path='{}', remaining_bytes={})",
                                           n_cams, lfs::core::path_to_utf8(file_path),
                                           static_cast<size_t>(end - cur)),
                               lfs::SmallFields{}.add("camera_count", n_cams));
        }
        if (n_cams > static_cast<uint64_t>(end - cur) / MIN_CAMERA_RECORD_BYTES) {
            throw_colmap_error(
                lfs::ErrorCode::DataLoss,
                std::format("cameras.bin camera count must fit the remaining payload "
                            "(camera_count={}, remaining_bytes={}, minimum_record_bytes={}, path='{}')",
                            n_cams, static_cast<size_t>(end - cur), MIN_CAMERA_RECORD_BYTES,
                            lfs::core::path_to_utf8(file_path)),
                lfs::SmallFields{}
                    .add("camera_count", n_cams)
                    .add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
        }
        LOG_DEBUG("Reading {} cameras from binary file{}", n_cams,
                  scale_factor != 1.0f ? std::format(" with scale factor {}", scale_factor) : "");

        std::unordered_map<uint32_t, CameraDataIntermediate> cams;
        cams.reserve(n_cams);

        for (uint64_t i = 0; i < n_cams; ++i) {
            if (should_poll_cancel(static_cast<size_t>(i))) {
                throw_if_load_cancel_requested(options, "COLMAP camera metadata load cancelled");
            }
            CameraDataIntermediate cam;
            cam.camera_id = read_u32(cur, end, "cameras.bin camera id");
            cam.model_id = read_i32(cur, end, "cameras.bin model id");
            const uint64_t width = read_u64(cur, end, "cameras.bin width");
            const uint64_t height = read_u64(cur, end, "cameras.bin height");
            bool valid = width > 0 && height > 0 &&
                         width <= static_cast<uint64_t>(std::numeric_limits<int>::max()) &&
                         height <= static_cast<uint64_t>(std::numeric_limits<int>::max());
            if (valid) {
                cam.width = static_cast<int>(width);
                cam.height = static_cast<int>(height);
                cam.original_width = cam.width;
                cam.original_height = cam.height;
                if (scale_factor != 1.0f) {
                    cam.width = static_cast<int>(cam.width / scale_factor);
                    cam.height = static_cast<int>(cam.height / scale_factor);
                }
                valid = cam.width > 0 && cam.height > 0;
            }

            auto it = camera_model_ids.find(cam.model_id);
            if (it == camera_model_ids.end() || it->second.second < 0) {
                throw_colmap_error(lfs::ErrorCode::Unsupported,
                                   std::format("Unsupported camera-model id: {}", cam.model_id),
                                   lfs::SmallFields{}.add("model_id", static_cast<std::int64_t>(cam.model_id)));
            }

            int32_t param_cnt = it->second.second;
            cam.params.resize(param_cnt);
            const auto [focal_x_index, focal_y_index] = focal_parameter_indices(it->second.first);

            for (int j = 0; j < param_cnt; j++) {
                const double parameter = read_f64(cur, end, "cameras.bin parameter");
                const bool is_focal = static_cast<size_t>(j) == focal_x_index ||
                                      static_cast<size_t>(j) == focal_y_index;
                const bool representable = std::isfinite(parameter) &&
                                           std::abs(parameter) <= std::numeric_limits<float>::max();
                if (representable) {
                    cam.params[j] = static_cast<float>(parameter);
                } else if (is_focal) {
                    cam.params[j] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    valid = false;
                }
                valid = valid && (representable || is_focal);
            }

            if (!valid) {
                if (tally) {
                    tally->record(std::format("camera_id={}", cam.camera_id));
                }
                continue;
            }
            const uint32_t camera_id = cam.camera_id;
            const auto [_, inserted] = cams.emplace(camera_id, std::move(cam));
            if (!inserted) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("cameras.bin camera ids must be unique among kept cameras "
                                               "(camera_id={}, record_index={}, parsed_unique_count={})",
                                               camera_id, i, cams.size()),
                                   lfs::SmallFields{}.add("camera_id", static_cast<std::uint64_t>(camera_id)));
            }
        }

        if (cur != end) {
            throw_colmap_error(lfs::ErrorCode::DataLoss,
                               "cameras.bin: trailing bytes",
                               lfs::SmallFields{}.add("cameras_read", cams.size()));
        }
        if (cams.empty()) {
            throw_colmap_error(
                lfs::ErrorCode::DataLoss,
                "cameras.bin contains no usable cameras",
                lfs::SmallFields{}
                    .add("declared_count", n_cams)
                    .add("skipped_count", tally ? tally->count() : 0));
        }
        return cams;
    }

    // -----------------------------------------------------------------------------
    //  points3D.bin
    // -----------------------------------------------------------------------------
    std::vector<Point3DData> read_point3D_binary_records(const std::filesystem::path& file_path,
                                                         const LoadOptions& options = {},
                                                         SkipTally* tally = nullptr) {
        LOG_TIMER_TRACE("Read points3D.bin");
        std::unique_ptr<BinaryBuffer> buf_owner;
        {
            LOG_TIMER_DEBUG("COLMAP points3D read");
            buf_owner = read_binary(file_path);
        }
        LOG_TIMER_DEBUG("COLMAP points3D parse");
        const char* cur = buf_owner->data();
        const char* end = cur + buf_owner->size();

        const uint64_t N = read_u64(cur, end, "points3D.bin point count");
        constexpr size_t MIN_POINT3D_RECORD_BYTES = sizeof(uint64_t) + 3 * sizeof(double) + 3 +
                                                    sizeof(double) + sizeof(uint64_t);
        if (N > static_cast<uint64_t>(end - cur) / MIN_POINT3D_RECORD_BYTES) {
            throw_colmap_error(
                lfs::ErrorCode::DataLoss,
                std::format("points3D.bin point count must fit the remaining payload "
                            "(point_count={}, remaining_bytes={}, minimum_record_bytes={}, path='{}')",
                            N, static_cast<size_t>(end - cur), MIN_POINT3D_RECORD_BYTES,
                            lfs::core::path_to_utf8(file_path)),
                lfs::SmallFields{}
                    .add("point_count", N)
                    .add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
        }
        struct PointRecordSpan {
            const char* begin = nullptr;
            const char* end = nullptr;
            uint64_t point_id = 0;
            uint64_t track_length = 0;
        };
        std::vector<PointRecordSpan> records(N);
        for (uint64_t i = 0; i < N; ++i) {
            if (should_poll_cancel(static_cast<size_t>(i))) {
                throw_if_load_cancel_requested(options, "COLMAP point cloud load cancelled");
            }
            records[i].begin = cur;
            records[i].point_id = read_u64(cur, end, "points3D.bin point id");
            (void)read_f64(cur, end, "points3D.bin x");
            (void)read_f64(cur, end, "points3D.bin y");
            (void)read_f64(cur, end, "points3D.bin z");
            if (static_cast<size_t>(end - cur) < 3) {
                throw_colmap_error(
                    lfs::ErrorCode::DataLoss,
                    std::format("points3D.bin color payload requires three remaining bytes "
                                "(point_id={}, remaining_bytes={}, required_bytes=3, record_index={})",
                                records[i].point_id, static_cast<size_t>(end - cur), i),
                    lfs::SmallFields{}.add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
            }
            cur += 3;
            (void)read_f64(cur, end, "points3D.bin error");
            const uint64_t track_len = read_u64(cur, end, "points3D.bin track length");
            if (track_len > static_cast<uint64_t>(end - cur) / (2 * sizeof(uint32_t))) {
                throw_colmap_error(
                    lfs::ErrorCode::DataLoss,
                    std::format("points3D.bin track length must fit the remaining payload "
                                "(point_id={}, track_length={}, remaining_bytes={}, track_record_bytes={})",
                                records[i].point_id, track_len, static_cast<size_t>(end - cur),
                                2 * sizeof(uint32_t)),
                    lfs::SmallFields{}
                        .add("track_length", track_len)
                        .add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
            }
            cur += static_cast<size_t>(track_len) * 2 * sizeof(uint32_t);
            records[i].track_length = track_len;
            records[i].end = cur;
        }
        LOG_DEBUG("Reading {} 3D points from binary file", N);
        std::vector<Point3DData> parsed(N);
        // Keep the public Point3DData::track representation, but perform its
        // vector allocations in one ordered pass. The parallel pass then only
        // fills already-sized storage and cannot serialize on the allocator.
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) {
            parsed[i].track_count = static_cast<size_t>(records[i].track_length);
            parsed[i].track.resize(static_cast<size_t>(records[i].track_length));
        }
        std::vector<uint8_t> valid(N, 0);
        std::vector<std::string> invalid_samples;
        size_t invalid_count = 0;
        std::mutex tally_mutex;
        std::atomic<bool> cancelled = false;
        {
            tbb::parallel_for(size_t{0}, static_cast<size_t>(N), [&](const size_t i) {
                if (should_poll_cancel(i) && is_load_cancel_requested(options)) {
                    cancelled.store(true, std::memory_order_relaxed);
                    return;
                }
                const char* record_cur = records[i].begin;
                const char* record_end = records[i].end;
                auto& point = parsed[i];
                point.point3D_id = read_u64(record_cur, record_end, "points3D.bin point id");
                point.xyz[0] = read_f64(record_cur, record_end, "points3D.bin x");
                point.xyz[1] = read_f64(record_cur, record_end, "points3D.bin y");
                point.xyz[2] = read_f64(record_cur, record_end, "points3D.bin z");
                bool point_valid = std::ranges::all_of(point.xyz, [](const double value) { return std::isfinite(value); });
                point.color[0] = static_cast<uint8_t>(*record_cur++);
                point.color[1] = static_cast<uint8_t>(*record_cur++);
                point.color[2] = static_cast<uint8_t>(*record_cur++);
                point.error = read_f64(record_cur, record_end, "points3D.bin error");
                point_valid = point_valid && std::isfinite(point.error);
                const uint64_t track_len = read_u64(record_cur, record_end, "points3D.bin track length");
                point.track_count = static_cast<size_t>(track_len);
                for (uint64_t j = 0; j < track_len; ++j) {
                    auto& track = point.track[static_cast<size_t>(j)];
                    track.image_id = read_u32(record_cur, record_end, "points3D.bin track image id");
                    track.point2D_idx = read_u32(record_cur, record_end, "points3D.bin track point index");
                }
                valid[i] = point_valid ? 1 : 0;
                if (!point_valid && tally) {
                    std::lock_guard lock(tally_mutex);
                    ++invalid_count;
                    if (invalid_samples.size() < 16) {
                        invalid_samples.push_back(std::format("point_id={}", point.point3D_id));
                    }
                }
            });
        }
        if (cancelled.load(std::memory_order_relaxed)) {
            throw_if_load_cancel_requested(options, "COLMAP point cloud load cancelled");
        }
        if (tally && invalid_count > 0) {
            for (size_t k = 0; k < invalid_count; ++k) {
                tally->record(k < invalid_samples.size() ? invalid_samples[k] : std::string{});
            }
        }

        std::vector<Point3DData> points;
        points.reserve(N);
        std::unordered_set<uint64_t> point_ids;
        point_ids.reserve(N);
        for (size_t i = 0; i < parsed.size(); ++i) {
            auto& point = parsed[i];
            if (!valid[i]) {
                continue;
            }
            if (!point_ids.insert(point.point3D_id).second) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("points3D.bin point ids must be unique among kept points "
                                               "(point_id={}, record_index={}, point_count={}, unique_count={})",
                                               point.point3D_id, i, N, point_ids.size()),
                                   lfs::SmallFields{}.add("point_id", point.point3D_id));
            }
            points.push_back(std::move(point));
        }
        if (cur != end) {
            throw_colmap_error(lfs::ErrorCode::DataLoss,
                               "points3D.bin: trailing bytes",
                               lfs::SmallFields{}.add("points_read", points.size()));
        }
        return points;
    }

    namespace {
        struct ColmapMappedFile {
            const char* data = nullptr;
            size_t size = 0;

#ifdef _WIN32
            HANDLE file_handle = INVALID_HANDLE_VALUE;
            HANDLE mapping_handle = INVALID_HANDLE_VALUE;

            ~ColmapMappedFile() {
                if (data)
                    UnmapViewOfFile(data);
                if (mapping_handle != INVALID_HANDLE_VALUE)
                    CloseHandle(mapping_handle);
                if (file_handle != INVALID_HANDLE_VALUE)
                    CloseHandle(file_handle);
            }

            bool map(const std::filesystem::path& filepath) {
                file_handle = CreateFileW(lfs::core::native_fs::native_path(filepath).c_str(), GENERIC_READ,
                                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                          nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                if (file_handle == INVALID_HANDLE_VALUE)
                    return false;
                LARGE_INTEGER li{};
                if (!GetFileSizeEx(file_handle, &li) || li.QuadPart <= 0)
                    return false;
                size = static_cast<size_t>(li.QuadPart);
                mapping_handle = CreateFileMappingW(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
                if (!mapping_handle)
                    return false;
                void* view = MapViewOfFile(mapping_handle, FILE_MAP_READ, 0, 0, 0);
                if (!view)
                    return false;
                data = static_cast<const char*>(view);
                return true;
            }
#else
            int fd = -1;

            ~ColmapMappedFile() {
                if (data && data != MAP_FAILED)
                    munmap(const_cast<char*>(data), size);
                if (fd >= 0)
                    close(fd);
            }

            bool map(const std::filesystem::path& filepath) {
                fd = open(filepath.c_str(), O_RDONLY);
                if (fd < 0)
                    return false;
                struct stat st {};
                if (fstat(fd, &st) < 0 || st.st_size <= 0)
                    return false;
                size = static_cast<size_t>(st.st_size);
                void* view = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
                if (view == MAP_FAILED)
                    return false;
                data = static_cast<const char*>(view);
                if (size >= (16ull << 20)) {
                    madvise(view, size, MADV_SEQUENTIAL);
                    madvise(view, size, MADV_WILLNEED);
                }
                return true;
            }
#endif
        };

        // Direct single-pass memory-mapped reader for points3D.bin -> PointCloud when
        // per-point track records are not requested. Avoids PointRecordSpan, Point3DData,
        // per-point track vector allocations, and hash table overhead for sorted IDs.
        PointCloud read_point3D_binary_direct(const std::filesystem::path& file_path,
                                              const LoadOptions& options = {},
                                              SkipTally* tally = nullptr) {
            LOG_TIMER_TRACE("Read points3D.bin direct");
            ColmapMappedFile mapped;
            std::unique_ptr<BinaryBuffer> fallback_buf;
            const char* cur = nullptr;
            const char* end = nullptr;
            if (mapped.map(file_path)) {
                cur = mapped.data;
                end = cur + mapped.size;
            } else {
                fallback_buf = read_binary(file_path);
                cur = fallback_buf->data();
                end = cur + fallback_buf->size();
            }

            const uint64_t N = read_u64(cur, end, "points3D.bin point count");
            constexpr size_t MIN_POINT3D_RECORD_BYTES =
                sizeof(uint64_t) + 3 * sizeof(double) + 3 + sizeof(double) + sizeof(uint64_t);
            if (N > static_cast<uint64_t>(end - cur) / MIN_POINT3D_RECORD_BYTES) {
                throw_colmap_error(
                    lfs::ErrorCode::DataLoss,
                    std::format("points3D.bin point count must fit the remaining payload "
                                "(point_count={}, remaining_bytes={}, minimum_record_bytes={}, path='{}')",
                                N, static_cast<size_t>(end - cur), MIN_POINT3D_RECORD_BYTES,
                                lfs::core::path_to_utf8(file_path)),
                    lfs::SmallFields{}
                        .add("point_count", N)
                        .add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
            }
            if (N == 0) {
                if (cur != end) {
                    throw_colmap_error(lfs::ErrorCode::DataLoss,
                                       "points3D.bin: trailing bytes",
                                       lfs::SmallFields{}.add("points_read", uint64_t{0}));
                }
                return {};
            }

            Tensor means = Tensor::empty({static_cast<size_t>(N), size_t{3}}, Device::CPU, DataType::Float32);
            Tensor colors = Tensor::empty({static_cast<size_t>(N), size_t{3}}, Device::CPU, DataType::UInt8);
            float* const means_ptr = means.ptr<float>();
            uint8_t* const colors_ptr = colors.ptr<uint8_t>();

            std::vector<uint64_t> kept_ids;
            kept_ids.reserve(static_cast<size_t>(N));
            bool strictly_increasing = true;
            uint64_t prev_id = 0;
            size_t kept = 0;

            for (uint64_t i = 0; i < N; ++i) {
                if (should_poll_cancel(static_cast<size_t>(i))) {
                    throw_if_load_cancel_requested(options, "COLMAP point cloud load cancelled");
                }
                uint64_t point_id = 0;
                double xyz[3] = {0.0, 0.0, 0.0};
                uint8_t rgb[3] = {0, 0, 0};
                double err = 0.0;
                uint64_t track_len = 0;

                if (static_cast<size_t>(end - cur) >= MIN_POINT3D_RECORD_BYTES) {
                    std::memcpy(&point_id, cur, sizeof(uint64_t));
                    std::memcpy(xyz, cur + 8, 3 * sizeof(double));
                    rgb[0] = static_cast<uint8_t>(cur[32]);
                    rgb[1] = static_cast<uint8_t>(cur[33]);
                    rgb[2] = static_cast<uint8_t>(cur[34]);
                    std::memcpy(&err, cur + 35, sizeof(double));
                    std::memcpy(&track_len, cur + 43, sizeof(uint64_t));
                    cur += MIN_POINT3D_RECORD_BYTES;
                } else {
                    point_id = read_u64(cur, end, "points3D.bin point id");
                    xyz[0] = read_f64(cur, end, "points3D.bin x");
                    xyz[1] = read_f64(cur, end, "points3D.bin y");
                    xyz[2] = read_f64(cur, end, "points3D.bin z");
                    if (static_cast<size_t>(end - cur) < 3) {
                        throw_colmap_error(
                            lfs::ErrorCode::DataLoss,
                            std::format("points3D.bin color payload requires three remaining bytes "
                                        "(point_id={}, remaining_bytes={}, required_bytes=3, record_index={})",
                                        point_id, static_cast<size_t>(end - cur), i),
                            lfs::SmallFields{}.add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
                    }
                    rgb[0] = static_cast<uint8_t>(*cur++);
                    rgb[1] = static_cast<uint8_t>(*cur++);
                    rgb[2] = static_cast<uint8_t>(*cur++);
                    err = read_f64(cur, end, "points3D.bin error");
                    track_len = read_u64(cur, end, "points3D.bin track length");
                }

                if (track_len > static_cast<uint64_t>(end - cur) / (2 * sizeof(uint32_t))) {
                    throw_colmap_error(
                        lfs::ErrorCode::DataLoss,
                        std::format("points3D.bin track length must fit the remaining payload "
                                    "(point_id={}, track_length={}, remaining_bytes={}, track_record_bytes={})",
                                    point_id, track_len, static_cast<size_t>(end - cur),
                                    2 * sizeof(uint32_t)),
                        lfs::SmallFields{}
                            .add("track_length", track_len)
                            .add("remaining_bytes", static_cast<std::uint64_t>(end - cur)));
                }
                cur += static_cast<size_t>(track_len) * 2 * sizeof(uint32_t);

                const bool point_valid =
                    std::isfinite(xyz[0]) && std::isfinite(xyz[1]) &&
                    std::isfinite(xyz[2]) && std::isfinite(err);
                if (!point_valid) {
                    if (tally) {
                        tally->record(std::format("point_id={}", point_id));
                    }
                    continue;
                }

                if (kept > 0 && point_id <= prev_id) {
                    strictly_increasing = false;
                }
                prev_id = point_id;
                kept_ids.push_back(point_id);

                means_ptr[kept * 3 + 0] = static_cast<float>(xyz[0]);
                means_ptr[kept * 3 + 1] = static_cast<float>(xyz[1]);
                means_ptr[kept * 3 + 2] = static_cast<float>(xyz[2]);
                colors_ptr[kept * 3 + 0] = rgb[0];
                colors_ptr[kept * 3 + 1] = rgb[1];
                colors_ptr[kept * 3 + 2] = rgb[2];
                ++kept;
            }

            if (!strictly_increasing) {
                std::unordered_set<uint64_t> seen;
                seen.reserve(kept);
                for (size_t idx = 0; idx < kept; ++idx) {
                    if (!seen.insert(kept_ids[idx]).second) {
                        throw_colmap_error(
                            lfs::ErrorCode::DataLoss,
                            std::format("points3D.bin point ids must be unique among kept points "
                                        "(point_id={}, record_index={}, point_count={}, unique_count={})",
                                        kept_ids[idx], idx, N, seen.size()),
                            lfs::SmallFields{}.add("point_id", kept_ids[idx]));
                    }
                }
            }

            if (cur != end) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   "points3D.bin: trailing bytes",
                                   lfs::SmallFields{}.add("points_read", kept));
            }
            if (kept == 0) {
                return {};
            }
            if (kept < static_cast<size_t>(N)) {
                means = means.slice(0, 0, kept).contiguous();
                colors = colors.slice(0, 0, kept).contiguous();
            }
            PointCloud cloud(std::move(means), std::move(colors));
            cloud.render_cache_revision = 1;
            return cloud;
        }
    } // namespace

    // Parallax a track must still resolve at a point's depth, in pixels.
    constexpr double kResolvedParallaxPixels = 0.25;

    // Each image's centre and focal, by image id, for clamp_unresolved_depths.
    static void record_views(const std::vector<ImageData>& images,
                             const std::unordered_map<uint32_t, CameraDataIntermediate>& cameras,
                             ColmapPointCloudRecords& records) {
        records.views.clear();
        for (const auto& image : images) {
            const auto camera = cameras.find(image.camera_id);
            if (camera == cameras.end() || camera->second.params.empty())
                continue;
            const auto r = qvec2rotmat_values(image.qvec);
            std::array<double, 4> view{0.0, 0.0, 0.0, camera->second.params[0]};
            for (int a = 0; a < 3; ++a)
                view[a] = -(r[a] * image.tvec[0] + r[3 + a] * image.tvec[1] + r[6 + a] * image.tvec[2]);
            records.views.emplace(image.image_id, view);
        }
    }

    // Moves each point beyond the depth at which its track's baseline across its ray resolves kResolvedParallaxPixels
    // along that ray, from the track's mean centre, to that depth.
    static void clamp_unresolved_depths(std::vector<Point3DData>& points,
                                        const std::unordered_map<uint32_t, std::array<double, 4>>& views) {
        std::atomic<size_t> moved{0};
        tbb::parallel_for(tbb::blocked_range<size_t>(0, points.size(), 4096), [&](const tbb::blocked_range<size_t>& range) {
            std::vector<std::array<double, 4>> track;
            std::vector<double> focals;
            size_t moved_here = 0;
            for (size_t i = range.begin(); i != range.end(); ++i) {
                auto& point = points[i];
                track.clear();
                for (const auto& element : point.track)
                    if (const auto view = views.find(element.image_id); view != views.end())
                        track.push_back(view->second);
                if (track.size() < 2)
                    continue;
                double center[3] = {0.0, 0.0, 0.0};
                for (const auto& view : track)
                    for (int a = 0; a < 3; ++a)
                        center[a] += view[a] / static_cast<double>(track.size());
                const double ray[3] = {point.xyz[0] - center[0], point.xyz[1] - center[1], point.xyz[2] - center[2]};
                const double depth = std::sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
                if (!(depth > 0.0) || !std::isfinite(depth))
                    continue;
                double across_sq = 0.0;
                focals.clear();
                for (const auto& view : track) {
                    const double offset[3] = {view[0] - center[0], view[1] - center[1], view[2] - center[2]};
                    const double along = (offset[0] * ray[0] + offset[1] * ray[1] + offset[2] * ray[2]) / depth;
                    across_sq = std::max(across_sq,
                                         offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2] - along * along);
                    focals.push_back(view[3]);
                }
                std::nth_element(focals.begin(), focals.begin() + focals.size() / 2, focals.end());
                const double limit = focals[focals.size() / 2] * 2.0 * std::sqrt(across_sq) / kResolvedParallaxPixels;
                if (!(limit > 0.0) || depth <= limit)
                    continue;
                for (int a = 0; a < 3; ++a)
                    point.xyz[a] = center[a] + ray[a] * (limit / depth);
                ++moved_here;
            }
            moved += moved_here;
        });
        if (moved > 0)
            LOG_INFO("COLMAP: moved {} of {} sparse points with unresolved depth to their parallax limit", moved.load(),
                     points.size());
    }

    PointCloud point3D_records_to_point_cloud(const std::vector<Point3DData>& points) {
        const uint64_t N = points.size();
        if (N == 0) {
            return {};
        }

        Tensor means = Tensor::empty({static_cast<size_t>(N), size_t{3}}, Device::CPU, DataType::Float32);
        Tensor colors_tensor = Tensor::empty({static_cast<size_t>(N), size_t{3}}, Device::CPU, DataType::UInt8);
        float* const pos_ptr = means.ptr<float>();
        uint8_t* const col_ptr = colors_tensor.ptr<uint8_t>();

        for (uint64_t i = 0; i < N; ++i) {
            pos_ptr[i * 3 + 0] = static_cast<float>(points[i].xyz[0]);
            pos_ptr[i * 3 + 1] = static_cast<float>(points[i].xyz[1]);
            pos_ptr[i * 3 + 2] = static_cast<float>(points[i].xyz[2]);
            col_ptr[i * 3 + 0] = points[i].color[0];
            col_ptr[i * 3 + 1] = points[i].color[1];
            col_ptr[i * 3 + 2] = points[i].color[2];
        }

        PointCloud cloud(std::move(means), std::move(colors_tensor));
        cloud.render_cache_revision = 1;
        return cloud;
    }

    ColmapPointCloudLoadStats point3D_records_to_point_cloud_with_stats(
        std::vector<Point3DData> points,
        const LoadOptions& options) {
        const int min_track_length = options.min_track_length;
        const bool has_track_data = std::any_of(points.begin(), points.end(), [](const Point3DData& point) {
            return point.track_count > 0;
        });
        const bool apply_track_filter = min_track_length > 0 && has_track_data;
        ColmapPointCloudLoadStats result{
            .point_cloud = {},
            .total_points = points.size(),
            .points_after_filtering = points.size(),
            .track_filter_applied = apply_track_filter,
        };

        if (apply_track_filter) {
            const auto min_track = static_cast<size_t>(min_track_length);
            std::erase_if(points, [min_track](const Point3DData& point) {
                return point.track_count < min_track;
            });
            result.points_after_filtering = points.size();
        }

        result.point_cloud = point3D_records_to_point_cloud(points);
        return result;
    }

    PointCloud read_point3D_binary(const std::filesystem::path& file_path,
                                   const LoadOptions& options = {}) {
        return read_point3D_binary_direct(file_path, options);
    }

    Result<LoadOutcome<std::vector<ImageData>>> read_colmap_images_binary(
        const std::filesystem::path& file_path,
        const LoadOptions& options) {
        try {
            SkipTally pose_tally;
            SkipTally point2d_tally;
            auto images = read_images_binary(file_path, options, &pose_tally, &point2d_tally);
            std::vector<Diagnostic> warnings;
            append_invalid_pose_warning(pose_tally, warnings);
            if (auto diagnostic = point2d_tally.to_diagnostic(
                    lfs::ErrorCode::DataLoss, "point2D observation(s)")) {
                warnings.push_back(std::move(*diagnostic));
            }
            return LoadOutcome<std::vector<ImageData>>{std::move(images), std::move(warnings)};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), file_path);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(lfs::Error(e.error()).with_context(
                "read COLMAP images.bin", LFS_SOURCE_SITE_CURRENT())));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP images.bin: {}", e.what()), file_path);
        }
    }

    Result<LoadOutcome<std::vector<Point3DData>>> read_colmap_point3D_binary_records(
        const std::filesystem::path& file_path,
        const LoadOptions& options) {
        try {
            SkipTally tally;
            auto records = read_point3D_binary_records(file_path, options, &tally);
            std::vector<Diagnostic> warnings;
            if (auto diagnostic = tally.to_diagnostic(lfs::ErrorCode::DataLoss, "point(s)")) {
                warnings.push_back(std::move(*diagnostic));
            }
            return LoadOutcome<std::vector<Point3DData>>{std::move(records), std::move(warnings)};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), file_path);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(lfs::Error(e.error()).with_context(
                "read COLMAP points3D.bin", LFS_SOURCE_SITE_CURRENT())));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP points3D.bin: {}", e.what()), file_path);
        }
    }

    // -----------------------------------------------------------------------------
    //  Text-file helpers
    // -----------------------------------------------------------------------------
    std::vector<std::string> read_text_file(const std::filesystem::path& file_path,
                                            const LoadOptions& options = {}) {
        LOG_TRACE("Reading text file: {}", lfs::core::path_to_utf8(file_path));
        std::ifstream file;
        if (!lfs::core::open_file_for_read(file_path, file)) {
            throw_colmap_error(lfs::ErrorCode::Internal,
                               "Failed to open " + lfs::core::path_to_utf8(file_path));
        }

        std::vector<std::string> lines;
        std::string line;
        while (std::getline(file, line)) {
            if (should_poll_cancel(lines.size())) {
                throw_if_load_cancel_requested(options, "COLMAP text metadata load cancelled");
            }
            if (line.starts_with("#"))
                continue;
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            // Skip empty lines
            if (line.empty())
                continue;
            lines.push_back(line);
        }

        if (!lines.empty() && lines.back().empty())
            lines.pop_back();

        LOG_TRACE("Read {} lines from text file", lines.size());
        return lines;
    }

    std::vector<std::string> split_string(const std::string& s, char delimiter) {
        std::vector<std::string> tokens;
        size_t start = 0;
        size_t end = s.find(delimiter);

        while (end != std::string::npos) {
            tokens.push_back(s.substr(start, end - start));
            start = end + 1;
            end = s.find(delimiter, start);
        }
        tokens.push_back(s.substr(start));

        return tokens;
    }

    bool has_image_extension(const std::string& name) {
        const auto dot_pos = name.rfind('.');
        return dot_pos != std::string::npos && dot_pos + 1 < name.size() &&
               std::isalpha(static_cast<unsigned char>(name[dot_pos + 1]));
    }

    bool parse_image_metadata_line(const std::string& line, ImageData& img) {
        std::istringstream iss(line);
        if (!(iss >> img.image_id >> img.qvec[0] >> img.qvec[1] >> img.qvec[2] >> img.qvec[3] >> img.tvec[0] >> img.tvec[1] >> img.tvec[2] >> img.camera_id)) {
            return false;
        }

        iss >> std::ws;
        if (!std::getline(iss, img.name) || !has_image_extension(img.name)) {
            return false;
        }

        const double qnorm = std::sqrt(
            static_cast<double>(img.qvec[0]) * img.qvec[0] +
            static_cast<double>(img.qvec[1]) * img.qvec[1] +
            static_cast<double>(img.qvec[2]) * img.qvec[2] +
            static_cast<double>(img.qvec[3]) * img.qvec[3]);
        return std::isfinite(qnorm) && std::abs(qnorm - 1.0) <= 1e-4 &&
               std::ranges::all_of(img.tvec, [](const float value) { return std::isfinite(value); });
    }

    bool looks_like_image_metadata_line(const std::string& line) {
        if (line.size() > IMAGE_METADATA_PROBE_LIMIT) {
            return false;
        }

        // Points2D lines (X Y POINT3D_ID ...) read as numbers too; a header has integer ids and an image name.
        const auto is_id = [](const std::string& token) {
            return !token.empty() && std::ranges::all_of(token, [](const unsigned char c) { return std::isdigit(c); });
        };
        std::istringstream iss(line);
        std::string image_id;
        float qvec[4]{};
        float tvec[3]{};
        std::string camera_id;
        std::string name;
        if (!(iss >> image_id >> qvec[0] >> qvec[1] >> qvec[2] >> qvec[3] >>
              tvec[0] >> tvec[1] >> tvec[2] >> camera_id) ||
            !is_id(image_id) || !is_id(camera_id)) {
            return false;
        }
        iss >> std::ws;
        return static_cast<bool>(std::getline(iss, name)) && has_image_extension(name);
    }

    bool read_next_short_metadata_line_or_skip(std::ifstream& file,
                                               std::string& pending_line,
                                               size_t& file_lines) {
        pending_line.clear();

        std::string probe;
        probe.reserve(256);

        char ch = '\0';
        bool read_any = false;
        while (file.get(ch)) {
            read_any = true;
            if (ch == '\n') {
                break;
            }
            if (probe.size() >= IMAGE_METADATA_PROBE_LIMIT) {
                file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                break;
            }
            probe.push_back(ch);
        }

        if (!read_any) {
            return false;
        }

        ++file_lines;
        if (!probe.empty() && probe.back() == '\r') {
            probe.pop_back();
        }

        if (probe.empty() || probe.starts_with("#") || !looks_like_image_metadata_line(probe)) {
            return false;
        }

        pending_line = std::move(probe);
        return true;
    }

    uint64_t parse_point3D_id_token(const std::string& token) {
        if (token == "-1") {
            return INVALID_POINT3D_ID;
        }
        return std::stoull(token);
    }

    std::vector<ImagePoint2D> parse_points2D_text_line(const std::string& line) {
        std::istringstream iss(line);
        std::vector<ImagePoint2D> points;
        while (true) {
            double x = 0.0;
            if (!(iss >> x)) {
                break;
            }
            double y = 0.0;
            std::string point_id;
            LFS_ASSERT_MSG(static_cast<bool>(iss >> y >> point_id),
                           std::format("COLMAP points2D line must contain x/y/id triples "
                                       "(parsed_x={}, line='{}')",
                                       x, line));
            LFS_ASSERT_MSG(std::isfinite(x) && std::isfinite(y),
                           std::format("COLMAP points2D coordinates must be finite "
                                       "(point_index={}, x={}, y={}, point3D_id_token='{}')",
                                       points.size(), x, y, point_id));
            points.push_back(ImagePoint2D{
                .x = x,
                .y = y,
                .point3D_id = parse_point3D_id_token(point_id),
            });
        }
        return points;
    }

    // -----------------------------------------------------------------------------
    //  images.txt
    // -----------------------------------------------------------------------------
    std::vector<ImageData> read_images_text(const std::filesystem::path& file_path,
                                            const LoadOptions& options = {},
                                            const bool parse_points2d = true) {
        LOG_TIMER_TRACE("Read images.txt");
        auto lines = read_text_file(file_path, options);
        const auto parse_start = std::chrono::high_resolution_clock::now();

        std::vector<ImageData> images;
        images.reserve(lines.size());
        std::unordered_set<uint32_t> image_ids;
        std::unordered_set<std::string> image_names;
        size_t total_points2d = 0;

        for (size_t line_idx = 0; line_idx < lines.size(); ++line_idx) {
            if (should_poll_cancel(line_idx)) {
                throw_if_load_cancel_requested(options, "COLMAP image metadata parse cancelled");
            }
            const auto& line = lines[line_idx];

            ImageData img;
            if (!parse_image_metadata_line(line, img)) {
                continue;
            }

            if (line_idx + 1 < lines.size()) {
                if (!parse_points2d) {
                    if (!looks_like_image_metadata_line(lines[line_idx + 1])) {
                        ++line_idx;
                    }
                } else {
                    ImageData maybe_next_image;
                    if (!parse_image_metadata_line(lines[line_idx + 1], maybe_next_image)) {
                        img.points2D = parse_points2D_text_line(lines[line_idx + 1]);
                        total_points2d += img.points2D.size();
                        ++line_idx;
                    }
                }
            }

            LFS_ASSERT_MSG(image_ids.insert(img.image_id).second,
                           std::format("images.txt image ids must be unique "
                                       "(image_id={}, name='{}', source_record={})",
                                       img.image_id, img.name, line_idx + 1));
            LFS_ASSERT_MSG(image_names.insert(img.name).second,
                           std::format("images.txt image names must be unique "
                                       "(name='{}', image_id={}, source_record={})",
                                       img.name, img.image_id, line_idx + 1));
            images.push_back(std::move(img));
        }

        if (images.empty()) {
            LOG_ERROR("No valid images found in {}", lfs::core::path_to_utf8(file_path));
            throw std::runtime_error("No valid images in images.txt");
        }

        LOG_INFO("[COLMAP_LOAD] parse images.txt images={} points2D={} parse_points2D={} source_lines={} elapsed_ms={:.2f}",
                 images.size(),
                 total_points2d,
                 parse_points2d,
                 lines.size(),
                 elapsed_ms(parse_start));
        LOG_DEBUG("Read {} images from text file", images.size());
        return images;
    }

    std::vector<ImageData> read_images_text_camera_metadata_only(
        const std::filesystem::path& file_path,
        const LoadOptions& options = {},
        SkipTally* pose_tally = nullptr) {
        LOG_TIMER_TRACE("Read images.txt camera metadata");

        std::ifstream file;
        if (!lfs::core::open_file_for_read(file_path, file)) {
            throw_colmap_error(lfs::ErrorCode::Internal,
                               "Failed to open " + lfs::core::path_to_utf8(file_path));
        }

        std::vector<ImageData> images;
        std::unordered_set<uint32_t> image_ids;
        std::unordered_set<std::string> image_names;
        std::string line;
        std::string pending_line;
        bool has_pending_line = false;
        size_t file_lines = 0;

        auto read_next_line = [&]() {
            if (has_pending_line) {
                line = std::move(pending_line);
                pending_line.clear();
                has_pending_line = false;
                return true;
            }

            if (!std::getline(file, line)) {
                return false;
            }

            ++file_lines;
            return true;
        };

        while (read_next_line()) {
            if (should_poll_cancel(file_lines)) {
                throw_if_load_cancel_requested(options, "COLMAP image metadata parse cancelled");
            }

            if (line.starts_with("#")) {
                continue;
            }
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }

            ImageData img;
            if (!parse_image_metadata_line(line, img)) {
                if (pose_tally) {
                    pose_tally->record(std::format("source_line={}", file_lines));
                }
                continue;
            }

            if (!image_ids.insert(img.image_id).second) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("images.txt image ids must be unique "
                                               "(image_id={}, name='{}', source_line={})",
                                               img.image_id, img.name, file_lines),
                                   lfs::SmallFields{}.add("image_id", static_cast<std::uint64_t>(img.image_id)));
            }
            if (!image_names.insert(img.name).second) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("images.txt image names must be unique "
                                               "(name='{}', image_id={}, source_line={})",
                                               img.name, img.image_id, file_lines),
                                   lfs::SmallFields{}.add("name", img.name));
            }
            images.push_back(std::move(img));
            has_pending_line = read_next_short_metadata_line_or_skip(file, pending_line, file_lines);
        }

        if (images.empty()) {
            throw_colmap_error(lfs::ErrorCode::DataLoss, "No valid images in images.txt");
        }

        LOG_DEBUG("Read {} images from text file", images.size());
        return images;
    }

    // -----------------------------------------------------------------------------
    //  cameras.txt
    // -----------------------------------------------------------------------------
    std::unordered_map<uint32_t, CameraDataIntermediate>
    read_cameras_text(const std::filesystem::path& file_path,
                      float scale_factor = 1.0f,
                      const LoadOptions& options = {},
                      SkipTally* tally = nullptr) {
        LOG_TIMER_TRACE("Read cameras.txt");
        LFS_ASSERT_MSG(std::isfinite(scale_factor) && scale_factor > 0.0f,
                       std::format("COLMAP camera scale factor must be finite and positive "
                                   "(scale_factor={}, path='{}')",
                                   scale_factor, lfs::core::path_to_utf8(file_path)));
        auto lines = read_text_file(file_path, options);

        LOG_DEBUG("Reading {} cameras from text file{}", lines.size(),
                  scale_factor != 1.0f ? std::format(" with scale factor {}", scale_factor) : "");

        std::unordered_map<uint32_t, CameraDataIntermediate> cams;

        for (size_t line_idx = 0; line_idx < lines.size(); ++line_idx) {
            if (should_poll_cancel(line_idx)) {
                throw_if_load_cancel_requested(options, "COLMAP camera metadata parse cancelled");
            }
            const auto& line = lines[line_idx];
            CameraDataIntermediate cam;
            std::string model_name;
            uint64_t camera_id = 0;
            uint64_t width = 0;
            uint64_t height = 0;
            std::istringstream camera_line(line);
            if (!(camera_line >> camera_id >> model_name >> width >> height) ||
                camera_id > std::numeric_limits<uint32_t>::max() || width == 0 || height == 0 ||
                width > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                height > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                if (tally) {
                    tally->record(std::format("source_line={}", line_idx + 1));
                }
                continue;
            }
            if (!camera_model_names.contains(model_name)) {
                throw_colmap_error(lfs::ErrorCode::Unsupported,
                                   std::format("Unknown COLMAP camera model '{}'", model_name),
                                   lfs::SmallFields{}.add("model_name", model_name));
            }

            cam.camera_id = static_cast<uint32_t>(camera_id);
            cam.model_id = static_cast<int>(camera_model_names.at(model_name));
            cam.width = static_cast<int>(width);
            cam.height = static_cast<int>(height);
            cam.original_width = cam.width;
            cam.original_height = cam.height;

            bool valid = true;
            double parameter = 0.0;
            const auto [focal_x_index, focal_y_index] = focal_parameter_indices(
                static_cast<CAMERA_MODEL>(cam.model_id));
            size_t parameter_index = 0;
            while (camera_line >> parameter) {
                const bool is_focal = parameter_index == focal_x_index || parameter_index == focal_y_index;
                const bool representable = std::isfinite(parameter) &&
                                           std::abs(parameter) <= std::numeric_limits<float>::max();
                valid = valid && (representable || is_focal);
                cam.params.push_back(representable ? static_cast<float>(parameter)
                                                   : std::numeric_limits<float>::quiet_NaN());
                ++parameter_index;
            }
            valid = valid && camera_line.eof();

            if (scale_factor != 1.0f) {
                cam.width = static_cast<int>(cam.width / scale_factor);
                cam.height = static_cast<int>(cam.height / scale_factor);
            }
            valid = valid && cam.width > 0 && cam.height > 0;

            auto it = camera_model_ids.find(cam.model_id);
            if (it == camera_model_ids.end() || it->second.second < 0) {
                throw_colmap_error(lfs::ErrorCode::Unsupported,
                                   std::format("cameras.txt camera model must have a parameter contract "
                                               "(camera_id={}, model_name='{}', model_id={}, source_line={})",
                                               cam.camera_id, model_name, cam.model_id, line_idx + 1),
                                   lfs::SmallFields{}.add("model_id", static_cast<std::int64_t>(cam.model_id)));
            }
            valid = valid && cam.params.size() == static_cast<size_t>(it->second.second);
            if (!valid) {
                if (tally) {
                    tally->record(std::format("camera_id={}", cam.camera_id));
                }
                continue;
            }
            const auto [_, inserted] = cams.emplace(cam.camera_id, std::move(cam));
            if (!inserted) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("cameras.txt camera ids must be unique "
                                               "(camera_id={}, source_line={})",
                                               camera_id, line_idx + 1),
                                   lfs::SmallFields{}.add("camera_id", static_cast<std::uint64_t>(camera_id)));
            }
        }

        if (cams.empty()) {
            throw_colmap_error(lfs::ErrorCode::DataLoss,
                               std::format("cameras.txt must contain at least one camera record "
                                           "(parsed_camera_count={}, source_line_count={}, path='{}')",
                                           cams.size(), lines.size(), lfs::core::path_to_utf8(file_path)));
        }
        return cams;
    }

    // -----------------------------------------------------------------------------
    //  points3D.txt
    // -----------------------------------------------------------------------------
    std::vector<Point3DData> read_point3D_text_records(const std::filesystem::path& file_path,
                                                       const LoadOptions& options = {},
                                                       const TrackParseMode track_mode = TrackParseMode::Full,
                                                       SkipTally* tally = nullptr) {
        LOG_TIMER_TRACE("Read points3D.txt");
        auto buffer = read_binary(file_path);

        std::vector<Point3DData> points;

        if (buffer->size() < POINTS3D_PARALLEL_MIN_BYTES) {
            points.reserve(std::max<size_t>(buffer->size() / 96, 1));
            for_each_data_line(
                std::span<const char>(buffer->data(), buffer->size()),
                options,
                "COLMAP point cloud parse cancelled",
                [&](const std::string_view line, const size_t source_line) {
                    Point3DData point;
                    if (parse_point3D_record_line(line, track_mode, point)) {
                        points.push_back(std::move(point));
                    } else if (tally) {
                        tally->record(std::format("source_line={}", source_line));
                    }
                });
        } else {
            struct RecordChunkResult {
                std::vector<Point3DData> points;
                SkipTally tally;
            };

            const auto chunks = split_line_aligned_chunks(
                std::span<const char>(buffer->data(), buffer->size()));
            std::vector<RecordChunkResult> results(chunks.size());
            // oneTBB propagates parse/cancellation exceptions to the caller and cancels sibling work.
            tbb::parallel_for(size_t{0}, chunks.size(), [&](const size_t chunk_index) {
                const auto& chunk = chunks[chunk_index];
                auto& result = results[chunk_index];
                result.points.reserve(std::max<size_t>(static_cast<size_t>(chunk.end - chunk.begin) / 96, 1));
                for_each_data_line(
                    std::span<const char>(chunk.begin, static_cast<size_t>(chunk.end - chunk.begin)),
                    options,
                    "COLMAP point cloud parse cancelled",
                    [&](const std::string_view line, const size_t source_line) {
                        Point3DData point;
                        if (parse_point3D_record_line(line, track_mode, point)) {
                            result.points.push_back(std::move(point));
                        } else {
                            result.tally.record(std::format("source_line={}", source_line));
                        }
                    });
            });

            size_t total_points = 0;
            for (const auto& result : results) {
                total_points += result.points.size();
                if (tally) {
                    tally->merge(result.tally);
                }
            }

            points.reserve(total_points);
            for (auto& result : results) {
                std::move(result.points.begin(), result.points.end(), std::back_inserter(points));
            }
        }
        buffer.reset();

        std::unordered_set<uint64_t> point_ids;
        point_ids.reserve(points.size());
        for (size_t point_index = 0; point_index < points.size(); ++point_index) {
            const auto& point = points[point_index];
            if (!point_ids.insert(point.point3D_id).second) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("points3D.txt point ids must be unique "
                                               "(point_id={}, record_index={}, point_count={}, unique_count={})",
                                               point.point3D_id, point_index, points.size(), point_ids.size()),
                                   lfs::SmallFields{}.add("point_id", point.point3D_id));
            }
        }

        LOG_DEBUG("Reading {} 3D points from text file", points.size());
        return points;
    }

    static Point3DTextPointCloudData parse_points3D_text_point_cloud_fast(
        const std::filesystem::path& file_path,
        const LoadOptions& options,
        SkipTally* tally = nullptr) {
        const auto start = std::chrono::high_resolution_clock::now();
        std::error_code file_size_ec;
        const auto byte_size = lfs::core::native_fs::file_size(file_path, file_size_ec);

        Point3DTextPointCloudData data;
        data.byte_size = file_size_ec ? 0 : byte_size;

        auto buffer = read_binary(file_path);
        if (buffer->size() < POINTS3D_PARALLEL_MIN_BYTES) {
            if (!file_size_ec) {
                const auto estimated_points = static_cast<size_t>(std::max<uintmax_t>(byte_size / 96, 1));
                data.positions.reserve(estimated_points * 3);
                data.colors.reserve(estimated_points * 3);
            }

            data.file_lines = for_each_data_line(
                std::span<const char>(buffer->data(), buffer->size()),
                options,
                "COLMAP point cloud parse cancelled",
                [&](const std::string_view line, const size_t source_line) {
                    if (!parse_point3D_point_cloud_line(
                            line, data.positions, data.colors, data.point_ids, data.point_count,
                            data.track_elements) &&
                        tally) {
                        tally->record(std::format("source_line={}", source_line));
                    }
                });
        } else {
            struct PointCloudChunkResult {
                std::vector<float> positions;
                std::vector<uint8_t> colors;
                std::vector<uint64_t> point_ids;
                size_t point_count = 0;
                size_t track_elements = 0;
                size_t file_lines = 0;
                SkipTally tally;
            };

            const auto chunks = split_line_aligned_chunks(
                std::span<const char>(buffer->data(), buffer->size()));
            std::vector<PointCloudChunkResult> results(chunks.size());
            // oneTBB propagates parse/cancellation exceptions to the caller and cancels sibling work.
            tbb::parallel_for(size_t{0}, chunks.size(), [&](const size_t chunk_index) {
                const auto& chunk = chunks[chunk_index];
                auto& result = results[chunk_index];
                const auto estimated_points = std::max<size_t>(static_cast<size_t>(chunk.end - chunk.begin) / 96, 1);
                result.positions.reserve(estimated_points * 3);
                result.colors.reserve(estimated_points * 3);
                result.point_ids.reserve(estimated_points);
                result.file_lines = for_each_data_line(
                    std::span<const char>(chunk.begin, static_cast<size_t>(chunk.end - chunk.begin)),
                    options,
                    "COLMAP point cloud parse cancelled",
                    [&](const std::string_view line, const size_t source_line) {
                        if (!parse_point3D_point_cloud_line(
                                line, result.positions, result.colors, result.point_ids, result.point_count,
                                result.track_elements)) {
                            result.tally.record(std::format("source_line={}", source_line));
                        }
                    });
            });

            size_t total_position_values = 0;
            size_t total_color_values = 0;
            size_t total_point_ids = 0;
            for (const auto& result : results) {
                data.point_count += result.point_count;
                data.track_elements += result.track_elements;
                data.file_lines += result.file_lines;
                total_position_values += result.positions.size();
                total_color_values += result.colors.size();
                total_point_ids += result.point_ids.size();
                if (tally) {
                    tally->merge(result.tally);
                }
            }

            data.positions.clear();
            data.colors.clear();
            data.positions.reserve(total_position_values);
            data.colors.reserve(total_color_values);
            data.point_ids.reserve(total_point_ids);
            for (auto& result : results) {
                std::move(result.positions.begin(), result.positions.end(), std::back_inserter(data.positions));
                std::move(result.colors.begin(), result.colors.end(), std::back_inserter(data.colors));
                std::move(result.point_ids.begin(), result.point_ids.end(), std::back_inserter(data.point_ids));
            }
        }
        buffer.reset();

        LFS_ASSERT_MSG(data.positions.size() == data.point_count * 3 &&
                           data.colors.size() == data.point_count * 3 &&
                           data.point_ids.size() == data.point_count,
                       std::format("points3D.txt parsed field counts must match the point count "
                                   "(point_count={}, position_values={}, expected_position_values={}, "
                                   "color_values={}, expected_color_values={}, point_id_count={})",
                                   data.point_count, data.positions.size(), data.point_count * 3,
                                   data.colors.size(), data.point_count * 3, data.point_ids.size()));
        std::unordered_set<uint64_t> unique_point_ids;
        unique_point_ids.reserve(data.point_ids.size());
        for (size_t point_index = 0; point_index < data.point_ids.size(); ++point_index) {
            const uint64_t point_id = data.point_ids[point_index];
            if (!unique_point_ids.insert(point_id).second) {
                throw_colmap_error(lfs::ErrorCode::DataLoss,
                                   std::format("points3D.txt point ids must be unique "
                                               "(point_id={}, record_index={}, point_count={}, unique_count={})",
                                               point_id, point_index, data.point_ids.size(),
                                               unique_point_ids.size()),
                                   lfs::SmallFields{}.add("point_id", point_id));
            }
        }

        LOG_INFO("[COLMAP_LOAD] parse points3D.txt point_cloud_fast points={} track_elements={} file_lines={} bytes={} elapsed_ms={:.2f}",
                 data.point_count,
                 data.track_elements,
                 data.file_lines,
                 file_size_ec ? std::string("unknown") : std::format("{}", byte_size),
                 elapsed_ms(start));

        return data;
    }

    PointCloud read_point3D_text(const std::filesystem::path& file_path,
                                 const LoadOptions& options = {},
                                 SkipTally* tally = nullptr) {
        LOG_TIMER_TRACE("Read points3D.txt point cloud");
        auto data = parse_points3D_text_point_cloud_fast(file_path, options, tally);

        if (data.point_count == 0) {
            return {};
        }

        Tensor means = Tensor::from_vector(data.positions, {data.point_count, 3}, Device::CUDA);
        Tensor colors_tensor = Tensor::from_blob(data.colors.data(), {data.point_count, 3}, Device::CPU, DataType::UInt8)
                                   .to(Device::CUDA)
                                   .contiguous();

        PointCloud cloud(std::move(means), std::move(colors_tensor));
        cloud.render_cache_revision = 1;
        return cloud;
    }

    struct ColmapPointPositions {
        std::unordered_map<uint64_t, std::array<float, 3>> sparse;
        std::vector<std::array<float, 3>> dense;
        std::vector<uint8_t> dense_valid;

        [[nodiscard]] bool empty() const noexcept {
            return sparse.empty() && dense.empty();
        }

        [[nodiscard]] const std::array<float, 3>* find(const uint64_t id) const noexcept {
            if (!dense.empty()) {
                if (id < dense_valid.size() && dense_valid[static_cast<size_t>(id)]) {
                    return &dense[static_cast<size_t>(id)];
                }
                return nullptr;
            }
            const auto it = sparse.find(id);
            return it == sparse.end() ? nullptr : &it->second;
        }
    };

    ColmapPointPositions make_colmap_point_positions(const std::vector<Point3DData>& records) {
        ColmapPointPositions positions;
        uint64_t max_id = 0;
        size_t valid_count = 0;
        for (const auto& point : records) {
            if (std::isfinite(point.xyz[0]) && std::isfinite(point.xyz[1]) &&
                std::isfinite(point.xyz[2])) {
                max_id = std::max(max_id, point.point3D_id);
                ++valid_count;
            }
        }
        constexpr uint64_t DENSE_ID_MULTIPLIER = 4;
        if (valid_count > 0 && max_id <= DENSE_ID_MULTIPLIER * records.size() &&
            max_id < static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            const auto dense_size = static_cast<size_t>(max_id) + 1;
            positions.dense.resize(dense_size);
            positions.dense_valid.resize(dense_size, 0);
            for (const auto& point : records) {
                if (std::isfinite(point.xyz[0]) && std::isfinite(point.xyz[1]) &&
                    std::isfinite(point.xyz[2])) {
                    const auto index = static_cast<size_t>(point.point3D_id);
                    positions.dense[index] = {
                        static_cast<float>(point.xyz[0]),
                        static_cast<float>(point.xyz[1]),
                        static_cast<float>(point.xyz[2])};
                    positions.dense_valid[index] = 1;
                }
            }
        } else {
            positions.sparse.reserve(records.size());
            for (const auto& point : records) {
                if (std::isfinite(point.xyz[0]) && std::isfinite(point.xyz[1]) &&
                    std::isfinite(point.xyz[2])) {
                    positions.sparse.emplace(
                        point.point3D_id,
                        std::array<float, 3>{
                            static_cast<float>(point.xyz[0]),
                            static_cast<float>(point.xyz[1]),
                            static_cast<float>(point.xyz[2])});
                }
            }
        }
        return positions;
    }

    ColmapPointPositions
    load_colmap_point_positions_if_needed(const std::filesystem::path& base,
                                          const std::vector<ImageData>& images,
                                          const LoadOptions& options,
                                          ColmapPointCloudRecords* shared_records = nullptr,
                                          SkipTally* point_tally = nullptr) {
        ColmapPointPositions points_xyz;
        bool any_observations = false;
        for (const auto& image : images) {
            if (!image.points2D.empty()) {
                any_observations = true;
                break;
            }
        }
        if (!any_observations) {
            return points_xyz;
        }

        try {
            const auto search_paths = get_colmap_search_paths(base);
            const fs::path points_bin = find_file_in_paths(search_paths, "points3D.bin");
            const fs::path points_txt = find_file_in_paths(search_paths, "points3D.txt");
            std::vector<Point3DData> records;
            const std::vector<Point3DData>* records_ptr = nullptr;
            if (shared_records && shared_records->loaded) {
                records_ptr = &shared_records->records;
            } else if (!points_bin.empty()) {
                records = read_point3D_binary_records(points_bin, options, point_tally);
                if (shared_records) {
                    shared_records->records = std::move(records);
                    shared_records->loaded = true;
                    records_ptr = &shared_records->records;
                } else {
                    records_ptr = &records;
                }
            } else if (!points_txt.empty()) {
                records = read_point3D_text_records(points_txt, options, TrackParseMode::CountOnly);
                records_ptr = &records;
            }
            if (records_ptr) {
                points_xyz = make_colmap_point_positions(*records_ptr);
            }
        } catch (const std::exception& e) {
            LOG_WARN("COLMAP SfM points unavailable for eval depth_absrel: {}", e.what());
        }
        return points_xyz;
    }

    void attach_sfm_observations(
        Camera& camera,
        const ImageData& image,
        const CameraDataIntermediate& cam_data,
        const ColmapPointPositions& points_xyz) {
        if (image.points2D.empty() || points_xyz.empty()) {
            return;
        }
        const float u_scale =
            cam_data.original_width > 0
                ? static_cast<float>(cam_data.width) / static_cast<float>(cam_data.original_width)
                : 1.0f;
        const float v_scale =
            cam_data.original_height > 0
                ? static_cast<float>(cam_data.height) / static_cast<float>(cam_data.original_height)
                : 1.0f;
        std::vector<Camera::SfmObservation> observations;
        std::vector<std::int64_t> point3d_ids;
        observations.reserve(image.points2D.size());
        point3d_ids.reserve(image.points2D.size());
        for (const auto& point : image.points2D) {
            if (point.point3D_id == INVALID_POINT3D_ID) {
                continue;
            }
            const auto* xyz = points_xyz.find(point.point3D_id);
            if (!xyz) {
                continue;
            }
            if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
                continue;
            }
            observations.push_back(Camera::SfmObservation{
                .u = static_cast<float>(point.x) * u_scale,
                .v = static_cast<float>(point.y) * v_scale,
                .x = (*xyz)[0],
                .y = (*xyz)[1],
                .z = (*xyz)[2]});
            point3d_ids.push_back(static_cast<std::int64_t>(point.point3D_id));
        }
        camera.set_sfm_observations(std::move(observations), std::move(point3d_ids));
    }

    struct ColmapCameraCalibration {
        float focal_x = 0.0f;
        float focal_y = 0.0f;
        float center_x = 0.0f;
        float center_y = 0.0f;
        Tensor radial_distortion;
        Tensor tangential_distortion;
        lfs::core::CameraModelType camera_model_type = lfs::core::CameraModelType::PINHOLE;
    };

    static std::optional<ColmapCameraCalibration>
    make_colmap_camera_calibration(const CameraDataIntermediate& cam_data) {
        const auto model_it = camera_model_ids.find(cam_data.model_id);
        if (model_it == camera_model_ids.end()) {
            return std::nullopt;
        }

        const CAMERA_MODEL model = model_it->second.first;
        const auto& params = cam_data.params;
        ColmapCameraCalibration calibration;
        switch (model) {
        case CAMERA_MODEL::SIMPLE_PINHOLE:
            calibration.focal_x = calibration.focal_y = params[0];
            calibration.center_x = params[1];
            calibration.center_y = params[2];
            calibration.radial_distortion = Tensor::empty({0}, Device::CPU);
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            break;

        case CAMERA_MODEL::PINHOLE:
            calibration.focal_x = params[0];
            calibration.focal_y = params[1];
            calibration.center_x = params[2];
            calibration.center_y = params[3];
            calibration.radial_distortion = Tensor::empty({0}, Device::CPU);
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            break;

        case CAMERA_MODEL::SIMPLE_RADIAL:
            calibration.focal_x = calibration.focal_y = params[0];
            calibration.center_x = params[1];
            calibration.center_y = params[2];
            calibration.radial_distortion = params[3] != 0.0f
                                                ? Tensor::from_vector({params[3]}, {1}, Device::CPU)
                                                : Tensor::empty({0}, Device::CPU);
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            break;

        case CAMERA_MODEL::RADIAL:
            calibration.focal_x = calibration.focal_y = params[0];
            calibration.center_x = params[1];
            calibration.center_y = params[2];
            calibration.radial_distortion = make_distortion_tensor({params[3], params[4]});
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            break;

        case CAMERA_MODEL::OPENCV:
            calibration.focal_x = params[0];
            calibration.focal_y = params[1];
            calibration.center_x = params[2];
            calibration.center_y = params[3];
            calibration.radial_distortion = make_distortion_tensor({params[4], params[5]});
            calibration.tangential_distortion = make_distortion_tensor({params[6], params[7]});
            break;

        case CAMERA_MODEL::FULL_OPENCV:
            calibration.focal_x = params[0];
            calibration.focal_y = params[1];
            calibration.center_x = params[2];
            calibration.center_y = params[3];
            calibration.radial_distortion = make_distortion_tensor(
                {params[4], params[5], params[8], params[9], params[10], params[11]});
            calibration.tangential_distortion = make_distortion_tensor({params[6], params[7]});
            break;

        case CAMERA_MODEL::OPENCV_FISHEYE:
            calibration.focal_x = params[0];
            calibration.focal_y = params[1];
            calibration.center_x = params[2];
            calibration.center_y = params[3];
            calibration.radial_distortion = Tensor::from_vector(
                {params[4], params[5], params[6], params[7]}, {4}, Device::CPU);
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            calibration.camera_model_type = lfs::core::CameraModelType::FISHEYE;
            break;

        case CAMERA_MODEL::RADIAL_FISHEYE:
            calibration.focal_x = calibration.focal_y = params[0];
            calibration.center_x = params[1];
            calibration.center_y = params[2];
            calibration.radial_distortion = Tensor::from_vector({params[3], params[4]}, {2}, Device::CPU);
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            calibration.camera_model_type = lfs::core::CameraModelType::FISHEYE;
            break;

        case CAMERA_MODEL::SIMPLE_RADIAL_FISHEYE:
            calibration.focal_x = calibration.focal_y = params[0];
            calibration.center_x = params[1];
            calibration.center_y = params[2];
            calibration.radial_distortion = Tensor::from_vector({params[3]}, {1}, Device::CPU);
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            calibration.camera_model_type = lfs::core::CameraModelType::FISHEYE;
            break;

        case CAMERA_MODEL::THIN_PRISM_FISHEYE:
            // fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1
            calibration.focal_x = params[0];
            calibration.focal_y = params[1];
            calibration.center_x = params[2];
            calibration.center_y = params[3];
            calibration.radial_distortion = Tensor::from_vector(
                {params[4], params[5], params[8], params[9]}, {4}, Device::CPU);
            calibration.tangential_distortion = Tensor::from_vector(
                {params[6], params[7], params[10], params[11]}, {4}, Device::CPU);
            calibration.camera_model_type = lfs::core::CameraModelType::THIN_PRISM_FISHEYE;
            break;

        case CAMERA_MODEL::EQUIRECTANGULAR:
            calibration.focal_x = calibration.focal_y = EQUIRECTANGULAR_DUMMY_FOCAL;
            calibration.center_x = 0.5f * static_cast<float>(cam_data.width);
            calibration.center_y = 0.5f * static_cast<float>(cam_data.height);
            calibration.radial_distortion = Tensor::empty({0}, Device::CPU);
            calibration.tangential_distortion = Tensor::empty({0}, Device::CPU);
            calibration.camera_model_type = lfs::core::CameraModelType::EQUIRECTANGULAR;
            break;

        case CAMERA_MODEL::FOV:
        default:
            return std::nullopt;
        }
        // Expand shared focal lengths before applying the exact ratio for each axis.
        if (model != CAMERA_MODEL::EQUIRECTANGULAR) {
            const float x_scale = static_cast<float>(cam_data.width) / static_cast<float>(cam_data.original_width);
            const float y_scale = static_cast<float>(cam_data.height) / static_cast<float>(cam_data.original_height);
            calibration.focal_x *= x_scale;
            calibration.focal_y *= y_scale;
            calibration.center_x *= x_scale;
            calibration.center_y *= y_scale;
        }
        return calibration;
    }

    static bool colmap_calibration_has_distortion(const ColmapCameraCalibration& calibration) {
        if (calibration.camera_model_type == lfs::core::CameraModelType::EQUIRECTANGULAR) {
            return false;
        }
        if (calibration.radial_distortion.is_valid() && calibration.radial_distortion.numel() > 0) {
            return true;
        }
        if (calibration.tangential_distortion.is_valid() && calibration.tangential_distortion.numel() > 0) {
            return true;
        }
        return calibration.camera_model_type != lfs::core::CameraModelType::PINHOLE;
    }

    struct RollingShutterSidecarCamera {
        lfs::core::ShutterType shutter_type = lfs::core::ShutterType::GLOBAL;
        float readout_seconds = 0.0f;
        float motion_span = 0.0f; // multiplier mapping (omega_camera, velocity_camera) to full-readout delta
        bool motion_in_seconds = false;
        bool has_readout_vector = false;
        std::array<float, 2> readout_vector{0.0f, 0.0f}; // Native signed two-axis [rx, ry] readout vector (s)
        bool has_fraction_frame_step = false;
        std::array<float, 2> fraction_frame_step{0.0f, 0.0f};
    };

    struct RollingShutterSidecarView {
        std::optional<uint32_t> image_id;
        std::string name;
        std::optional<uint32_t> camera_id;
        std::optional<lfs::core::ShutterType> shutter_type;
        std::optional<float> readout_seconds;
        bool has_readout_vector = false;
        std::array<float, 2> readout_vector{0.0f, 0.0f};
        bool has_motion = false;
        std::array<float, 3> omega_camera{0.0f, 0.0f, 0.0f};
        std::array<float, 3> velocity_camera{0.0f, 0.0f, 0.0f};
        bool has_poses = false;
        std::array<float, 16> w2c_start{};
        std::array<float, 16> w2c_end{};
    };

    struct RollingShutterSidecar {
        lfs::core::ShutterType default_shutter_type = lfs::core::ShutterType::GLOBAL;
        float default_readout_seconds = 0.0f;
        bool has_default_readout_vector = false;
        std::array<float, 2> default_readout_vector{0.0f, 0.0f};
        lfs::core::Camera::SfmObservationConvention sparse_observation_convention =
            lfs::core::Camera::SfmObservationConvention::Unknown;
        std::unordered_map<uint32_t, RollingShutterSidecarCamera> cameras;
        std::unordered_map<uint32_t, size_t> view_by_image_id;
        std::unordered_map<std::string, size_t> view_by_name;
        std::vector<RollingShutterSidecarView> views;
    };

    static const char* shutter_type_to_string(const lfs::core::ShutterType type) {
        switch (type) {
        case lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM:
            return "ROLLING_TOP_TO_BOTTOM";
        case lfs::core::ShutterType::ROLLING_LEFT_TO_RIGHT:
            return "ROLLING_LEFT_TO_RIGHT";
        case lfs::core::ShutterType::ROLLING_BOTTOM_TO_TOP:
            return "ROLLING_BOTTOM_TO_TOP";
        case lfs::core::ShutterType::ROLLING_RIGHT_TO_LEFT:
            return "ROLLING_RIGHT_TO_LEFT";
        case lfs::core::ShutterType::GLOBAL:
        default:
            return "GLOBAL";
        }
    }

    static std::optional<lfs::core::ShutterType> parse_shutter_type_string(const std::string_view value) {
        if (value == "GLOBAL")
            return lfs::core::ShutterType::GLOBAL;
        if (value == "ROLLING_TOP_TO_BOTTOM")
            return lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM;
        if (value == "ROLLING_LEFT_TO_RIGHT")
            return lfs::core::ShutterType::ROLLING_LEFT_TO_RIGHT;
        if (value == "ROLLING_BOTTOM_TO_TOP")
            return lfs::core::ShutterType::ROLLING_BOTTOM_TO_TOP;
        if (value == "ROLLING_RIGHT_TO_LEFT")
            return lfs::core::ShutterType::ROLLING_RIGHT_TO_LEFT;
        return std::nullopt;
    }

    static lfs::core::ShutterType infer_shutter_type_from_pair(const double fx, const double fy) {
        if (fx == 0.0 && fy == 0.0)
            return lfs::core::ShutterType::GLOBAL;
        if (std::abs(fy) >= std::abs(fx))
            return fy >= 0.0 ? lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM
                             : lfs::core::ShutterType::ROLLING_BOTTOM_TO_TOP;
        return fx >= 0.0 ? lfs::core::ShutterType::ROLLING_LEFT_TO_RIGHT
                         : lfs::core::ShutterType::ROLLING_RIGHT_TO_LEFT;
    }

    template <size_t N>
    static bool parse_json_float_array(const nlohmann::json& j, std::array<float, N>& out) {
        if (!j.is_array() || j.size() != N)
            return false;
        for (size_t i = 0; i < N; ++i) {
            if (!j[i].is_number())
                return false;
            const double v = j[i].get<double>();
            if (!std::isfinite(v))
                return false;
            out[i] = static_cast<float>(v);
        }
        return true;
    }

    static bool parse_json_colmap_pose(const nlohmann::json& j, std::array<float, 16>& w2c_out) {
        if (!j.is_object() || !j.contains("qvec") || !j.contains("tvec"))
            return false;
        std::array<float, 4> q{};
        std::array<float, 3> t{};
        if (!parse_json_float_array(j["qvec"], q) || !parse_json_float_array(j["tvec"], t))
            return false;
        const double qnorm = std::sqrt(double(q[0]) * q[0] + double(q[1]) * q[1] +
                                       double(q[2]) * q[2] + double(q[3]) * q[3]);
        if (!(qnorm > 1e-8) || !std::isfinite(qnorm))
            return false;
        const double qw = q[0] / qnorm;
        const double qx = q[1] / qnorm;
        const double qy = q[2] / qnorm;
        const double qz = q[3] / qnorm;
        w2c_out = {
            static_cast<float>(1.0 - 2.0 * (qy * qy + qz * qz)),
            static_cast<float>(2.0 * (qx * qy - qw * qz)),
            static_cast<float>(2.0 * (qx * qz + qw * qy)),
            t[0],
            static_cast<float>(2.0 * (qx * qy + qw * qz)),
            static_cast<float>(1.0 - 2.0 * (qx * qx + qz * qz)),
            static_cast<float>(2.0 * (qy * qz - qw * qx)),
            t[1],
            static_cast<float>(2.0 * (qx * qz - qw * qy)),
            static_cast<float>(2.0 * (qy * qz + qw * qx)),
            static_cast<float>(1.0 - 2.0 * (qx * qx + qy * qy)),
            t[2],
            0.0f,
            0.0f,
            0.0f,
            1.0f,
        };
        return true;
    }

    static bool parse_readout_field(const nlohmann::json& value, float& seconds_out,
                                    std::optional<lfs::core::ShutterType>& inferred_type,
                                    std::array<float, 2>* vector_out = nullptr,
                                    bool* has_vector_out = nullptr) {
        if (has_vector_out)
            *has_vector_out = false;
        if (value.is_number()) {
            const double s = value.get<double>();
            if (!std::isfinite(s))
                return false;
            seconds_out = static_cast<float>(std::abs(s));
            if (s != 0.0 && !inferred_type)
                inferred_type = infer_shutter_type_from_pair(0.0, s);
            return true;
        }
        if (value.is_array() && value.size() == 2 && value[0].is_number() && value[1].is_number()) {
            const double rx = value[0].get<double>();
            const double ry = value[1].get<double>();
            if (!std::isfinite(rx) || !std::isfinite(ry))
                return false;
            // Preserve the exact signed two-axis readout vector [rx, ry] and use its Euclidean magnitude
            // (matches |rx| or |ry| identically for single-axis vectors while preserving combined 2-axis sweep).
            seconds_out = static_cast<float>(std::hypot(rx, ry));
            if (vector_out)
                *vector_out = {static_cast<float>(rx), static_cast<float>(ry)};
            if (has_vector_out)
                *has_vector_out = true;
            if (!inferred_type)
                inferred_type = infer_shutter_type_from_pair(rx, ry);
            return true;
        }
        return false;
    }

    static std::optional<RollingShutterSidecar> load_rolling_shutter_sidecar(const fs::path& sparse_dir) {
        if (sparse_dir.empty())
            return std::nullopt;
        const fs::path path = sparse_dir / "rolling-shutter.json";
        if (!lfs::core::native_fs::exists(path))
            return std::nullopt;

        std::ifstream file;
        if (!lfs::core::open_file_for_read(path, std::ios::binary, file)) {
            LOG_WARN("Ignoring unreadable rolling-shutter sidecar '{}'", lfs::core::path_to_utf8(path));
            return std::nullopt;
        }
        const nlohmann::json doc = nlohmann::json::parse(file, nullptr, /*allow_exceptions=*/false);
        if (doc.is_discarded() || !doc.is_object()) {
            LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': invalid JSON object",
                     lfs::core::path_to_utf8(path));
            return std::nullopt;
        }
        if (!doc.contains("version") || !doc["version"].is_number_integer() || doc["version"].get<int>() != 1) {
            LOG_WARN("Ignoring rolling-shutter sidecar '{}': expected version == 1",
                     lfs::core::path_to_utf8(path));
            return std::nullopt;
        }
        if (!doc.contains("views") || !doc["views"].is_array()) {
            LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': missing 'views' array",
                     lfs::core::path_to_utf8(path));
            return std::nullopt;
        }

        RollingShutterSidecar sidecar;
        if (doc.contains("sparse_observation_convention") && doc["sparse_observation_convention"].is_string()) {
            const std::string conv = doc["sparse_observation_convention"].get<std::string>();
            if (conv == "raw_sensor") {
                sidecar.sparse_observation_convention = lfs::core::Camera::SfmObservationConvention::RawSensor;
            } else if (conv == "frame_center_compensated") {
                sidecar.sparse_observation_convention =
                    lfs::core::Camera::SfmObservationConvention::FrameCenterCompensated;
            }
        }
        std::optional<lfs::core::ShutterType> top_inferred;
        if (doc.contains("shutter_type")) {
            if (!doc["shutter_type"].is_string()) {
                LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': invalid top-level shutter_type",
                         lfs::core::path_to_utf8(path));
                return std::nullopt;
            }
            const auto parsed = parse_shutter_type_string(doc["shutter_type"].get<std::string>());
            if (!parsed) {
                LOG_WARN("Ignoring rolling-shutter sidecar '{}': unsupported shutter_type '{}'",
                         lfs::core::path_to_utf8(path), doc["shutter_type"].get<std::string>());
                return std::nullopt;
            }
            sidecar.default_shutter_type = *parsed;
        }
        if (doc.contains("readout_seconds") && !doc["readout_seconds"].is_null()) {
            if (!parse_readout_field(doc["readout_seconds"], sidecar.default_readout_seconds, top_inferred,
                                     &sidecar.default_readout_vector, &sidecar.has_default_readout_vector)) {
                LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': invalid top-level readout_seconds",
                         lfs::core::path_to_utf8(path));
                return std::nullopt;
            }
            if (sidecar.default_shutter_type == lfs::core::ShutterType::GLOBAL && top_inferred)
                sidecar.default_shutter_type = *top_inferred;
        }

        if (doc.contains("cameras")) {
            if (!doc["cameras"].is_array()) {
                LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': 'cameras' must be an array",
                         lfs::core::path_to_utf8(path));
                return std::nullopt;
            }
            for (const auto& cam_j : doc["cameras"]) {
                if (!cam_j.is_object() || !cam_j.contains("camera_id") || !cam_j["camera_id"].is_number_integer()) {
                    LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': invalid camera entry",
                             lfs::core::path_to_utf8(path));
                    return std::nullopt;
                }
                const int64_t raw_cid = cam_j["camera_id"].get<int64_t>();
                if (raw_cid < 0 || raw_cid > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
                    continue;
                RollingShutterSidecarCamera cam_rs;
                cam_rs.shutter_type = sidecar.default_shutter_type;
                cam_rs.readout_seconds = sidecar.default_readout_seconds;
                cam_rs.has_readout_vector = sidecar.has_default_readout_vector;
                cam_rs.readout_vector = sidecar.default_readout_vector;
                std::optional<lfs::core::ShutterType> explicit_type;
                std::optional<lfs::core::ShutterType> inferred_type;
                if (cam_j.contains("shutter_type") && cam_j["shutter_type"].is_string()) {
                    explicit_type = parse_shutter_type_string(cam_j["shutter_type"].get<std::string>());
                    if (!explicit_type) {
                        LOG_WARN("Ignoring rolling-shutter sidecar '{}': unsupported camera shutter_type '{}'",
                                 lfs::core::path_to_utf8(path), cam_j["shutter_type"].get<std::string>());
                        return std::nullopt;
                    }
                    cam_rs.shutter_type = *explicit_type;
                }
                if (cam_j.contains("fraction_frame_step") && cam_j["fraction_frame_step"].is_array() &&
                    cam_j["fraction_frame_step"].size() == 2 &&
                    cam_j["fraction_frame_step"][0].is_number() && cam_j["fraction_frame_step"][1].is_number()) {
                    const double fx = cam_j["fraction_frame_step"][0].get<double>();
                    const double fy = cam_j["fraction_frame_step"][1].get<double>();
                    if (std::isfinite(fx) && std::isfinite(fy)) {
                        cam_rs.has_fraction_frame_step = true;
                        cam_rs.fraction_frame_step = {static_cast<float>(fx), static_cast<float>(fy)};
                        cam_rs.motion_span = static_cast<float>(std::hypot(fx, fy));
                        inferred_type = infer_shutter_type_from_pair(fx, fy);
                    }
                }
                if (cam_j.contains("readout_seconds") && !cam_j["readout_seconds"].is_null()) {
                    if (!parse_readout_field(cam_j["readout_seconds"], cam_rs.readout_seconds, inferred_type,
                                             &cam_rs.readout_vector, &cam_rs.has_readout_vector)) {
                        LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': invalid camera readout_seconds",
                                 lfs::core::path_to_utf8(path));
                        return std::nullopt;
                    }
                }
                if (!explicit_type && inferred_type)
                    cam_rs.shutter_type = *inferred_type;
                const bool motion_in_seconds =
                    cam_j.contains("motion_time_unit") && cam_j["motion_time_unit"].is_string() &&
                    cam_j["motion_time_unit"].get<std::string>() == "second";
                cam_rs.motion_in_seconds = motion_in_seconds;
                if ((motion_in_seconds && cam_rs.readout_seconds > 0.0f) || cam_rs.motion_span <= 0.0f)
                    cam_rs.motion_span = cam_rs.readout_seconds;
                sidecar.cameras[static_cast<uint32_t>(raw_cid)] = cam_rs;
            }
        }

        sidecar.views.reserve(doc["views"].size());
        for (const auto& view_j : doc["views"]) {
            if (!view_j.is_object()) {
                LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': view entry is not an object",
                         lfs::core::path_to_utf8(path));
                return std::nullopt;
            }
            RollingShutterSidecarView v;
            if (view_j.contains("image_id") && view_j["image_id"].is_number_integer()) {
                const int64_t raw_id = view_j["image_id"].get<int64_t>();
                if (raw_id >= 0 && raw_id <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
                    v.image_id = static_cast<uint32_t>(raw_id);
            }
            if (view_j.contains("name") && view_j["name"].is_string()) {
                v.name = view_j["name"].get<std::string>();
            }
            if (!v.image_id && v.name.empty())
                continue;
            if (view_j.contains("camera_id") && view_j["camera_id"].is_number_integer()) {
                const int64_t raw_cid = view_j["camera_id"].get<int64_t>();
                if (raw_cid >= 0 && raw_cid <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
                    v.camera_id = static_cast<uint32_t>(raw_cid);
            }
            if (view_j.contains("shutter_type") && view_j["shutter_type"].is_string()) {
                v.shutter_type = parse_shutter_type_string(view_j["shutter_type"].get<std::string>());
                if (!v.shutter_type) {
                    LOG_WARN("Ignoring rolling-shutter sidecar '{}': unsupported view shutter_type '{}'",
                             lfs::core::path_to_utf8(path), view_j["shutter_type"].get<std::string>());
                    return std::nullopt;
                }
            }
            if (view_j.contains("readout_seconds") && !view_j["readout_seconds"].is_null()) {
                float sec = 0.0f;
                std::optional<lfs::core::ShutterType> inf;
                if (!parse_readout_field(view_j["readout_seconds"], sec, inf,
                                         &v.readout_vector, &v.has_readout_vector)) {
                    LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': invalid view readout_seconds",
                             lfs::core::path_to_utf8(path));
                    return std::nullopt;
                }
                v.readout_seconds = sec;
                if (!v.shutter_type && inf)
                    v.shutter_type = inf;
            }
            const bool has_omega = view_j.contains("omega_camera") && parse_json_float_array(view_j["omega_camera"], v.omega_camera);
            const bool has_vel = view_j.contains("velocity_camera") && parse_json_float_array(view_j["velocity_camera"], v.velocity_camera);
            v.has_motion = has_omega || has_vel;
            if (view_j.contains("pose_start") && view_j.contains("pose_end")) {
                if (!parse_json_colmap_pose(view_j["pose_start"], v.w2c_start) ||
                    !parse_json_colmap_pose(view_j["pose_end"], v.w2c_end)) {
                    LOG_WARN("Ignoring malformed rolling-shutter sidecar '{}': invalid pose_start/pose_end",
                             lfs::core::path_to_utf8(path));
                    return std::nullopt;
                }
                v.has_poses = true;
            }
            if (!v.has_poses && !v.has_motion)
                continue;
            const size_t idx = sidecar.views.size();
            if (v.image_id)
                sidecar.view_by_image_id.emplace(*v.image_id, idx);
            if (!v.name.empty())
                sidecar.view_by_name.emplace(v.name, idx);
            sidecar.views.push_back(std::move(v));
        }

        if (sidecar.views.empty())
            return std::nullopt;
        return sidecar;
    }

    static bool apply_rolling_shutter_sidecar_to_camera(Camera& camera,
                                                        const ImageData& img,
                                                        const RollingShutterSidecar& sidecar) {
        const RollingShutterSidecarView* view = nullptr;
        if (const auto it = sidecar.view_by_image_id.find(img.image_id); it != sidecar.view_by_image_id.end()) {
            const auto& candidate = sidecar.views[it->second];
            if (candidate.name.empty() || candidate.name == img.name)
                view = &candidate;
        }
        if (!view) {
            if (const auto it = sidecar.view_by_name.find(img.name); it != sidecar.view_by_name.end())
                view = &sidecar.views[it->second];
        }
        if (!view)
            return false;

        lfs::core::ShutterType shutter_type = sidecar.default_shutter_type;
        float readout_seconds = sidecar.default_readout_seconds;
        float motion_span = sidecar.default_readout_seconds;
        bool cam_uses_fraction_step = false;
        const uint32_t cam_id = view->camera_id.value_or(img.camera_id);
        if (const auto cit = sidecar.cameras.find(cam_id); cit != sidecar.cameras.end()) {
            shutter_type = cit->second.shutter_type;
            readout_seconds = cit->second.readout_seconds;
            motion_span = cit->second.motion_span;
            cam_uses_fraction_step = cit->second.has_fraction_frame_step && !cit->second.motion_in_seconds;
        }
        if (view->shutter_type)
            shutter_type = *view->shutter_type;
        if (view->readout_seconds) {
            readout_seconds = *view->readout_seconds;
            if (!cam_uses_fraction_step || motion_span <= 0.0f)
                motion_span = readout_seconds;
        }
        if (shutter_type == lfs::core::ShutterType::GLOBAL)
            return false;

        if (view->has_poses) {
            camera.set_rolling_shutter_poses(
                shutter_type, view->w2c_start, view->w2c_end,
                readout_seconds, view->omega_camera, view->velocity_camera);
            if (camera.has_rolling_shutter())
                camera.set_sfm_observation_convention(sidecar.sparse_observation_convention);
            return camera.has_rolling_shutter();
        }
        if (view->has_motion && motion_span > 0.0f) {
            const std::array<float, 3> omega_dt{
                view->omega_camera[0] * motion_span,
                view->omega_camera[1] * motion_span,
                view->omega_camera[2] * motion_span,
            };
            const std::array<float, 3> vel_dt{
                view->velocity_camera[0] * motion_span,
                view->velocity_camera[1] * motion_span,
                view->velocity_camera[2] * motion_span,
            };
            camera.set_rolling_shutter(
                shutter_type, omega_dt, vel_dt,
                readout_seconds, view->omega_camera, view->velocity_camera);
            if (camera.has_rolling_shutter())
                camera.set_sfm_observation_convention(sidecar.sparse_observation_convention);
            return camera.has_rolling_shutter();
        }
        return false;
    }

    // -----------------------------------------------------------------------------
    //  Assemble cameras with dimension verification
    // -----------------------------------------------------------------------------
    Result<LoadOutcome<std::tuple<std::vector<std::shared_ptr<Camera>>, Tensor>>>
    assemble_colmap_cameras(const std::filesystem::path& base_path,
                            const std::unordered_map<uint32_t, CameraDataIntermediate>& cam_map,
                            const std::vector<ImageData>& images,
                            const std::string& images_folder,
                            const LoadOptions& options = {},
                            ColmapDatasetCaches caches = {},
                            const ColmapPointPositions& points_xyz = {},
                            const RollingShutterSidecar* rolling_shutter = nullptr) {

        LOG_TIMER_TRACE("Assemble COLMAP cameras");
        LOG_TIMER_DEBUG("COLMAP assemble: cameras");

        std::filesystem::path images_path = base_path / lfs::core::utf8_to_path(images_folder);

        if (!lfs::core::native_fs::exists(images_path)) {
            return make_error(ErrorCode::PATH_NOT_FOUND,
                              "Images folder does not exist", images_path);
        }

        std::vector<std::shared_ptr<Camera>> cameras;
        cameras.reserve(images.size());
        std::vector<const ImageData*> camera_images;
        std::vector<const CameraDataIntermediate*> camera_data;
        camera_images.reserve(images.size());
        camera_data.reserve(images.size());
        PriorResolutionSummary prior_resolutions;
        SkipTally image_tally;
        std::vector<std::string> missing_images;
        std::vector<std::string> unreadable_images;

        struct CameraAssemblyEntry {
            std::shared_ptr<Camera> camera;
            const ImageData* image = nullptr;
            const CameraDataIntermediate* camera_data = nullptr;
            std::array<float, 3> position{};
            bool missing_image = false;
            bool unreadable_image = false;
            bool depth_matched = false;
            bool normal_matched = false;
            std::array<int, 4> depth_sizes{}, normal_sizes{};
            std::optional<Diagnostic> image_aspect_warning;
            size_t undistort_crop_failures = 0;
            size_t undistort_fisheye_crop_failures = 0;
        };
        std::vector<CameraAssemblyEntry> assembled(images.size());
        std::vector<SkipTally> image_tallies(images.size());
        std::vector<std::optional<Error>> errors(images.size());

        LFS_ASSERT_MSG(caches.images && caches.masks && caches.depths && caches.normals,
                       "COLMAP camera assembly requires validated dataset caches");
        const auto& image_cache = *caches.images;
        const auto& mask_cache = *caches.masks;
        const auto& depth_cache = *caches.depths;
        const auto& normal_cache = *caches.normals;
        size_t depth_matched_count = 0;
        size_t normal_matched_count = 0;
        size_t undistort_crop_failures = 0;
        size_t undistort_camera_count = 0;
        size_t undistort_fisheye_crop_failures = 0;
        std::unordered_map<uint32_t, std::optional<lfs::core::UndistortParams>> undistort_cache;
        undistort_cache.reserve(cam_map.size());
        std::unordered_map<uint32_t, ColmapCameraCalibration> calibrations;
        calibrations.reserve(cam_map.size());
        std::unordered_set<uint32_t> invalid_focal_camera_ids;

        // Undistortion depends only on the COLMAP camera calibration, not on
        // the image pose. Compute it once per camera before workers start so
        // the image loop only installs an immutable memoized value.
        for (const auto& [camera_id, cam_data] : cam_map) {
            auto calibration = make_colmap_camera_calibration(cam_data);
            if (!calibration) {
                continue;
            }
            if (calibration->camera_model_type != lfs::core::CameraModelType::EQUIRECTANGULAR &&
                (!std::isfinite(calibration->focal_x) || !std::isfinite(calibration->focal_y) ||
                 calibration->focal_x <= 0.0f || calibration->focal_y <= 0.0f)) {
                invalid_focal_camera_ids.insert(camera_id);
                continue;
            }
            if (colmap_calibration_has_distortion(*calibration)) {
                LOG_TIMER_DEBUG("COLMAP assemble: undistort");
                undistort_cache.emplace(
                    camera_id,
                    lfs::core::compute_undistort_params(
                        calibration->focal_x, calibration->focal_y,
                        calibration->center_x, calibration->center_y,
                        cam_data.width, cam_data.height,
                        calibration->radial_distortion,
                        calibration->tangential_distortion,
                        calibration->camera_model_type));
            } else {
                undistort_cache.emplace(camera_id, std::nullopt);
            }
            calibrations.emplace(camera_id, std::move(*calibration));
        }

        // Preserve the serial loader's compact UID assignment even though
        // camera construction below is indexed by the source image.
        std::vector<int> camera_indices(images.size(), -1);
        std::vector<uint8_t> invalid_focal_images(images.size(), 0);
        int next_camera_index = 0;
        for (size_t i = 0; i < images.size(); ++i) {
            const auto camera_it = cam_map.find(images[i].camera_id);
            if (camera_it != cam_map.end() && calibrations.contains(images[i].camera_id)) {
                camera_indices[i] = next_camera_index++;
            }
        }

        // Accumulate camera positions for scene center
        std::vector<float> camera_positions;
        camera_positions.reserve(images.size() * 3);

        std::atomic<bool> cancelled = false;
        std::atomic<bool> used_recursive_image_lookup = false;
        auto rotation_storage = std::make_shared<std::vector<float>>(images.size() * 9);
        auto translation_storage = std::make_shared<std::vector<float>>(images.size() * 3);
        const Tensor rotation_batch = Tensor::from_external_owner(
            rotation_storage->data(), {images.size(), 3, 3}, Device::CPU, DataType::Float32,
            rotation_storage, images.size());
        const Tensor translation_batch = Tensor::from_external_owner(
            translation_storage->data(), {images.size(), 3}, Device::CPU, DataType::Float32,
            translation_storage, images.size());
        {
            LOG_TIMER_DEBUG("COLMAP assemble: parallel build");
            tbb::parallel_for(size_t{0}, images.size(), [&](const size_t i) {
                if (should_poll_cancel(i) && is_load_cancel_requested(options)) {
                    cancelled.store(true, std::memory_order_relaxed);
                    return;
                }
                const ImageData& img = images[i];
                auto& output = assembled[i];
                output.image = &img;

                if (invalid_focal_camera_ids.contains(img.camera_id)) {
                    invalid_focal_images[i] = 1;
                    return;
                }

                const std::filesystem::path image_rel_path = lfs::core::utf8_to_path(img.name);
                std::filesystem::path image_path = images_path / image_rel_path;

                if (!safe_exists(image_path)) {
                    if (auto image_lookup = image_cache.lookup(image_rel_path);
                        image_lookup.found()) {
                        used_recursive_image_lookup.store(true, std::memory_order_relaxed);
                        image_path = std::move(image_lookup.path);
                    } else if (image_lookup.ambiguous()) {
                        errors[i] = make_ambiguous_image_reference_error(images_path, img.name).error();
                        return;
                    }
                }

                const bool image_file_present = safe_is_regular_file(image_path);

                auto it = cam_map.find(img.camera_id);
                if (it == cam_map.end()) {
                    image_tallies[i].record(img.name);
                    return;
                }

                const auto& cam_data = it->second;

                const auto model_it = camera_model_ids.find(cam_data.model_id);
                if (model_it == camera_model_ids.end()) {
                    errors[i] = make_error(
                                    ErrorCode::UNSUPPORTED_FORMAT,
                                    std::format("Invalid camera model ID {} for image '{}'", cam_data.model_id, img.name),
                                    image_path)
                                    .error();
                    return;
                }
                const auto calibration_it = calibrations.find(img.camera_id);
                if (calibration_it == calibrations.end()) {
                    image_tallies[i].record(img.name);
                    return;
                }
                const auto& calibration = calibration_it->second;

                // Keep the per-image pose data in pageable batch storage. CPU
                // Tensor::empty uses the pinned allocator, whose mutex would turn
                // these tiny per-image allocations into a serial section.
                const auto rotation = qvec2rotmat_values(img.qvec);
                std::copy(rotation.begin(), rotation.end(), rotation_storage->begin() + i * 9);
                std::copy(img.tvec.begin(), img.tvec.end(), translation_storage->begin() + i * 3);
                // Drop the batch dimension before handing the views to Camera. Both
                // slices are dense, so contiguous() preserves the shared pageable
                // storage and its lifetime while making the tensor contract explicit.
                Tensor R = rotation_batch.slice(0, i, i + 1).squeeze(0).contiguous();
                Tensor T = translation_batch.slice(0, i, i + 1).squeeze(0).contiguous();

                // Calculate camera position: -R^T * T
                float RT[9];
                const float* R_ptr = R.ptr<float>();
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        RT[r * 3 + c] = R_ptr[c * 3 + r]; // Transpose
                    }
                }

                float cam_pos[3] = {0, 0, 0};
                const float* T_ptr = T.ptr<float>();
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        cam_pos[r] -= RT[r * 3 + c] * T_ptr[c];
                    }
                }

                output.position = {cam_pos[0], cam_pos[1], cam_pos[2]};

                std::filesystem::path mask_path;
                if (auto mask_lookup = mask_cache.lookup(img.name); mask_lookup.found()) {
                    mask_path = std::move(mask_lookup.path);
                } else if (mask_lookup.ambiguous()) {
                    if (options.load_masks) {
                        errors[i] = make_ambiguous_mask_reference_error(base_path, img.name).error();
                        return;
                    }
                    LOG_WARN("Mask for image '{}' is ambiguous; skipping sidecar because mask usage is disabled",
                             img.name);
                }

                std::filesystem::path depth_path;
                if (auto depth_lookup = depth_cache.lookup(img.name); depth_lookup.found()) {
                    depth_path = std::move(depth_lookup.path);
                    output.depth_matched = true;
                } else if (depth_lookup.ambiguous()) {
                    if (options.load_depths) {
                        errors[i] = make_error(
                                        ErrorCode::INVALID_DATASET,
                                        std::format("Depth map for image '{}' is ambiguous across the dataset depth folders. "
                                                    "Keep depth maps in the same relative subdirectories as the images or rename them uniquely.",
                                                    img.name),
                                        base_path)
                                        .error();
                        return;
                    }
                    LOG_WARN("Depth map for image '{}' is ambiguous; skipping sidecar because depth usage is disabled",
                             img.name);
                }

                std::filesystem::path normal_path;
                if (auto normal_lookup = normal_cache.lookup(img.name); normal_lookup.found()) {
                    normal_path = std::move(normal_lookup.path);
                    output.normal_matched = true;
                } else if (normal_lookup.ambiguous()) {
                    if (options.load_normals) {
                        errors[i] = make_error(
                                        ErrorCode::INVALID_DATASET,
                                        std::format("Normal map for image '{}' is ambiguous across the dataset normal folders. "
                                                    "Keep normal maps in the same relative subdirectories as the images or rename them uniquely.",
                                                    img.name),
                                        base_path)
                                        .error();
                        return;
                    }
                    LOG_WARN("Normal map for image '{}' is ambiguous; skipping sidecar because normal usage is disabled",
                             img.name);
                }

                // Validate mask/depth dimensions match image dimensions
                std::optional<std::tuple<int, int, int>> image_info;
                auto get_image_info_cached = [&]() {
                    if (!image_info.has_value()) {
                        image_info = lfs::core::get_image_info(image_path);
                    }
                    return *image_info;
                };
                // Advisory only: retain existing import behavior when a header cannot be probed.
                if (image_file_present) {
                    try {
                        const auto [img_w, img_h, img_c] = get_image_info_cached();
                        if (img_w > 0 && img_h > 0) {
                            const double aspect_scale = (static_cast<double>(img_w) * cam_data.height) /
                                                        (static_cast<double>(img_h) * cam_data.width);
                            if (std::abs(aspect_scale - 1.0) > 0.01) {
                                output.image_aspect_warning = Diagnostic{
                                    .code = lfs::ErrorCode::InvalidArgument,
                                    .message = std::format(
                                        "Image '{}' is {}x{} but COLMAP camera {} is {}x{} (aspect ratio differs by {:.1f}%). "
                                        "Intrinsics will be scaled independently in x and y; check for cropping or incorrect camera metadata.",
                                        img.name, img_w, img_h, img.camera_id, cam_data.width, cam_data.height,
                                        std::abs(aspect_scale - 1.0) * 100.0),
                                    .fields = lfs::SmallFields{},
                                };
                            }
                        }
                    } catch (const std::exception& e) {
                        output.unreadable_image = true;
                        LOG_DEBUG("Could not read dataset image '{}': {}", img.name, e.what());
                    }
                }
                if (image_file_present && options.load_masks && !mask_path.empty()) {
                    auto [img_w, img_h, img_c] = get_image_info_cached();
                    auto [mask_w, mask_h, mask_c] = lfs::core::get_image_info(mask_path);
                    if (img_w != mask_w || img_h != mask_h) {
                        errors[i] = make_error(
                                        ErrorCode::MASK_SIZE_MISMATCH,
                                        std::format("Mask '{}' is {}x{} but image '{}' is {}x{}",
                                                    lfs::core::path_to_utf8(mask_path.filename()), mask_w, mask_h,
                                                    img.name, img_w, img_h),
                                        mask_path)
                                        .error();
                        return;
                    }
                }
                if (image_file_present && options.load_depths && !depth_path.empty()) {
                    auto [img_w, img_h, img_c] = get_image_info_cached();
                    std::optional<std::tuple<int, int, int>> depth_info;
                    try {
                        depth_info = lfs::core::get_image_info(depth_path);
                    } catch (const std::exception& e) {
                        if (!options.depth_auto_generate) {
                            errors[i] = make_error(
                                            ErrorCode::CORRUPTED_DATA,
                                            std::format("Failed to read depth map '{}': {}",
                                                        lfs::core::path_to_utf8(depth_path.filename()),
                                                        e.what()),
                                            depth_path)
                                            .error();
                            return;
                        }
                        LOG_WARN("Unreadable depth map '{}' ({}); ignoring it so auto-generate can overwrite that file",
                                 lfs::core::path_to_utf8(depth_path.filename()), e.what());
                        output.depth_matched = false;
                        depth_path.clear();
                    }
                    if (depth_info) {
                        const auto [depth_w, depth_h, depth_c] = *depth_info;
                        if (depth_c != 1 || !sidecar_dimensions_match_contract(depth_w, depth_h, img_w, img_h)) {
                            if (!options.depth_auto_generate) {
                                errors[i] = make_error(
                                                ErrorCode::DEPTH_SIZE_MISMATCH,
                                                std::format("Depth map '{}' is {}x{} but image '{}' is {}x{}; expected a 1-channel map with aspect ratio within 1%",
                                                            lfs::core::path_to_utf8(depth_path.filename()), depth_w, depth_h,
                                                            img.name, img_w, img_h),
                                                depth_path)
                                                .error();
                                return;
                            }
                            LOG_WARN("Depth map '{}' is {}x{} but image '{}' is {}x{}; "
                                     "ignoring it so auto-generate can overwrite that file",
                                     lfs::core::path_to_utf8(depth_path.filename()),
                                     depth_w, depth_h, img.name, img_w, img_h);
                            output.depth_matched = false;
                            depth_path.clear();
                        } else {
                            output.depth_sizes = {depth_w, depth_h, img_w, img_h};
                        }
                    }
                }
                if (image_file_present && options.load_normals && !normal_path.empty()) {
                    auto [img_w, img_h, img_c] = get_image_info_cached();
                    std::optional<std::tuple<int, int, int>> normal_info;
                    try {
                        normal_info = lfs::core::get_image_info(normal_path);
                    } catch (const std::exception& e) {
                        if (options.normal_auto_generate) {
                            LOG_WARN("Unreadable normal map '{}' ({}); ignoring it so auto-generate can overwrite that file",
                                     lfs::core::path_to_utf8(normal_path.filename()), e.what());
                            output.normal_matched = false;
                            normal_path.clear();
                        } else {
                            errors[i] = make_error(
                                            ErrorCode::CORRUPTED_DATA,
                                            std::format("Failed to read normal map '{}': {}",
                                                        lfs::core::path_to_utf8(normal_path.filename()),
                                                        e.what()),
                                            normal_path)
                                            .error();
                            return;
                        }
                    }
                    if (normal_info) {
                        const auto [normal_w, normal_h, normal_c] = *normal_info;
                        if (normal_c != 3 || !sidecar_dimensions_match_contract(normal_w, normal_h, img_w, img_h)) {
                            if (options.normal_auto_generate) {
                                LOG_WARN("Normal map '{}' is {}x{} but image '{}' is {}x{}; "
                                         "ignoring it so auto-generate can overwrite that file",
                                         lfs::core::path_to_utf8(normal_path.filename()),
                                         normal_w, normal_h, img.name, img_w, img_h);
                                output.normal_matched = false;
                                normal_path.clear();
                            } else {
                                errors[i] = make_error(
                                                ErrorCode::NORMAL_SIZE_MISMATCH,
                                                std::format("Normal map '{}' is {}x{} but image '{}' is {}x{}; expected a 3-channel map with aspect ratio within 1%",
                                                            lfs::core::path_to_utf8(normal_path.filename()), normal_w, normal_h,
                                                            img.name, img_w, img_h),
                                                normal_path)
                                                .error();
                                return;
                            }
                        }
                        if (!normal_path.empty())
                            output.normal_sizes = {normal_w, normal_h, img_w, img_h};
                    }
                }

                // Create Camera
                auto camera = std::make_shared<Camera>(
                    R,
                    T,
                    calibration.focal_x, calibration.focal_y,
                    calibration.center_x, calibration.center_y,
                    calibration.radial_distortion,
                    calibration.tangential_distortion,
                    calibration.camera_model_type,
                    img.capture_seconds ? img.capture_camera_name : img.name,
                    image_path,
                    mask_path,
                    cam_data.width,
                    cam_data.height,
                    camera_indices[i],
                    img.capture_seconds ? img.capture_camera_id : static_cast<int>(img.camera_id),
                    depth_path,
                    normal_path);
                if (img.capture_seconds)
                    camera->set_capture_seconds(*img.capture_seconds);
                if (rolling_shutter)
                    (void)apply_rolling_shutter_sidecar_to_camera(*camera, img, *rolling_shutter);
                // The probed prior sizes decide whether the priors travel at their own size, and size the loader's slots.
                camera->set_prior_sizes({output.depth_sizes[0], output.depth_sizes[1]},
                                        {output.normal_sizes[0], output.normal_sizes[1]});

                const auto undistort_it = undistort_cache.find(img.camera_id);
                if (undistort_it != undistort_cache.end() && undistort_it->second) {
                    camera->adopt_undistortion(*undistort_it->second);
                }
                if (camera->undistort_params().crop_solve_failed) {
                    output.undistort_crop_failures = 1;
                    if (calibration.camera_model_type == lfs::core::CameraModelType::FISHEYE ||
                        calibration.camera_model_type == lfs::core::CameraModelType::THIN_PRISM_FISHEYE) {
                        output.undistort_fisheye_crop_failures = 1;
                    }
                }
                if (!image_file_present) {
                    camera->set_has_image(false);
                    output.missing_image = true;
                }
                output.camera_data = &cam_data;
                output.camera = std::move(camera);
            });
        }

        if (cancelled.load(std::memory_order_relaxed)) {
            throw_if_load_cancel_requested(options, "COLMAP camera assembly cancelled");
        }
        for (const auto& error : errors) {
            if (error) {
                return std::unexpected<Error>(*error);
            }
        }
        if (used_recursive_image_lookup.load(std::memory_order_relaxed)) {
            LOG_WARN("COLMAP images are not in the expected flat layout under '{}'; "
                     "falling back to recursive image lookup",
                     lfs::core::path_to_utf8(images_path));
        }
        {
            LOG_TIMER_DEBUG("COLMAP assemble: compact");
            for (size_t i = 0; i < assembled.size(); ++i) {
                auto& output = assembled[i];
                image_tally.merge(image_tallies[i]);
                if (!output.camera) {
                    continue;
                }
                camera_positions.insert(camera_positions.end(), output.position.begin(), output.position.end());
                camera_images.push_back(output.image);
                camera_data.push_back(output.camera_data);
                cameras.push_back(std::move(output.camera));
                if (output.missing_image) {
                    missing_images.push_back(output.image->name);
                }
                if (output.unreadable_image) {
                    unreadable_images.push_back(output.image->name);
                }
                prior_resolutions.add(output.depth_sizes, false);
                prior_resolutions.add(output.normal_sizes, true);
                depth_matched_count += output.depth_matched ? 1 : 0;
                normal_matched_count += output.normal_matched ? 1 : 0;
                undistort_camera_count += 1;
                undistort_crop_failures += output.undistort_crop_failures;
                undistort_fisheye_crop_failures += output.undistort_fisheye_crop_failures;
            }
        }

        prior_resolutions.log();

        if (!options.camera_masks.empty()) {
            if (auto applied = apply_camera_masks_to_cameras(
                    cameras, options.camera_masks, normalize_absolute_dir_path(base_path),
                    normalize_absolute_dir_path(images_path), options.load_masks);
                !applied) {
                return std::unexpected(applied.error());
            }
        }

        std::atomic<bool> observation_cancelled = false;
        {
            LOG_TIMER_DEBUG("COLMAP assemble: sfm observations");
            tbb::parallel_for(tbb::blocked_range<size_t>(0, cameras.size(), 32),
                              [&](const tbb::blocked_range<size_t>& range) {
                                  for (size_t i = range.begin(); i != range.end(); ++i) {
                                      if (should_poll_cancel(i) && is_load_cancel_requested(options)) {
                                          observation_cancelled.store(true, std::memory_order_relaxed);
                                          return;
                                      }
                                      attach_sfm_observations(*cameras[i], *camera_images[i],
                                                              *camera_data[i], points_xyz);
                                  }
                              });
        }
        if (observation_cancelled.load(std::memory_order_relaxed)) {
            throw_if_load_cancel_requested(options, "COLMAP camera assembly cancelled");
        }

        if (undistort_crop_failures > 0) {
            if (undistort_fisheye_crop_failures > 0) {
                LOG_WARN("Undistort crop solve failed for {} of {} cameras; original intrinsics kept; "
                         "fisheye-family lenses cannot be rectified to pinhole and are handled natively by GUT",
                         undistort_crop_failures, undistort_camera_count);
            } else {
                LOG_WARN("Undistort crop solve failed for {} of {} cameras; original intrinsics kept",
                         undistort_crop_failures, undistort_camera_count);
            }
        }

        std::vector<std::string> invalid_focal_names;
        for (size_t i = 0; i < invalid_focal_images.size(); ++i) {
            if (invalid_focal_images[i])
                invalid_focal_names.push_back(images[i].name);
        }
        if (!invalid_focal_names.empty())
            notify_invalid_dataset_cameras(invalid_focal_names);

        if (cameras.empty()) {
            if (!invalid_focal_names.empty()) {
                return make_error(ErrorCode::CORRUPTED_DATA,
                                  format_no_valid_dataset_cameras_error(), base_path);
            }
            return make_error(ErrorCode::CORRUPTED_DATA,
                              "No usable images remain after skipping cameras with a missing or unsupported model",
                              base_path);
        }

        const bool any_present_image = std::any_of(
            cameras.begin(), cameras.end(), [](const auto& camera) { return camera->has_image(); });
        if (!any_present_image) {
            return make_error(
                ErrorCode::EMPTY_DATASET,
                format_all_dataset_images_missing_message(
                    missing_images,
                    lfs::core::path_to_utf8(images_path)),
                images_path);
        }

        Tensor scene_center;
        {
            LOG_TIMER_DEBUG("COLMAP assemble: scene center");
            // Compute scene center as mean of camera positions
            Tensor scene_center_tensor = Tensor::from_vector(camera_positions, {cameras.size(), 3}, Device::CPU);
            scene_center = scene_center_tensor.mean({0}, false);
        }

        const size_t training_image_count = static_cast<size_t>(
            std::count_if(cameras.begin(), cameras.end(), [](const auto& camera) {
                return camera->has_image();
            }));
        LOG_INFO("Training with {} images ({} camera records)", training_image_count, cameras.size());
        if (depth_cache.has_depth_dirs()) {
            if (depth_matched_count == 0) {
                LOG_WARN("Depth folder found but no depth map matched any of the {} images. "
                         "Depth files must share the image filename or its trailing frame number.",
                         cameras.size());
            } else {
                LOG_INFO("Depth maps matched for {}/{} images", depth_matched_count, cameras.size());
            }
        }
        if (normal_cache.has_normal_dirs()) {
            if (normal_matched_count == 0) {
                LOG_WARN("Normal folder found but no normal map matched any of the {} images. "
                         "Normal files must share the image filename or its trailing frame number.",
                         cameras.size());
            } else {
                LOG_INFO("Normal maps matched for {}/{} images", normal_matched_count, cameras.size());
            }
        }

        std::vector<Diagnostic> warnings;
        // A whole cropped dataset would otherwise add one warning per image.
        size_t aspect_mismatches = 0;
        for (auto& output : assembled) {
            if (!output.image_aspect_warning)
                continue;
            if (++aspect_mismatches > kMaxSkipSamples) {
                LOG_DEBUG("{}", output.image_aspect_warning->message);
                continue;
            }
            LOG_WARN("{}", output.image_aspect_warning->message);
            warnings.push_back(std::move(*output.image_aspect_warning));
        }
        if (aspect_mismatches > kMaxSkipSamples) {
            auto summary = std::format("{} more image(s) differ in aspect ratio from their COLMAP camera",
                                       aspect_mismatches - kMaxSkipSamples);
            LOG_WARN("{}", summary);
            warnings.push_back(Diagnostic{
                .code = lfs::ErrorCode::InvalidArgument,
                .message = std::move(summary),
                .fields = lfs::SmallFields{}.add("count", static_cast<std::int64_t>(aspect_mismatches)),
            });
        }
        if (auto diagnostic = image_tally.to_diagnostic(
                lfs::ErrorCode::DataLoss, "image(s) with an unusable camera")) {
            warnings.push_back(std::move(*diagnostic));
        }
        if (!invalid_focal_names.empty()) {
            const std::string message = format_invalid_dataset_cameras_warning(invalid_focal_names);
            warnings.push_back(Diagnostic{
                .code = lfs::ErrorCode::InvalidArgument,
                .message = message,
                .fields = lfs::SmallFields{}
                              .add("invalid_camera_count", static_cast<std::int64_t>(invalid_focal_names.size()))
                              .add("examples", join_invalid_dataset_camera_examples(invalid_focal_names)),
            });
        }
        if (!missing_images.empty()) {
            warnings.push_back(missing_dataset_images_diagnostic(missing_images));
            notify_missing_dataset_images(missing_images);
        }
        if (!unreadable_images.empty()) {
            warnings.push_back(unreadable_dataset_images_diagnostic(unreadable_images));
            notify_unreadable_dataset_images(unreadable_images);
        }
        return LoadOutcome<std::tuple<std::vector<std::shared_ptr<Camera>>, Tensor>>{
            std::make_tuple(std::move(cameras), scene_center), std::move(warnings)};
    }

    struct ColmapSparseModelData {
        std::unordered_map<uint32_t, CameraDataIntermediate> cameras;
        std::vector<ImageData> images;
        std::vector<Point3DData> points3D;
        bool source_binary = true;
    };

    std::vector<uint32_t> sorted_camera_ids(const std::unordered_map<uint32_t, CameraDataIntermediate>& cameras) {
        std::vector<uint32_t> ids;
        ids.reserve(cameras.size());
        for (const auto& [id, _] : cameras) {
            ids.push_back(id);
        }
        std::sort(ids.begin(), ids.end());
        return ids;
    }

    ColmapSparseModelData read_colmap_sparse_model_for_write(const fs::path& source_base) {
        const auto search_paths = get_colmap_search_paths(source_base);
        const fs::path cameras_bin = find_file_in_paths(search_paths, "cameras.bin");
        const fs::path images_bin = find_file_in_paths(search_paths, "images.bin");
        const fs::path points_bin = find_file_in_paths(search_paths, "points3D.bin");
        const fs::path cameras_txt = find_file_in_paths(search_paths, "cameras.txt");
        const fs::path images_txt = find_file_in_paths(search_paths, "images.txt");
        const fs::path points_txt = find_file_in_paths(search_paths, "points3D.txt");

        const bool has_binary_pair = !cameras_bin.empty() && !images_bin.empty();
        const bool has_text_pair = !cameras_txt.empty() && !images_txt.empty();
        if (!has_binary_pair && !has_text_pair) {
            throw std::runtime_error("Missing COLMAP cameras/images pair in source");
        }

        ColmapSparseModelData model;
        model.source_binary = has_binary_pair;
        if (has_binary_pair) {
            model.cameras = read_cameras_binary(cameras_bin, 1.0f);
            model.images = read_images_binary(images_bin);
            if (!points_bin.empty()) {
                model.points3D = read_point3D_binary_records(points_bin);
            } else if (!points_txt.empty()) {
                model.points3D = read_point3D_text_records(points_txt);
            }
        } else {
            model.cameras = read_cameras_text(cameras_txt, 1.0f);
            model.images = read_images_text(images_txt);
            if (!points_txt.empty()) {
                model.points3D = read_point3D_text_records(points_txt);
            } else if (!points_bin.empty()) {
                model.points3D = read_point3D_binary_records(points_bin);
            }
        }

        return model;
    }

    std::vector<float> rotmat_to_qvec(const glm::mat3& R) {
        const double m00 = R[0][0];
        const double m01 = R[1][0];
        const double m02 = R[2][0];
        const double m10 = R[0][1];
        const double m11 = R[1][1];
        const double m12 = R[2][1];
        const double m20 = R[0][2];
        const double m21 = R[1][2];
        const double m22 = R[2][2];

        double qw = 1.0;
        double qx = 0.0;
        double qy = 0.0;
        double qz = 0.0;
        const double trace = m00 + m11 + m22;
        if (trace > 0.0) {
            const double s = std::sqrt(trace + 1.0) * 2.0;
            qw = 0.25 * s;
            qx = (m21 - m12) / s;
            qy = (m02 - m20) / s;
            qz = (m10 - m01) / s;
        } else if (m00 > m11 && m00 > m22) {
            const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
            qw = (m21 - m12) / s;
            qx = 0.25 * s;
            qy = (m01 + m10) / s;
            qz = (m02 + m20) / s;
        } else if (m11 > m22) {
            const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
            qw = (m02 - m20) / s;
            qx = (m01 + m10) / s;
            qy = 0.25 * s;
            qz = (m12 + m21) / s;
        } else {
            const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
            qw = (m10 - m01) / s;
            qx = (m02 + m20) / s;
            qy = (m12 + m21) / s;
            qz = 0.25 * s;
        }

        const double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (norm <= 1e-12) {
            throw std::runtime_error("Cannot convert degenerate rotation to quaternion");
        }
        qw /= norm;
        qx /= norm;
        qy /= norm;
        qz /= norm;
        if (qw < 0.0) {
            qw = -qw;
            qx = -qx;
            qy = -qy;
            qz = -qz;
        }

        return {
            static_cast<float>(qw),
            static_cast<float>(qx),
            static_cast<float>(qy),
            static_cast<float>(qz),
        };
    }

    std::pair<std::vector<float>, std::vector<float>>
    transformed_camera_pose(const Camera& camera, const glm::mat4& data_world_transform) {
        auto R_cpu = camera.R().cpu().contiguous();
        auto T_cpu = camera.T().cpu().contiguous();
        auto R_acc = R_cpu.accessor<float, 2>();
        auto T_acc = T_cpu.accessor<float, 1>();

        glm::mat3 camera_to_world_rotation(1.0f);
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                camera_to_world_rotation[col][row] = R_acc(col, row);
            }
        }

        const glm::vec3 t(T_acc(0), T_acc(1), T_acc(2));
        const glm::vec3 camera_center = -(camera_to_world_rotation * t);

        glm::mat4 camera_to_world(1.0f);
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                camera_to_world[col][row] = camera_to_world_rotation[col][row];
            }
        }
        camera_to_world[3] = glm::vec4(camera_center, 1.0f);

        const glm::mat4 transformed_c2w = data_world_transform * camera_to_world;
        glm::vec3 basis_x(transformed_c2w[0]);
        glm::vec3 basis_y(transformed_c2w[1]);
        glm::vec3 basis_z(transformed_c2w[2]);

        const float len_x = glm::length(basis_x);
        const float len_y = glm::length(basis_y);
        const float len_z = glm::length(basis_z);
        if (len_x <= 1e-8f || len_y <= 1e-8f || len_z <= 1e-8f) {
            throw std::runtime_error("Cannot export camera with degenerate transform");
        }
        basis_x /= len_x;
        basis_y /= len_y;
        basis_z /= len_z;

        if (std::abs(glm::dot(basis_x, basis_y)) > 1e-3f ||
            std::abs(glm::dot(basis_x, basis_z)) > 1e-3f ||
            std::abs(glm::dot(basis_y, basis_z)) > 1e-3f) {
            throw std::runtime_error("COLMAP camera export requires rigid or uniform-scale camera transforms");
        }

        glm::mat3 transformed_camera_to_world(1.0f);
        transformed_camera_to_world[0] = basis_x;
        transformed_camera_to_world[1] = basis_y;
        transformed_camera_to_world[2] = basis_z;

        const glm::mat3 world_to_camera_rotation = glm::transpose(transformed_camera_to_world);
        const glm::vec3 transformed_center(transformed_c2w[3]);
        const glm::vec3 transformed_t = -(world_to_camera_rotation * transformed_center);

        return {
            rotmat_to_qvec(world_to_camera_rotation),
            {transformed_t.x, transformed_t.y, transformed_t.z},
        };
    }

    CameraDataIntermediate make_colmap_camera_for_scene(const Camera& camera) {
        const auto read_distortion = [&](const Tensor& tensor, const size_t max_count) {
            if (!tensor.is_valid() || tensor.numel() == 0)
                return std::vector<float>{};
            if (tensor.numel() > max_count)
                throw std::runtime_error(std::format("Unsupported COLMAP distortion for '{}'", camera.image_name()));
            return tensor.to(DataType::Float32).to_vector();
        };
        CameraDataIntermediate record;
        record.width = record.original_width = camera.camera_width();
        record.height = record.original_height = camera.camera_height();
        record.params = {camera.focal_x(), camera.focal_y(), camera.center_x(), camera.center_y()};
        if (camera.is_undistort_prepared() && !lfs::core::is_view(camera.undistort_params())) {
            // The sparse model describes the original files, including their distortion.
            const auto& source = camera.undistort_params();
            record.width = record.original_width = source.src_width;
            record.height = record.original_height = source.src_height;
            record.params = {source.src_fx, source.src_fy, source.src_cx, source.src_cy};
        }
        CAMERA_MODEL model;
        switch (camera.camera_model_type()) {
        case lfs::core::CameraModelType::PINHOLE: {
            auto radial = read_distortion(camera.radial_distortion(), 6);
            auto tangential = read_distortion(camera.tangential_distortion(), 2);
            if (radial.empty() && tangential.empty()) {
                model = CAMERA_MODEL::PINHOLE;
                break;
            }
            const bool full = radial.size() > 2;
            radial.resize(full ? 6 : 2);
            tangential.resize(2);
            record.params.insert(record.params.end(), {radial[0], radial[1], tangential[0], tangential[1]});
            if (full)
                record.params.insert(record.params.end(), radial.begin() + 2, radial.end());
            model = full ? CAMERA_MODEL::FULL_OPENCV : CAMERA_MODEL::OPENCV;
            break;
        }
        case lfs::core::CameraModelType::FISHEYE: {
            auto radial = read_distortion(camera.radial_distortion(), 4);
            (void)read_distortion(camera.tangential_distortion(), 0);
            radial.resize(4);
            record.params.insert(record.params.end(), radial.begin(), radial.end());
            model = CAMERA_MODEL::OPENCV_FISHEYE;
            break;
        }
        case lfs::core::CameraModelType::THIN_PRISM_FISHEYE: {
            auto radial = read_distortion(camera.radial_distortion(), 4);
            auto tangential = read_distortion(camera.tangential_distortion(), 4);
            radial.resize(4);
            tangential.resize(4);
            record.params.insert(record.params.end(), {radial[0], radial[1], tangential[0], tangential[1],
                                                       radial[2], radial[3], tangential[2], tangential[3]});
            model = CAMERA_MODEL::THIN_PRISM_FISHEYE;
            break;
        }
        case lfs::core::CameraModelType::EQUIRECTANGULAR:
            model = CAMERA_MODEL::EQUIRECTANGULAR;
            record.params = {static_cast<float>(record.width), static_cast<float>(record.height)};
            break;
        default:
            throw std::runtime_error(std::format("Unsupported COLMAP camera model for '{}'", camera.image_name()));
        }
        if (!std::ranges::all_of(record.params, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error(std::format("Non-finite COLMAP camera parameters for '{}'", camera.image_name()));
        record.model_id = static_cast<int>(model);
        return record;
    }

    ColmapBinaryCameraRecord make_colmap_binary_camera_record(const Camera& camera, const uint32_t camera_id) {
        const auto record = make_colmap_camera_for_scene(camera);
        return {
            .camera_id = camera_id,
            .model_id = record.model_id,
            .width = static_cast<uint64_t>(record.width),
            .height = static_cast<uint64_t>(record.height),
            .params = std::vector<double>(record.params.begin(), record.params.end()),
        };
    }

    ColmapSparseModelData colmap_model_from_scene(const std::vector<ColmapCameraWriteData>& cameras) {
        ColmapSparseModelData model;
        model.source_binary = true;
        model.images.reserve(cameras.size());
        std::map<std::tuple<int, int, int, int, std::vector<float>>, uint32_t> intrinsics;
        for (const auto& entry : cameras) {
            if (!entry.camera || !entry.camera->has_image())
                throw std::runtime_error("COLMAP export requires a live image camera for every scene entry");
            const auto& camera = *entry.camera;
            auto record = make_colmap_camera_for_scene(camera);
            auto key = std::make_tuple(camera.camera_id(), record.model_id, record.width, record.height, record.params);
            const auto [it, inserted] = intrinsics.try_emplace(std::move(key), static_cast<uint32_t>(intrinsics.size() + 1));
            if (inserted) {
                record.camera_id = it->second;
                model.cameras.emplace(record.camera_id, std::move(record));
            }
            model.images.push_back(ImageData{.image_id = static_cast<uint32_t>(model.images.size() + 1),
                                             .camera_id = it->second,
                                             .name = camera.image_name()});
        }
        return model;
    }

    size_t update_image_poses_from_cameras(
        std::vector<ImageData>& images,
        const std::vector<ColmapCameraWriteData>& cameras) {
        LFS_ASSERT_MSG(!images.empty(),
                       std::format("COLMAP pose export requires at least one source image "
                                   "(image_count={}, scene_camera_count={})",
                                   images.size(), cameras.size()));
        std::unordered_map<std::string, const ColmapCameraWriteData*> camera_by_name;
        camera_by_name.reserve(cameras.size());
        for (size_t camera_index = 0; camera_index < cameras.size(); ++camera_index) {
            const auto& item = cameras[camera_index];
            LFS_ASSERT_MSG(item.camera != nullptr,
                           std::format("COLMAP pose export requires every scene camera pointer "
                                       "to be non-null (camera_index={}, camera_pointer={}, "
                                       "scene_camera_count={}, image_count={})",
                                       camera_index, static_cast<const void*>(item.camera.get()),
                                       cameras.size(), images.size()));
            const std::string& image_name = item.camera->image_name();
            LFS_ASSERT_MSG(!image_name.empty(),
                           std::format("COLMAP pose export requires every scene camera to have an "
                                       "image name (camera_index={}, image_name='{}', "
                                       "scene_camera_count={})",
                                       camera_index, image_name, cameras.size()));
            const auto [_, inserted] = camera_by_name.emplace(image_name, &item);
            LFS_ASSERT_MSG(inserted,
                           std::format("COLMAP pose export received duplicate scene camera name '{}'", image_name));
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 4; ++row) {
                    LFS_ASSERT_MSG(std::isfinite(item.data_world_transform[col][row]),
                                   std::format("COLMAP pose export transform elements must be finite "
                                               "(camera_index={}, image_name='{}', column={}, row={}, value={})",
                                               camera_index, image_name, col, row,
                                               item.data_world_transform[col][row]));
                }
            }
        }

        const size_t source_image_count = images.size();
        size_t matched = 0;
        std::erase_if(images, [&](ImageData& image) {
            // Keep live-camera images by updating their poses; drop source images whose cameras were deleted.
            const auto it = camera_by_name.find(image.name);
            if (it == camera_by_name.end()) {
                return true;
            }
            auto [qvec, tvec] = transformed_camera_pose(*it->second->camera, it->second->data_world_transform);
            LFS_ASSERT_MSG(std::ranges::all_of(qvec, [](const float value) { return std::isfinite(value); }) &&
                               std::ranges::all_of(tvec, [](const float value) { return std::isfinite(value); }),
                           std::format("COLMAP pose for '{}' is not finite", image.name));
            image.qvec = std::move(qvec);
            image.tvec = std::move(tvec);
            ++matched;
            return false;
        });

        LFS_ASSERT_MSG(matched != 0,
                       std::format("COLMAP pose export must match at least one source image "
                                   "(matched_count={}, source_image_count={}, "
                                   "unique_camera_name_count={}, scene_camera_count={})",
                                   matched, source_image_count, camera_by_name.size(), cameras.size()));
        LFS_ASSERT_MSG(matched == images.size(),
                       std::format("COLMAP pose export must match every surviving image "
                                   "(matched_count={}, surviving_image_count={}, "
                                   "unique_camera_name_count={}, scene_camera_count={})",
                                   matched, images.size(), camera_by_name.size(), cameras.size()));
        if (images.size() != source_image_count) {
            LOG_WARN("COLMAP export skipped {} source images with no current scene camera",
                     source_image_count - images.size());
        }
        if (matched != camera_by_name.size()) {
            LOG_WARN("COLMAP export matched {} source images but received {} scene cameras",
                     matched, camera_by_name.size());
        }
        return source_image_count - images.size();
    }

    uint8_t float_color_to_u8(const float value) {
        LFS_ASSERT_MSG(std::isfinite(value) && value >= 0.0f && value <= 1.0f,
                       std::format("COLMAP float point colors must be finite and in [0,1] "
                                   "(color_value={}, valid_range=[0,1])",
                                   value));
        const float clamped = std::clamp(value, 0.0f, 1.0f);
        return static_cast<uint8_t>(std::round(clamped * 255.0f));
    }

    std::vector<Point3DData> build_points3D_for_write(
        const std::vector<Point3DData>& source_points,
        const PointCloud* point_cloud,
        const glm::mat4& point_cloud_transform) {
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                LFS_ASSERT_MSG(std::isfinite(point_cloud_transform[col][row]),
                               std::format("COLMAP point transform elements must be finite "
                                           "(column={}, row={}, value={}, source_point_count={}, "
                                           "live_point_count={})",
                                           col, row, point_cloud_transform[col][row],
                                           source_points.size(),
                                           point_cloud != nullptr ? point_cloud->size() : 0));
            }
        }
        if (!point_cloud || point_cloud->size() <= 0 || !point_cloud->means.is_valid()) {
            // No live scene point cloud (training replaced it with a splat
            // model, etc.) — fall back to the COLMAP source points, but still
            // apply the caller-supplied world transform so the exported points
            // stay in the same frame as the exported cameras. Identity is a
            // no-op so the cost is negligible when nothing was reoriented.
            if (point_cloud_transform == glm::mat4(1.0f)) {
                return source_points;
            }
            std::vector<Point3DData> points = source_points;
            for (size_t point_index = 0; point_index < points.size(); ++point_index) {
                auto& p = points[point_index];
                const glm::vec3 local(static_cast<float>(p.xyz[0]),
                                      static_cast<float>(p.xyz[1]),
                                      static_cast<float>(p.xyz[2]));
                const glm::vec3 world = glm::vec3(point_cloud_transform * glm::vec4(local, 1.0f));
                LFS_ASSERT_MSG(std::isfinite(world.x) && std::isfinite(world.y) && std::isfinite(world.z),
                               std::format("COLMAP point transform must produce finite coordinates "
                                           "(point_index={}, point_id={}, local=[{},{},{}], "
                                           "world=[{},{},{}])",
                                           point_index, p.point3D_id, local.x, local.y, local.z,
                                           world.x, world.y, world.z));
                p.xyz[0] = world.x;
                p.xyz[1] = world.y;
                p.xyz[2] = world.z;
            }
            return points;
        }

        const size_t N = static_cast<size_t>(point_cloud->size());
        LFS_ASSERT_MSG(point_cloud->means.dtype() == DataType::Float32 &&
                           point_cloud->means.ndim() == 2 &&
                           point_cloud->means.size(0) == N &&
                           point_cloud->means.size(1) == 3,
                       std::format("COLMAP point export requires PointCloud.means to be Float32 [N,3] "
                                   "(means_dtype={}({}), means_shape={}, expected_rows={}, "
                                   "expected_columns=3, point_cloud_size={})",
                                   dtype_name(point_cloud->means.dtype()),
                                   static_cast<int>(point_cloud->means.dtype()),
                                   point_cloud->means.shape().str(), N, point_cloud->size()));
        std::vector<Point3DData> points;
        if (source_points.size() == N) {
            points = source_points;
        } else {
            points.resize(N);
            for (size_t i = 0; i < N; ++i) {
                points[i].point3D_id = static_cast<uint64_t>(i + 1);
                points[i].error = 0.0;
            }
            LOG_WARN("COLMAP export point count changed from {} to {}; writing new point ids without tracks",
                     source_points.size(), N);
        }

        auto means_cpu = point_cloud->means.cpu().contiguous();
        auto means_acc = means_cpu.accessor<float, 2>();

        const bool has_colors = point_cloud->colors.is_valid();
        Tensor colors_cpu;
        Tensor colors_float_cpu;
        if (has_colors) {
            LFS_ASSERT_MSG(point_cloud->colors.ndim() == 2 &&
                               point_cloud->colors.size(0) == N &&
                               point_cloud->colors.size(1) == 3 &&
                               (point_cloud->colors.dtype() == DataType::UInt8 ||
                                point_cloud->colors.dtype() == DataType::Float32),
                           std::format("COLMAP point export requires colors to be UInt8 or Float32 [N,3] "
                                       "(colors_dtype={}({}), colors_shape={}, expected_rows={}, "
                                       "expected_columns=3, point_cloud_size={})",
                                       dtype_name(point_cloud->colors.dtype()),
                                       static_cast<int>(point_cloud->colors.dtype()),
                                       point_cloud->colors.shape().str(), N, point_cloud->size()));
            colors_cpu = point_cloud->colors.cpu().contiguous();
            if (colors_cpu.dtype() != DataType::UInt8) {
                colors_float_cpu = colors_cpu.to(DataType::Float32).contiguous();
            }
        }

        for (size_t i = 0; i < N; ++i) {
            const glm::vec3 local_point(means_acc(i, 0), means_acc(i, 1), means_acc(i, 2));
            LFS_ASSERT_MSG(std::isfinite(local_point.x) && std::isfinite(local_point.y) &&
                               std::isfinite(local_point.z),
                           std::format("COLMAP point {} has non-finite coordinates", i));
            const glm::vec3 world_point = glm::vec3(point_cloud_transform * glm::vec4(local_point, 1.0f));
            LFS_ASSERT_MSG(std::isfinite(world_point.x) && std::isfinite(world_point.y) &&
                               std::isfinite(world_point.z),
                           std::format("COLMAP transformed point {} is non-finite", i));
            points[i].xyz[0] = world_point.x;
            points[i].xyz[1] = world_point.y;
            points[i].xyz[2] = world_point.z;

            if (!has_colors) {
                points[i].color[0] = 255;
                points[i].color[1] = 255;
                points[i].color[2] = 255;
            } else if (colors_cpu.dtype() == DataType::UInt8) {
                auto color_acc = colors_cpu.accessor<uint8_t, 2>();
                points[i].color[0] = color_acc(i, 0);
                points[i].color[1] = color_acc(i, 1);
                points[i].color[2] = color_acc(i, 2);
            } else {
                auto color_acc = colors_float_cpu.accessor<float, 2>();
                points[i].color[0] = float_color_to_u8(color_acc(i, 0));
                points[i].color[1] = float_color_to_u8(color_acc(i, 1));
                points[i].color[2] = float_color_to_u8(color_acc(i, 2));
            }
        }

        return points;
    }

    bool point_cloud_requires_untracked_export(const std::vector<Point3DData>& source_points,
                                               const PointCloud* point_cloud) {
        return point_cloud && point_cloud->size() > 0 && point_cloud->means.is_valid() &&
               source_points.size() != static_cast<size_t>(point_cloud->size());
    }

    void clear_image_point3D_references(std::vector<ImageData>& images) {
        for (auto& image : images) {
            for (auto& point : image.points2D) {
                point.point3D_id = INVALID_POINT3D_ID;
            }
        }
    }

    void clear_point3D_tracks(std::vector<Point3DData>& points) {
        for (auto& point : points) {
            point.track.clear();
            point.track_count = 0;
        }
    }

    double mean_observations_per_image(const auto& images) {
        if (images.empty()) {
            return 0.0;
        }
        size_t observations = 0;
        for (const auto& image : images) {
            observations += image.points2D.size();
        }
        return static_cast<double>(observations) / static_cast<double>(images.size());
    }

    double mean_track_length(const auto& points) {
        if (points.empty()) {
            return 0.0;
        }
        size_t track_elements = 0;
        for (const auto& point : points) {
            track_elements += point.track.size();
        }
        return static_cast<double>(track_elements) / static_cast<double>(points.size());
    }

    std::string point3D_id_to_text(const uint64_t point3D_id) {
        if (point3D_id == INVALID_POINT3D_ID) {
            return "-1";
        }
        return std::to_string(point3D_id);
    }

    void validate_colmap_model_for_write(const ColmapSparseModelData& model,
                                         const bool binary) {
        LFS_ASSERT_MSG(!model.cameras.empty(),
                       std::format("COLMAP writer requires at least one camera "
                                   "(camera_count={}, image_count={}, point_count={}, binary={})",
                                   model.cameras.size(), model.images.size(),
                                   model.points3D.size(), binary));
        LFS_ASSERT_MSG(!model.images.empty(),
                       std::format("COLMAP writer requires at least one image "
                                   "(image_count={}, camera_count={}, point_count={}, binary={})",
                                   model.images.size(), model.cameras.size(),
                                   model.points3D.size(), binary));

        for (const auto& [camera_id, camera] : model.cameras) {
            LFS_ASSERT_MSG(camera.camera_id == camera_id,
                           std::format("COLMAP camera map key must match its record id "
                                       "(map_key={}, record_camera_id={}, camera_count={})",
                                       camera_id, camera.camera_id, model.cameras.size()));
            LFS_ASSERT_MSG(camera.width > 0 && camera.height > 0,
                           std::format("COLMAP camera dimensions must be positive "
                                       "(camera_id={}, width={}, height={}, model_id={})",
                                       camera_id, camera.width, camera.height, camera.model_id));
            const auto camera_model = camera_model_ids.find(camera.model_id);
            LFS_ASSERT_MSG(camera_model != camera_model_ids.end() &&
                               camera_model->second.second >= 0,
                           std::format("COLMAP camera {} has unsupported model id {}",
                                       camera_id, camera.model_id));
            LFS_ASSERT_MSG(camera.params.size() ==
                               static_cast<size_t>(camera_model->second.second),
                           std::format("COLMAP camera {} has the wrong parameter count", camera_id));
            LFS_ASSERT_MSG(std::ranges::all_of(camera.params, [](const float value) {
                               return std::isfinite(value);
                           }),
                           std::format("COLMAP camera {} has non-finite parameters", camera_id));
        }

        std::unordered_map<uint32_t, const ImageData*> image_by_id;
        std::unordered_set<std::string> image_names;
        image_by_id.reserve(model.images.size());
        image_names.reserve(model.images.size());
        for (const auto& image : model.images) {
            LFS_ASSERT_MSG(image_by_id.emplace(image.image_id, &image).second,
                           std::format("COLMAP image ids must be unique at write time "
                                       "(image_id={}, name='{}')",
                                       image.image_id, image.name));
            LFS_ASSERT_MSG(!image.name.empty() && image_names.insert(image.name).second,
                           std::format("COLMAP image names must be non-empty and unique at write time "
                                       "(image_id={}, name='{}')",
                                       image.image_id, image.name));
            LFS_ASSERT_MSG(image.name.find('\0') == std::string::npos,
                           std::format("COLMAP image names must not contain embedded null bytes "
                                       "(image_id={}, name_length={}, null_offset={}, binary={})",
                                       image.image_id, image.name.size(), image.name.find('\0'), binary));
            LFS_ASSERT_MSG(binary ||
                               (image.name.find('\n') == std::string::npos &&
                                image.name.find('\r') == std::string::npos),
                           std::format("COLMAP text image names must not contain line breaks "
                                       "(image_id={}, name='{}', newline_offset={}, "
                                       "carriage_return_offset={}, binary={})",
                                       image.image_id, image.name, image.name.find('\n'),
                                       image.name.find('\r'), binary));
            LFS_ASSERT_MSG(model.cameras.contains(image.camera_id),
                           std::format("COLMAP image {} references missing camera {}",
                                       image.image_id, image.camera_id));
            LFS_ASSERT_MSG(image.qvec.size() == 4 && image.tvec.size() == 3,
                           std::format("COLMAP image pose must contain a four-component quaternion "
                                       "and three-component translation "
                                       "(image_id={}, quaternion_count={}, translation_count={})",
                                       image.image_id, image.qvec.size(), image.tvec.size()));
            const double qnorm = std::sqrt(std::inner_product(
                image.qvec.begin(), image.qvec.end(), image.qvec.begin(), 0.0));
            LFS_ASSERT_MSG(std::isfinite(qnorm) && std::abs(qnorm - 1.0) <= 1e-4,
                           std::format("COLMAP image quaternion must be finite and normalized "
                                       "(image_id={}, norm={}, q=[{},{},{},{}])",
                                       image.image_id, qnorm, image.qvec[0], image.qvec[1],
                                       image.qvec[2], image.qvec[3]));
            LFS_ASSERT_MSG(std::ranges::all_of(image.tvec, [](const float value) {
                               return std::isfinite(value);
                           }),
                           std::format("COLMAP image {} translation must be finite", image.image_id));
            for (const auto& point : image.points2D) {
                LFS_ASSERT_MSG(std::isfinite(point.x) && std::isfinite(point.y),
                               std::format("COLMAP image {} has non-finite point2D coordinates",
                                           image.image_id));
            }
        }

        std::unordered_map<uint64_t, const Point3DData*> point_by_id;
        point_by_id.reserve(model.points3D.size());
        for (const auto& point : model.points3D) {
            LFS_ASSERT_MSG(point_by_id.emplace(point.point3D_id, &point).second,
                           std::format("COLMAP point3D ids must be unique at write time "
                                       "(point_id={}, point_count={}, unique_count={})",
                                       point.point3D_id, model.points3D.size(), point_by_id.size()));
            LFS_ASSERT_MSG(std::ranges::all_of(point.xyz, [](const double value) {
                               return std::isfinite(value);
                           }),
                           std::format("COLMAP point {} coordinates must be finite", point.point3D_id));
            LFS_ASSERT_MSG(std::isfinite(point.error),
                           std::format("COLMAP point {} error must be finite",
                                       point.point3D_id));
            LFS_ASSERT_MSG(point.track_count == point.track.size(),
                           std::format("COLMAP point track count must match its stored track "
                                       "(point3D_id={}, declared_count={}, stored_count={})",
                                       point.point3D_id, point.track_count, point.track.size()));
            std::unordered_set<uint64_t> track_observations;
            for (const auto& track : point.track) {
                const auto image = image_by_id.find(track.image_id);
                LFS_ASSERT_MSG(image != image_by_id.end(),
                               std::format("COLMAP point {} track references missing image {}",
                                           point.point3D_id, track.image_id));
                const uint64_t observation = (uint64_t{track.image_id} << 32) | track.point2D_idx;
                LFS_ASSERT_MSG(track_observations.insert(observation).second,
                               std::format("COLMAP point {} track repeats observation in image {} at point2D {}",
                                           point.point3D_id, track.image_id, track.point2D_idx));
                LFS_ASSERT_MSG(track.point2D_idx < image->second->points2D.size(),
                               std::format("COLMAP point track index must be in bounds for its image "
                                           "(point3D_id={}, image_id={}, point2D_index={}, point2D_count={})",
                                           point.point3D_id, track.image_id, track.point2D_idx,
                                           image->second->points2D.size()));
                LFS_ASSERT_MSG(image->second->points2D[track.point2D_idx].point3D_id ==
                                   point.point3D_id,
                               std::format("COLMAP point {} track is not associated back from image {}",
                                           point.point3D_id, track.image_id));
            }
        }

        for (const auto& image : model.images) {
            for (size_t point2D_index = 0; point2D_index < image.points2D.size(); ++point2D_index) {
                const uint64_t point_id = image.points2D[point2D_index].point3D_id;
                if (point_id == INVALID_POINT3D_ID)
                    continue;
                const auto point = point_by_id.find(point_id);
                LFS_ASSERT_MSG(point != point_by_id.end(),
                               std::format("COLMAP image {} references missing point {}",
                                           image.image_id, point_id));
                LFS_ASSERT_MSG(std::ranges::any_of(point->second->track, [&](const auto& track) {
                                   return track.image_id == image.image_id &&
                                          track.point2D_idx == point2D_index;
                               }),
                               std::format("COLMAP image {} point {} has no reciprocal track", image.image_id, point_id));
            }
        }
    }

    void validate_colmap_round_trip(const fs::path& output_sparse_path,
                                    const bool binary,
                                    const ColmapSparseModelData& expected) {
        const auto cameras = binary
                                 ? read_cameras_binary(output_sparse_path / "cameras.bin", 1.0f)
                                 : read_cameras_text(output_sparse_path / "cameras.txt", 1.0f);
        const auto images = binary
                                ? read_images_binary(output_sparse_path / "images.bin")
                                : read_images_text(output_sparse_path / "images.txt");
        LFS_ASSERT_MSG(cameras.size() == expected.cameras.size(),
                       std::format("COLMAP writer round-trip must preserve the camera count "
                                   "(observed_count={}, expected_count={}, path='{}', binary={})",
                                   cameras.size(), expected.cameras.size(),
                                   lfs::core::path_to_utf8(output_sparse_path), binary));
        LFS_ASSERT_MSG(images.size() == expected.images.size(),
                       std::format("COLMAP writer round-trip must preserve the image count "
                                   "(observed_count={}, expected_count={}, path='{}', binary={})",
                                   images.size(), expected.images.size(),
                                   lfs::core::path_to_utf8(output_sparse_path), binary));

        for (const auto& [camera_id, source] : expected.cameras) {
            const auto written = cameras.find(camera_id);
            LFS_ASSERT_MSG(written != cameras.end(),
                           std::format("COLMAP writer round-trip must preserve camera ids "
                                       "(missing_camera_id={}, observed_camera_count={}, "
                                       "expected_camera_count={}, path='{}')",
                                       camera_id, cameras.size(), expected.cameras.size(),
                                       lfs::core::path_to_utf8(output_sparse_path)));
            LFS_ASSERT_MSG(written->second.model_id == source.model_id &&
                               written->second.width == source.width &&
                               written->second.height == source.height &&
                               written->second.params == source.params,
                           std::format("COLMAP writer round-trip changed camera {}", camera_id));
        }

        for (size_t i = 0; i < expected.images.size(); ++i) {
            const auto& source = expected.images[i];
            const auto& written = images[i];
            LFS_ASSERT_MSG(written.image_id == source.image_id &&
                               written.camera_id == source.camera_id &&
                               written.name == source.name &&
                               written.points2D.size() == source.points2D.size(),
                           std::format("COLMAP writer round-trip changed image record {}", i));
            for (size_t value = 0; value < source.qvec.size(); ++value) {
                LFS_ASSERT_MSG(std::abs(written.qvec[value] - source.qvec[value]) <= 1e-6f,
                               std::format("COLMAP writer round-trip changed image {} quaternion",
                                           source.image_id));
            }
            for (size_t value = 0; value < source.tvec.size(); ++value) {
                LFS_ASSERT_MSG(std::abs(written.tvec[value] - source.tvec[value]) <= 1e-6f,
                               std::format("COLMAP writer round-trip changed image {} translation",
                                           source.image_id));
            }
            for (size_t point_index = 0; point_index < source.points2D.size(); ++point_index) {
                const auto& source_point = source.points2D[point_index];
                const auto& written_point = written.points2D[point_index];
                LFS_ASSERT_MSG(source_point.x == written_point.x &&
                                   source_point.y == written_point.y &&
                                   source_point.point3D_id == written_point.point3D_id,
                               std::format("COLMAP writer round-trip changed image {} point2D {}",
                                           source.image_id, point_index));
            }
        }

        if (!expected.points3D.empty()) {
            const auto points = binary
                                    ? read_point3D_binary_records(output_sparse_path / "points3D.bin")
                                    : read_point3D_text_records(output_sparse_path / "points3D.txt");
            LFS_ASSERT_MSG(points.size() == expected.points3D.size(),
                           std::format("COLMAP writer round-trip must preserve the point3D count "
                                       "(observed_count={}, expected_count={}, path='{}', binary={})",
                                       points.size(), expected.points3D.size(),
                                       lfs::core::path_to_utf8(output_sparse_path), binary));
            for (size_t i = 0; i < expected.points3D.size(); ++i) {
                const auto& source = expected.points3D[i];
                const auto& written = points[i];
                LFS_ASSERT_MSG(written.point3D_id == source.point3D_id &&
                                   std::equal(std::begin(written.xyz), std::end(written.xyz),
                                              std::begin(source.xyz)) &&
                                   std::equal(std::begin(written.color), std::end(written.color),
                                              std::begin(source.color)) &&
                                   written.error == source.error &&
                                   written.track.size() == source.track.size(),
                               std::format("COLMAP writer round-trip changed point {}", source.point3D_id));
                for (size_t track_index = 0; track_index < source.track.size(); ++track_index) {
                    LFS_ASSERT_MSG(written.track[track_index].image_id ==
                                           source.track[track_index].image_id &&
                                       written.track[track_index].point2D_idx ==
                                           source.track[track_index].point2D_idx,
                                   std::format("COLMAP writer round-trip changed point {} track {}",
                                               source.point3D_id, track_index));
                }
            }
        } else if (binary) {
            const auto written_points = read_point3D_binary_records(
                output_sparse_path / "points3D.bin");
            LFS_ASSERT_MSG(written_points.empty(),
                           std::format("COLMAP writer round-trip must preserve an empty point3D set "
                                       "(observed_count={}, expected_count=0, path='{}', binary=true)",
                                       written_points.size(),
                                       lfs::core::path_to_utf8(output_sparse_path / "points3D.bin")));
        } else {
            const auto points_path = output_sparse_path / "points3D.txt";
            std::ifstream points_stream(lfs::core::native_fs::native_path(points_path));
            LFS_ASSERT_MSG(points_stream.is_open(),
                           std::format("COLMAP writer verification must reopen empty points3D.txt "
                                       "(is_open={}, path='{}')",
                                       points_stream.is_open(),
                                       lfs::core::path_to_utf8(points_path)));
            std::string line;
            size_t line_number = 0;
            while (std::getline(points_stream, line)) {
                ++line_number;
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                LFS_ASSERT_MSG(line.empty() || line.starts_with('#'),
                               std::format("COLMAP writer must not emit point records for an empty "
                                           "point3D set (line_number={}, line='{}', path='{}')",
                                           line_number, line,
                                           lfs::core::path_to_utf8(points_path)));
            }
        }
    }
    void finalize_colmap_output(std::ofstream& stream, const fs::path& path) {
        stream.flush();
        LFS_ASSERT_MSG(stream.good(),
                       std::format("Failed to flush COLMAP output '{}'", lfs::core::path_to_utf8(path)));
        stream.close();
        LFS_ASSERT_MSG(!stream.fail(),
                       std::format("Failed to close COLMAP output '{}'", lfs::core::path_to_utf8(path)));
    }

    Result<void> write_colmap_cameras_binary(
        const std::filesystem::path& path,
        const std::span<const ColmapBinaryCameraRecord> cameras) {
        std::ofstream stream(lfs::core::native_fs::native_path(path), std::ios::trunc | std::ios::binary);
        if (!stream.is_open()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to open " + lfs::core::path_to_utf8(path),
                              path);
        }

        write_pod<uint64_t>(stream, static_cast<uint64_t>(cameras.size()));
        for (const auto& camera : cameras) {
            write_pod<uint32_t>(stream, camera.camera_id);
            write_pod<int32_t>(stream, camera.model_id);
            write_pod<uint64_t>(stream, camera.width);
            write_pod<uint64_t>(stream, camera.height);
            for (const double param : camera.params) {
                write_pod<double>(stream, param);
            }
        }
        stream.flush();
        if (!stream.good()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to flush " + lfs::core::path_to_utf8(path),
                              path);
        }
        stream.close();
        if (stream.fail()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to close " + lfs::core::path_to_utf8(path),
                              path);
        }
        return {};
    }

    Result<void> write_colmap_images_binary(
        const std::filesystem::path& path,
        const std::span<const ColmapBinaryImageRecord> images) {
        std::ofstream stream(lfs::core::native_fs::native_path(path), std::ios::trunc | std::ios::binary);
        if (!stream.is_open()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to open " + lfs::core::path_to_utf8(path),
                              path);
        }

        write_pod<uint64_t>(stream, static_cast<uint64_t>(images.size()));
        for (const auto& image : images) {
            write_pod<uint32_t>(stream, image.image_id);
            for (const double value : image.qvec) {
                write_pod<double>(stream, value);
            }
            for (const double value : image.tvec) {
                write_pod<double>(stream, value);
            }
            write_pod<uint32_t>(stream, image.camera_id);
            stream.write(image.name.c_str(), static_cast<std::streamsize>(image.name.size() + 1));
            write_pod<uint64_t>(stream, static_cast<uint64_t>(image.points2D.size()));
            for (const auto& point : image.points2D) {
                write_pod<double>(stream, point.x);
                write_pod<double>(stream, point.y);
                write_pod<uint64_t>(stream, point.point3D_id);
            }
        }
        stream.flush();
        if (!stream.good()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to flush " + lfs::core::path_to_utf8(path),
                              path);
        }
        stream.close();
        if (stream.fail()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to close " + lfs::core::path_to_utf8(path),
                              path);
        }
        return {};
    }

    template <typename PointAt>
    static Result<void> write_colmap_points3D_binary_impl(
        const std::filesystem::path& path,
        const size_t count, const PointAt& point_at) {
        std::ofstream stream(lfs::core::native_fs::native_path(path), std::ios::trunc | std::ios::binary);
        if (!stream.is_open()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to open " + lfs::core::path_to_utf8(path),
                              path);
        }

        write_pod<uint64_t>(stream, static_cast<uint64_t>(count));
        for (size_t i = 0; i < count; ++i) {
            const auto& point = point_at(i);
            write_pod<uint64_t>(stream, point.point3D_id);
            write_pod<double>(stream, point.xyz[0]);
            write_pod<double>(stream, point.xyz[1]);
            write_pod<double>(stream, point.xyz[2]);
            write_pod<uint8_t>(stream, point.rgb[0]);
            write_pod<uint8_t>(stream, point.rgb[1]);
            write_pod<uint8_t>(stream, point.rgb[2]);
            write_pod<double>(stream, point.error);
            write_pod<uint64_t>(stream, static_cast<uint64_t>(point.track.size()));
            for (const auto& track : point.track) {
                write_pod<uint32_t>(stream, track.image_id);
                write_pod<uint32_t>(stream, track.point2D_idx);
            }
        }
        stream.flush();
        if (!stream.good()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to flush " + lfs::core::path_to_utf8(path),
                              path);
        }
        stream.close();
        if (stream.fail()) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              "Failed to close " + lfs::core::path_to_utf8(path),
                              path);
        }
        return {};
    }

    Result<void> write_colmap_points3D_binary(
        const std::filesystem::path& path,
        const std::span<const ColmapBinaryPoint3DRecord> points) {
        return write_colmap_points3D_binary_impl(path, points.size(), [&](size_t i) -> const auto& { return points[i]; });
    }

    Result<void> write_colmap_points3D_binary(
        const std::filesystem::path& path, const size_t count,
        const std::function<ColmapBinaryPoint3DRecord(size_t)>& point_at) {
        return write_colmap_points3D_binary_impl(path, count, point_at);
    }

    void write_cameras_binary_file(const fs::path& path,
                                   const std::unordered_map<uint32_t, CameraDataIntermediate>& cameras) {
        std::vector<ColmapBinaryCameraRecord> records;
        records.reserve(cameras.size());
        for (const uint32_t camera_id : sorted_camera_ids(cameras)) {
            const auto& camera = cameras.at(camera_id);
            ColmapBinaryCameraRecord rec;
            rec.camera_id = camera_id;
            rec.model_id = camera.model_id;
            rec.width = static_cast<uint64_t>(camera.width);
            rec.height = static_cast<uint64_t>(camera.height);
            rec.params.reserve(camera.params.size());
            for (const float param : camera.params) {
                rec.params.push_back(static_cast<double>(param));
            }
            records.push_back(std::move(rec));
        }
        if (const auto res = write_colmap_cameras_binary(path, records); !res) {
            throw std::runtime_error(res.error().format());
        }
    }

    void write_images_binary_file(const fs::path& path, const std::vector<ImageData>& images) {
        std::vector<ColmapBinaryImageRecord> records;
        records.reserve(images.size());
        for (const auto& image : images) {
            ColmapBinaryImageRecord rec;
            rec.image_id = image.image_id;
            rec.camera_id = image.camera_id;
            for (size_t i = 0; i < 4 && i < image.qvec.size(); ++i)
                rec.qvec[i] = static_cast<double>(image.qvec[i]);
            for (size_t i = 0; i < 3 && i < image.tvec.size(); ++i)
                rec.tvec[i] = static_cast<double>(image.tvec[i]);
            rec.name = image.name;
            rec.points2D.reserve(image.points2D.size());
            for (const auto& pt : image.points2D) {
                rec.points2D.push_back({pt.x, pt.y, pt.point3D_id});
            }
            records.push_back(std::move(rec));
        }
        if (const auto res = write_colmap_images_binary(path, records); !res) {
            throw std::runtime_error(res.error().format());
        }
    }

    void write_points3D_binary_file(const fs::path& path, const std::vector<Point3DData>& points) {
        std::vector<ColmapBinaryPoint3DRecord> records;
        records.reserve(points.size());
        for (const auto& point : points) {
            ColmapBinaryPoint3DRecord rec;
            rec.point3D_id = point.point3D_id;
            rec.xyz = {point.xyz[0], point.xyz[1], point.xyz[2]};
            rec.rgb = {point.color[0], point.color[1], point.color[2]};
            rec.error = point.error;
            rec.track.reserve(point.track.size());
            for (const auto& t : point.track) {
                rec.track.push_back({t.image_id, t.point2D_idx});
            }
            records.push_back(std::move(rec));
        }
        if (const auto res = write_colmap_points3D_binary(path, records); !res) {
            throw std::runtime_error(res.error().format());
        }
    }

    void write_cameras_text_file(const fs::path& path,
                                 const auto& cameras) {
        std::ofstream stream(lfs::core::native_fs::native_path(path), std::ios::trunc);
        if (!stream.is_open()) {
            throw std::runtime_error("Failed to open " + lfs::core::path_to_utf8(path));
        }

        stream << std::setprecision(17);
        stream << "# Camera list with one line of data per camera:\n";
        stream << "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n";
        stream << "# Number of cameras: " << cameras.size() << '\n';
        for (const auto& [camera_id, camera] : cameras) {
            stream << camera_id << ' '
                   << camera_model_name(camera.model_id) << ' '
                   << camera.width << ' '
                   << camera.height;
            for (const auto param : camera.params) {
                stream << ' ' << param;
            }
            stream << '\n';
        }
        finalize_colmap_output(stream, path);
    }

    void write_images_text_file(const fs::path& path, const auto& images) {
        std::ofstream stream(lfs::core::native_fs::native_path(path), std::ios::trunc);
        if (!stream.is_open()) {
            throw std::runtime_error("Failed to open " + lfs::core::path_to_utf8(path));
        }

        stream << std::setprecision(17);
        stream << "# Image list with two lines of data per image:\n";
        stream << "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n";
        stream << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n";
        stream << "# Number of images: " << images.size()
               << ", mean observations per image: " << mean_observations_per_image(images) << '\n';

        for (const auto& image : images) {
            stream << image.image_id;
            for (const auto value : image.qvec) {
                stream << ' ' << value;
            }
            for (const auto value : image.tvec) {
                stream << ' ' << value;
            }
            stream << ' ' << image.camera_id << ' ' << image.name << '\n';

            for (size_t i = 0; i < image.points2D.size(); ++i) {
                if (i > 0) {
                    stream << ' ';
                }
                const auto& point = image.points2D[i];
                stream << point.x << ' ' << point.y << ' ' << point3D_id_to_text(point.point3D_id);
            }
            stream << '\n';
        }
        finalize_colmap_output(stream, path);
    }

    void write_points3D_text_file(const fs::path& path, const auto& points) {
        std::ofstream stream(lfs::core::native_fs::native_path(path), std::ios::trunc);
        if (!stream.is_open()) {
            throw std::runtime_error("Failed to open " + lfs::core::path_to_utf8(path));
        }

        stream << std::setprecision(17);
        stream << "# 3D point list with one line of data per point:\n";
        stream << "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n";
        stream << "# Number of points: " << points.size()
               << ", mean track length: " << mean_track_length(points) << '\n';

        for (const auto& point : points) {
            const auto& color = [&]() -> const auto& {
                if constexpr (requires { point.rgb; })
                    return point.rgb;
                else
                    return point.color;
            }();
            stream << point.point3D_id << ' '
                   << point.xyz[0] << ' '
                   << point.xyz[1] << ' '
                   << point.xyz[2] << ' '
                   << static_cast<int>(color[0]) << ' '
                   << static_cast<int>(color[1]) << ' '
                   << static_cast<int>(color[2]) << ' '
                   << point.error;
            for (const auto& track : point.track) {
                stream << ' ' << track.image_id << ' ' << track.point2D_idx;
            }
            stream << '\n';
        }
        finalize_colmap_output(stream, path);
    }

    static void write_colmap_sparse_text_impl(
        const std::filesystem::path& directory,
        const std::span<const ColmapBinaryCameraRecord> cameras,
        const std::span<const ColmapBinaryImageRecord> images,
        const auto& points) {
        std::vector<const ColmapBinaryCameraRecord*> ordered_cameras;
        ordered_cameras.reserve(cameras.size());
        for (const auto& camera : cameras)
            ordered_cameras.push_back(&camera);
        std::ranges::sort(ordered_cameras, {}, [](const auto* camera) { return camera->camera_id; });
        const auto entries = ordered_cameras | std::views::transform([](const auto* camera) {
                                 return std::pair<uint32_t, const ColmapBinaryCameraRecord&>{camera->camera_id, *camera};
                             });
        write_cameras_text_file(directory / "cameras.txt", entries);
        write_images_text_file(directory / "images.txt", images);
        write_points3D_text_file(directory / "points3D.txt", points);
    }

    void write_colmap_sparse_text(
        const std::filesystem::path& directory,
        const std::span<const ColmapBinaryCameraRecord> cameras,
        const std::span<const ColmapBinaryImageRecord> images,
        const std::span<const ColmapBinaryPoint3DRecord> points) {
        write_colmap_sparse_text_impl(directory, cameras, images, points);
    }

    void write_colmap_sparse_text(
        const std::filesystem::path& directory,
        const std::span<const ColmapBinaryCameraRecord> cameras,
        const std::span<const ColmapBinaryImageRecord> images,
        const size_t point_count,
        const std::function<ColmapBinaryPoint3DRecord(size_t)>& point_at) {
        const auto points = std::views::iota(size_t{0}, point_count) | std::views::transform(point_at);
        write_colmap_sparse_text_impl(directory, cameras, images, points);
    }

    void remove_obsolete_sparse_files(const fs::path& output_sparse_path, const bool wrote_binary) {
        auto remove_if_present = [&](const char* file_name) {
            std::error_code ec;
            lfs::core::native_fs::remove(output_sparse_path / file_name, ec);
            if (ec) {
                throw std::runtime_error(std::format(
                    "Failed to remove stale COLMAP sparse file '{}': {}",
                    file_name,
                    ec.message()));
            }
        };

        if (wrote_binary) {
            remove_if_present("cameras.txt");
            remove_if_present("images.txt");
            remove_if_present("points3D.txt");
        } else {
            remove_if_present("cameras.bin");
            remove_if_present("images.bin");
            remove_if_present("points3D.bin");
        }
    }

    // -----------------------------------------------------------------------------
    //  Public API
    // -----------------------------------------------------------------------------

    static fs::path absolute_sparse_directory(const fs::path& path) {
        std::error_code ec;
        auto canonical = lfs::core::native_fs::weakly_canonical(path, ec);
        if (!ec && !canonical.empty()) {
            return canonical;
        }

        ec.clear();
        auto absolute = fs::absolute(path, ec);
        if (!ec && !absolute.empty()) {
            return absolute.lexically_normal();
        }

        return path;
    }

    Result<std::filesystem::path> find_colmap_sparse_model_path(
        const std::filesystem::path& source_base, bool* const binary) {
        if (source_base.empty()) {
            return make_error(ErrorCode::PATH_NOT_FOUND,
                              "COLMAP source path is empty",
                              source_base);
        }

        try {
            const auto search_paths = get_colmap_search_paths(source_base);
            const fs::path cameras_bin = find_file_in_paths(search_paths, "cameras.bin");
            const fs::path images_bin = find_file_in_paths(search_paths, "images.bin");
            if (!cameras_bin.empty() && !images_bin.empty()) {
                if (binary)
                    *binary = true;
                return absolute_sparse_directory(cameras_bin.parent_path());
            }

            const fs::path cameras_txt = find_file_in_paths(search_paths, "cameras.txt");
            const fs::path images_txt = find_file_in_paths(search_paths, "images.txt");
            if (!cameras_txt.empty() && !images_txt.empty()) {
                if (binary)
                    *binary = false;
                return absolute_sparse_directory(cameras_txt.parent_path());
            }

            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              "Missing required COLMAP metadata pair (cameras.bin/images.bin or cameras.txt/images.txt)",
                              source_base);
        } catch (const std::exception& e) {
            return make_error(ErrorCode::READ_FAILURE,
                              std::format("Failed to locate COLMAP sparse model: {}", e.what()),
                              source_base);
        }
    }

    static fs::path get_sparse_file_path(const fs::path& base, const std::string& filename) {
        auto search_paths = get_colmap_search_paths(base);
        auto found = find_file_in_paths(search_paths, filename);

        if (!found.empty()) {
            LOG_TRACE("Found sparse file at: {}", lfs::core::path_to_utf8(found));
            return found;
        }

        std::string error_msg = std::format("Cannot find '{}' in any location", filename);
        throw_colmap_error(lfs::ErrorCode::NotFound, std::move(error_msg));
    }

    Result<LoadOutcome<PointCloud>> read_colmap_point_cloud(
        const std::filesystem::path& filepath,
        const LoadOptions& options,
        ColmapPointCloudRecords* point_records) {
        LOG_TIMER_TRACE("Read COLMAP point cloud");
        try {
            const fs::path points3d_file = get_sparse_file_path(filepath, "points3D.bin");
            SkipTally tally;
            std::vector<Diagnostic> warnings;
            if (!point_records) {
                auto cloud = read_point3D_binary_direct(points3d_file, options, &tally);
                if (auto diagnostic = tally.to_diagnostic(lfs::ErrorCode::DataLoss, "point(s)")) {
                    warnings.push_back(std::move(*diagnostic));
                }
                return LoadOutcome<PointCloud>{std::move(cloud), std::move(warnings)};
            }
            std::vector<Point3DData> records;
            if (point_records->loaded) {
                records = std::move(point_records->records);
                warnings = std::move(point_records->warnings);
                point_records->records.clear();
                point_records->warnings.clear();
                point_records->loaded = false;
            } else {
                records = read_point3D_binary_records(points3d_file, options, &tally);
                if (auto diagnostic = tally.to_diagnostic(lfs::ErrorCode::DataLoss, "point(s)")) {
                    warnings.push_back(std::move(*diagnostic));
                }
            }
            clamp_unresolved_depths(records, point_records->views);
            auto cloud = point3D_records_to_point_cloud(records);
            return LoadOutcome<PointCloud>{std::move(cloud), std::move(warnings)};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), filepath);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "read COLMAP point cloud", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(filepath)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP point cloud: {}", e.what()), filepath);
        }
    }

    Result<LoadOutcome<ColmapPointCloudLoadStats>> read_colmap_point_cloud_with_stats(
        const std::filesystem::path& filepath,
        const LoadOptions& options,
        ColmapPointCloudRecords* point_records) {
        LOG_TIMER_TRACE("Read COLMAP point cloud");
        try {
            const fs::path points3d_file = get_sparse_file_path(filepath, "points3D.bin");
            SkipTally tally;
            std::vector<Point3DData> records;
            std::vector<Diagnostic> warnings;
            if (point_records && point_records->loaded) {
                records = std::move(point_records->records);
                warnings = std::move(point_records->warnings);
                point_records->records.clear();
                point_records->warnings.clear();
                point_records->loaded = false;
            } else {
                records = read_point3D_binary_records(points3d_file, options, &tally);
                if (auto diagnostic = tally.to_diagnostic(lfs::ErrorCode::DataLoss, "point(s)")) {
                    warnings.push_back(std::move(*diagnostic));
                }
            }
            if (point_records)
                clamp_unresolved_depths(records, point_records->views);
            auto stats = point3D_records_to_point_cloud_with_stats(std::move(records), options);
            return LoadOutcome<ColmapPointCloudLoadStats>{std::move(stats), std::move(warnings)};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), filepath);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "read COLMAP point cloud with stats", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(filepath)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP point cloud with stats: {}", e.what()), filepath);
        }
    }

    namespace {
        struct ColmapLayoutMetadata {
            std::vector<ImageData> images;
            std::unordered_map<uint32_t, CameraDataIntermediate> cameras;
        };

        Result<ColmapLayoutMetadata> read_colmap_layout_metadata(const fs::path& base,
                                                                 const std::string& images_folder,
                                                                 const LoadOptions& options) {
            const auto search_paths = get_colmap_search_paths(base);
            const fs::path cameras_bin = find_file_in_paths(search_paths, "cameras.bin");
            const fs::path images_bin = find_file_in_paths(search_paths, "images.bin");
            const fs::path cameras_txt = find_file_in_paths(search_paths, "cameras.txt");
            const fs::path images_txt = find_file_in_paths(search_paths, "images.txt");

            const bool has_binary_pair = !cameras_bin.empty() && !images_bin.empty();
            const bool has_text_pair = !cameras_txt.empty() && !images_txt.empty();

            if (!has_binary_pair && !has_text_pair) {
                return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                                  "Missing required COLMAP metadata pair (cameras.bin/images.bin or cameras.txt/images.txt)",
                                  base);
            }

            ColmapLayoutMetadata metadata;
            const float scale_factor = extract_scale_from_folder(images_folder);
            if (has_binary_pair) {
                metadata.cameras = read_cameras_binary(cameras_bin, scale_factor, options);
                metadata.images = read_images_binary(images_bin, options);
            } else {
                metadata.cameras = read_cameras_text(cameras_txt, scale_factor, options);
                metadata.images = read_images_text_camera_metadata_only(images_txt, options);
            }
            return metadata;
        }
    } // namespace

    Result<std::string> resolve_colmap_images_folder(const std::filesystem::path& base,
                                                     const std::string& images_folder) {
        const auto requested = lfs::core::utf8_to_path(images_folder);
        if (lfs::core::native_fs::exists(base / requested)) {
            return images_folder;
        }

        // A relative images folder that is not inside the dataset may sit next to it,
        // resolved from the working directory like the dataset path itself.
        if (requested.is_relative()) {
            std::error_code ec;
            if (lfs::core::native_fs::is_directory(requested, ec)) {
                auto outside = lfs::core::path_to_utf8(std::filesystem::absolute(requested, ec).lexically_normal());
                LOG_INFO("Images folder '{}' is outside the dataset; using {}", images_folder, outside);
                return outside;
            }
        }

        // If the specified folder doesn't exist, check for flat structure
        LOG_TIMER_DEBUG("COLMAP resolve image directory");
        const auto search_paths = get_colmap_search_paths(base);
        const auto metadata_in_root = [&](const char* const name) {
            const auto file = find_file_in_paths(search_paths, name);
            return !file.empty() && paths_equivalent_or_lexically_equal(file.parent_path(), base);
        };
        if (!metadata_in_root("cameras.txt") && !metadata_in_root("cameras.bin")) {
            return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                              std::format("Images directory '{}' not found in the dataset or the working directory",
                                          images_folder),
                              base);
        }
        for (const auto& entry : lfs::core::native_fs::directory_iterator(base)) {
            if (lfs::core::native_fs::entry_is_regular_file(base, entry) && is_image_file(entry.path())) {
                LOG_INFO("Detected flat structure - using root directory for images");
                return std::string(".");
            }
        }
        return make_error(ErrorCode::MISSING_REQUIRED_FILES,
                          std::format("Images directory '{}' not found and no images in root", images_folder),
                          base);
    }

    std::vector<lfs::core::param::CameraMaskSpec> discover_colmap_camera_masks(
        const std::filesystem::path& base,
        const std::string& images_folder,
        const LoadOptions& options) {
        if (!safe_is_directory(base / CAMERA_MASKS_FOLDER)) {
            return {};
        }
        try {
            const auto folder = resolve_colmap_images_folder(base, images_folder);
            if (!folder) {
                return {};
            }
            const auto metadata = read_colmap_layout_metadata(base, *folder, options);
            if (!metadata) {
                return {};
            }
            const fs::path images_path = base / lfs::core::utf8_to_path(*folder);
            const RecursiveFileCache image_files(images_path, options.cancel_requested);
            const auto norm_base = normalize_absolute_dir_path(base);
            const auto norm_images = normalize_absolute_dir_path(images_path);
            const auto invalid_camera_ids = invalid_focal_camera_ids(metadata->cameras);
            std::vector<CameraMaskLayoutEntry> entries;
            entries.reserve(metadata->images.size());
            for (const auto& image : metadata->images) {
                if (invalid_camera_ids.contains(image.camera_id)) {
                    continue;
                }
                const auto file = image_files.lookup(lfs::core::utf8_to_path(image.name).lexically_normal());
                entries.push_back(camera_mask_layout_entry(image, file, norm_base, norm_images));
            }
            return discover_dataset_camera_masks(base, entries);
        } catch (const std::exception& e) {
            LOG_WARN("Could not look for camera masks in '{}': {}", lfs::core::path_to_utf8(base), e.what());
            return {};
        }
    }

    Result<void> validate_colmap_dataset_layout(const std::filesystem::path& base,
                                                const std::string& images_folder,
                                                const LoadOptions& options) {
        try {
            const auto metadata = read_colmap_layout_metadata(base, images_folder, options);
            if (!metadata) {
                return std::unexpected(metadata.error());
            }

            auto validation = validate_colmap_dataset_layout_impl(
                base, images_folder, metadata->images, metadata->cameras, options);
            if (!validation) {
                return std::unexpected(validation.error());
            }
            return {};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), base);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "validate COLMAP dataset layout", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(base)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to validate COLMAP dataset: {}", e.what()),
                              base);
        }
    }

    static Result<void> expand_colmap_timed_observations(
        std::vector<ImageData>& images, const LoadOptions& options, const fs::path& base) {
        if (options.colmap_timed_observations.empty())
            return {};
        std::unordered_map<std::string, const ImageData*> poses;
        std::unordered_set<std::string> requested;
        for (const auto& observation : options.colmap_timed_observations)
            requested.insert(observation.camera_name);
        for (const auto& image : images) {
            const auto path = lfs::core::utf8_to_path(image.name);
            const auto stem = lfs::core::path_to_utf8(path.stem());
            const auto parent = lfs::core::path_to_utf8(path.parent_path().filename());
            if (stem != parent && requested.contains(stem) && requested.contains(parent))
                return make_error(ErrorCode::INVALID_DATASET,
                                  std::format("COLMAP calibration image '{}' matches two timed cameras", image.name), base);
            const auto& key = requested.contains(stem) ? stem : parent;
            if (requested.contains(key) && !poses.emplace(key, &image).second)
                return make_error(ErrorCode::INVALID_DATASET,
                                  std::format("Multiple COLMAP calibration images for camera '{}'", key), base);
        }
        if (poses.size() != requested.size() || images.size() != poses.size())
            return make_error(ErrorCode::INVALID_DATASET,
                              std::format("Expected one COLMAP pose per timed camera ({} cameras, {} poses, {} matched)",
                                          requested.size(), images.size(), poses.size()),
                              base);

        std::vector<ImageData> expanded;
        expanded.reserve(options.colmap_timed_observations.size());
        for (const auto& observation : options.colmap_timed_observations) {
            throw_if_load_cancel_requested(options);
            const auto& pose = *poses.at(observation.camera_name);
            if (pose.image_id > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
                return make_error(ErrorCode::INVALID_DATASET,
                                  std::format("COLMAP calibration image ID exceeds the camera range for '{}'", observation.camera_name),
                                  base);
            expanded.push_back({.image_id = static_cast<std::uint32_t>(expanded.size() + 1),
                                .camera_id = pose.camera_id,
                                .name = observation.relative_image,
                                .qvec = pose.qvec,
                                .tvec = pose.tvec,
                                .capture_seconds = observation.seconds,
                                .capture_camera_name = observation.camera_name,
                                .capture_camera_id = static_cast<int>(pose.image_id)});
        }
        images = std::move(expanded);
        return {};
    }

    Result<LoadOutcome<std::tuple<std::vector<std::shared_ptr<Camera>>, Tensor>>>
    read_colmap_cameras_and_images(const std::filesystem::path& base,
                                   const std::string& images_folder,
                                   const LoadOptions& options,
                                   ColmapPointCloudRecords* point_records) {

        LOG_TIMER_TRACE("Read COLMAP cameras and images");

        try {
            const float scale_factor = extract_scale_from_folder(images_folder);
            const fs::path cams_file = get_sparse_file_path(base, "cameras.bin");
            const fs::path images_file = get_sparse_file_path(base, "images.bin");

            SkipTally camera_tally;
            SkipTally pose_tally;
            SkipTally point2d_tally;
            SkipTally point_tally;
            auto cam_map = read_cameras_binary(cams_file, scale_factor, options, &camera_tally);
            auto images = read_images_binary(images_file, options, &pose_tally, &point2d_tally);
            if (point_records)
                record_views(images, cam_map, *point_records);
            if (auto expanded = expand_colmap_timed_observations(images, options, base); !expanded)
                return std::unexpected(expanded.error());

            auto validation = validate_colmap_dataset_layout_impl(base, images_folder, images, cam_map, options);
            if (!validation) {
                return std::unexpected(validation.error());
            }

            auto points_xyz = load_colmap_point_positions_if_needed(
                base, images, options, point_records, point_records ? &point_tally : nullptr);
            if (point_records && point_records->loaded) {
                if (auto diagnostic = point_tally.to_diagnostic(lfs::ErrorCode::DataLoss, "point(s)")) {
                    point_records->warnings.push_back(std::move(*diagnostic));
                }
            }
            const auto rolling_shutter = load_rolling_shutter_sidecar(cams_file.parent_path());
            auto assembled = assemble_colmap_cameras(
                base, cam_map, images, images_folder, options, std::move(*validation), points_xyz,
                rolling_shutter ? &*rolling_shutter : nullptr);
            if (!assembled) {
                return std::unexpected(assembled.error());
            }
            if (rolling_shutter) {
                const auto& loaded_cams = std::get<0>(assembled->value);
                const size_t attached = static_cast<size_t>(std::ranges::count_if(
                    loaded_cams, [](const auto& cam) { return cam && cam->has_rolling_shutter(); }));
                if (attached > 0) {
                    LOG_INFO("Loaded rolling-shutter sidecar '{}' ({}/{} view(s) attached)",
                             lfs::core::path_to_utf8(cams_file.parent_path() / "rolling-shutter.json"),
                             attached, loaded_cams.size());
                }
            }
            auto outcome = std::move(*assembled);
            if (auto diagnostic = camera_tally.to_diagnostic(lfs::ErrorCode::DataLoss, "camera(s)")) {
                outcome.warnings.push_back(std::move(*diagnostic));
            }
            append_invalid_pose_warning(pose_tally, outcome.warnings);
            if (auto diagnostic = point2d_tally.to_diagnostic(
                    lfs::ErrorCode::DataLoss, "point2D observation(s)")) {
                outcome.warnings.push_back(std::move(*diagnostic));
            }
            return outcome;
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), base);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "read COLMAP cameras and images", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(base)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP cameras and images: {}", e.what()), base);
        }
    }

    Result<LoadOutcome<PointCloud>> read_colmap_point_cloud_text(
        const std::filesystem::path& filepath,
        const LoadOptions& options,
        ColmapPointCloudRecords* point_records) {
        LOG_TIMER_TRACE("Read COLMAP point cloud (text)");
        try {
            const fs::path points3d_file = get_sparse_file_path(filepath, "points3D.txt");
            SkipTally tally;
            PointCloud cloud;
            if (point_records && !point_records->views.empty()) {
                auto records = read_point3D_text_records(points3d_file, options, TrackParseMode::Full, &tally);
                clamp_unresolved_depths(records, point_records->views);
                cloud = point3D_records_to_point_cloud(records);
            } else {
                cloud = read_point3D_text(points3d_file, options, &tally);
            }
            std::vector<Diagnostic> warnings;
            if (auto diagnostic = tally.to_diagnostic(lfs::ErrorCode::DataLoss, "point(s)")) {
                warnings.push_back(std::move(*diagnostic));
            }
            return LoadOutcome<PointCloud>{std::move(cloud), std::move(warnings)};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), filepath);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "read COLMAP text point cloud", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(filepath)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP text point cloud: {}", e.what()), filepath);
        }
    }

    Result<LoadOutcome<ColmapPointCloudLoadStats>> read_colmap_point_cloud_text_with_stats(
        const std::filesystem::path& filepath,
        const LoadOptions& options,
        ColmapPointCloudRecords* point_records) {
        LOG_TIMER_TRACE("Read COLMAP point cloud (text)");
        try {
            const fs::path points3d_file = get_sparse_file_path(filepath, "points3D.txt");
            SkipTally tally;
            const bool clamping = point_records && !point_records->views.empty();
            auto records = read_point3D_text_records(
                points3d_file, options, clamping ? TrackParseMode::Full : TrackParseMode::CountOnly, &tally);
            if (clamping)
                clamp_unresolved_depths(records, point_records->views);
            auto stats = point3D_records_to_point_cloud_with_stats(std::move(records), options);
            std::vector<Diagnostic> warnings;
            if (auto diagnostic = tally.to_diagnostic(lfs::ErrorCode::DataLoss, "point(s)")) {
                warnings.push_back(std::move(*diagnostic));
            }
            return LoadOutcome<ColmapPointCloudLoadStats>{std::move(stats), std::move(warnings)};
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), filepath);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "read COLMAP text point cloud with stats", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(filepath)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP text point cloud with stats: {}", e.what()), filepath);
        }
    }

    Result<LoadOutcome<std::tuple<std::vector<std::shared_ptr<Camera>>, Tensor>>>
    read_colmap_cameras_and_images_text(const std::filesystem::path& base,
                                        const std::string& images_folder,
                                        const LoadOptions& options,
                                        ColmapPointCloudRecords* point_records) {

        LOG_TIMER_TRACE("Read COLMAP cameras and images (text)");

        try {
            const float scale_factor = extract_scale_from_folder(images_folder);
            const fs::path cams_file = get_sparse_file_path(base, "cameras.txt");
            const fs::path images_file = get_sparse_file_path(base, "images.txt");

            SkipTally camera_tally;
            SkipTally pose_tally;
            auto cam_map = read_cameras_text(cams_file, scale_factor, options, &camera_tally);
            auto images = read_images_text_camera_metadata_only(images_file, options, &pose_tally);
            if (point_records)
                record_views(images, cam_map, *point_records);
            if (auto expanded = expand_colmap_timed_observations(images, options, base); !expanded)
                return std::unexpected(expanded.error());

            auto validation = validate_colmap_dataset_layout_impl(base, images_folder, images, cam_map, options);
            if (!validation) {
                return std::unexpected(validation.error());
            }
            auto points_xyz = load_colmap_point_positions_if_needed(base, images, options);
            const auto rolling_shutter = load_rolling_shutter_sidecar(cams_file.parent_path());
            auto assembled = assemble_colmap_cameras(
                base, cam_map, images, images_folder, options, std::move(*validation), points_xyz,
                rolling_shutter ? &*rolling_shutter : nullptr);
            if (!assembled) {
                return std::unexpected(assembled.error());
            }
            if (rolling_shutter) {
                const auto& loaded_cams = std::get<0>(assembled->value);
                const size_t attached = static_cast<size_t>(std::ranges::count_if(
                    loaded_cams, [](const auto& cam) { return cam && cam->has_rolling_shutter(); }));
                if (attached > 0) {
                    LOG_INFO("Loaded rolling-shutter sidecar '{}' ({}/{} view(s) attached)",
                             lfs::core::path_to_utf8(cams_file.parent_path() / "rolling-shutter.json"),
                             attached, loaded_cams.size());
                }
            }
            auto outcome = std::move(*assembled);
            if (auto diagnostic = camera_tally.to_diagnostic(lfs::ErrorCode::DataLoss, "camera(s)")) {
                outcome.warnings.push_back(std::move(*diagnostic));
            }
            append_invalid_pose_warning(pose_tally, outcome.warnings);
            return outcome;
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), base);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "read COLMAP cameras and images from text", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(base)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP cameras and images from text: {}", e.what()), base);
        }
    }

    Result<std::tuple<std::vector<std::shared_ptr<Camera>>, Tensor>>
    read_colmap_cameras_only(const std::filesystem::path& sparse_path, float scale_factor, int first_uid) {
        LOG_TIMER_TRACE("Read COLMAP cameras only");
        try {

            std::unordered_map<uint32_t, CameraDataIntermediate> cam_map;
            std::vector<ImageData> images;
            std::vector<std::string> invalid_focal_names;
            SkipTally camera_tally;
            SkipTally pose_tally;
            SkipTally point2d_tally;
            SkipTally image_tally;

            const bool has_binary = lfs::core::native_fs::exists(sparse_path / "cameras.bin") && lfs::core::native_fs::exists(sparse_path / "images.bin");
            const bool has_text = lfs::core::native_fs::exists(sparse_path / "cameras.txt") && lfs::core::native_fs::exists(sparse_path / "images.txt");

            if (!has_binary && !has_text) {
                return make_error(ErrorCode::PATH_NOT_FOUND,
                                  "Missing cameras.bin/images.bin or cameras.txt/images.txt",
                                  sparse_path);
            }

            if (has_binary) {
                cam_map = read_cameras_binary(sparse_path / "cameras.bin", scale_factor, {}, &camera_tally);
                images = read_images_binary(sparse_path / "images.bin", {}, &pose_tally, &point2d_tally);
            } else {
                cam_map = read_cameras_text(sparse_path / "cameras.txt", scale_factor, {}, &camera_tally);
                images = read_images_text_camera_metadata_only(sparse_path / "images.txt", {}, &pose_tally);
            }

            LOG_INFO("Read {} cameras and {} images from COLMAP", cam_map.size(), images.size());
            const auto rolling_shutter = load_rolling_shutter_sidecar(sparse_path);
            size_t rs_attached = 0;

            if (first_uid < 0 || images.size() > static_cast<size_t>(std::numeric_limits<int>::max() - first_uid))
                throw std::overflow_error("COLMAP camera uids would exceed the int range");

            std::vector<std::shared_ptr<Camera>> cameras;
            cameras.reserve(images.size());
            UndistortionCache undistortions;

            std::vector<float> camera_positions;
            camera_positions.reserve(images.size() * 3);

            for (size_t i = 0; i < images.size(); ++i) {
                const ImageData& img = images[i];

                auto it = cam_map.find(img.camera_id);
                if (it == cam_map.end()) {
                    image_tally.record(img.name);
                    continue;
                }

                const auto& cam_data = it->second;

                Tensor R = qvec2rotmat(img.qvec);
                Tensor T = Tensor::from_vector(img.tvec, {3}, Device::CPU);

                auto R_cpu = R.cpu();
                auto T_cpu = T.cpu();

                float RT[9];
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        RT[r * 3 + c] = R_cpu.ptr<float>()[c * 3 + r];
                    }
                }

                float cam_pos[3] = {0, 0, 0};
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        cam_pos[r] -= RT[r * 3 + c] * T_cpu.ptr<float>()[c];
                    }
                }

                auto model_it = camera_model_ids.find(cam_data.model_id);
                if (model_it == camera_model_ids.end()) {
                    return make_error(ErrorCode::UNSUPPORTED_FORMAT,
                                      std::format("Invalid camera model ID {} for image '{}'", cam_data.model_id, img.name),
                                      sparse_path);
                }

                CAMERA_MODEL model = model_it->second.first;
                const auto& params = cam_data.params;

                float focal_x = 0, focal_y = 0, center_x = 0, center_y = 0;
                Tensor radial_dist, tangential_dist;
                lfs::core::CameraModelType camera_model_type = lfs::core::CameraModelType::PINHOLE;

                switch (model) {
                case CAMERA_MODEL::SIMPLE_PINHOLE:
                    focal_x = focal_y = params[0];
                    center_x = params[1];
                    center_y = params[2];
                    radial_dist = Tensor::empty({0}, Device::CPU);
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    break;

                case CAMERA_MODEL::PINHOLE:
                    focal_x = params[0];
                    focal_y = params[1];
                    center_x = params[2];
                    center_y = params[3];
                    radial_dist = Tensor::empty({0}, Device::CPU);
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    break;

                case CAMERA_MODEL::SIMPLE_RADIAL:
                    focal_x = focal_y = params[0];
                    center_x = params[1];
                    center_y = params[2];
                    if (params[3] != 0.0f) {
                        radial_dist = Tensor::from_vector({params[3]}, {1}, Device::CPU);
                    } else {
                        radial_dist = Tensor::empty({0}, Device::CPU);
                    }
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    break;

                case CAMERA_MODEL::RADIAL:
                    focal_x = focal_y = params[0];
                    center_x = params[1];
                    center_y = params[2];
                    radial_dist = make_distortion_tensor({params[3], params[4]});
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    break;

                case CAMERA_MODEL::OPENCV:
                    focal_x = params[0];
                    focal_y = params[1];
                    center_x = params[2];
                    center_y = params[3];
                    radial_dist = make_distortion_tensor({params[4], params[5]});
                    tangential_dist = make_distortion_tensor({params[6], params[7]});
                    break;

                case CAMERA_MODEL::FULL_OPENCV:
                    focal_x = params[0];
                    focal_y = params[1];
                    center_x = params[2];
                    center_y = params[3];
                    radial_dist = make_distortion_tensor({params[4], params[5], params[8], params[9], params[10], params[11]});
                    tangential_dist = make_distortion_tensor({params[6], params[7]});
                    break;

                case CAMERA_MODEL::OPENCV_FISHEYE:
                    focal_x = params[0];
                    focal_y = params[1];
                    center_x = params[2];
                    center_y = params[3];
                    radial_dist = Tensor::from_vector({params[4], params[5], params[6], params[7]}, {4}, Device::CPU);
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    camera_model_type = lfs::core::CameraModelType::FISHEYE;
                    break;

                case CAMERA_MODEL::RADIAL_FISHEYE:
                    focal_x = focal_y = params[0];
                    center_x = params[1];
                    center_y = params[2];
                    radial_dist = Tensor::from_vector({params[3], params[4]}, {2}, Device::CPU);
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    camera_model_type = lfs::core::CameraModelType::FISHEYE;
                    break;

                case CAMERA_MODEL::SIMPLE_RADIAL_FISHEYE:
                    focal_x = focal_y = params[0];
                    center_x = params[1];
                    center_y = params[2];
                    radial_dist = Tensor::from_vector({params[3]}, {1}, Device::CPU);
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    camera_model_type = lfs::core::CameraModelType::FISHEYE;
                    break;

                case CAMERA_MODEL::THIN_PRISM_FISHEYE:
                    focal_x = params[0];
                    focal_y = params[1];
                    center_x = params[2];
                    center_y = params[3];
                    radial_dist = Tensor::from_vector({params[4], params[5], params[8], params[9]}, {4}, Device::CPU);
                    tangential_dist = Tensor::from_vector({params[6], params[7], params[10], params[11]}, {4}, Device::CPU);
                    camera_model_type = lfs::core::CameraModelType::THIN_PRISM_FISHEYE;
                    break;

                case CAMERA_MODEL::FOV:
                    image_tally.record(img.name);
                    continue;

                case CAMERA_MODEL::EQUIRECTANGULAR:
                    // Equirectangular 360 panorama. params = [width, height]; no real
                    // intrinsics. The EQUIRECTANGULAR rasterizer derives projection
                    // from the image dimensions, so we only set placeholder focal/center.
                    focal_x = focal_y = EQUIRECTANGULAR_DUMMY_FOCAL;
                    center_x = 0.5f * static_cast<float>(cam_data.width);
                    center_y = 0.5f * static_cast<float>(cam_data.height);
                    radial_dist = Tensor::empty({0}, Device::CPU);
                    tangential_dist = Tensor::empty({0}, Device::CPU);
                    camera_model_type = lfs::core::CameraModelType::EQUIRECTANGULAR;
                    break;

                default:
                    image_tally.record(img.name);
                    continue;
                }

                if (model != CAMERA_MODEL::EQUIRECTANGULAR) {
                    const float x_scale = static_cast<float>(cam_data.width) / static_cast<float>(cam_data.original_width);
                    const float y_scale = static_cast<float>(cam_data.height) / static_cast<float>(cam_data.original_height);
                    focal_x *= x_scale;
                    focal_y *= y_scale;
                    center_x *= x_scale;
                    center_y *= y_scale;
                }
                if (model != CAMERA_MODEL::EQUIRECTANGULAR &&
                    (!std::isfinite(focal_x) || !std::isfinite(focal_y) ||
                     focal_x <= 0.0f || focal_y <= 0.0f)) {
                    invalid_focal_names.push_back(img.name);
                    continue;
                }

                camera_positions.push_back(cam_pos[0]);
                camera_positions.push_back(cam_pos[1]);
                camera_positions.push_back(cam_pos[2]);

                auto camera = std::make_shared<Camera>(
                    R,
                    T,
                    focal_x, focal_y,
                    center_x, center_y,
                    radial_dist,
                    tangential_dist,
                    camera_model_type,
                    img.name,
                    fs::path{}, // Empty image path
                    fs::path{}, // Empty mask path
                    cam_data.width,
                    cam_data.height,
                    first_uid + static_cast<int>(cameras.size()),
                    static_cast<int>(img.camera_id));
                if (rolling_shutter && apply_rolling_shutter_sidecar_to_camera(*camera, img, *rolling_shutter))
                    ++rs_attached;
                undistortions.adopt(*camera);

                cameras.push_back(std::move(camera));
            }

            if (!invalid_focal_names.empty())
                notify_invalid_dataset_cameras(invalid_focal_names);
            if (cameras.empty()) {
                if (!invalid_focal_names.empty()) {
                    return make_error(ErrorCode::CORRUPTED_DATA,
                                      format_no_valid_dataset_cameras_error(), sparse_path);
                }
                return make_error(ErrorCode::CORRUPTED_DATA,
                                  "No usable images remain after skipping cameras with a missing or unsupported model",
                                  sparse_path);
            }

            Tensor scene_center_tensor = Tensor::from_vector(camera_positions, {cameras.size(), 3}, Device::CPU);
            Tensor scene_center = scene_center_tensor.mean({0}, false);

            const size_t skipped = camera_tally.count() + pose_tally.count() +
                                   point2d_tally.count() + image_tally.count();
            if (skipped != 0) {
                LOG_WARN("COLMAP: skipped {} camera/image/point2D record(s) during read_colmap_cameras_only",
                         skipped);
            }
            if (rs_attached > 0) {
                LOG_INFO("Loaded rolling-shutter sidecar '{}' ({}/{} view(s) attached)",
                         lfs::core::path_to_utf8(sparse_path / "rolling-shutter.json"),
                         rs_attached, cameras.size());
            }
            LOG_INFO("Loaded {} cameras (no images required)", cameras.size());

            return std::make_tuple(std::move(cameras), scene_center);
        } catch (const LoadCancelledError& e) {
            return make_error(ErrorCode::CANCELLED, e.what(), sparse_path);
        } catch (const lfs::Exception& e) {
            return std::unexpected(from_lfs_error(
                lfs::Error(e.error()).with_context(
                    "read COLMAP cameras only", LFS_SOURCE_SITE_CURRENT(),
                    lfs::SmallFields{}.add("path", lfs::core::path_to_utf8(sparse_path)))));
        } catch (const std::exception& e) {
            return make_error(ErrorCode::CORRUPTED_DATA,
                              std::format("Failed to read COLMAP cameras only: {}", e.what()), sparse_path);
        }
    }

    Result<void> write_colmap_reconstruction(
        const std::filesystem::path& source_base,
        const std::filesystem::path& output_sparse_path,
        const std::vector<ColmapCameraWriteData>& cameras,
        const PointCloud* point_cloud,
        const glm::mat4& point_cloud_transform,
        const ColmapWriteOptions& options) {
        LOG_TIMER_TRACE("Write COLMAP reconstruction");

        if (source_base.empty()) {
            return make_error(ErrorCode::PATH_NOT_FOUND,
                              "COLMAP source path is required for write-back",
                              source_base);
        }
        if (output_sparse_path.empty()) {
            return make_error(ErrorCode::PATH_NOT_FOUND,
                              "COLMAP output sparse path is required",
                              output_sparse_path);
        }
        if (cameras.empty()) {
            return make_error(ErrorCode::EMPTY_DATASET,
                              "Cannot write COLMAP reconstruction without cameras",
                              output_sparse_path);
        }

        try {
            if (options.from_scene) {
                const auto source = core::native_fs::weakly_canonical(source_base);
                const auto destination = core::native_fs::weakly_canonical(output_sparse_path);
                const auto contains = [](const fs::path& root, fs::path path) {
                    while (!path.empty()) {
                        if (paths_equivalent_or_lexically_equal(root, path))
                            return true;
                        auto parent = path.parent_path();
                        if (parent == path)
                            break;
                        path = std::move(parent);
                    }
                    return false;
                };
                if (contains(source, destination) || contains(destination, source)) {
                    return make_error(ErrorCode::PATH_NOT_WRITABLE,
                                      "Choose a COLMAP export folder separate from the SLAM source",
                                      output_sparse_path);
                }
            }
            ColmapSparseModelData model = options.from_scene ? colmap_model_from_scene(cameras)
                                                             : read_colmap_sparse_model_for_write(source_base);
            const size_t dropped_images = update_image_poses_from_cameras(model.images, cameras);
            std::unordered_map<std::string, uint32_t> orig_cam_id_by_img_name;
            orig_cam_id_by_img_name.reserve(model.images.size());
            for (const auto& img : model.images)
                orig_cam_id_by_img_name.emplace(img.name, img.camera_id);

            // Preserve refined camera intrinsics (focal, principal point, distortion) from the live
            // scene cameras through COLMAP write-back so cameras_refined/cameras.bin never loses
            // calibrated/optimized intrinsics (Astra-3 §4 & P5.4).
            if (!options.from_scene) {
                std::unordered_map<std::string, const ColmapCameraWriteData*> cam_by_name;
                cam_by_name.reserve(cameras.size());
                for (const auto& entry : cameras) {
                    if (entry.camera)
                        cam_by_name.emplace(entry.camera->image_name(), &entry);
                }
                auto build_refined_camera_record = [](const Camera& cam,
                                                      const CameraDataIntermediate* src) -> CameraDataIntermediate {
                    auto rec = make_colmap_camera_for_scene(cam);
                    if (src && src->original_width > 0 && src->original_height > 0 &&
                        rec.width > 0 && rec.height > 0 &&
                        (rec.width != src->original_width || rec.height != src->original_height) &&
                        rec.model_id != static_cast<int>(CAMERA_MODEL::EQUIRECTANGULAR)) {
                        const float sx = static_cast<float>(src->original_width) / static_cast<float>(rec.width);
                        const float sy = static_cast<float>(src->original_height) / static_cast<float>(rec.height);
                        rec.width = rec.original_width = src->original_width;
                        rec.height = rec.original_height = src->original_height;
                        if (rec.params.size() >= 4) {
                            rec.params[0] *= sx;
                            rec.params[1] *= sy;
                            rec.params[2] *= sx;
                            rec.params[3] *= sy;
                        }
                    }
                    return rec;
                };
                auto record_differs_from_source = [](const CameraDataIntermediate& refined,
                                                     const CameraDataIntermediate& src) -> bool {
                    if (refined.width != src.width || refined.height != src.height)
                        return true;
                    // Compare physical focal/principal-point/distortion parameters even if model id matches.
                    if (refined.model_id == src.model_id && refined.params.size() == src.params.size()) {
                        for (size_t i = 0; i < refined.params.size(); ++i) {
                            if (std::abs(refined.params[i] - src.params[i]) > 1e-4f)
                                return true;
                        }
                        return false;
                    }
                    // Compare canonical (fx, fy, cx, cy) for simplified source models like SIMPLE_PINHOLE.
                    const auto src_cal = make_colmap_camera_calibration(src);
                    if (src_cal && refined.params.size() >= 4) {
                        const bool intr_changed =
                            std::abs(refined.params[0] - src_cal->focal_x) > 1e-4f ||
                            std::abs(refined.params[1] - src_cal->focal_y) > 1e-4f ||
                            std::abs(refined.params[2] - src_cal->center_x) > 1e-4f ||
                            std::abs(refined.params[3] - src_cal->center_y) > 1e-4f;
                        if (intr_changed)
                            return true;
                    }
                    // Preserve lossless model id when source and live distortion match (e.g. SIMPLE_PINHOLE).
                    return false;
                };

                uint32_t next_cam_id = 1;
                for (const auto& [cid, _] : model.cameras)
                    next_cam_id = std::max(next_cam_id, cid + 1);
                std::unordered_map<uint32_t, std::vector<size_t>> images_by_cam;
                for (size_t i = 0; i < model.images.size(); ++i)
                    images_by_cam[model.images[i].camera_id].push_back(i);

                for (const auto& [orig_cid, img_indices] : images_by_cam) {
                    const auto src_it = model.cameras.find(orig_cid);
                    if (src_it == model.cameras.end())
                        continue;
                    const CameraDataIntermediate src_copy = src_it->second;
                    std::map<std::tuple<int, int, int, std::vector<float>>, uint32_t> variant_ids;
                    bool any_changed = false;
                    std::vector<CameraDataIntermediate> refined_per_img;
                    refined_per_img.reserve(img_indices.size());
                    for (const size_t img_i : img_indices) {
                        const auto cit = cam_by_name.find(model.images[img_i].name);
                        if (cit == cam_by_name.end() || !cit->second->camera) {
                            refined_per_img.push_back(src_copy);
                            continue;
                        }
                        auto rec = build_refined_camera_record(*cit->second->camera, &src_copy);
                        if (record_differs_from_source(rec, src_copy)) {
                            any_changed = true;
                            refined_per_img.push_back(std::move(rec));
                        } else {
                            refined_per_img.push_back(src_copy);
                        }
                    }
                    if (!any_changed)
                        continue;
                    for (size_t k = 0; k < img_indices.size(); ++k) {
                        auto& rec = refined_per_img[k];
                        auto key = std::make_tuple(rec.model_id, rec.width, rec.height, rec.params);
                        auto vit = variant_ids.find(key);
                        if (vit == variant_ids.end()) {
                            const uint32_t assigned_id = variant_ids.empty() ? orig_cid : next_cam_id++;
                            rec.camera_id = assigned_id;
                            model.cameras[assigned_id] = rec;
                            vit = variant_ids.emplace(std::move(key), assigned_id).first;
                        }
                        model.images[img_indices[k]].camera_id = vit->second;
                    }
                }
            }

            const bool clear_observation_links = point_cloud_requires_untracked_export(model.points3D, point_cloud);
            model.points3D = build_points3D_for_write(model.points3D, point_cloud, point_cloud_transform);
            if (clear_observation_links || dropped_images > 0 || model.points3D.empty()) {
                // Omitted images can leave point tracks referencing image ids that are no longer exported.
                clear_image_point3D_references(model.images);
                clear_point3D_tracks(model.points3D);
            }

            const bool write_binary = options.format == ColmapWriteFormat::Binary ||
                                      (options.format == ColmapWriteFormat::Auto && model.source_binary);
            validate_colmap_model_for_write(model, write_binary);

            std::error_code ec;
            const auto output_parent = output_sparse_path.parent_path().empty()
                                           ? fs::path{"."}
                                           : output_sparse_path.parent_path();
            lfs::core::native_fs::create_directories(output_parent, ec);
            if (ec) {
                return make_error(ErrorCode::PERMISSION_DENIED,
                                  std::format("Cannot create COLMAP output parent directory: {}", ec.message()),
                                  output_sparse_path);
            }

            const auto staging_path = make_atomic_temp_output_path(output_sparse_path);
            ScopedStagingDirectory staging_cleanup(staging_path);
            clone_sparse_directory_for_staging(output_sparse_path, staging_path);

            if (write_binary) {
                write_cameras_binary_file(staging_path / "cameras.bin", model.cameras);
                write_images_binary_file(staging_path / "images.bin", model.images);
                write_points3D_binary_file(staging_path / "points3D.bin", model.points3D);
            } else {
                const auto ids = sorted_camera_ids(model.cameras);
                const auto entries = ids | std::views::transform([&](const uint32_t id) {
                                         return std::pair<uint32_t, const CameraDataIntermediate&>{id, model.cameras.at(id)};
                                     });
                write_cameras_text_file(staging_path / "cameras.txt", entries);
                write_images_text_file(staging_path / "images.txt", model.images);
                write_points3D_text_file(staging_path / "points3D.txt", model.points3D);
            }
            remove_obsolete_sparse_files(staging_path, write_binary);
            validate_colmap_round_trip(staging_path, write_binary, model);

            // Preserve rolling-shutter sidecar (including native two-axis readout vectors and exact
            // recomposed pose_start/pose_end endpoints under refined/transformed camera poses).
            {
                std::optional<RollingShutterSidecar> source_rs;
                if (!options.from_scene) {
                    if (auto src_sparse = find_colmap_sparse_model_path(source_base))
                        source_rs = load_rolling_shutter_sidecar(*src_sparse);
                }
                std::unordered_map<std::string, const ColmapCameraWriteData*> cam_by_name;
                cam_by_name.reserve(cameras.size());
                bool any_rs = false;
                for (const auto& entry : cameras) {
                    if (entry.camera) {
                        cam_by_name.emplace(entry.camera->image_name(), &entry);
                        if (entry.camera->has_rolling_shutter())
                            any_rs = true;
                    }
                }
                const fs::path rs_path = staging_path / "rolling-shutter.json";
                if (any_rs) {
                    auto qvec_tvec_to_mat = [](const std::vector<float>& q, const std::vector<float>& t) {
                        const double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
                        std::array<double, 16> m{};
                        m[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
                        m[1] = 2.0 * (qx * qy - qw * qz);
                        m[2] = 2.0 * (qx * qz + qw * qy);
                        m[3] = t[0];
                        m[4] = 2.0 * (qx * qy + qw * qz);
                        m[5] = 1.0 - 2.0 * (qx * qx + qz * qz);
                        m[6] = 2.0 * (qy * qz - qw * qx);
                        m[7] = t[1];
                        m[8] = 2.0 * (qx * qz - qw * qy);
                        m[9] = 2.0 * (qy * qz + qw * qx);
                        m[10] = 1.0 - 2.0 * (qx * qx + qy * qy);
                        m[11] = t[2];
                        m[15] = 1.0;
                        return m;
                    };
                    auto compose_endpoint_json = [&](const std::array<float, 16>& rel,
                                                     const std::array<double, 16>& mid,
                                                     const double scale) -> nlohmann::json {
                        std::array<double, 16> srel{};
                        for (size_t k = 0; k < 16; ++k)
                            srel[k] = static_cast<double>(rel[k]);
                        srel[3] *= scale;
                        srel[7] *= scale;
                        srel[11] *= scale;
                        std::array<double, 16> out{};
                        for (int r = 0; r < 4; ++r) {
                            for (int c = 0; c < 4; ++c) {
                                double sum = 0.0;
                                for (int k = 0; k < 4; ++k)
                                    sum += srel[size_t(r * 4 + k)] * mid[size_t(k * 4 + c)];
                                out[size_t(r * 4 + c)] = sum;
                            }
                        }
                        glm::mat3 R(1.0f);
                        for (int r = 0; r < 3; ++r)
                            for (int c = 0; c < 3; ++c)
                                R[c][r] = static_cast<float>(out[size_t(r * 4 + c)]);
                        const auto q = rotmat_to_qvec(R);
                        return nlohmann::json{
                            {"qvec", {q[0], q[1], q[2], q[3]}},
                            {"tvec", {out[3], out[7], out[11]}},
                        };
                    };

                    nlohmann::json rs_cameras = nlohmann::json::array();
                    std::unordered_set<uint32_t> written_rs_cams;
                    nlohmann::json rs_views = nlohmann::json::array();
                    lfs::core::ShutterType top_type = lfs::core::ShutterType::GLOBAL;
                    float top_readout = 0.0f;

                    for (const auto& img : model.images) {
                        const auto it = cam_by_name.find(img.name);
                        if (it == cam_by_name.end() || !it->second->camera ||
                            !it->second->camera->has_rolling_shutter())
                            continue;
                        const auto& cam = *it->second->camera;
                        const auto& rs = cam.rolling_shutter();
                        if (top_type == lfs::core::ShutterType::GLOBAL) {
                            top_type = rs.type;
                            top_readout = rs.readout_seconds;
                        }

                        const RollingShutterSidecarCamera* src_cam_rs = nullptr;
                        const RollingShutterSidecarView* src_view_rs = nullptr;
                        if (source_rs) {
                            if (const auto cit = source_rs->cameras.find(img.camera_id); cit != source_rs->cameras.end())
                                src_cam_rs = &cit->second;
                            if (const auto vit = source_rs->view_by_name.find(img.name); vit != source_rs->view_by_name.end())
                                src_view_rs = &source_rs->views[vit->second];
                            if (!src_cam_rs && src_view_rs && src_view_rs->camera_id) {
                                if (const auto cit = source_rs->cameras.find(*src_view_rs->camera_id);
                                    cit != source_rs->cameras.end())
                                    src_cam_rs = &cit->second;
                            }
                            if (!src_cam_rs) {
                                if (const auto oit = orig_cam_id_by_img_name.find(img.name);
                                    oit != orig_cam_id_by_img_name.end()) {
                                    if (const auto cit = source_rs->cameras.find(oit->second);
                                        cit != source_rs->cameras.end())
                                        src_cam_rs = &cit->second;
                                }
                            }
                        }

                        if (written_rs_cams.insert(img.camera_id).second) {
                            nlohmann::json cj = {
                                {"camera_id", img.camera_id},
                                {"shutter_type", shutter_type_to_string(rs.type)},
                                {"motion_time_unit", "second"},
                            };
                            if (src_cam_rs && src_cam_rs->has_readout_vector) {
                                cj["readout_seconds"] = {src_cam_rs->readout_vector[0], src_cam_rs->readout_vector[1]};
                            } else if (source_rs && source_rs->has_default_readout_vector) {
                                cj["readout_seconds"] = {source_rs->default_readout_vector[0],
                                                         source_rs->default_readout_vector[1]};
                            } else {
                                cj["readout_seconds"] = rs.readout_seconds;
                            }
                            if (src_cam_rs && src_cam_rs->has_fraction_frame_step) {
                                cj["fraction_frame_step"] = {src_cam_rs->fraction_frame_step[0],
                                                             src_cam_rs->fraction_frame_step[1]};
                            }
                            rs_cameras.push_back(std::move(cj));
                        }

                        const double scale =
                            std::max(1e-8, static_cast<double>(glm::length(glm::vec3(it->second->data_world_transform[0]))));
                        const auto mid_mat = qvec_tvec_to_mat(img.qvec, img.tvec);
                        nlohmann::json vj = {
                            {"image_id", img.image_id},
                            {"camera_id", img.camera_id},
                            {"name", img.name},
                            {"shutter_type", shutter_type_to_string(rs.type)},
                            {"omega_camera", {rs.omega_camera[0], rs.omega_camera[1], rs.omega_camera[2]}},
                            {"velocity_camera", {rs.velocity_camera[0] * scale, rs.velocity_camera[1] * scale, rs.velocity_camera[2] * scale}},
                            {"pose_start", compose_endpoint_json(rs.start_rel, mid_mat, scale)},
                            {"pose_end", compose_endpoint_json(rs.end_rel, mid_mat, scale)},
                        };
                        if (src_view_rs && src_view_rs->has_readout_vector) {
                            vj["readout_seconds"] = {src_view_rs->readout_vector[0], src_view_rs->readout_vector[1]};
                        } else if (src_cam_rs && src_cam_rs->has_readout_vector) {
                            vj["readout_seconds"] = {src_cam_rs->readout_vector[0], src_cam_rs->readout_vector[1]};
                        } else {
                            vj["readout_seconds"] = rs.readout_seconds;
                        }
                        rs_views.push_back(std::move(vj));
                    }

                    nlohmann::json rs_doc = {
                        {"version", 1},
                        {"shutter_type", shutter_type_to_string(top_type)},
                        {"cameras", std::move(rs_cameras)},
                        {"views", std::move(rs_views)},
                    };
                    if (source_rs &&
                        source_rs->sparse_observation_convention ==
                            lfs::core::Camera::SfmObservationConvention::RawSensor) {
                        rs_doc["sparse_observation_convention"] = "raw_sensor";
                    } else if (source_rs &&
                               source_rs->sparse_observation_convention ==
                                   lfs::core::Camera::SfmObservationConvention::FrameCenterCompensated) {
                        rs_doc["sparse_observation_convention"] = "frame_center_compensated";
                    }
                    if (source_rs && source_rs->has_default_readout_vector) {
                        rs_doc["readout_seconds"] = {source_rs->default_readout_vector[0],
                                                     source_rs->default_readout_vector[1]};
                    } else {
                        rs_doc["readout_seconds"] = top_readout;
                    }
                    std::ofstream rs_stream(lfs::core::native_fs::native_path(rs_path), std::ios::trunc);
                    if (!rs_stream.is_open())
                        throw std::runtime_error("Failed to open " + lfs::core::path_to_utf8(rs_path));
                    rs_stream << rs_doc.dump(2) << '\n';
                    finalize_colmap_output(rs_stream, rs_path);
                    (void)detail::sync_file_for_durable_replace(rs_path);
                } else {
                    std::error_code rm_ec;
                    lfs::core::native_fs::remove(rs_path, rm_ec);
                }
            }

            sync_colmap_generation(staging_path, write_binary);
            publish_staged_colmap_generation(staging_path, output_sparse_path);

            LOG_INFO("Wrote COLMAP {} reconstruction to '{}' ({} cameras, {} images, {} points)",
                     write_binary ? "binary" : "text",
                     lfs::core::path_to_utf8(output_sparse_path),
                     model.cameras.size(),
                     model.images.size(),
                     model.points3D.size());
            return {};
        } catch (const std::exception& e) {
            return make_error(ErrorCode::WRITE_FAILURE,
                              std::format("Failed to write COLMAP reconstruction: {}", e.what()),
                              output_sparse_path);
        }
    }

} // namespace lfs::io
