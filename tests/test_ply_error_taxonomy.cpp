/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/alloc_counter.hpp"
#include "core/failure_report.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data_transform.hpp"
#include "io/formats/ply.hpp"
#include "io/formats/transforms.hpp"
#include "io/loaders/ply_loader.hpp"
#include "io/temporal_ply.hpp"
#include "io/temporal_splat_payload.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    constexpr std::string_view kGaussianProperties =
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float opacity\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n";

    class LogHandlerGuard {
    public:
        explicit LogHandlerGuard(lfs::core::LogHandler handler)
            : token_(lfs::core::Logger::get().add_log_handler(std::move(handler))) {}

        ~LogHandlerGuard() {
            lfs::core::Logger::get().remove_log_handler(token_);
        }

        LogHandlerGuard(const LogHandlerGuard&) = delete;
        LogHandlerGuard& operator=(const LogHandlerGuard&) = delete;

    private:
        lfs::core::LogHandlerToken token_;
    };

    std::string make_binary_header(const size_t vertex_count,
                                   const std::string_view properties) {
        return std::format(
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex {}\n"
            "{}"
            "end_header\n",
            vertex_count, properties);
    }

    void append_float(std::string& bytes, const float value) {
        const size_t offset = bytes.size();
        bytes.resize(offset + sizeof(value));
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    }

    template <size_t N>
    void append_row(std::string& bytes, const std::array<float, N>& values) {
        for (const float value : values) {
            append_float(bytes, value);
        }
    }

    void write_binary_file(const fs::path& path,
                           const std::string_view header,
                           const std::string_view body = {}) {
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(stream.is_open());
        stream.write(header.data(), static_cast<std::streamsize>(header.size()));
        stream.write(body.data(), static_cast<std::streamsize>(body.size()));
        ASSERT_TRUE(stream.good());
    }

    lfs::io::LoadOptions cpu_splat_load_options() {
        lfs::io::LoadOptions options;
        options.splat_tensor_allocator =
            [](lfs::core::TensorShape shape, const size_t,
               const lfs::core::DataType dtype, const std::string_view) {
                return lfs::core::Tensor::empty(
                    std::move(shape), lfs::core::Device::CPU, dtype);
            };
        return options;
    }

    void append_gaussian_row(std::string& bytes,
                             const float x,
                             const float scale,
                             const float opacity,
                             const float rot_w,
                             const float sh0 = 0.0f) {
        append_row(bytes, std::array<float, 14>{
                              x, 2.0f, 3.0f,
                              scale, scale, scale, opacity,
                              rot_w, 0.0f, 0.0f, 0.0f,
                              sh0, 0.0f, 0.0f});
    }

    std::string gaussian_properties_with_dc() {
        return std::format(
            "{}"
            "property float f_dc_0\n"
            "property float f_dc_1\n"
            "property float f_dc_2\n",
            kGaussianProperties);
    }

    std::vector<float> opacity_values(const lfs::core::SplatData& splat) {
        return splat.opacity_raw().cpu().contiguous().to_vector();
    }

    float sigmoid(const float value) {
        return 1.0f / (1.0f + std::exp(-value));
    }

    template <class T>
    std::optional<T> find_field(const lfs::SmallFields& fields,
                                const std::string_view key) {
        for (const auto& entry : fields.entries()) {
            if (entry.key == key) {
                if (const auto* value = std::get_if<T>(&entry.value)) {
                    return *value;
                }
            }
        }
        return std::nullopt;
    }

    template <class T>
    std::optional<T> find_error_field(const lfs::Error& error,
                                      const std::string_view key) {
        for (const auto& frame : error.frames()) {
            if (auto value = find_field<T>(frame.fields, key)) {
                return value;
            }
        }
        return std::nullopt;
    }

    bool is_failure_log_level(const lfs::core::LogLevel level) {
        return level == lfs::core::LogLevel::Error ||
               level == lfs::core::LogLevel::Critical;
    }

    void expect_point_cloud_failure(const fs::path& input,
                                    const std::string_view expected_message) {
        const auto direct_result = lfs::io::load_ply_point_cloud(input, {});
        ASSERT_FALSE(direct_result.has_value());
        EXPECT_NE(direct_result.error().find(expected_message), std::string::npos);

        lfs::io::PLYLoader loader;
        const auto legacy_result = loader.load(input);
        ASSERT_FALSE(legacy_result.has_value());
        EXPECT_EQ(legacy_result.error().code, lfs::io::ErrorCode::CORRUPTED_DATA);
    }

    class PlyErrorTaxonomyTest : public ::testing::Test {
    protected:
        void SetUp() override {
            lfs::core::reset_failure_report_dedup_for_testing();
            previous_log_level_ = lfs::core::Logger::get().level();
            lfs::core::Logger::get().set_level(lfs::core::LogLevel::Info);

            static std::atomic<std::uint64_t> sequence{0};
            const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
            temp_dir_ = fs::temp_directory_path() /
                        std::format("lfs_ply_error_taxonomy_{}_{}", tick,
                                    sequence.fetch_add(1, std::memory_order_relaxed));
            ASSERT_TRUE(fs::create_directories(temp_dir_));
        }

        void TearDown() override {
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
            lfs::core::Logger::get().set_level(previous_log_level_);
        }

        fs::path path(const std::string_view filename) const {
            return temp_dir_ / filename;
        }

        fs::path temp_dir_;
        lfs::core::LogLevel previous_log_level_ = lfs::core::LogLevel::Info;
    };

    TEST_F(PlyErrorTaxonomyTest, MissingFileReturnsNotFoundWithPathAndNoFailureLog) {
        const fs::path missing = path("missing.ply");
        std::atomic<size_t> failure_logs{0};
        const LogHandlerGuard handler(
            [&](const lfs::core::LogLevel level, const lfs::core::SourceSite&,
                const std::string_view) {
                if (is_failure_log_level(level)) {
                    failure_logs.fetch_add(1, std::memory_order_relaxed);
                }
            });

        const auto result = lfs::io::load_ply(missing);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::NotFound);
        EXPECT_EQ(find_error_field<std::string>(result.error(), "path"),
                  lfs::core::path_to_utf8(missing));
        EXPECT_EQ(failure_logs.load(std::memory_order_relaxed), 0u);

        lfs::io::PLYLoader loader;
        const auto legacy_result = loader.load(missing);
        ASSERT_FALSE(legacy_result.has_value());
        EXPECT_EQ(legacy_result.error().code, lfs::io::ErrorCode::PATH_NOT_FOUND);
        EXPECT_EQ(failure_logs.load(std::memory_order_relaxed), 0u);
    }

    TEST_F(PlyErrorTaxonomyTest, TemporalImportRejectsPartialMotionAndInvalidObservationRange) {
        std::string properties = gaussian_properties_with_dc();
        for (const auto name : lfs::io::temporal_ply_property_names)
            properties += std::format("property float {}\n", name);
        const std::string range = "comment lichtfeld_time_range 0 1\n";
        std::string body;
        append_gaussian_row(body, 0, 0, 0, 1);
        append_row(body, std::array<float, 30>{});
        const auto file = path("motion.ply");
        lfs::io::project::TemporalSplatPlayback playback;
        const auto load = [&](std::string header, const std::string& data) {
            write_binary_file(file, make_binary_header(1, header), data);
            return lfs::io::load_ply(file, cpu_splat_load_options(), &playback);
        };
        ASSERT_TRUE(load(range + properties, body));
        ASSERT_EQ(playback.rows.size(), 1u);
        lfs::io::PLYLoader loader;
        auto imported = loader.load(file, cpu_splat_load_options());
        ASSERT_TRUE(imported) << imported.error().format();
        const auto model = std::get<std::shared_ptr<lfs::core::SplatData>>(imported->data);
        ASSERT_TRUE(model->has_temporal_motion());
        const auto static_path = path("temporal-export.spz");
        const auto static_result = lfs::io::save_spz(*model, {.output_path = static_path});
        ASSERT_FALSE(static_result);
        EXPECT_EQ(static_result.error().code, lfs::io::ErrorCode::UNSUPPORTED_FORMAT);
        EXPECT_FALSE(lfs::core::native_fs::exists(static_path));

        const auto exported = path("motion-export.ply");
        const auto saved = lfs::io::save_ply(*model, {.output_path = exported});
        ASSERT_TRUE(saved) << saved.error().format();
        lfs::io::project::TemporalSplatPlayback reloaded;
        ASSERT_TRUE(lfs::io::load_ply(exported, cpu_splat_load_options(), &reloaded));
        EXPECT_EQ(reloaded.rows, playback.rows);
        model->temporal_rows.reset();
        const auto live_path = path("live-model.ply");
        auto filtered = lfs::core::extract_by_mask(*model, lfs::core::Tensor::ones({1}, model->means_raw().device()));
        ASSERT_EQ(filtered.size(), 1u);
        ASSERT_TRUE(filtered.temporal_time_range.has_value());
        EXPECT_FALSE(lfs::io::save_ply(filtered, {.output_path = live_path}));
        EXPECT_FALSE(lfs::io::save_ply(*model, {.output_path = live_path}));
        EXPECT_FALSE(lfs::io::save_spz(*model, {.output_path = static_path}));
        EXPECT_FALSE(lfs::core::native_fs::exists(live_path));
        EXPECT_FALSE(lfs::core::native_fs::exists(static_path));
        EXPECT_EQ(reloaded.first_seconds, playback.first_seconds);
        EXPECT_EQ(reloaded.last_seconds, playback.last_seconds);
        EXPECT_FALSE(load(range + range + properties, body));
        EXPECT_FALSE(load("comment lichtfeld_time_range 2 1\n" + properties, body));
        EXPECT_FALSE(load(range + gaussian_properties_with_dc(), body));
        EXPECT_FALSE(load(range + properties.substr(0, properties.rfind("property")), body));
        auto wrong_type = properties;
        wrong_type.replace(wrong_type.rfind("float"), 5, "int");
        EXPECT_FALSE(load(range + wrong_type, body));
        const float invalid_flag = 2;
        std::memcpy(body.data() + (14 + 2) * sizeof(float), &invalid_flag, sizeof(float));
        EXPECT_FALSE(load(range + properties, body));
    }

    TEST_F(PlyErrorTaxonomyTest, InvalidHeaderReturnsInvalidArgument) {
        const fs::path input = path("invalid_header.ply");
        write_binary_file(input, "not a PLY header\n");

        const auto result = lfs::io::load_ply(input);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
    }

    TEST_F(PlyErrorTaxonomyTest, CheckedBodySizeOverflowReturnsResourceExhausted) {
        const fs::path input = path("overflow.ply");
        const std::string header = std::format(
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex {}\n"
            "property float x\n"
            "end_header\n",
            std::numeric_limits<size_t>::max());
        write_binary_file(input, header);

        const auto result = lfs::io::load_ply(input);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::ResourceExhausted);
    }

    TEST_F(PlyErrorTaxonomyTest, ChecksHostMemoryBeforeInitialAndCompactedStaging) {
        const auto input = path("staging.ply");
        std::string body;
        append_gaussian_row(body, 1.f, -2.f, 0.25f, 1.f);
        append_gaussian_row(body, std::numeric_limits<float>::quiet_NaN(), -2.f, 0.25f, 1.f);
        write_binary_file(input, make_binary_header(2, gaussian_properties_with_dc()), body);

        constexpr std::size_t row_bytes = 14 * sizeof(float);
        const auto expect_rejection = [&](const int fail_on_query, const std::size_t rows) {
            SCOPED_TRACE(fail_on_query);
            int queries = 0;
            const auto requested = rows * row_bytes;
            const auto result = lfs::io::detail::load_ply_with_staging_budget(
                input, cpu_splat_load_options(), nullptr, 0, [&] {
                    return ++queries == fail_on_query ? requested - 1 : 2 * row_bytes;
                });

            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(queries, fail_on_query);
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::ResourceExhausted);
            EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "gaussian_count"), rows);
            EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "requested_bytes"), requested);
            EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "available_host_bytes"), requested - 1);
        };
        expect_rejection(1, 2);
        expect_rejection(2, 1);

        // The initial allocation fits exactly. Compaction lands on the threshold.
        int queries = 0;
        const auto result = lfs::io::detail::load_ply_with_staging_budget(
            input, cpu_splat_load_options(), nullptr, row_bytes, [&] {
                ++queries;
                return 2 * row_bytes;
            });
        ASSERT_TRUE(result.has_value()) << lfs::format_for_developer(result.error());
        EXPECT_EQ(queries, 1);
        EXPECT_EQ(result->value.size(), 1u);
    }

    TEST_F(PlyErrorTaxonomyTest, LargeSh3ModelLoadsBeyondTwelveGiB) {
        const char* const input = std::getenv("LFS_TEST_LARGE_SH3_PLY");
        if (!input || !*input)
            GTEST_SKIP() << "Set LFS_TEST_LARGE_SH3_PLY to a valid SH3 PLY with at least 52M splats. "
                            "Allow roughly twice the staging size in RAM for staging and CPU tensors.";

        // CPU tensors avoid requiring a GPU large enough to hold the entire model.
        const auto result = lfs::io::load_ply(lfs::core::utf8_to_path(input), cpu_splat_load_options());
        ASSERT_TRUE(result.has_value()) << lfs::format_for_developer(result.error());
        EXPECT_EQ(result->value.get_max_sh_degree(), 3);
        EXPECT_GE(result->value.size(), 52'000'000u);
        EXPECT_TRUE(result->warnings.empty());
    }

    TEST_F(PlyErrorTaxonomyTest, TruncatedBodyReturnsDataLossWithByteCounts) {
        const fs::path input = path("truncated.ply");
        const std::string header = make_binary_header(
            2,
            "property float x\n"
            "property float y\n"
            "property float z\n");
        std::string body;
        append_row(body, std::array{1.0f, 2.0f, 3.0f});
        write_binary_file(input, header, body);

        const auto result = lfs::io::load_ply(input);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "declared_vertices"), 2);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "vertex_stride"), 12);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "required_bytes"), 24);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "available_bytes"), 12);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "complete_vertices"), 1);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "missing_bytes"), 12);
    }

    TEST_F(PlyErrorTaxonomyTest, AllInvalidRowsReturnDataLoss) {
        const fs::path input = path("all_invalid.ply");
        std::string body;
        append_row(body, std::array<float, 11>{
                             std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f,
                             -2.0f, -2.0f, -2.0f, 0.25f,
                             1.0f, 0.0f, 0.0f, 0.0f});
        write_binary_file(input, make_binary_header(1, kGaussianProperties), body);

        const auto result = lfs::io::load_ply(input);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "invalid_rows"), 1);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "vertex_count"), 1);
    }

    TEST_F(PlyErrorTaxonomyTest, PartialInvalidRowsReturnStructuredWarning) {
        const fs::path input = path("partial_invalid.ply");
        const std::string properties = std::format(
            "{}"
            "property float f_rest_0\n"
            "property float f_rest_1\n"
            "property float f_rest_2\n"
            "property float f_rest_3\n"
            "property float f_rest_4\n"
            "property float f_rest_5\n"
            "property float f_rest_6\n"
            "property float f_rest_7\n"
            "property float f_rest_8\n",
            kGaussianProperties);
        std::string body;
        append_row(body, std::array<float, 20>{
                             1.0f, 2.0f, 3.0f,
                             -2.0f, -2.0f, -2.0f, 0.25f,
                             1.0f, 0.0f, 0.0f, 0.0f,
                             0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        append_row(body, std::array<float, 20>{
                             std::numeric_limits<float>::quiet_NaN(), 5.0f, 6.0f,
                             -2.0f, -2.0f, -2.0f, 0.25f,
                             1.0f, 0.0f, 0.0f, 0.0f,
                             0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        write_binary_file(input, make_binary_header(2, properties), body);
        lfs::io::LoadOptions options;
        options.splat_tensor_allocator =
            [](lfs::core::TensorShape shape, const size_t, const lfs::core::DataType dtype,
               const std::string_view) {
                return lfs::core::Tensor::empty(
                    std::move(shape), lfs::core::Device::CPU, dtype);
            };

        auto result = lfs::io::load_ply(input, options);

        ASSERT_TRUE(result.has_value()) << lfs::format_for_developer(result.error());
        EXPECT_EQ(result->value.size(), 1u);
        ASSERT_EQ(result->warnings.size(), 1u);
        const lfs::io::Diagnostic& warning = result->warnings.front();
        EXPECT_EQ(warning.code, lfs::ErrorCode::DataLoss);
        EXPECT_EQ(find_field<std::int64_t>(warning.fields, "invalid_rows"), 1);
        EXPECT_NE(warning.message.find("1 invalid splat(s)"), std::string::npos);

        lfs::io::PLYLoader loader;
        const auto loader_result = loader.load(input, options);
        ASSERT_TRUE(loader_result.has_value()) << loader_result.error().format();
        ASSERT_EQ(loader_result->warnings.size(), 1u);
        EXPECT_NE(loader_result->warnings.front().find("1 invalid splat(s)"),
                  std::string::npos);
    }

    TEST_F(PlyErrorTaxonomyTest, RepairsPositiveInfiniteOpacityInFusedDecode) {
        const fs::path input = path("positive_infinite_opacity.ply");
        std::string body;
        append_gaussian_row(body, 1.0f, -2.0f,
                            std::numeric_limits<float>::infinity(), 1.0f);
        write_binary_file(input, make_binary_header(1, gaussian_properties_with_dc()), body);

        const auto result = lfs::io::load_ply(input, cpu_splat_load_options());

        ASSERT_TRUE(result.has_value()) << lfs::format_for_developer(result.error());
        EXPECT_EQ(result->value.size(), 1u);
        const std::vector<float> opacity = opacity_values(result->value);
        ASSERT_EQ(opacity.size(), 1u);
        EXPECT_TRUE(std::isfinite(opacity[0]));
        EXPECT_FLOAT_EQ(opacity[0], 20.0f);
        ASSERT_EQ(result->warnings.size(), 1u);
        EXPECT_EQ(find_field<std::int64_t>(
                      result->warnings.front().fields,
                      "repaired_opacity_values"),
                  1);
        EXPECT_FALSE(find_field<std::int64_t>(
            result->warnings.front().fields, "invalid_rows"));
    }

    TEST_F(PlyErrorTaxonomyTest, RepairsNegativeInfiniteOpacityInFusedDecode) {
        const fs::path input = path("negative_infinite_opacity.ply");
        std::string body;
        append_gaussian_row(body, 1.0f, -2.0f,
                            -std::numeric_limits<float>::infinity(), 1.0f);
        write_binary_file(input, make_binary_header(1, gaussian_properties_with_dc()), body);

        const auto result = lfs::io::load_ply(input, cpu_splat_load_options());

        ASSERT_TRUE(result.has_value()) << lfs::format_for_developer(result.error());
        EXPECT_EQ(result->value.size(), 1u);
        const std::vector<float> opacity = opacity_values(result->value);
        ASSERT_EQ(opacity.size(), 1u);
        EXPECT_TRUE(std::isfinite(opacity[0]));
        EXPECT_FLOAT_EQ(opacity[0], -20.0f);
        ASSERT_EQ(result->warnings.size(), 1u);
        EXPECT_EQ(find_field<std::int64_t>(
                      result->warnings.front().fields,
                      "repaired_opacity_values"),
                  1);
        EXPECT_FALSE(find_field<std::int64_t>(
            result->warnings.front().fields, "invalid_rows"));
    }

    TEST_F(PlyErrorTaxonomyTest, RepairsInfiniteOpacityWhenCompactingInvalidRows) {
        const fs::path input = path("compacted_positive_infinite_opacity.ply");
        std::string body;
        append_gaussian_row(body, 1.0f, -2.0f,
                            std::numeric_limits<float>::infinity(), 1.0f);
        append_gaussian_row(body, std::numeric_limits<float>::quiet_NaN(), -2.0f,
                            0.25f, 1.0f);
        write_binary_file(input, make_binary_header(2, gaussian_properties_with_dc()), body);

        const auto result = lfs::io::load_ply(input, cpu_splat_load_options());

        ASSERT_TRUE(result.has_value()) << lfs::format_for_developer(result.error());
        EXPECT_EQ(result->value.size(), 1u);
        const std::vector<float> opacity = opacity_values(result->value);
        ASSERT_EQ(opacity.size(), 1u);
        EXPECT_TRUE(std::isfinite(opacity[0]));
        EXPECT_FLOAT_EQ(opacity[0], 20.0f);

        size_t discard_warnings = 0;
        size_t repair_warnings = 0;
        for (const auto& warning : result->warnings) {
            if (find_field<std::int64_t>(warning.fields, "invalid_rows")) {
                ++discard_warnings;
                EXPECT_EQ(find_field<std::int64_t>(warning.fields, "invalid_rows"), 1);
            }
            if (find_field<std::int64_t>(
                    warning.fields, "repaired_opacity_values")) {
                ++repair_warnings;
                EXPECT_EQ(find_field<std::int64_t>(
                              warning.fields,
                              "repaired_opacity_values"),
                          1);
            }
        }
        EXPECT_EQ(discard_warnings, 1u);
        EXPECT_EQ(repair_warnings, 1u);
    }

    TEST_F(PlyErrorTaxonomyTest, RejectsNaNOpacity) {
        const fs::path input = path("nan_opacity.ply");
        std::string body;
        append_gaussian_row(body, 1.0f, -2.0f,
                            std::numeric_limits<float>::quiet_NaN(), 1.0f);
        write_binary_file(input, make_binary_header(1, gaussian_properties_with_dc()), body);

        const auto result = lfs::io::load_ply(input, cpu_splat_load_options());

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::DataLoss);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "invalid_rows"), 1);
        EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "non_finite_values"), 1);
    }

    TEST_F(PlyErrorTaxonomyTest, RejectsNonFiniteGaussianFieldsExceptOpacityInfinity) {
        struct Case {
            std::string_view filename;
            std::array<float, 14> row;
        };
        const auto inf = std::numeric_limits<float>::infinity();
        const std::array<Case, 4> cases{
            Case{"non_finite_position.ply",
                 {inf, 2.0f, 3.0f, -2.0f, -2.0f, -2.0f, 0.25f,
                  1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
            Case{"non_finite_scale.ply",
                 {1.0f, 2.0f, 3.0f, -inf, -2.0f, -2.0f, 0.25f,
                  1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
            Case{"non_finite_rotation.ply",
                 {1.0f, 2.0f, 3.0f, -2.0f, -2.0f, -2.0f, 0.25f,
                  inf, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}},
            Case{"non_finite_sh.ply",
                 {1.0f, 2.0f, 3.0f, -2.0f, -2.0f, -2.0f, 0.25f,
                  1.0f, 0.0f, 0.0f, 0.0f, inf, 0.0f, 0.0f}},
        };

        for (const auto& test_case : cases) {
            SCOPED_TRACE(test_case.filename);
            const fs::path input = path(test_case.filename);
            std::string body;
            append_row(body, test_case.row);
            write_binary_file(input, make_binary_header(1, gaussian_properties_with_dc()), body);

            const auto result = lfs::io::load_ply(input, cpu_splat_load_options());

            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::DataLoss);
            EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "invalid_rows"), 1);
            EXPECT_EQ(find_error_field<std::int64_t>(result.error(), "non_finite_values"), 1);
        }
    }

    TEST_F(PlyErrorTaxonomyTest, ExportImportOfRepairedOpacityRemainsFiniteAndOpaque) {
        const fs::path input = path("export_import_positive_infinite_opacity_input.ply");
        const fs::path exported = path("export_import_positive_infinite_opacity_output.ply");
        std::string body;
        append_gaussian_row(body, 1.0f, -2.0f,
                            std::numeric_limits<float>::infinity(), 1.0f);
        write_binary_file(input, make_binary_header(1, gaussian_properties_with_dc()), body);

        auto loaded = lfs::io::load_ply(input, cpu_splat_load_options());
        ASSERT_TRUE(loaded.has_value()) << lfs::format_for_developer(loaded.error());
        const std::vector<float> repaired_opacity = opacity_values(loaded->value);
        ASSERT_EQ(repaired_opacity.size(), 1u);
        ASSERT_TRUE(std::isfinite(repaired_opacity[0]));

        const auto saved = lfs::io::save_ply(
            loaded->value, {.output_path = exported, .binary = true});
        ASSERT_TRUE(saved.has_value()) << saved.error().format();

        auto reloaded = lfs::io::load_ply(exported, cpu_splat_load_options());
        ASSERT_TRUE(reloaded.has_value()) << lfs::format_for_developer(reloaded.error());
        const std::vector<float> roundtrip_opacity = opacity_values(reloaded->value);
        ASSERT_EQ(roundtrip_opacity.size(), 1u);
        EXPECT_TRUE(std::isfinite(roundtrip_opacity[0]));
        EXPECT_NEAR(sigmoid(roundtrip_opacity[0]), 1.0f, 1.0e-6f);
        EXPECT_NEAR(sigmoid(roundtrip_opacity[0]), sigmoid(repaired_opacity[0]), 1.0e-7f);
    }

    TEST_F(PlyErrorTaxonomyTest, CancellationReturnsCancelled) {
        const fs::path input = path("cancelled.ply");
        write_binary_file(input, "not a PLY header\n");
        lfs::io::LoadOptions options;
        options.cancel_requested = [] { return true; };

        const auto result = lfs::io::load_ply(input, options);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::Cancelled);
    }

    TEST_F(PlyErrorTaxonomyTest, TruncatedBodyReportsExactlyOnceAtLoaderOwnerBoundary) {
        const fs::path input = path("owner_log_truncated.ply");
        std::string body;
        append_row(body, std::array<float, 11>{
                             1.0f, 2.0f, 3.0f,
                             -2.0f, -2.0f, -2.0f, 0.25f,
                             1.0f, 0.0f, 0.0f, 0.0f});
        write_binary_file(input, make_binary_header(2, kGaussianProperties), body);

        std::atomic<size_t> failure_logs{0};
        const LogHandlerGuard handler(
            [&](const lfs::core::LogLevel level, const lfs::core::SourceSite&,
                const std::string_view) {
                if (is_failure_log_level(level)) {
                    failure_logs.fetch_add(1, std::memory_order_relaxed);
                }
            });

        lfs::io::PLYLoader loader;
        const auto result = loader.load(input);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, lfs::io::ErrorCode::CORRUPTED_DATA);
        EXPECT_EQ(failure_logs.load(std::memory_order_relaxed), 1u);
    }

    TEST_F(PlyErrorTaxonomyTest, HeaderStructuralMalformationsReturnInvalidArgument) {
        struct Case {
            std::string description;
            std::string header;
            std::vector<std::pair<std::string, std::int64_t>> integer_fields;
            std::vector<std::pair<std::string, std::string>> string_fields;
        };

        const auto header_with_properties = [](const std::string_view properties) {
            return make_binary_header(1, properties);
        };
        const std::vector<Case> cases{
            {"duplicate format",
             "ply\nformat binary_little_endian 1.0\nformat binary_little_endian 1.0\n"
             "element vertex 1\nproperty float x\nend_header\n"},
            {"element before format",
             "ply\nelement vertex 1\nformat binary_little_endian 1.0\n"
             "property float x\nend_header\n"},
            {"duplicate vertex element",
             "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
             "element vertex 1\nproperty float x\nend_header\n"},
            {"property trailing text", header_with_properties("property float x trailing\n")},
            {"invalid property name",
             header_with_properties(std::string("property float invalid\x01name\n")),
             {},
             {{"property_name", std::string("invalid\x01name")}}},
            {"duplicate property name",
             header_with_properties("property float x\nproperty float x\n"),
             {},
             {{"property_name", "x"}}},
            {"unparseable f_dc suffix",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float f_dc_bad\n"),
             {{"max_exclusive", 48}},
             {{"property_name", "f_dc_bad"}}},
            {"out-of-range f_rest suffix",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float f_rest_999\n"),
             {{"max_exclusive", 135}},
             {{"property_name", "f_rest_999"}}},
            {"unparseable scale suffix",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float scale_bad\n"),
             {},
             {{"property_name", "scale_bad"}}},
            {"out-of-range rotation suffix",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float rot_4\n"),
             {},
             {{"property_name", "rot_4"}}},
            {"recognized property with wrong type",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property uchar opacity\n"),
             {},
             {{"property_name", "opacity"}, {"property_type", "uchar"}}},
            {"incomplete scale triplet",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float scale_0\nproperty float scale_1\n"),
             {{"scale_properties_present", 2}}},
            {"incomplete rotation quad",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float rot_0\nproperty float rot_1\n"
                                    "property float rot_2\n"),
             {{"rotation_properties_present", 3}}},
            {"sparse f_dc indices",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float f_dc_0\nproperty float f_dc_5\n"),
             {{"missing_index", 1}, {"dc_count", 6}}},
            {"f_dc count not divisible by three",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float f_dc_0\n"),
             {{"dc_count", 1}}},
            {"f_rest count not divisible by three",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float f_rest_0\n"),
             {{"rest_count", 1}}},
            {"incomplete SH band",
             header_with_properties("property float x\nproperty float y\nproperty float z\n"
                                    "property float f_rest_0\nproperty float f_rest_1\n"
                                    "property float f_rest_2\nproperty float f_rest_3\n"
                                    "property float f_rest_4\nproperty float f_rest_5\n"),
             {{"rest_count", 6}, {"coefficients_per_channel", 2}, {"candidate_root", 1}}},
        };

        size_t case_index = 0;
        for (const auto& test_case : cases) {
            SCOPED_TRACE(test_case.description);
            const fs::path input = path(std::format("structural_{}.ply", case_index++));
            write_binary_file(input, test_case.header, std::string(600, '\0'));

            const auto result = lfs::io::load_ply(input);

            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
            for (const auto& [key, expected] : test_case.integer_fields) {
                EXPECT_EQ(find_error_field<std::int64_t>(result.error(), key), expected);
            }
            for (const auto& [key, expected] : test_case.string_fields) {
                EXPECT_EQ(find_error_field<std::string>(result.error(), key), expected);
            }
        }
    }

    TEST_F(PlyErrorTaxonomyTest, UnsupportedSchemaVariantsReturnUnsupported) {
        struct Case {
            std::string_view description;
            std::string header;
            std::optional<std::string> observed_format;
        };
        const std::array<Case, 3> cases{
            Case{"ASCII format",
                 "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n",
                 "format ascii 1.0"},
            Case{"big-endian format",
                 "ply\nformat binary_big_endian 1.0\nelement vertex 1\n"
                 "property float x\nend_header\n",
                 "format binary_big_endian 1.0"},
            Case{"list property",
                 "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                 "property list uchar float x\nend_header\n",
                 std::nullopt},
        };

        size_t case_index = 0;
        for (const auto& test_case : cases) {
            SCOPED_TRACE(test_case.description);
            const fs::path input = path(std::format("unsupported_{}.ply", case_index++));
            write_binary_file(input, test_case.header);

            const auto result = lfs::io::load_ply(input);

            ASSERT_FALSE(result.has_value());
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::Unsupported);
            if (test_case.observed_format) {
                EXPECT_EQ(find_error_field<std::string>(result.error(), "observed_format"),
                          test_case.observed_format);
            }
        }
    }

    TEST_F(PlyErrorTaxonomyTest, ZeroVertexPointCloudReturnsLegacyDataLoss) {
        const fs::path input = path("point_cloud_zero_vertices.ply");
        write_binary_file(input, make_binary_header(
                                     0, "property float x\nproperty float y\nproperty float z\n"));

        expect_point_cloud_failure(input, "at least one vertex");
    }

    TEST_F(PlyErrorTaxonomyTest, TruncatedPointCloudBodyReturnsLegacyDataLoss) {
        const fs::path input = path("point_cloud_truncated.ply");
        std::string body;
        for (int row = 0; row < 10; ++row) {
            append_row(body, std::array<float, 3>{1.0f, 2.0f, 3.0f});
        }
        write_binary_file(input,
                          make_binary_header(
                              1000, "property float x\nproperty float y\nproperty float z\n"),
                          body);

        expect_point_cloud_failure(input, "holds 10 of 1000 rows");
    }

    TEST_F(PlyErrorTaxonomyTest, OversizedPointCloudCountFailsWithoutReadingTheBody) {
        const fs::path input = path("point_cloud_oversized.ply");
        std::string body;
        append_row(body, std::array<float, 3>{1.0f, 2.0f, 3.0f});
        write_binary_file(input,
                          make_binary_header(
                              size_t{1} << 62, "property float x\nproperty float y\nproperty float z\n"),
                          body);

        const auto start = std::chrono::steady_clock::now();
        expect_point_cloud_failure(input, "exceeds maximum supported limit");
        EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
    }

    TEST_F(PlyErrorTaxonomyTest, NonFinitePointCloudPositionReturnsLegacyDataLoss) {
        const fs::path input = path("point_cloud_non_finite_position.ply");
        std::string body;
        append_row(body, std::array<float, 3>{
                             std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f});
        write_binary_file(input,
                          make_binary_header(
                              1, "property float x\nproperty float y\nproperty float z\n"),
                          body);

        expect_point_cloud_failure(input, "flat_index=0");
    }

    TEST_F(PlyErrorTaxonomyTest, NonFinitePointCloudFloatColorReturnsLegacyDataLoss) {
        const fs::path input = path("point_cloud_non_finite_color.ply");
        std::string body;
        append_row(body, std::array<float, 6>{
                             1.0f, 2.0f, 3.0f,
                             std::numeric_limits<float>::quiet_NaN(), 0.5f, 1.0f});
        write_binary_file(input,
                          make_binary_header(
                              1, "property float x\nproperty float y\nproperty float z\n"
                                 "property float red\nproperty float green\nproperty float blue\n"),
                          body);

        expect_point_cloud_failure(input, "flat_index=0");
    }

    TEST_F(PlyErrorTaxonomyTest, NonFinitePointCloudNormalReturnsLegacyDataLoss) {
        const fs::path input = path("point_cloud_non_finite_normal.ply");
        std::string body;
        append_row(body, std::array<float, 6>{
                             1.0f, 2.0f, 3.0f,
                             std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f});
        write_binary_file(input,
                          make_binary_header(
                              1, "property float x\nproperty float y\nproperty float z\n"
                                 "property float nx\nproperty float ny\nproperty float nz\n"),
                          body);

        expect_point_cloud_failure(input, "flat_index=0");
    }

    TEST_F(PlyErrorTaxonomyTest, HostileHeaderDoesNotEmitTensorContractViolation) {
        const fs::path input = path("duplicate_format_no_contract_report.ply");
        write_binary_file(
            input,
            "ply\nformat binary_little_endian 1.0\nformat binary_little_endian 1.0\n"
            "element vertex 1\nproperty float x\nend_header\n");
        std::atomic<bool> saw_tensor_contract{false};
        const LogHandlerGuard handler(
            [&](const lfs::core::LogLevel, const lfs::core::SourceSite&,
                const std::string_view message) {
                if (message.contains("tensor contract violation")) {
                    saw_tensor_contract.store(true, std::memory_order_relaxed);
                }
            });

        const auto result = lfs::io::load_ply(input);

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
        EXPECT_FALSE(saw_tensor_contract.load(std::memory_order_relaxed));
    }

    TEST_F(PlyErrorTaxonomyTest, DeterministicHeaderTruncationNeverSucceedsOrReturnsInternal) {
        std::string full_bytes = make_binary_header(3, kGaussianProperties);
        const std::array<float, 11> row{
            1.0f, 2.0f, 3.0f,
            -2.0f, -2.0f, -2.0f, 0.25f,
            1.0f, 0.0f, 0.0f, 0.0f};
        append_row(full_bytes, row);
        append_row(full_bytes, row);
        append_row(full_bytes, row);

        std::mt19937 random(12345u);
        std::uniform_int_distribution<size_t> truncation_length(0, full_bytes.size() - 1);
        for (size_t iteration = 0; iteration < 200; ++iteration) {
            SCOPED_TRACE(iteration);
            const fs::path input = path(std::format("truncated_fuzz_{}.ply", iteration));
            const size_t length = truncation_length(random);
            write_binary_file(input, std::string_view(full_bytes).substr(0, length));

            const auto result = lfs::io::load_ply(input);

            ASSERT_FALSE(result.has_value());
            const lfs::ErrorCode code = result.error().code();
            EXPECT_TRUE(code == lfs::ErrorCode::DataLoss ||
                        code == lfs::ErrorCode::InvalidArgument ||
                        code == lfs::ErrorCode::Unsupported ||
                        code == lfs::ErrorCode::ResourceExhausted)
                << "unexpected code " << static_cast<int>(code)
                << " for truncation length " << length;
        }
    }

} // namespace

TEST_F(PlyErrorTaxonomyTest, ExportRepairsInfiniteOpacityWithoutChangingSourceOrAllocatingVram) {
    using namespace lfs::core;
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> original{inf, -inf, 16.85f, -30.0f};
    for (const auto device : {Device::CPU, Device::CUDA}) {
        for (const bool binary : {true, false}) {
            PointCloud pc;
            pc.means = Tensor::zeros({4, 3}, device);
            pc.opacity = Tensor::from_vector(original, {4, 1}, device);
            const auto output = path("infinite_export.ply");
            const auto allocations_before = alloc_counter::snapshot();
            const auto saved = lfs::io::save_ply(pc, {.output_path = output, .binary = binary});
            ASSERT_TRUE(saved.has_value()) << saved.error().format();
            EXPECT_EQ(alloc_counter::delta_since(allocations_before), 0u)
                << "Opacity repair must not allocate VRAM, including transient driver allocations";
            const auto unchanged = pc.opacity.cpu().to_vector();
            EXPECT_EQ(unchanged, original);
            // Inspect the serialized values, without relying on the importer's repair.
            std::ifstream stream(output, std::ios::binary);
            std::string line;
            size_t columns = 0, opacity_column = 0;
            while (std::getline(stream, line) && line != "end_header") {
                if (line.starts_with("property ")) {
                    if (line == "property float opacity")
                        opacity_column = columns;
                    ++columns;
                }
            }
            ASSERT_GT(columns, opacity_column);
            for (size_t row = 0; row < original.size(); ++row) {
                float value = 0.0f;
                for (size_t col = 0; col < columns; ++col) {
                    if (binary)
                        stream.read(reinterpret_cast<char*>(&value), sizeof(value));
                    else
                        stream >> value;
                    ASSERT_TRUE(stream.good());
                    if (col == opacity_column) {
                        ASSERT_TRUE(std::isfinite(value));
                        EXPECT_NEAR(value, row < 2 ? std::copysign(20.0f, original[row]) : original[row], 1e-5f);
                    }
                }
            }
        }
    }
}

TEST_F(PlyErrorTaxonomyTest, ExportStillRejectsNaNOpacityAndInfinitePositions) {
    using namespace lfs::core;
    for (const bool bad_opacity : {true, false}) {
        PointCloud pc;
        pc.means = Tensor::zeros({1, 3}, Device::CPU);
        pc.opacity = Tensor::from_vector(std::vector<float>{std::numeric_limits<float>::infinity()}, {1, 1}, Device::CPU);
        if (bad_opacity)
            pc.opacity.ptr<float>()[0] = std::numeric_limits<float>::quiet_NaN();
        else
            pc.means.ptr<float>()[0] = std::numeric_limits<float>::infinity();
        const auto output = path("invalid_export.ply");
        const auto saved = lfs::io::save_ply(pc, {.output_path = output, .binary = true});
        ASSERT_FALSE(saved.has_value());
        EXPECT_NE(saved.error().format().find(bad_opacity ? "PointCloud.opacity" : "PointCloud.means"), std::string::npos);
        EXPECT_FALSE(fs::exists(output));
    }
}

TEST_F(PlyErrorTaxonomyTest, ExportSupportsLongLegalFileName) {
    using namespace lfs::core;
    PointCloud pc;
    pc.means = Tensor::zeros({1, 3}, Device::CPU);
    pc.opacity = Tensor::zeros({1, 1}, Device::CPU);

    for (const bool binary : {true, false}) {
        const auto output = path(std::string(250, binary ? 'b' : 'a') + ".ply");
        const auto saved = lfs::io::save_ply(pc, {.output_path = output, .binary = binary});
        ASSERT_TRUE(saved.has_value()) << saved.error().format();
        EXPECT_TRUE(lfs::core::native_fs::exists(output));
        EXPECT_GT(lfs::core::native_fs::file_size(output), 0u);
    }
}

TEST_F(PlyErrorTaxonomyTest, SplatExportRepairsOpacityAfterDeletedRowFiltering) {
    using namespace lfs::core;
    std::string body;
    for (int i = 0; i < 4; ++i)
        append_gaussian_row(body, float(i), -2.0f, 0.0f, 1.0f);
    const auto input = path("splat_export_input.ply");
    write_binary_file(input, make_binary_header(4, gaussian_properties_with_dc()), body);
    auto loaded = lfs::io::load_ply(input, cpu_splat_load_options());
    ASSERT_TRUE(loaded.has_value());
    auto& splat = loaded->value;
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> original{inf, -inf, 16.85f, std::numeric_limits<float>::quiet_NaN()};
    splat.opacity_raw() = Tensor::from_vector(original, {4, 1}, Device::CPU);
    splat.deleted() = Tensor::from_vector(std::vector<bool>{false, false, false, true}, {4}, Device::CPU);
    const auto output = path("splat_export_output.ply");
    const auto saved = lfs::io::save_ply(splat, {.output_path = output, .binary = true});
    ASSERT_TRUE(saved.has_value()) << saved.error().format();
    auto roundtrip = lfs::io::load_ply(output, cpu_splat_load_options());
    ASSERT_TRUE(roundtrip.has_value()) << lfs::format_for_developer(roundtrip.error());
    const auto values = opacity_values(roundtrip->value);
    ASSERT_EQ(values.size(), 3u);
    EXPECT_NEAR(values[0], 20.0f, 1e-5f);
    EXPECT_NEAR(values[1], -20.0f, 1e-5f);
    EXPECT_NEAR(values[2], 16.85f, 1e-5f);
    const auto unchanged = splat.opacity_raw().to_vector();
    EXPECT_EQ(unchanged[0], inf);
    EXPECT_EQ(unchanged[1], -inf);
    EXPECT_FLOAT_EQ(unchanged[2], original[2]);
    EXPECT_TRUE(std::isnan(unchanged[3]));
}

namespace {
    // Properties are written individually so the fixture does not share the reader's packing assumptions.
    class PlyPropertyOrderTest : public PlyErrorTaxonomyTest,
                                 public ::testing::WithParamInterface<std::tuple<int, int, int, int>> {
    protected:
        template <typename T>
        static void write_scalar(std::ofstream& out, T value, int encoding) {
            if (encoding == 0) {
                out << +value << ' ';
                return;
            }
            std::array<char, sizeof(T)> bytes;
            std::memcpy(bytes.data(), &value, sizeof(T));
            if ((encoding == 2) != (std::endian::native == std::endian::big))
                std::reverse(bytes.begin(), bytes.end());
            out.write(bytes.data(), bytes.size());
        }
    };

    TEST_P(PlyPropertyOrderTest, NamedFieldsPreservePositionsColorsAndNormals) {
        const auto [encoding, order, position_type, color_type] = GetParam();
        const std::array<std::string, 3> encodings{"ascii", "binary_little_endian", "binary_big_endian"};
        const std::array<std::string, 4> position_types{"float", "double", "int", "uchar"};
        const std::array<std::string, 4> color_types{"uchar", "float", "char", "double"};
        const std::array<std::string, 10> names{"x", "y", "z", "red", "green", "blue", "nx", "ny", "nz", "confidence"};
        const std::array<std::array<int, 10>, 4> orders{{
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
            {3, 0, 5, 2, 4, 1, 8, 6, 7, 9},
            {2, 1, 0, 3, 4, 5, 7, 8, 6, 9},
            {0, 1, 2, 5, 3, 4, 6, 7, 8, 9},
        }};
        const auto input = path("named_properties.ply");
        {
            std::ofstream out(input, std::ios::binary);
            out << "ply\nformat " << encodings[encoding] << " 1.0\nelement vertex 4\n";
            for (int p : orders[order]) {
                if (p >= 3 && p <= 5 && color_type >= 4)
                    continue;
                const auto type = p < 3   ? position_types[position_type]
                                  : p < 6 ? color_types[color_type]
                                  : p < 9 ? "double"
                                          : "uchar";
                out << "property " << type << ' ' << names[p] << '\n';
            }
            out << "end_header\n";
            for (int row = 0; row < 4; ++row) {
                for (int p : orders[order]) {
                    const int value = 1 + row * 10 + p;
                    if (p < 3) {
                        switch (position_type) {
                        case 0: write_scalar(out, float(value), encoding); break;
                        case 1: write_scalar(out, double(value), encoding); break;
                        case 2: write_scalar(out, int32_t(value), encoding); break;
                        case 3: write_scalar(out, uint8_t(value), encoding); break;
                        }
                    } else if (p < 6) {
                        switch (color_type) {
                        case 0: write_scalar(out, uint8_t(value), encoding); break;
                        case 1: write_scalar(out, float(p - 3) * 0.5f, encoding); break;
                        case 2: write_scalar(out, int8_t(value), encoding); break;
                        case 3: write_scalar(out, double(value), encoding); break;
                        }
                    } else if (p < 9) {
                        write_scalar(out, double(value), encoding);
                    } else {
                        write_scalar(out, uint8_t(value), encoding);
                    }
                }
                if (encoding == 0)
                    out << '\n';
            }
        }
        auto check = [&](const lfs::core::PointCloud& cloud, bool simple) {
            const auto means = cloud.means.cpu().to_vector();
            const auto colors = cloud.colors.cpu().to_vector();
            ASSERT_EQ(means.size(), 12);
            ASSERT_EQ(colors.size(), 12);
            for (int row = 0; row < 4; ++row) {
                for (int axis = 0; axis < 3; ++axis) {
                    EXPECT_EQ(means[row * 3 + axis], 1 + row * 10 + axis);
                    const int expected = color_type == 1                                  ? (axis == 0 ? 0 : axis == 1 ? 127
                                                                                                                       : 255)
                                         : color_type == 0 || (simple && color_type == 2) ? 4 + row * 10 + axis
                                                                                          : 255;
                    EXPECT_EQ(colors[row * 3 + axis], expected);
                }
            }
            if (!simple) {
                const auto normals = cloud.normals.cpu().to_vector();
                ASSERT_EQ(normals.size(), 12);
                for (int i = 0; i < 12; ++i)
                    EXPECT_EQ(normals[i], 7 + (i / 3) * 10 + i % 3);
            }
        };
        check(lfs::io::load_simple_ply_point_cloud(input, {}), true);
        if (position_type < 2) {
            const auto cloud = lfs::io::load_ply_point_cloud(input, {});
            ASSERT_TRUE(cloud.has_value()) << cloud.error();
            check(*cloud, false);
        }
    }

    INSTANTIATE_TEST_SUITE_P(EncodingsAndTypes, PlyPropertyOrderTest,
                             ::testing::Combine(::testing::Range(0, 3), ::testing::Range(0, 4),
                                                ::testing::Range(0, 4), ::testing::Range(0, 5)));

    TEST(PlyAntialiasedMetadataTest, ExportAndImportRenderModeComments) {
        static std::atomic_uint64_t seq = 0;
        const fs::path dir = fs::temp_directory_path() /
                             std::format("lfs_ply_aa_test_{}_{}",
                                         std::chrono::steady_clock::now().time_since_epoch().count(),
                                         seq++);
        fs::create_directories(dir);
        struct Cleanup {
            fs::path path;
            ~Cleanup() {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
        } cleanup{dir};

        auto make_splat = [](const bool antialiased) {
            using namespace lfs::core;
            auto means = Tensor::zeros({2, 3}, Device::CUDA, DataType::Float32);
            auto sh0 = Tensor::zeros({2, 1, 3}, Device::CUDA, DataType::Float32);
            auto shN = Tensor::zeros({2, 0, 3}, Device::CUDA, DataType::Float32);
            auto scaling = Tensor::zeros({2, 3}, Device::CUDA, DataType::Float32);
            auto rotation = Tensor::from_vector(
                std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0}, {2, 4}, Device::CUDA);
            auto opacity = Tensor::zeros({2, 1}, Device::CUDA, DataType::Float32);
            SplatData splat(0, means, sh0, shN, scaling, rotation, opacity, 1.0f);
            splat.set_antialiased(antialiased);
            return splat;
        };

        auto read_header = [](const fs::path& p) {
            std::ifstream in(p, std::ios::binary);
            std::string line, hdr;
            while (std::getline(in, line)) {
                hdr += line;
                hdr += '\n';
                if (line == "end_header" || line == "end_header\r")
                    break;
            }
            return hdr;
        };

        // 1. Binary export of mip-trained splat writes `comment SplatRenderMode: mip` and round-trips.
        const fs::path mip_bin = dir / "mip_bin.ply";
        ASSERT_TRUE(lfs::io::save_ply(make_splat(true), {.output_path = mip_bin, .binary = true}).has_value());
        const std::string mip_hdr = read_header(mip_bin);
        EXPECT_NE(mip_hdr.find("comment SplatRenderMode: mip\n"), std::string::npos) << mip_hdr;
        auto loaded_mip = lfs::io::load_ply(mip_bin);
        ASSERT_TRUE(loaded_mip.has_value()) << loaded_mip.error().detail();
        EXPECT_TRUE(loaded_mip->value.is_antialiased());

        // 2. Binary export of non-mip splat omits SplatRenderMode comment and loads as false.
        const fs::path def_bin = dir / "default_bin.ply";
        ASSERT_TRUE(lfs::io::save_ply(make_splat(false), {.output_path = def_bin, .binary = true}).has_value());
        const std::string def_hdr = read_header(def_bin);
        EXPECT_EQ(def_hdr.find("SplatRenderMode"), std::string::npos) << def_hdr;
        auto loaded_def = lfs::io::load_ply(def_bin);
        ASSERT_TRUE(loaded_def.has_value()) << loaded_def.error().detail();
        EXPECT_FALSE(loaded_def->value.is_antialiased());

        // 3. ASCII export writes `comment SplatRenderMode: mip` iff antialiased.
        const fs::path mip_ascii = dir / "mip_ascii.ply";
        const fs::path def_ascii = dir / "def_ascii.ply";
        ASSERT_TRUE(lfs::io::save_ply(make_splat(true), {.output_path = mip_ascii, .binary = false}).has_value());
        ASSERT_TRUE(lfs::io::save_ply(make_splat(false), {.output_path = def_ascii, .binary = false}).has_value());
        EXPECT_NE(read_header(mip_ascii).find("comment SplatRenderMode: mip\n"), std::string::npos);
        EXPECT_EQ(read_header(def_ascii).find("SplatRenderMode"), std::string::npos);

        // 4. Explicit PlySaveOptions::antialiased override takes precedence over SplatData flag.
        const fs::path override_on = dir / "override_on.ply";
        const fs::path override_off = dir / "override_off.ply";
        ASSERT_TRUE(lfs::io::save_ply(make_splat(false), {.output_path = override_on, .antialiased = true}).has_value());
        ASSERT_TRUE(lfs::io::save_ply(make_splat(true), {.output_path = override_off, .antialiased = false}).has_value());
        EXPECT_NE(read_header(override_on).find("comment SplatRenderMode: mip\n"), std::string::npos);
        EXPECT_EQ(read_header(override_off).find("SplatRenderMode"), std::string::npos);

        // 5. Standard SplatRenderMode comment parsing (case-insensitive, last-comment-wins, unknown ignored).
        auto write_comment_ply = [&](const std::string& name, const std::string& comments) {
            const fs::path path = dir / name;
            std::string bytes = std::format(
                "ply\n"
                "format binary_little_endian 1.0\n"
                "{}"
                "element vertex 1\n"
                "{}"
                "end_header\n",
                comments, kGaussianProperties);
            append_row<11>(bytes, {0, 0, 0, -2, -2, -2, 0, 1, 0, 0, 0});
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            return path;
        };

        const std::array<std::pair<std::string, bool>, 7> cases = {{
            {"comment SplatRenderMode: mip\n", true},
            {"comment splatrendermode : MIP\n", true},
            {"comment SplatRenderMode: default\n", false},
            {"comment SplatRenderMode: 2dgs\n", false},
            {"comment SplatRenderMode: mip\ncomment SplatRenderMode: default\n", false},
            {"comment SplatRenderMode: default\ncomment SplatRenderMode: mip\n", true},
            {"comment SplatRenderMode: mip\ncomment SplatRenderMode: unknown\n", true},
        }};
        for (size_t i = 0; i < cases.size(); ++i) {
            SCOPED_TRACE(cases[i].first);
            const auto path = write_comment_ply(std::format("case_{}.ply", i), cases[i].first);
            auto loaded = lfs::io::load_ply(path);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().detail();
            EXPECT_EQ(loaded->value.is_antialiased(), cases[i].second);
        }
    }
} // namespace
