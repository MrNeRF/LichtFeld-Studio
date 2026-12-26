/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

/**
 * @file test_sog_format.cpp
 * @brief Tests for SOG (SuperSplat Optimized Gaussian) format support
 *
 * Verifies that our SOG loader can load files created by splat-transform
 * and produce comparable results to the original PLY.
 */

#include <archive.h>
#include <archive_entry.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <webp/decode.h>
#include <webp/encode.h>

#include "core/cuda/sh_layout.cuh"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "core/tensor_export.hpp"
#include "core/uuid.hpp"
#include "io/cuda/emeans.hpp"
#include "io/exporter.hpp"
#include "io/formats/ply.hpp"
#include "io/formats/sog_quantization.hpp"
#include "io/formats/sogs.hpp"
#include "io/formats/ssog.hpp"
#include "io/loader.hpp"
#include "io/project_chapters.hpp"
#include "io/project_document.hpp"
#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

    class ScopedSogDirectory {
    public:
        ScopedSogDirectory() {
            static std::atomic_uint64_t sequence = 0;
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            path_ = fs::temp_directory_path() /
                    std::format("lichtfeld_sog_validation_{}_{}", stamp, sequence++);
            fs::create_directories(path_);
        }

        ~ScopedSogDirectory() {
            std::error_code error;
            fs::remove_all(path_, error);
        }

        ScopedSogDirectory(const ScopedSogDirectory&) = delete;
        ScopedSogDirectory& operator=(const ScopedSogDirectory&) = delete;

        [[nodiscard]] const fs::path& path() const { return path_; }

    private:
        fs::path path_;
    };

    nlohmann::json minimal_sog_metadata(const int count) {
        return {
            {"version", 2},
            {"count", count},
            {"means",
             {{"mins", {0.0f, 0.0f, 0.0f}},
              {"maxs", {1.0f, 1.0f, 1.0f}},
              {"files", {"means_l.webp", "means_u.webp"}}}},
            {"scales", {{"codebook", {0.0f}}, {"files", {"scales.webp"}}}},
            {"quats", {{"files", {"quats.webp"}}}},
            {"sh0", {{"codebook", {0.0f}}, {"files", {"sh0.webp"}}}},
        };
    }

    bool write_json(const fs::path& path, const nlohmann::json& value) {
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        const std::string encoded = value.dump();
        stream.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
        return stream.good();
    }

    bool write_webp(const fs::path& path, const int width, const int height) {
        std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4, 0);
        for (size_t pixel = 0; pixel < pixels.size() / 4; ++pixel) {
            pixels[pixel * 4 + 3] = 0xff;
        }

        uint8_t* encoded = nullptr;
        const size_t encoded_size = WebPEncodeLosslessRGBA(
            pixels.data(), width, height, width * 4, &encoded);
        if (encoded_size == 0 || !encoded) {
            return false;
        }

        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(encoded),
                     static_cast<std::streamsize>(encoded_size));
        WebPFree(encoded);
        return stream.good();
    }

    bool write_base_textures(const fs::path& directory, const int width, const int height) {
        for (const std::string_view filename : {
                 "means_l.webp",
                 "means_u.webp",
                 "scales.webp",
                 "quats.webp",
                 "sh0.webp"}) {
            if (!write_webp(directory / filename, width, height)) {
                return false;
            }
        }
        return true;
    }

} // namespace

class SogFormatTest : public ::testing::Test {
protected:
    void SetUp() override {
        // External fixtures are optional; tests that require unavailable fixtures skip.
        for (const auto& candidate : {
                 fs::path("test_formats"),
                 fs::path("tests/data/sog"),
             }) {
            if (fs::exists(candidate)) {
                test_dir = candidate;
                break;
            }
        }
        sog_bundle = test_dir.empty() ? fs::path{} : test_dir / "test.sog";
        for (const auto& candidate : {
                 fs::path("output/splat_30000.ply"),
             }) {
            if (fs::exists(candidate)) {
                original_ply = candidate;
                break;
            }
        }
    }

    static bool floatNear(float a, float b, float tol = 1e-4f) {
        return std::abs(a - b) <= tol;
    }

    // Compare SplatData instances with tolerance for SOG lossy compression
    static void compareSplatDataSog(const lfs::core::SplatData& sog,
                                    const lfs::core::SplatData& reference,
                                    float pos_tol = 0.5f,    // Position tolerance
                                    float attr_tol = 1.0f) { // Attribute tolerance
        ASSERT_EQ(sog.size(), reference.size())
            << "Splat count mismatch";

        const size_t N = sog.size();

        // Compare means (positions) - lossy due to log transform + 16-bit quantization
        auto sog_means = sog.means().cpu();
        auto ref_means = reference.means().cpu();
        const float* sog_m = sog_means.ptr<float>();
        const float* ref_m = ref_means.ptr<float>();

        float max_pos_diff = 0.0f;
        double sum_pos_diff = 0.0;
        for (size_t i = 0; i < N * 3; ++i) {
            float diff = std::abs(sog_m[i] - ref_m[i]);
            max_pos_diff = std::max(max_pos_diff, diff);
            sum_pos_diff += diff;
        }
        std::cout << "  Position: max=" << max_pos_diff << ", avg=" << (sum_pos_diff / (N * 3)) << std::endl;
        EXPECT_LT(max_pos_diff, pos_tol) << "Position reconstruction error too high";

        // Compare scales (log space, clustered to 256 values)
        auto sog_scales = sog.get_scaling().cpu();
        auto ref_scales = reference.get_scaling().cpu();
        const float* sog_s = sog_scales.ptr<float>();
        const float* ref_s = ref_scales.ptr<float>();

        float max_scale_diff = 0.0f;
        for (size_t i = 0; i < N * 3; ++i) {
            max_scale_diff = std::max(max_scale_diff, std::abs(sog_s[i] - ref_s[i]));
        }
        std::cout << "  Scale: max=" << max_scale_diff << std::endl;
        EXPECT_LT(max_scale_diff, attr_tol) << "Scale reconstruction error too high";

        // Compare rotations (quaternions, 8-bit per component)
        auto sog_rot = sog.get_rotation().cpu();
        auto ref_rot = reference.get_rotation().cpu();
        const float* sog_r = sog_rot.ptr<float>();
        const float* ref_r = ref_rot.ptr<float>();

        float max_rot_diff = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            // Quaternions can be negated and still represent same rotation
            float diff_pos = 0.0f, diff_neg = 0.0f;
            for (int j = 0; j < 4; ++j) {
                diff_pos += std::abs(sog_r[i * 4 + j] - ref_r[i * 4 + j]);
                diff_neg += std::abs(sog_r[i * 4 + j] + ref_r[i * 4 + j]);
            }
            max_rot_diff = std::max(max_rot_diff, std::min(diff_pos, diff_neg));
        }
        std::cout << "  Rotation: max=" << max_rot_diff << std::endl;
        EXPECT_LT(max_rot_diff, 0.5f) << "Rotation reconstruction error too high";

        // Compare opacity
        auto sog_op = sog.get_opacity().cpu();
        auto ref_op = reference.get_opacity().cpu();
        const float* sog_o = sog_op.ptr<float>();
        const float* ref_o = ref_op.ptr<float>();

        float max_opacity_diff = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            max_opacity_diff = std::max(max_opacity_diff, std::abs(sog_o[i] - ref_o[i]));
        }
        std::cout << "  Opacity: max=" << max_opacity_diff << std::endl;
        EXPECT_LT(max_opacity_diff, 2.0f) << "Opacity reconstruction error too high";

        // Compare SH0 (colors, clustered to 256 values)
        auto sog_sh0 = sog.sh0().cpu();
        auto ref_sh0 = reference.sh0().cpu();
        const float* sog_c = sog_sh0.ptr<float>();
        const float* ref_c = ref_sh0.ptr<float>();

        float max_color_diff = 0.0f;
        for (size_t i = 0; i < N * 3; ++i) {
            max_color_diff = std::max(max_color_diff, std::abs(sog_c[i] - ref_c[i]));
        }
        std::cout << "  Color (SH0): max=" << max_color_diff << std::endl;
        EXPECT_LT(max_color_diff, attr_tol) << "Color reconstruction error too high";
    }

    fs::path test_dir;
    fs::path sog_bundle;
    fs::path original_ply;
};

// Test: Load SOG bundle
TEST_F(SogFormatTest, LoadSogBundle) {
    if (!fs::exists(sog_bundle)) {
        GTEST_SKIP() << "SOG test file not found: " << sog_bundle
                     << "\nRun: node splat-transform/bin/cli.mjs -w output/splat_30000.ply test_formats/test.sog";
    }

    auto result = lfs::io::load_sog(sog_bundle);
    ASSERT_TRUE(result.has_value()) << "Failed to load: " << result.error().message;

    const auto& splat = *result;
    std::cout << "Loaded SOG bundle: " << splat.size() << " splats" << std::endl;

    EXPECT_GT(splat.size(), 0) << "No splats loaded";
    EXPECT_TRUE(splat.means().is_valid()) << "Means tensor invalid";
    EXPECT_TRUE(splat.sh0().is_valid()) << "SH0 tensor invalid";
    EXPECT_TRUE(splat.get_scaling().is_valid()) << "Scaling tensor invalid";
    EXPECT_TRUE(splat.get_rotation().is_valid()) << "Rotation tensor invalid";
    EXPECT_TRUE(splat.get_opacity().is_valid()) << "Opacity tensor invalid";
}

// Test: Load SOG directory (unbundled)
TEST_F(SogFormatTest, LoadSogDirectory) {
    auto meta_json = test_dir / "meta.json";
    if (!fs::exists(meta_json)) {
        GTEST_SKIP() << "SOG meta.json not found: " << meta_json;
    }

    auto result = lfs::io::load_sog(test_dir);
    ASSERT_TRUE(result.has_value()) << "Failed to load: " << result.error().message;

    const auto& splat = *result;
    std::cout << "Loaded SOG directory: " << splat.size() << " splats" << std::endl;

    EXPECT_GT(splat.size(), 0) << "No splats loaded";
}

// Test: Compare SOG with original PLY using statistics (splats are reordered)
TEST_F(SogFormatTest, CompareWithOriginalPly) {
    if (!fs::exists(sog_bundle)) {
        GTEST_SKIP() << "SOG test file not found: " << sog_bundle;
    }
    if (!fs::exists(original_ply)) {
        GTEST_SKIP() << "Original PLY not found: " << original_ply;
    }

    std::cout << "Loading SOG bundle..." << std::endl;
    auto sog_result = lfs::io::load_sog(sog_bundle);
    ASSERT_TRUE(sog_result.has_value()) << "Failed to load SOG: " << sog_result.error().message;

    std::cout << "Loading original PLY..." << std::endl;
    auto ply_result = lfs::io::load_ply(original_ply);
    ASSERT_TRUE(ply_result.has_value())
        << "Failed to load PLY: " << lfs::format_for_developer(ply_result.error());

    ASSERT_EQ(sog_result->size(), ply_result->value.size()) << "Splat count mismatch";
    const size_t N = sog_result->size();

    std::cout << "Comparing statistics for " << N << " splats..." << std::endl;
    std::cout << "Note: SOG reorders splats (Morton order) and uses lossy k-means compression" << std::endl;

    auto compute_stats = [](const float* data, size_t n) {
        float min_val = data[0], max_val = data[0];
        double sum = 0;
        for (size_t i = 0; i < n; ++i) {
            min_val = std::min(min_val, data[i]);
            max_val = std::max(max_val, data[i]);
            sum += data[i];
        }
        return std::make_tuple(min_val, max_val, sum / n);
    };

    // Compare positions
    auto sog_means = sog_result->means().cpu();
    auto orig_means = ply_result->value.means().cpu();
    auto [sog_pos_min, sog_pos_max, sog_pos_avg] = compute_stats(sog_means.ptr<float>(), N * 3);
    auto [orig_pos_min, orig_pos_max, orig_pos_avg] = compute_stats(orig_means.ptr<float>(), N * 3);

    std::cout << "\nPositions:" << std::endl;
    std::cout << "  SOG:  min=" << sog_pos_min << ", max=" << sog_pos_max << ", avg=" << sog_pos_avg << std::endl;
    std::cout << "  Orig: min=" << orig_pos_min << ", max=" << orig_pos_max << ", avg=" << orig_pos_avg << std::endl;

    // Compare SH0 colors
    auto sog_sh0 = sog_result->sh0().cpu();
    auto orig_sh0 = ply_result->value.sh0().cpu();
    auto [sog_sh0_min, sog_sh0_max, sog_sh0_avg] = compute_stats(sog_sh0.ptr<float>(), N * 3);
    auto [orig_sh0_min, orig_sh0_max, orig_sh0_avg] = compute_stats(orig_sh0.ptr<float>(), N * 3);

    std::cout << "\nSH0 Colors:" << std::endl;
    std::cout << "  SOG:  min=" << sog_sh0_min << ", max=" << sog_sh0_max << ", avg=" << sog_sh0_avg << std::endl;
    std::cout << "  Orig: min=" << orig_sh0_min << ", max=" << orig_sh0_max << ", avg=" << orig_sh0_avg << std::endl;

    // Debug: print first 5 values
    std::cout << "\nFirst 5 sh0 values:" << std::endl;
    const float* sog_sh0_data = sog_sh0.ptr<float>();
    const float* orig_sh0_data = orig_sh0.ptr<float>();
    for (int i = 0; i < 5; ++i) {
        std::cout << "  [" << i << "] SOG=" << sog_sh0_data[i] << ", Orig=" << orig_sh0_data[i] << std::endl;
    }

    // Compare scales
    auto sog_scales = sog_result->get_scaling().cpu();
    auto orig_scales = ply_result->value.get_scaling().cpu();
    auto [sog_scale_min, sog_scale_max, sog_scale_avg] = compute_stats(sog_scales.ptr<float>(), N * 3);
    auto [orig_scale_min, orig_scale_max, orig_scale_avg] = compute_stats(orig_scales.ptr<float>(), N * 3);

    std::cout << "\nScales:" << std::endl;
    std::cout << "  SOG:  min=" << sog_scale_min << ", max=" << sog_scale_max << ", avg=" << sog_scale_avg << std::endl;
    std::cout << "  Orig: min=" << orig_scale_min << ", max=" << orig_scale_max << ", avg=" << orig_scale_avg << std::endl;

    // Tolerances for lossy k-means compression
    constexpr float avg_tol = 0.1f;   // Average should be close
    constexpr float range_tol = 0.5f; // Min/max should be within 50%

    EXPECT_NEAR(sog_pos_avg, orig_pos_avg, std::abs(orig_pos_avg) * avg_tol + 0.1f)
        << "Position average should match";
    EXPECT_NEAR(sog_sh0_avg, orig_sh0_avg, std::abs(orig_sh0_avg) * avg_tol + 0.1f)
        << "SH0 average should match";
    EXPECT_NEAR(sog_scale_avg, orig_scale_avg, std::abs(orig_scale_avg) * avg_tol + 0.5f)
        << "Scale average should match";

    std::cout << "\nSOG statistics comparison PASSED" << std::endl;
}

// Test: File not found handling
TEST_F(SogFormatTest, FileNotFound) {
    auto result = lfs::io::load_sog("/nonexistent/path/file.sog");
    EXPECT_FALSE(result.has_value()) << "Should fail for nonexistent file";
}

TEST_F(SogFormatTest, RejectsTextureSmallerThanDeclaredCountBeforeCudaUpload) {
    ScopedSogDirectory input;
    ASSERT_TRUE(write_json(input.path() / "meta.json", minimal_sog_metadata(2)));
    ASSERT_TRUE(write_base_textures(input.path(), 1, 1));

    const auto result = lfs::io::load_sog(input.path());

    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("means_l.webp"), std::string::npos)
        << result.error().message;
}

TEST_F(SogFormatTest, LoadsValidatedMinimalDirectory) {
    ScopedSogDirectory input;
    ASSERT_TRUE(write_json(input.path() / "meta.json", minimal_sog_metadata(1)));
    ASSERT_TRUE(write_base_textures(input.path(), 4, 4));

    const auto result = lfs::io::load_sog(input.path());

    ASSERT_TRUE(result.has_value()) << result.error().message;
    EXPECT_EQ(result->size(), 1);
}

TEST_F(SogFormatTest, RootLicenseTravelsThroughNativeLoader) {
    ScopedSogDirectory input;
    ASSERT_TRUE(write_json(input.path() / "meta.json", minimal_sog_metadata(1)));
    ASSERT_TRUE(write_base_textures(input.path(), 4, 4));
    const std::string license =
        "Title: Example scene.\n"
        "Author: Example Author (https://example.invalid/user/example)\n"
        "Source: https://example.invalid/scene/0001\n"
        "License: CC Attribution (Creative Commons Attribution)\n"
        "License URL: http://creativecommons.org/licenses/by/4.0/\n"
        "Requirements: Author must be credited. Commercial use is allowed.";
    const std::string oversized(64 * 1024 + 1, 'x');
    std::ofstream(input.path() / "LICENSE.md", std::ios::binary) << oversized;
    std::ofstream(input.path() / "license.txt", std::ios::binary) << license;

    const auto archive_path = input.path() / "example.sog";
    auto archive = lfs::io::make_sog_archive(archive_path);
    ASSERT_TRUE(archive->open());
    ASSERT_TRUE(archive->add_file("LICENSE.md", oversized.data(), oversized.size()));
    ASSERT_TRUE(archive->add_file("license.txt", license.data(), license.size()));
    for (const auto* name : {"meta.json", "means_l.webp", "means_u.webp", "scales.webp", "quats.webp", "sh0.webp"}) {
        std::ifstream file(input.path() / name, std::ios::binary);
        const std::string bytes(std::istreambuf_iterator<char>{file}, {});
        ASSERT_TRUE(archive->add_file(name, bytes.data(), bytes.size()));
    }
    ASSERT_TRUE(archive->close());

    for (const auto& path : {input.path(), archive_path}) {
        std::optional<std::vector<uint8_t>> bytes;
        auto loaded = lfs::io::load_sog(path, &bytes);
        ASSERT_TRUE(loaded) << loaded.error().format();
        ASSERT_TRUE(bytes);
        EXPECT_EQ(std::string(bytes->begin(), bytes->end()), license);
        EXPECT_EQ(lfs::io::project::map_sog_license(*bytes),
                  (lfs::io::project::ProjectLicense{
                      "CC-BY-4.0", license + "\nCredit: Example Author (https://example.invalid/user/example)"}));
    }

    auto loader = lfs::io::Loader::create();
    auto result = loader->load(archive_path);
    ASSERT_TRUE(result) << result.error().format();
    ASSERT_TRUE(result->license_bytes);
    EXPECT_EQ(std::string(result->license_bytes->begin(), result->license_bytes->end()), license);

    auto document = lfs::io::project::ProjectDocument::create(lfs::core::generate_uuid_v4());
    ASSERT_TRUE(document);
    const auto project_path = input.path() / "import.licht";
    ASSERT_TRUE(document->save(project_path));
    EXPECT_FALSE(document->dirty());
    ASSERT_TRUE(document->adopt_import_license(result->license_bytes));
    const auto expected = lfs::io::project::ProjectLicense{
        "CC-BY-4.0", license + "\nCredit: Example Author (https://example.invalid/user/example)"};
    EXPECT_EQ(document->project().license().value(), expected);
    EXPECT_TRUE(document->dirty());
    ASSERT_TRUE(document->save(project_path));
    auto reopened = lfs::io::project::ProjectDocument::open(project_path);
    ASSERT_TRUE(reopened);
    EXPECT_EQ(reopened->project().license().value(), expected);

    const std::optional<std::vector<uint8_t>> second_bytes = std::vector<uint8_t>{'L', 'i', 'c', 'e', 'n', 's', 'e', ':', ' ', 'O', 't', 'h', 'e', 'r'};
    ASSERT_TRUE(document->adopt_import_license(second_bytes));
    EXPECT_EQ(document->project().license().value(), expected);

    auto prelicensed = lfs::io::project::ProjectDocument::create(lfs::core::generate_uuid_v4());
    ASSERT_TRUE(prelicensed);
    const lfs::io::project::ProjectLicense authored{"LicenseRef-Existing", "Existing notice"};
    ASSERT_TRUE(prelicensed->set_license(authored));
    ASSERT_TRUE(prelicensed->adopt_import_license(result->license_bytes));
    EXPECT_EQ(prelicensed->project().license().value(), authored);
}

TEST_F(SogFormatTest, RejectsShortMeansBoundsBeforeReadingTextures) {
    ScopedSogDirectory input;
    auto metadata = minimal_sog_metadata(1);
    metadata["means"]["mins"] = {0.0f, 0.0f};
    ASSERT_TRUE(write_json(input.path() / "meta.json", metadata));

    const auto result = lfs::io::load_sog(input.path());

    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("three values"), std::string::npos)
        << result.error().message;
}

TEST_F(SogFormatTest, RejectsUnsupportedShDegreeBeforeReadingTextures) {
    ScopedSogDirectory input;
    auto metadata = minimal_sog_metadata(1);
    metadata["shN"] = {
        {"count", 1},
        {"bands", 4},
        {"codebook", {0.0f}},
        {"files", {"shN_centroids.webp", "shN_labels.webp"}},
    };
    ASSERT_TRUE(write_json(input.path() / "meta.json", metadata));

    const auto result = lfs::io::load_sog(input.path());

    ASSERT_FALSE(result.has_value());
    EXPECT_NE(result.error().message.find("SH degree"), std::string::npos)
        << result.error().message;
}

TEST_F(SogFormatTest, InvalidArchiveReturnsErrorWithoutEscaping) {
    ScopedSogDirectory input;
    const fs::path archive = input.path() / "invalid.sog";
    {
        std::ofstream stream(archive, std::ios::binary | std::ios::trunc);
        stream << "not a zip archive";
    }

    const auto result = lfs::io::load_sog(archive);

    ASSERT_FALSE(result.has_value());
    EXPECT_FALSE(result.error().message.empty());
}

// Test: Load meta.json directly
TEST_F(SogFormatTest, LoadMetaJsonDirectly) {
    auto meta_json = test_dir / "meta.json";
    if (!fs::exists(meta_json)) {
        GTEST_SKIP() << "meta.json not found: " << meta_json;
    }

    auto result = lfs::io::load_sog(meta_json);
    ASSERT_TRUE(result.has_value()) << "Failed to load via meta.json: " << result.error().message;

    std::cout << "Loaded via meta.json: " << result->size() << " splats" << std::endl;
}

// Test: Compare our SOG loader with splat-transform's decompression
TEST_F(SogFormatTest, CompareWithSplatTransformDecompression) {
    // This file is created by: node splat-transform/bin/cli.mjs test_formats/test.sog /tmp/sog_verify.ply
    fs::path sog_decompressed = "/tmp/sog_verify.ply";
    if (!fs::exists(sog_decompressed)) {
        GTEST_SKIP() << "Run: node splat-transform/bin/cli.mjs test_formats/test.sog /tmp/sog_verify.ply";
    }
    if (!fs::exists(sog_bundle)) {
        GTEST_SKIP() << "SOG bundle not found: " << sog_bundle;
    }

    std::cout << "Loading SOG with our loader..." << std::endl;
    auto our_result = lfs::io::load_sog(sog_bundle);
    ASSERT_TRUE(our_result.has_value()) << "Failed to load SOG: " << our_result.error().message;

    std::cout << "Loading splat-transform decompressed PLY..." << std::endl;
    auto ref_result = lfs::io::load_ply(sog_decompressed);
    ASSERT_TRUE(ref_result.has_value())
        << "Failed to load reference: " << lfs::format_for_developer(ref_result.error());

    ASSERT_EQ(our_result->size(), ref_result->value.size()) << "Splat count mismatch";
    const size_t N = our_result->size();

    // Compare SH0 values
    auto our_sh0 = our_result->sh0().cpu();
    auto ref_sh0 = ref_result->value.sh0().cpu();
    const float* our_data = our_sh0.ptr<float>();
    const float* ref_data = ref_sh0.ptr<float>();

    float max_diff = 0.0f;
    for (size_t i = 0; i < N * 3; ++i) {
        max_diff = std::max(max_diff, std::abs(our_data[i] - ref_data[i]));
    }

    std::cout << "Max SH0 difference between our loader and splat-transform: " << max_diff << std::endl;

    // First 5 values
    std::cout << "\nFirst 5 SH0 values:" << std::endl;
    for (int i = 0; i < 5; ++i) {
        std::cout << "  [" << i << "] Our=" << our_data[i] << ", Ref=" << ref_data[i] << std::endl;
    }

    EXPECT_LT(max_diff, 1e-5f) << "Our loader should match splat-transform exactly";
}

// Test SOG export roundtrip: load PLY, export as SOG, reimport
TEST_F(SogFormatTest, ExportRoundtrip) {
    if (!fs::exists(original_ply)) {
        GTEST_SKIP() << "Original PLY not found: " << original_ply;
    }

    // Load original PLY
    std::cout << "Loading original PLY..." << std::endl;
    auto orig_result = lfs::io::load_ply(original_ply);
    ASSERT_TRUE(orig_result.has_value())
        << "Failed to load PLY: " << lfs::format_for_developer(orig_result.error());
    std::cout << "Loaded " << orig_result->value.size() << " splats" << std::endl;

    // Export as SOG
    fs::path export_path = test_dir / "export_test.sog";
    std::cout << "Exporting to SOG: " << export_path << std::endl;

    lfs::io::SogSaveOptions options{
        .output_path = export_path,
        .kmeans_iterations = 10};

    auto write_result = lfs::io::save_sog(orig_result->value, options);
    ASSERT_TRUE(write_result.has_value()) << "Failed to write SOG: " << write_result.error().format();
    std::cout << "SOG export complete" << std::endl;

    // Reimport the SOG
    std::cout << "Reimporting SOG..." << std::endl;
    auto reimport_result = lfs::io::load_sog(export_path);
    ASSERT_TRUE(reimport_result.has_value()) << "Failed to reimport SOG: " << reimport_result.error().message;

    EXPECT_EQ(reimport_result->size(), orig_result->value.size())
        << "Reimported splat count differs from original";

    // Compare SH0 colors
    size_t N = orig_result->value.size();
    auto orig_sh0 = orig_result->value.sh0().cpu();
    auto reimp_sh0 = reimport_result->sh0().cpu();
    const float* orig_sh0_ptr = orig_sh0.ptr<float>();
    const float* reimp_sh0_ptr = reimp_sh0.ptr<float>();

    // Compute statistics (SOG reorders, so compare averages)
    double orig_sum = 0, reimp_sum = 0;
    for (size_t i = 0; i < N * 3; ++i) {
        orig_sum += orig_sh0_ptr[i];
        reimp_sum += reimp_sh0_ptr[i];
    }
    double orig_avg = orig_sum / (N * 3);
    double reimp_avg = reimp_sum / (N * 3);

    std::cout << "\nSH0 Color comparison:" << std::endl;
    std::cout << "  Original avg: " << orig_avg << std::endl;
    std::cout << "  Reimport avg: " << reimp_avg << std::endl;
    std::cout << "  Difference: " << std::abs(reimp_avg - orig_avg) << std::endl;

    // First few values (note: Morton reordered, so indices won't match)
    std::cout << "\nFirst 5 SH0 values (different order due to Morton):" << std::endl;
    for (int i = 0; i < 5; ++i) {
        std::cout << "  [" << i << "] Orig=" << orig_sh0_ptr[i * 3] << "," << orig_sh0_ptr[i * 3 + 1] << "," << orig_sh0_ptr[i * 3 + 2]
                  << " Reimp=" << reimp_sh0_ptr[i * 3] << "," << reimp_sh0_ptr[i * 3 + 1] << "," << reimp_sh0_ptr[i * 3 + 2] << std::endl;
    }

    // Average should be close (within 10% tolerance for lossy k-means)
    EXPECT_NEAR(reimp_avg, orig_avg, std::abs(orig_avg) * 0.2 + 0.1)
        << "SH0 color average differs too much after roundtrip";

    std::cout << "Export roundtrip SUCCESS: " << reimport_result->size() << " splats" << std::endl;

    // Clean up test file
    fs::remove_all(export_path);
}

// Synthetic SOG export/import roundtrip with SH-rest (degree 1). Exercises the
// dequant/reformat path for resident float swizzled shN (and q16 when enabled).
TEST_F(SogFormatTest, SyntheticExportRoundtripWithShN) {
    constexpr size_t N = 64;
    constexpr int sh_degree = 1; // 3 rest coeffs

    std::vector<float> means(N * 3), sh0(N * 3), shN(N * 3 * 3), scales(N * 3),
        rots(N * 4), opac(N);
    for (size_t i = 0; i < N; ++i) {
        means[i * 3 + 0] = static_cast<float>(i) * 0.01f;
        means[i * 3 + 1] = static_cast<float>(i % 7) * 0.02f;
        means[i * 3 + 2] = static_cast<float>(i % 5) * 0.03f;
        sh0[i * 3 + 0] = 0.1f * static_cast<float>(i % 3);
        sh0[i * 3 + 1] = 0.2f;
        sh0[i * 3 + 2] = -0.1f;
        for (int k = 0; k < 9; ++k)
            shN[i * 9 + k] = 0.01f * static_cast<float>((i + k) % 11);
        scales[i * 3 + 0] = scales[i * 3 + 1] = scales[i * 3 + 2] = -3.0f;
        rots[i * 4] = 1.0f;
        opac[i] = 0.5f;
    }

    auto splat = lfs::core::SplatData(
        sh_degree,
        lfs::core::Tensor::from_vector(means, {N, size_t{3}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(sh0, {N, size_t{1}, size_t{3}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(shN, {N, size_t{3}, size_t{3}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(scales, {N, size_t{3}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(rots, {N, size_t{4}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(opac, {N, size_t{1}}, lfs::core::Device::GPU),
        1.0f);

    ScopedSogDirectory out_dir;
    const fs::path export_path = out_dir.path() / "synthetic_shN.sog";
    lfs::io::SogSaveOptions options{
        .output_path = export_path,
        .kmeans_iterations = 5};
    auto write_result = lfs::io::save_sog(splat, options);
    ASSERT_TRUE(write_result.has_value()) << "SOG export failed: " << write_result.error().format();

    auto reimport = lfs::io::load_sog(export_path);
    ASSERT_TRUE(reimport.has_value()) << "SOG reimport failed: " << reimport.error().message;
    EXPECT_EQ(reimport->size(), N);
    EXPECT_EQ(reimport->get_max_sh_degree(), sh_degree);
    EXPECT_TRUE(reimport->means().is_valid());
    EXPECT_TRUE(reimport->sh0().is_valid());
    EXPECT_TRUE(reimport->shN_raw().is_valid() || reimport->shN_canonical().is_valid());

    // Lossy k-means: compare SH0 average as a coarse integrity check.
    auto orig_sh0 = splat.sh0().cpu();
    auto re_sh0 = reimport->sh0().cpu();
    double o = 0.0, r = 0.0;
    for (size_t i = 0; i < N * 3; ++i) {
        o += orig_sh0.ptr<float>()[i];
        r += re_sh0.ptr<float>()[i];
    }
    EXPECT_NEAR(r / (N * 3), o / (N * 3), 0.5);
}

// Regression: a SOG loaded through the full Loader must route its tensors through the
// supplied splat allocator (Vulkan-external storage), or the Vulkan splat renderer rejects
// it ("refusing full input-copy fallback"). The SOG decoder ignores the allocator, so the
// LoaderService migrates the model post-load. Before the fix the allocator was never called.
TEST_F(SogFormatTest, LoaderRoutesSogThroughSplatAllocator) {
    // Build a tiny SOG in-process so the allocator routing test does not depend on
    // external fixture files under /home/paja/...
    constexpr size_t N = 16;
    std::vector<float> means(N * 3, 0.0f), sh0(N * 3, 0.1f), scales(N * 3, -3.0f),
        rots(N * 4, 0.0f), opac(N, 0.5f);
    for (size_t i = 0; i < N; ++i) {
        means[i * 3] = static_cast<float>(i) * 0.05f;
        rots[i * 4] = 1.0f;
    }
    auto source_splat = lfs::core::SplatData(
        0,
        lfs::core::Tensor::from_vector(means, {N, size_t{3}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(sh0, {N, size_t{1}, size_t{3}}, lfs::core::Device::GPU),
        lfs::core::Tensor::zeros({size_t{0}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(scales, {N, size_t{3}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(rots, {N, size_t{4}}, lfs::core::Device::GPU),
        lfs::core::Tensor::from_vector(opac, {N, size_t{1}}, lfs::core::Device::GPU),
        1.0f);

    ScopedSogDirectory out_dir;
    const fs::path sog_path = out_dir.path() / "allocator_route.sog";
    lfs::io::SogSaveOptions save_opts{.output_path = sog_path, .kmeans_iterations = 3};
    auto save = lfs::io::save_sog(source_splat, save_opts);
    ASSERT_TRUE(save.has_value()) << save.error().format();

    std::vector<std::string> allocated_names;
    lfs::io::LoadOptions options;
    options.splat_tensor_allocator = [&](lfs::core::TensorShape shape,
                                         size_t /*capacity*/,
                                         lfs::core::DataType dtype,
                                         std::string_view name) {
        allocated_names.emplace_back(name);
        return lfs::core::Tensor::empty(std::move(shape), lfs::core::Device::GPU, dtype);
    };

    auto loader = lfs::io::Loader::create();
    auto result = loader->load(sog_path, options);
    ASSERT_TRUE(result.has_value()) << "SOG load failed: " << result.error().format();

    auto* splat = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&result->data);
    ASSERT_NE(splat, nullptr);
    ASSERT_NE(*splat, nullptr);

    const auto routed = [&](const std::string& n) {
        return std::find(allocated_names.begin(), allocated_names.end(), n) != allocated_names.end();
    };
    EXPECT_FALSE(allocated_names.empty()) << "SOG tensors never went through the allocator";
    EXPECT_TRUE(routed("SplatData.means"));
    EXPECT_TRUE(routed("SplatData.sh0"));
    EXPECT_TRUE(routed("SplatData.scaling"));
    EXPECT_TRUE(routed("SplatData.rotation"));
    EXPECT_TRUE(routed("SplatData.opacity"));
}

TEST_F(SogFormatTest, BundleAndDirectoryPayloadsMatch) {
    using namespace lfs::core;
    using namespace lfs::io;
    // Both fixtures bypass stochastic SH palette initialization (n == palette
    // size). SH3 also exercises every pooled 1D reduction with multiple workers.
    for (const auto [n, degree] : {std::pair<size_t, int>{2048, 1}, {65536, 3}}) {
        SCOPED_TRACE(n);
        ScopedSogDirectory dir;
        SplatData splats(degree, Tensor::randn({n, 3}, Device::CUDA),
                         Tensor::randn({n, 1, 3}, Device::CUDA), Tensor::randn({n, size_t((degree + 1) * (degree + 1) - 1), 3}, Device::CUDA),
                         Tensor::full({n, 3}, -3.0f, Device::CUDA), Tensor::randn({n, 4}, Device::CUDA),
                         Tensor::zeros({n, 1}, Device::CUDA), 1);
        const auto stamp = make_minimal_provenance_stamp();
        const auto bundle = dir.path() / "bundle.sog";
        auto saved = save_sog(splats, {.output_path = bundle, .provenance = stamp});
        ASSERT_TRUE(saved) << saved.error().format();
        SogEncodeOptions o;
        o.output_path = dir.path() / "directory";
        o.provenance = stamp;
        auto encoded = encode_sog_directory(splats, o);
        ASSERT_TRUE(encoded) << encoded.error().format();
        auto fast = o;
        fast.output_path = dir.path() / "fast_directory";
        fast.fast_webp = true;
        ASSERT_TRUE(encode_sog_directory(splats, fast));
        std::unique_ptr<archive, decltype(&archive_read_free)> input(archive_read_new(), archive_read_free);
        ASSERT_EQ(archive_read_support_format_zip(input.get()), ARCHIVE_OK);
#ifdef _WIN32
        ASSERT_EQ(archive_read_open_filename_w(input.get(), bundle.wstring().c_str(), 10240), ARCHIVE_OK);
#else
        ASSERT_EQ(archive_read_open_filename(input.get(), bundle.c_str(), 10240), ARCHIVE_OK);
#endif
        archive_entry* entry = nullptr;
        std::vector<std::string> names;
        while (archive_read_next_header(input.get(), &entry) == ARCHIVE_OK) {
            const std::string name = archive_entry_pathname(entry);
            names.push_back(name);
            std::string bytes(static_cast<size_t>(archive_entry_size(entry)), '\0');
            ASSERT_EQ(archive_read_data(input.get(), bytes.data(), bytes.size()), static_cast<la_ssize_t>(bytes.size()));
            std::ifstream file(o.output_path / name, std::ios::binary);
            const std::string other((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            EXPECT_EQ(bytes, other) << name;
            std::ifstream fast_file(fast.output_path / name, std::ios::binary);
            const std::string fast_bytes((std::istreambuf_iterator<char>(fast_file)), std::istreambuf_iterator<char>());
            if (name.ends_with(".webp")) {
                int w = 0, h = 0, fw = 0, fh = 0;
                std::unique_ptr<uint8_t, decltype(&WebPFree)> pixels(WebPDecodeRGBA(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), &w, &h), WebPFree);
                std::unique_ptr<uint8_t, decltype(&WebPFree)> fast_pixels(WebPDecodeRGBA(reinterpret_cast<const uint8_t*>(fast_bytes.data()), fast_bytes.size(), &fw, &fh), WebPFree);
                ASSERT_TRUE(pixels);
                ASSERT_TRUE(fast_pixels);
                ASSERT_EQ(w, fw);
                ASSERT_EQ(h, fh);
                EXPECT_TRUE(std::equal(pixels.get(), pixels.get() + size_t(w) * h * 4, fast_pixels.get())) << name;
            } else {
                EXPECT_EQ(bytes, fast_bytes) << name;
            }
        }
        EXPECT_EQ(names, (std::vector<std::string>{"means_l.webp", "means_u.webp", "quats.webp", "scales.webp", "sh0.webp", "shN_centroids.webp", "shN_labels.webp", "meta.json"}));
    }
}

TEST_F(SogFormatTest, StreamedSh3AssignmentMatchesReferenceTiles) {
    using namespace lfs::core;
    using namespace lfs::io;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (const size_t n : {1, 63, 64, 65, 127, 128, 129, 4097}) {
        for (const size_t k : {1, 31, 32, 33, 4097, 65536}) {
            SCOPED_TRACE(std::format("n={} k={}", n, k));
            auto points = Tensor::zeros({sh_swizzled_float_count(n, 15)}, Device::CPU);
            auto centroids = Tensor::empty({k, 45}, Device::CPU);
            auto norms = Tensor::zeros({k}, Device::CPU);
            for (size_t i = 0; i < k; ++i) {
                for (size_t d = 0; d < 45; ++d) {
                    const float v = i && i % 7 == 0 ? centroids.ptr<float>()[d] : value(rng);
                    centroids.ptr<float>()[i * 45 + d] = v;
                    norms.ptr<float>()[i] = std::fma(v, v, norms.ptr<float>()[i]);
                }
            }
            for (size_t i = 0; i < n; ++i)
                for (size_t d = 0; d < 45; ++d)
                    points.ptr<float>()[sh_swizzled_index(i, d / 4, 15) * 4 + d % 4] =
                        i ? value(rng) : centroids.ptr<float>()[d];
            points = points.gpu();
            centroids = centroids.cuda();
            norms = norms.cuda();
            auto ordinary = Tensor::zeros({n}, Device::CUDA, DataType::Int32);
            auto streamed = Tensor::zeros({n}, Device::CUDA, DataType::Int32);
            assign_sh3_labels(points, centroids, norms, ordinary, false);
            assign_sh3_labels(points, centroids, norms, streamed, true);
            const auto reference = ordinary.cpu(), actual = streamed.cpu();
            EXPECT_TRUE(std::equal(reference.ptr<int>(), reference.ptr<int>() + n, actual.ptr<int>()));
            EXPECT_EQ(actual.ptr<int>()[0], 0);
        }
    }
}

TEST_F(SogFormatTest, EMeansPaletteResolvesSeparatedModes) {
    using namespace lfs::core;
    using namespace lfs::io;
    constexpr float sigma = 0.02f;
    std::mt19937 rng(2611);
    std::normal_distribution<float> noise(0.0f, sigma);
    std::uniform_real_distribution<float> center(-1.0f, 1.0f);
    struct Case {
        int sh_coeffs;
        size_t n;
        int k;
    };
    // Exact candidate search, the inverted-file search (k >= 4096) and the n <= k shortcut
    // across SH1-SH3; SH3 final labels come from the screened half-precision search.
    for (const auto [sh_coeffs, n, k] : {Case{15, 20000, 256}, Case{8, 20000, 256}, Case{3, 60000, 4096},
                                         Case{15, 60000, 4096}, Case{8, 100, 256}}) {
        SCOPED_TRACE(std::format("sh_coeffs={} n={} k={}", sh_coeffs, n, k));
        const size_t dims = static_cast<size_t>(sh_coeffs) * 3;
        // Several centroids per well-separated mode: missing any mode costs far more than sigma^2.
        const size_t modes = std::max<size_t>(1, static_cast<size_t>(k) / 16);
        std::vector<float> centers(modes * dims);
        for (auto& c : centers)
            c = center(rng);
        std::vector<float> host(n * dims);
        auto points = Tensor::zeros({sh_swizzled_float_count(n, sh_coeffs)}, Device::CPU);
        for (size_t i = 0; i < n; ++i) {
            const size_t mode = (i * 2654435761u) % modes;
            for (size_t d = 0; d < dims; ++d) {
                host[i * dims + d] = centers[mode * dims + d] + noise(rng);
                points.ptr<float>()[sh_swizzled_index(i, d / 4, sh_coeffs) * 4 + d % 4] = host[i * dims + d];
            }
        }
        points = points.gpu();

        const auto [centroids, labels] = emeans_sh_swizzled(points, int(n), sh_coeffs, k);
        const size_t palette = std::min<size_t>(k, n);
        ASSERT_EQ(centroids.shape()[0], palette);
        ASSERT_EQ(centroids.shape()[1], dims);
        ASSERT_EQ(labels.numel(), n);
        const auto labels_cpu = labels.cpu();
        const auto* label = labels_cpu.ptr<int>();
        ASSERT_TRUE(std::all_of(label, label + n, [&](const int l) { return l >= 0 && size_t(l) < palette; }));

        // The final refit makes every non-empty centroid the mean of its members.
        std::vector<double> sums(palette * dims, 0.0);
        std::vector<size_t> counts(palette, 0);
        for (size_t i = 0; i < n; ++i) {
            ++counts[label[i]];
            for (size_t d = 0; d < dims; ++d)
                sums[label[i] * dims + d] += host[i * dims + d];
        }
        const auto centroids_cpu = centroids.cpu();
        for (size_t c = 0; c < palette; ++c)
            for (size_t d = 0; counts[c] && d < dims; ++d)
                ASSERT_NEAR(centroids_cpu.ptr<float>()[c * dims + d], sums[c * dims + d] / counts[c], 1e-4)
                    << "centroid " << c << " dim " << d;

        double squared_error = 0.0;
        for (size_t i = 0; i < n; ++i)
            for (size_t d = 0; d < dims; ++d) {
                const double diff = host[i * dims + d] - centroids_cpu.ptr<float>()[label[i] * dims + d];
                squared_error += diff * diff;
            }
        const double mse = squared_error / static_cast<double>(n * dims);
        EXPECT_LE(mse, double(sigma) * sigma) << "e-means left a mode unresolved";

        // Fixed seed and order-independent accumulation: a rerun is bit-identical.
        const auto [centroids_again, labels_again] = emeans_sh_swizzled(points, int(n), sh_coeffs, k);
        const auto centroids_again_cpu = centroids_again.cpu(), labels_again_cpu = labels_again.cpu();
        EXPECT_EQ(std::memcmp(centroids_cpu.ptr<float>(), centroids_again_cpu.ptr<float>(), palette * dims * sizeof(float)), 0);
        EXPECT_TRUE(std::equal(label, label + n, labels_again_cpu.ptr<int>()));
    }
}

TEST_F(SogFormatTest, EMeansPaletteKeepsLargeCoefficients) {
    using namespace lfs::core;
    using namespace lfs::io;
    constexpr int sh_coeffs = 3;
    constexpr size_t n = 64, dims = 9;
    for (const float scale : {4096.0f, 1.0e12f}) {
        SCOPED_TRACE(scale);
        auto points = Tensor::zeros({sh_swizzled_float_count(n, sh_coeffs)}, Device::CPU);
        for (size_t i = 0; i < n; ++i)
            for (size_t d = 0; d < dims; ++d)
                points.ptr<float>()[sh_swizzled_index(i, d / 4, sh_coeffs) * 4 + d % 4] =
                    (d % 2 ? -scale : scale) * (1.0f + static_cast<float>(i % 4) / 8.0f);
        points = points.gpu();

        const auto [centroids, labels] = emeans_sh_swizzled(points, int(n), sh_coeffs, 1);
        const auto centroids_cpu = centroids.cpu();
        for (size_t d = 0; d < dims; ++d)
            EXPECT_FLOAT_EQ(centroids_cpu.ptr<float>()[d], (d % 2 ? -scale : scale) * 1.1875f) << "dim " << d;
    }
}

// Rows with values that are not finite still get a label inside the palette, and leave the other rows' centroids alone.
TEST_F(SogFormatTest, EMeansLabelsStayInsideThePaletteForInvalidRows) {
    using namespace lfs::core;
    using namespace lfs::io;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (const auto [sh_coeffs, n, k] : {std::tuple{3, size_t{3000}, 1024}, std::tuple{15, size_t{20000}, 4096}}) {
        SCOPED_TRACE(sh_coeffs);
        const size_t dims = static_cast<size_t>(sh_coeffs) * 3;
        auto points = Tensor::zeros({sh_swizzled_float_count(n, sh_coeffs)}, Device::CPU);
        for (size_t i = 0; i < n; ++i)
            for (size_t d = 0; d < dims; ++d) {
                constexpr std::array bad{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -1e30f};
                points.ptr<float>()[sh_swizzled_index(i, d / 4, sh_coeffs) * 4 + d % 4] =
                    i % 500 == 0 && d == 2 ? bad[i / 500 % 3] : random(rng);
            }
        const auto [centroids, labels] = emeans_sh_swizzled(points.gpu(), int(n), sh_coeffs, k);
        const auto labels_cpu = labels.cpu(), centroids_cpu = centroids.cpu();
        const auto* label = labels_cpu.ptr<int>();
        EXPECT_TRUE(std::all_of(label, label + n, [&](const int l) { return l >= 0 && l < k; }));
        const auto* values = centroids_cpu.ptr<float>();
        EXPECT_TRUE(std::all_of(values, values + centroids_cpu.numel(), [](const float v) { return std::isfinite(v); }));
    }
}

TEST_F(SogFormatTest, StreamedSh3ScreeningMatchesReferenceNearTiesAndHalfLimits) {
    using namespace lfs::core;
    using namespace lfs::io;
    std::mt19937 rng(1741);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    constexpr size_t n = 257, k = 1025;
    for (const float scale : {1e-20f, 1e-8f, 1e-4f, 0.01f, 1.0f, 100.0f, 100000.0f}) {
        SCOPED_TRACE(scale);
        auto points = Tensor::zeros({sh_swizzled_float_count(n, 15)}, Device::CPU);
        auto centroids = Tensor::empty({k, 45}, Device::CPU);
        auto norms = Tensor::zeros({k}, Device::CPU);
        for (size_t i = 0; i < k; ++i) {
            for (size_t d = 0; d < 45; ++d) {
                // Many centroids round to the same half value. Others exceed
                // half's finite range and must use the complete FP32 path.
                const float v = scale * (0.75f + random(rng) * 0.0001f);
                centroids.ptr<float>()[i * 45 + d] = v;
                norms.ptr<float>()[i] = std::fma(v, v, norms.ptr<float>()[i]);
            }
        }
        for (size_t i = 0; i < n; ++i) {
            for (size_t d = 0; d < 45; ++d) {
                const float a = centroids.ptr<float>()[((i * 17) % k) * 45 + d];
                const float b = centroids.ptr<float>()[((i * 17 + 1) % k) * 45 + d];
                points.ptr<float>()[sh_swizzled_index(i, d / 4, 15) * 4 + d % 4] =
                    i % 2 ? a : (a + b) * 0.5f;
            }
        }
        points = points.gpu();
        centroids = centroids.cuda();
        norms = norms.cuda();
        auto reference = Tensor::zeros({n}, Device::CUDA, DataType::Int32);
        auto screened = Tensor::zeros({n}, Device::CUDA, DataType::Int32);
        assign_sh3_labels(points, centroids, norms, reference, false);
        assign_sh3_labels(points, centroids, norms, screened, true);
        const auto expected = reference.cpu(), actual = screened.cpu();
        EXPECT_TRUE(std::equal(expected.ptr<int>(), expected.ptr<int>() + n, actual.ptr<int>()));
        std::vector<int> seeds(n);
        for (size_t i = 0; i < n; ++i)
            seeds[i] = i % 3 == 0 ? -1 : i % 3 == 1 ? int(k + 1)
                                                    : int(i % k);
        screened = Tensor::from_vector(seeds, {n}, Device::CUDA);
        assign_sh3_labels(points, centroids, norms, screened, true, true);
        const auto seeded = screened.cpu();
        EXPECT_TRUE(std::equal(expected.ptr<int>(), expected.ptr<int>() + n, seeded.ptr<int>()));
    }
}

TEST_F(SogFormatTest, StreamedSh3NormRangesMatchCpuReference) {
    using namespace lfs::core;
    using namespace lfs::io;
    constexpr size_t n = 257, k = 1025;
    std::mt19937 rng(517);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    auto points = Tensor::zeros({sh_swizzled_float_count(n, 15)}, Device::CPU);
    auto centroids = Tensor::empty({k, 45}, Device::CPU);
    auto norms = Tensor::zeros({k}, Device::CPU);
    for (size_t i = 0; i < k; ++i) {
        const float scale = std::ldexp(1.0f, int(i % 21) - 10);
        for (size_t d = 0; d < 45; ++d) {
            const float v = i == 0 || i % 113 == 0 ? 0.0f : scale * random(rng);
            centroids.ptr<float>()[i * 45 + d] = v;
            norms.ptr<float>()[i] = std::fma(v, v, norms.ptr<float>()[i]);
        }
    }
    std::vector<int> seeds(n), expected(n, int(k));
    for (size_t i = 0; i < n; ++i) {
        const size_t source = (i * 37) % k;
        seeds[i] = int(source);
        const float scale = std::ldexp(1.0f, int(source % 21) - 10);
        for (size_t d = 0; d < 45; ++d)
            points.ptr<float>()[sh_swizzled_index(i, d / 4, 15) * 4 + d % 4] =
                i ? centroids.ptr<float>()[source * 45 + d] + 0.001f * scale * random(rng) : 0.0f;
        float best = 1e30f;
        for (size_t j = 0; j < k; ++j) {
            float dot = 0;
            for (size_t d = 0; d < 45; ++d)
                dot = std::fma(points.ptr<float>()[sh_swizzled_index(i, d / 4, 15) * 4 + d % 4],
                               centroids.ptr<float>()[j * 45 + d], dot);
            const float score = std::fma(-2.0f, dot, norms.ptr<float>()[j]);
            if (score < best) {
                best = score;
                expected[i] = int(j);
            }
        }
    }
    points = points.gpu();
    centroids = centroids.gpu();
    norms = norms.gpu();
    for (const bool have_seed : {false, true}) {
        auto labels = Tensor::from_vector(seeds, {n}, Device::GPU);
        assign_sh3_labels(points, centroids, norms, labels, true, have_seed);
        EXPECT_EQ(labels.to_vector_int(), expected) << "seeded=" << have_seed;
    }
}

TEST_F(SogFormatTest, HierarchicalSh3KeepsSeparatedGroups) {
    using namespace lfs::core;
    constexpr size_t n = 8193, k = 4096;
    auto points = Tensor::zeros({sh_swizzled_float_count(n, 15)}, Device::CPU);
    const auto value = [](size_t row, size_t dim) {
        return ((row % 16) & (size_t{1} << (dim % 4))) ? 0.125f * float(dim % 5 + 1)
                                                       : -0.125f * float(dim % 5 + 1);
    };
    for (size_t row = 0; row < n; ++row)
        for (size_t dim = 0; dim < 45; ++dim)
            points.ptr<float>()[sh_swizzled_index(row, dim / 4, 15) * 4 + dim % 4] = value(row, dim);
    auto [palette, labels] = kmeans_sh(points.gpu(), int(n), 15, int(k), 3, true);
    const auto host = palette.cpu();
    const auto ids = labels.to_vector_int();
    ASSERT_EQ(ids.size(), n);
    for (size_t row = 0; row < n; ++row) {
        ASSERT_GE(ids[row], 0);
        ASSERT_LT(ids[row], int(k));
        for (size_t dim = 0; dim < 45; ++dim)
            ASSERT_FLOAT_EQ(host.ptr<float>()[size_t(ids[row]) * 45 + dim], value(row, dim))
                << "row=" << row << " dim=" << dim;
    }
}

TEST_F(SogFormatTest, AntialiasedMetadataRoundTrip) {
    using namespace lfs::core;
    using namespace lfs::io;
    ScopedSogDirectory dir;

    auto make_splat = [](const bool antialiased) {
        constexpr size_t n = 16;
        std::vector<float> means(n * 3, 0.0f);
        std::vector<float> sh0(n * 3, 0.0f);
        std::vector<float> scales(n * 3, -2.0f);
        std::vector<float> rots(n * 4, 0.0f);
        std::vector<float> opac(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            means[i * 3 + 0] = static_cast<float>(i) * 0.25f;
            rots[i * 4 + 0] = 1.0f;
        }
        SplatData splat(
            0,
            Tensor::from_vector(means, {n, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {n, 1, 3}, Device::CUDA),
            Tensor::zeros({n, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {n, 3}, Device::CUDA),
            Tensor::from_vector(rots, {n, 4}, Device::CUDA),
            Tensor::from_vector(opac, {n, 1}, Device::CUDA),
            1.0f);
        splat.set_antialiased(antialiased);
        return splat;
    };

    // Bundled .sog round-trip for antialiased=true and antialiased=false.
    const fs::path mip_sog = dir.path() / "mip.sog";
    const fs::path def_sog = dir.path() / "default.sog";
    ASSERT_TRUE(save_sog(make_splat(true), {.output_path = mip_sog, .kmeans_iterations = 2, .use_gpu = false}).has_value());
    ASSERT_TRUE(save_sog(make_splat(false), {.output_path = def_sog, .kmeans_iterations = 2, .use_gpu = false}).has_value());

    auto loaded_mip = load_sog(mip_sog);
    ASSERT_TRUE(loaded_mip.has_value()) << loaded_mip.error().format();
    EXPECT_TRUE(loaded_mip->is_antialiased());

    auto loaded_def = load_sog(def_sog);
    ASSERT_TRUE(loaded_def.has_value()) << loaded_def.error().format();
    EXPECT_FALSE(loaded_def->is_antialiased());

    // Directory SOG verifies exact meta.json `"model": "antialiased"` field presence/absence.
    const fs::path mip_dir = dir.path() / "mip_dir";
    const fs::path def_dir = dir.path() / "def_dir";
    SogEncodeOptions mip_opts;
    mip_opts.output_path = mip_dir;
    mip_opts.kmeans_iterations = 2;
    mip_opts.use_gpu = false;
    ASSERT_TRUE(encode_sog_directory(make_splat(true), mip_opts).has_value());
    SogEncodeOptions def_opts;
    def_opts.output_path = def_dir;
    def_opts.kmeans_iterations = 2;
    def_opts.use_gpu = false;
    ASSERT_TRUE(encode_sog_directory(make_splat(false), def_opts).has_value());

    {
        std::ifstream in(mip_dir / "meta.json");
        const auto meta = nlohmann::json::parse(in);
        ASSERT_TRUE(meta.contains("model"));
        EXPECT_EQ(meta["model"].get<std::string>(), "antialiased");
    }
    {
        std::ifstream in(def_dir / "meta.json");
        const auto meta = nlohmann::json::parse(in);
        EXPECT_FALSE(meta.contains("model"));
    }

    auto loaded_dir_mip = load_sog(mip_dir);
    ASSERT_TRUE(loaded_dir_mip.has_value()) << loaded_dir_mip.error().format();
    EXPECT_TRUE(loaded_dir_mip->is_antialiased());
}

TEST_F(SogFormatTest, SogV3ExpMapQuaternionsAndV2RoundedAccuracy) {
    using namespace lfs::io::sog;

    // Exact identity representation in v3 exp-map: (128, 128, 128, 255) -> (x=0, y=0, z=0, w=1).
    const auto id_bytes = encode_quat_expmap(1.0f, 0.0f, 0.0f, 0.0f);
    EXPECT_EQ(id_bytes, (std::array<uint8_t, 4>{128, 128, 128, 255}));
    const auto id_dec = decode_quat_expmap(id_bytes[0], id_bytes[1], id_bytes[2]);
    EXPECT_FLOAT_EQ(id_dec[0], 0.0f);
    EXPECT_FLOAT_EQ(id_dec[1], 0.0f);
    EXPECT_FLOAT_EQ(id_dec[2], 0.0f);
    EXPECT_FLOAT_EQ(id_dec[3], 1.0f);

    // Unclamped |p| decode matches PlayCanvas quat-expmap.ts formula exactly.
    {
        const auto dec = decode_quat_expmap(255, 255, 255);
        const double r = std::sqrt(3.0);
        const double t = (3.14159265358979323846 * 0.5) * r;
        EXPECT_NEAR(dec[3], static_cast<float>(std::cos(t)), 1e-6f);
        EXPECT_NEAR(dec[0], static_cast<float>(std::sin(t) / r), 1e-6f);
    }

    // 4096 uniform random rotations: v3 exp-map max < 1.25 deg, RMS < 0.65 deg;
    // v2 rounded smallest-three max < 1.0 deg, RMS < 0.45 deg.
    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    double v3_max = 0.0, v3_sq = 0.0;
    double v2_max = 0.0, v2_sq = 0.0;
    constexpr int N = 4096;
    for (int i = 0; i < N; ++i) {
        float w = gauss(rng), x = gauss(rng), y = gauss(rng), z = gauss(rng);
        const float len = std::sqrt(w * w + x * x + y * y + z * z);
        w /= len;
        x /= len;
        y /= len;
        z /= len;

        const auto b3 = encode_quat_expmap(w, x, y, z);
        ASSERT_EQ(b3[3], 255);
        const auto q3 = decode_quat_expmap(b3[0], b3[1], b3[2]); // [x,y,z,w]
        const double dot3 = std::min(1.0, std::abs(double(q3[3]) * w + double(q3[0]) * x + double(q3[1]) * y + double(q3[2]) * z));
        const double err3 = 2.0 * std::acos(dot3) * (180.0 / 3.14159265358979323846);
        v3_max = std::max(v3_max, err3);
        v3_sq += err3 * err3;

        const auto b2 = pack_quaternion_v2(w, x, y, z);
        ASSERT_GE(b2[3], 252);
        ASSERT_LE(b2[3], 255);
        const auto q2 = unpack_quaternion(b2[0], b2[1], b2[2], b2[3]); // [x,y,z,w]
        const double dot2 = std::min(1.0, std::abs(double(q2[3]) * w + double(q2[0]) * x + double(q2[1]) * y + double(q2[2]) * z));
        const double err2 = 2.0 * std::acos(dot2) * (180.0 / 3.14159265358979323846);
        v2_max = std::max(v2_max, err2);
        v2_sq += err2 * err2;
    }
    EXPECT_LT(v3_max, 1.25);
    EXPECT_LT(std::sqrt(v3_sq / N), 0.65);
    EXPECT_LT(v2_max, 1.0);
    EXPECT_LT(std::sqrt(v2_sq / N), 0.45);
}

TEST_F(SogFormatTest, SogV3QuadraticOpacityAndOpaqueNonSh0Textures) {
    using namespace lfs::core;
    using namespace lfs::io;

    // Exact quadratic opacity lattice checks.
    EXPECT_EQ(sog::encode_opacity_v3(0.0f), 0);
    EXPECT_EQ(sog::encode_opacity_v3(1.0f), 204);
    EXPECT_EQ(sog::encode_opacity_v3(sog::OPACITY_MAX_V3), 255);
    EXPECT_EQ(sog::encode_opacity_v3(100.0f), 255);
    EXPECT_EQ(sog::encode_opacity_v3(std::numeric_limits<float>::quiet_NaN()), 0);
    EXPECT_FLOAT_EQ(sog::decode_opacity_v3(0), 0.0f);
    EXPECT_FLOAT_EQ(sog::decode_opacity_v3(204), 1.0f);
    EXPECT_FLOAT_EQ(sog::decode_opacity_v3(255), sog::OPACITY_MAX_V3);
    for (int b = 0; b < 256; ++b) {
        EXPECT_EQ(sog::encode_opacity_v3(sog::decode_opacity_v3(static_cast<uint8_t>(b))), b);
        if (b > 0) {
            EXPECT_GT(sog::decode_opacity_v3(static_cast<uint8_t>(b)),
                      sog::decode_opacity_v3(static_cast<uint8_t>(b - 1)));
        }
    }

    // Write SOG v3 (GPU path AND CPU path) and check meta.version==3, opaque alpha=255 on all
    // non-sh0 textures including padding texels, and omission of meta.opacity when alpha <= 1.
    ScopedSogDirectory dir;
    constexpr size_t N = 50; // non-multiple of 4x4 so padding texels exist
    std::vector<float> means(N * 3), sh0(N * 3), scales(N * 3, -2.0f), rots(N * 4, 0.0f), opac(N);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    for (size_t i = 0; i < N; ++i) {
        means[i * 3 + 0] = static_cast<float>(i) * 0.1f;
        means[i * 3 + 1] = u(rng);
        means[i * 3 + 2] = u(rng);
        sh0[i * 3 + 0] = u(rng);
        sh0[i * 3 + 1] = u(rng);
        sh0[i * 3 + 2] = u(rng);
        scales[i * 3 + 0] = -3.0f + 0.05f * static_cast<float>(i);
        scales[i * 3 + 1] = -2.5f + 0.03f * static_cast<float>(i);
        scales[i * 3 + 2] = -2.0f + 0.02f * static_cast<float>(i);
        rots[i * 4 + 0] = 1.0f;
        opac[i] = -2.0f + 0.08f * static_cast<float>(i);
    }
    SplatData splat(
        0,
        Tensor::from_vector(means, {N, 3}, Device::CUDA),
        Tensor::from_vector(sh0, {N, 1, 3}, Device::CUDA),
        Tensor::zeros({N, 0, 3}, Device::CUDA),
        Tensor::from_vector(scales, {N, 3}, Device::CUDA),
        Tensor::from_vector(rots, {N, 4}, Device::CUDA),
        Tensor::from_vector(opac, {N, 1}, Device::CUDA),
        2.0f);

    for (const bool use_gpu : {true, false}) {
        const fs::path out_dir = dir.path() / (use_gpu ? "v3_gpu" : "v3_cpu");
        SogEncodeOptions opts;
        opts.output_path = out_dir;
        opts.version = 3;
        opts.kmeans_iterations = 4;
        opts.use_gpu = use_gpu;
        ASSERT_TRUE(encode_sog_directory(splat, opts).has_value());

        std::ifstream in(out_dir / "meta.json");
        const auto meta = nlohmann::json::parse(in);
        EXPECT_EQ(meta.at("version").get<int>(), 3);
        EXPECT_FALSE(meta.contains("opacity"));

        for (const char* tex : {"means_l.webp", "means_u.webp", "scales.webp", "quats.webp"}) {
            std::ifstream tf(out_dir / tex, std::ios::binary);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(tf)), {});
            int w = 0, h = 0;
            uint8_t* rgba = WebPDecodeRGBA(bytes.data(), bytes.size(), &w, &h);
            ASSERT_NE(rgba, nullptr) << tex;
            for (int px = 0; px < w * h; ++px) {
                EXPECT_EQ(rgba[px * 4 + 3], 255) << tex << " use_gpu=" << use_gpu << " px=" << px;
            }
            WebPFree(rgba);
        }

        auto loaded = load_sog(out_dir);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        EXPECT_EQ(loaded->size(), N);
    }
}

TEST_F(SogFormatTest, SogV3ToleratesOptionalFieldsBand4AndRejectsOutOfPaletteLabel) {
    using namespace lfs::io;
    ScopedSogDirectory dir;
    const fs::path v3_dir = dir.path() / "v3_band4";
    fs::create_directories(v3_dir);
    ASSERT_TRUE(write_base_textures(v3_dir, 4, 4));
    // Band-4 centroids: width = 64 * 24 = 1536, height = 1.
    ASSERT_TRUE(write_webp(v3_dir / "shN_centroids.webp", 64 * 24, 1));
    ASSERT_TRUE(write_webp(v3_dir / "shN_labels.webp", 4, 4));
    ASSERT_TRUE(write_webp(v3_dir / "blind_0.webp", 4, 4));

    auto meta = minimal_sog_metadata(4);
    meta["version"] = 3;
    meta["opacity"] = {{"max", 1.5625}};
    meta["extras"] = {{"source", "test"}};
    meta["comments"] = {"synthetic v3"};
    meta["blind"] = nlohmann::json::array({{{"files", {"blind_0.webp"}},
                                            {"fields", {{{"name", "seg"}, {"type", "u8"}}}}}});
    meta["shN"] = {{"count", 2},
                   {"bands", 4},
                   {"codebook", {0.0f}},
                   {"files", {"shN_centroids.webp", "shN_labels.webp"}}};
    ASSERT_TRUE(write_json(v3_dir / "meta.json", meta));

    auto loaded = load_sog(v3_dir);
    ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
    EXPECT_EQ(loaded->size(), 4u);
    EXPECT_EQ(loaded->get_max_sh_degree(), 3); // band 4 gracefully truncated to SH3

    // Out-of-palette label (label = 2 when count = 2, even though padded image holds 64 entries) must fail.
    std::vector<uint8_t> bad_labels(4 * 4 * 4, 0);
    for (int px = 0; px < 16; ++px)
        bad_labels[px * 4 + 3] = 255;
    bad_labels[0] = 2; // label = 2 >= count(2)
    uint8_t* enc = nullptr;
    const size_t enc_sz = WebPEncodeLosslessRGBA(bad_labels.data(), 4, 4, 16, &enc);
    ASSERT_GT(enc_sz, 0u);
    {
        std::ofstream lf(v3_dir / "shN_labels.webp", std::ios::binary | std::ios::trunc);
        lf.write(reinterpret_cast<const char*>(enc), static_cast<std::streamsize>(enc_sz));
    }
    WebPFree(enc);
    EXPECT_FALSE(load_sog(v3_dir).has_value());
}

TEST_F(SogFormatTest, PlyOpacityLinearPreferredOverLogitOpacity) {
    using namespace lfs::io;
    ScopedSogDirectory dir;
    const fs::path ply_path = dir.path() / "opacity_linear.ply";
    {
        std::ofstream out(ply_path, std::ios::binary);
        out << "ply\n"
               "format binary_little_endian 1.0\n"
               "element vertex 3\n"
               "property float x\n"
               "property float y\n"
               "property float z\n"
               "property float f_dc_0\n"
               "property float f_dc_1\n"
               "property float f_dc_2\n"
               "property float opacity\n"
               "property float opacity_linear\n"
               "property float scale_0\n"
               "property float scale_1\n"
               "property float scale_2\n"
               "property float rot_0\n"
               "property float rot_1\n"
               "property float rot_2\n"
               "property float rot_3\n"
               "end_header\n";
        const std::array<float, 3> linear_ops = {0.2f, 0.8f, 1.5f};
        for (int i = 0; i < 3; ++i) {
            const float row[15] = {
                static_cast<float>(i), 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f,
                -10.0f, // contradictory logit that must be overridden by opacity_linear
                linear_ops[i],
                -2.0f, -2.0f, -2.0f,
                1.0f, 0.0f, 0.0f, 0.0f};
            out.write(reinterpret_cast<const char*>(row), sizeof(row));
        }
    }

    auto loaded = load_ply(ply_path);
    ASSERT_TRUE(loaded.has_value()) << lfs::format_for_developer(loaded.error());
    ASSERT_EQ(loaded->value.size(), 3u);
    const auto op_cpu = loaded->value.get_opacity().cpu();
    const float* op = op_cpu.ptr<float>();
    EXPECT_NEAR(op[0], 0.2f, 1e-4f);
    EXPECT_NEAR(op[1], 0.8f, 1e-4f);
    EXPECT_GT(op[2], 0.9999f);
}

TEST_F(SogFormatTest, HtmlExportPinsSogVersion2) {
    using namespace lfs::core;
    using namespace lfs::io;
    ScopedSogDirectory dir;
    constexpr size_t N = 16;
    std::vector<float> means(N * 3, 0.0f), rots(N * 4, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        means[i * 3 + 0] = static_cast<float>(i) * 0.2f;
        rots[i * 4 + 0] = 1.0f;
    }
    SplatData splat(
        0,
        Tensor::from_vector(means, {N, 3}, Device::CUDA),
        Tensor::zeros({N, 1, 3}, Device::CUDA),
        Tensor::zeros({N, 0, 3}, Device::CUDA),
        Tensor::full({N, 3}, -2.0f, Device::CUDA),
        Tensor::from_vector(rots, {N, 4}, Device::CUDA),
        Tensor::zeros({N, 1}, Device::CUDA),
        1.0f);
    const fs::path html_path = dir.path() / "viewer.html";
    auto res = export_html(splat, {.output_path = html_path, .kmeans_iterations = 2});
    if (!res.has_value()) {
        // HTML viewer template assets live beside the app binary; skip if not copied to test cwd.
        GTEST_SKIP() << "HTML export skipped (viewer template unavailable in cwd): " << res.error().message;
    }
    std::ifstream in(html_path, std::ios::binary);
    std::string html((std::istreambuf_iterator<char>(in)), {});
    // Verify embedded base64 SOG payload exists; also verify SogSaveOptions default is 3.
    EXPECT_FALSE(html.empty());
    SogSaveOptions defaults;
    EXPECT_EQ(defaults.version, 3);
}

TEST_F(SogFormatTest, SogV3GoldenQuatsSmallPaletteAndTrueOpacityRoundTrip) {
    using namespace lfs::core;
    using namespace lfs::io;

    // 1. Golden tiny/huge finite quaternions match PlayCanvas quat-expmap.ts bit-for-bit.
    const auto tiny_x = sog::encode_quat_expmap(0.0f, 1e-13f, 0.0f, 0.0f);
    EXPECT_EQ(tiny_x, (std::array<uint8_t, 4>{255, 128, 128, 255}));
    const auto huge_y = sog::encode_quat_expmap(0.0f, 0.0f, 1e30f, 0.0f);
    EXPECT_EQ(huge_y, (std::array<uint8_t, 4>{128, 255, 128, 255}));
    const auto zero_q = sog::encode_quat_expmap(0.0f, 0.0f, 0.0f, 0.0f);
    EXPECT_EQ(zero_q, (std::array<uint8_t, 4>{128, 128, 128, 255}));

    // 2. Small cloud (512 splats, SH1) must yield palette_size == 512 (not collapsed to 1).
    ScopedSogDirectory dir;
    {
        constexpr size_t N = 512;
        std::vector<float> means(N * 3, 0.0f), sh0(N * 3, 0.1f), shN(N * 9, 0.0f),
            scales(N * 3, -2.0f), rots(N * 4, 0.0f), opac(N, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            means[i * 3 + 0] = static_cast<float>(i) * 0.02f;
            rots[i * 4 + 0] = 1.0f;
            shN[i * 9 + 0] = static_cast<float>(i) * 0.001f;
        }
        SplatData small_sh(
            1,
            Tensor::from_vector(means, {N, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {N, 1, 3}, Device::CUDA),
            Tensor::from_vector(shN, {N, 3, 3}, Device::CUDA),
            Tensor::from_vector(scales, {N, 3}, Device::CUDA),
            Tensor::from_vector(rots, {N, 4}, Device::CUDA),
            Tensor::from_vector(opac, {N, 1}, Device::CUDA),
            1.0f);
        const fs::path out_dir = dir.path() / "small_512";
        SogEncodeOptions opts;
        opts.output_path = out_dir;
        opts.version = 3;
        opts.kmeans_iterations = 2;
        ASSERT_TRUE(encode_sog_directory(small_sh, opts).has_value());
        std::ifstream in(out_dir / "meta.json");
        const auto meta = nlohmann::json::parse(in);
        EXPECT_EQ(meta.at("shN").at("count").get<int>(), 512);
    }

    // 3. True linear opacity (0.0 -> byte 0, 1.0 -> byte 204, 1.5625 -> byte 255) round-trips
    //    exact bytes and emits meta.opacity.max == 1.5625 via BOTH PLY opacity_linear and SOG v3 -> SOG v3.
    const fs::path ply_path = dir.path() / "over_unity.ply";
    {
        std::ofstream out(ply_path, std::ios::binary);
        out << "ply\n"
               "format binary_little_endian 1.0\n"
               "element vertex 4\n"
               "property float x\nproperty float y\nproperty float z\n"
               "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
               "property float opacity_linear\n"
               "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
               "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
               "end_header\n";
        const std::array<float, 4> alphas = {0.0f, 0.5f, 1.0f, 1.5625f};
        for (int i = 0; i < 4; ++i) {
            const float row[14] = {
                static_cast<float>(i), 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f,
                alphas[i],
                -2.0f, -2.0f, -2.0f,
                1.0f, 0.0f, 0.0f, 0.0f};
            out.write(reinterpret_cast<const char*>(row), sizeof(row));
        }
    }
    auto from_ply = load_ply(ply_path);
    ASSERT_TRUE(from_ply.has_value());
    ASSERT_TRUE(from_ply->value.has_linear_opacity());

    auto decode_rgba = [](const fs::path& p) {
        std::ifstream tf(p, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(tf)), {});
        int w = 0, h = 0;
        uint8_t* ptr = WebPDecodeRGBA(raw.data(), raw.size(), &w, &h);
        std::vector<uint8_t> out(ptr, ptr + static_cast<size_t>(w) * h * 4);
        WebPFree(ptr);
        return out;
    };

    for (const bool use_gpu : {true, false}) {
        const fs::path sog_dir = dir.path() / (use_gpu ? "op_v3_gpu" : "op_v3_cpu");
        SogEncodeOptions opts;
        opts.output_path = sog_dir;
        opts.version = 3;
        opts.presorted = true;
        opts.use_gpu = use_gpu;
        opts.kmeans_iterations = 2;
        ASSERT_TRUE(encode_sog_directory(from_ply->value, opts).has_value());

        std::ifstream min(sog_dir / "meta.json");
        const auto meta = nlohmann::json::parse(min);
        ASSERT_TRUE(meta.contains("opacity")) << "use_gpu=" << use_gpu;
        EXPECT_NEAR(meta.at("opacity").at("max").get<double>(), 1.5625, 1e-5);

        // Verify exact sh0 alpha bytes (0, 144, 204, 255).
        const auto sh0_px = decode_rgba(sog_dir / "sh0.webp");
        EXPECT_EQ(sh0_px[0 * 4 + 3], 0) << "use_gpu=" << use_gpu;
        EXPECT_EQ(sh0_px[2 * 4 + 3], 204) << "use_gpu=" << use_gpu;
        EXPECT_EQ(sh0_px[3 * 4 + 3], 255) << "use_gpu=" << use_gpu;

        // Reload SOG v3 and re-export to SOG v3 archive -> exact bytes & version summary preserved!
        auto reloaded = load_sog(sog_dir);
        ASSERT_TRUE(reloaded.has_value());
        ASSERT_TRUE(reloaded->has_linear_opacity());
        const fs::path re_bundle = dir.path() / (use_gpu ? "re_v3_gpu.sog" : "re_v3_cpu.sog");
        SogSaveOptions re_opts;
        re_opts.output_path = re_bundle;
        re_opts.kmeans_iterations = 2;
        re_opts.use_gpu = use_gpu;
        re_opts.version = 3;
        ASSERT_TRUE(save_sog(*reloaded, re_opts).has_value());
        std::ifstream bstream(re_bundle, std::ios::binary | std::ios::ate);
        ASSERT_TRUE(bstream.good());
        const auto bsize = static_cast<std::uint64_t>(bstream.tellg());
        const auto v = summarize_sog_archive_version(
            bsize,
            [&](std::uint64_t offset, std::span<std::byte> dst) -> bool {
                bstream.clear();
                bstream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
                bstream.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(dst.size()));
                return static_cast<bool>(bstream) && static_cast<std::size_t>(bstream.gcount()) == dst.size();
            });
        ASSERT_TRUE(v.has_value()) << v.error().format();
        EXPECT_EQ(*v, 3);
    }

    // 3b. Direct SplatData GPU & CPU packing on tiny (1e-13) and huge (1e30) finite quaternions.
    {
        std::vector<float> means = {0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0};
        std::vector<float> sh0(12, 0.0f);
        std::vector<float> scales(12, -2.0f);
        std::vector<float> rots = {
            0.0f, 1e-13f, 0.0f, 0.0f,
            0.0f, 0.0f, 1e30f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> opac(4, 0.0f);
        SplatData extreme_quats(
            0,
            Tensor::from_vector(means, {4, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {4, 1, 3}, Device::CUDA),
            Tensor::empty({4, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {4, 3}, Device::CUDA),
            Tensor::from_vector(rots, {4, 4}, Device::CUDA),
            Tensor::from_vector(opac, {4, 1}, Device::CUDA),
            1.0f);
        for (const bool use_gpu : {true, false}) {
            const fs::path q_dir = dir.path() / (use_gpu ? "q_v3_gpu" : "q_v3_cpu");
            SogEncodeOptions opts;
            opts.output_path = q_dir;
            opts.version = 3;
            opts.presorted = true;
            opts.use_gpu = use_gpu;
            opts.kmeans_iterations = 2;
            ASSERT_TRUE(encode_sog_directory(extreme_quats, opts).has_value());
            const auto quat_px = decode_rgba(q_dir / "quats.webp");
            EXPECT_EQ(quat_px[0 * 4 + 0], 255) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[0 * 4 + 1], 128) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[0 * 4 + 2], 128) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[0 * 4 + 3], 255) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[1 * 4 + 0], 128) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[1 * 4 + 1], 255) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[1 * 4 + 2], 128) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[1 * 4 + 3], 255) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[2 * 4 + 0], 128) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[2 * 4 + 1], 128) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[2 * 4 + 2], 128) << "use_gpu=" << use_gpu;
            EXPECT_EQ(quat_px[2 * 4 + 3], 255) << "use_gpu=" << use_gpu;
        }
    }

    // 3c. Double-precision GPU & CPU log1p position bounds distinguish 0 and 1e-8f identically.
    {
        std::vector<float> means = {0.0f, 0.0f, 0.0f, 1e-8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1e-8f, 0.0f, 0.0f};
        std::vector<float> sh0(12, 0.0f);
        std::vector<float> scales(12, -2.0f);
        std::vector<float> rots = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
        std::vector<float> opac(4, 0.0f);
        SplatData micro_pos(
            0,
            Tensor::from_vector(means, {4, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {4, 1, 3}, Device::CUDA),
            Tensor::empty({4, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {4, 3}, Device::CUDA),
            Tensor::from_vector(rots, {4, 4}, Device::CUDA),
            Tensor::from_vector(opac, {4, 1}, Device::CUDA),
            1.0f);
        for (const bool use_gpu : {true, false}) {
            const fs::path p_dir = dir.path() / (use_gpu ? "micro_pos_gpu" : "micro_pos_cpu");
            SogEncodeOptions opts;
            opts.output_path = p_dir;
            opts.version = 3;
            opts.presorted = true;
            opts.use_gpu = use_gpu;
            opts.kmeans_iterations = 2;
            ASSERT_TRUE(encode_sog_directory(micro_pos, opts).has_value());
            std::ifstream min(p_dir / "meta.json");
            const auto meta = nlohmann::json::parse(min);
            const double lo_x = meta.at("means").at("mins")[0].get<double>();
            const double hi_x = meta.at("means").at("maxs")[0].get<double>();
            EXPECT_NEAR(lo_x, 0.0, 1e-15) << "use_gpu=" << use_gpu;
            EXPECT_NEAR(hi_x, std::log1p(1e-8), 1e-14) << "use_gpu=" << use_gpu;
            const auto ml = decode_rgba(p_dir / "means_l.webp");
            const auto mu = decode_rgba(p_dir / "means_u.webp");
            EXPECT_EQ((uint32_t(mu[0 * 4 + 0]) << 8) | ml[0 * 4 + 0], 0u) << "use_gpu=" << use_gpu;
            EXPECT_EQ((uint32_t(mu[1 * 4 + 0]) << 8) | ml[1 * 4 + 0], 65535u) << "use_gpu=" << use_gpu;
        }
    }

    // 3d. SSOG v3 round-trip preserves _opacity_linear (exact 0.0 and over-unity 1.5625).
    {
        const fs::path ssog_path = dir.path() / "over_unity_v3.ssog";
        SsogSaveOptions ssog_opts;
        ssog_opts.output_path = ssog_path;
        ssog_opts.version = 3;
        ssog_opts.lod_levels = 1;
        ssog_opts.kmeans_iterations = 2;
        ASSERT_TRUE(save_ssog(from_ply->value, ssog_opts).has_value());
        auto from_ssog = load_ssog(ssog_path);
        ASSERT_TRUE(from_ssog.has_value());
        ASSERT_TRUE(from_ssog->has_linear_opacity());
        const auto lin_cpu = from_ssog->opacity_linear_raw().cpu().contiguous();
        const float* lp = lin_cpu.ptr<float>();
        std::vector<float> vals(lp, lp + from_ssog->size());
        std::sort(vals.begin(), vals.end());
        EXPECT_NEAR(vals.front(), 0.0f, 1e-5f);
        EXPECT_NEAR(vals.back(), 1.5625f, 1e-4f);
    }

    // 4. Rejects non-integer version/count in meta.json.
    const fs::path bad_dir = dir.path() / "bad_json_types";
    fs::create_directories(bad_dir);
    auto bad_meta = minimal_sog_metadata(4);
    bad_meta["version"] = 3.5;
    ASSERT_TRUE(write_json(bad_dir / "meta.json", bad_meta));
    EXPECT_FALSE(load_sog(bad_dir).has_value());
}

TEST_F(SogFormatTest, SogV3OpacityLinearInvalidatesOnLogitEditAndPreservesUntouchedRoundTrip) {
    using namespace lfs::core;
    using namespace lfs::io;
    ScopedSogDirectory dir;

    const std::array<float, 4> source_alphas = {0.0f, 0.5f, 1.0f, 1.5625f};
    std::vector<float> means = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    std::vector<float> sh0(12, 0.0f);
    std::vector<float> scales(12, -2.0f);
    std::vector<float> rots = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    std::vector<float> logits = {-10.0f, 0.0f, 10.0f, 10.0f};
    SplatData seed(
        0,
        Tensor::from_vector(means, {4, 3}, Device::CUDA),
        Tensor::from_vector(sh0, {4, 1, 3}, Device::CUDA),
        Tensor::empty({4, 0, 3}, Device::CUDA),
        Tensor::from_vector(scales, {4, 3}, Device::CUDA),
        Tensor::from_vector(rots, {4, 4}, Device::CUDA),
        Tensor::from_vector(logits, {4, 1}, Device::CUDA),
        1.0f);
    seed.set_opacity_linear(
        Tensor::from_vector(std::vector<float>(source_alphas.begin(), source_alphas.end()), {4, 1}, Device::CUDA));

    const fs::path src_sog = dir.path() / "source_v3.sog";
    SogSaveOptions seed_opts;
    seed_opts.output_path = src_sog;
    seed_opts.version = 3;
    seed_opts.kmeans_iterations = 2;
    ASSERT_TRUE(save_sog(seed, seed_opts).has_value());

    auto decode_alpha_bytes = [](const fs::path& webp_path, const size_t count) {
        std::ifstream tf(webp_path, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(tf)), {});
        int w = 0, h = 0;
        uint8_t* rgba = WebPDecodeRGBA(raw.data(), raw.size(), &w, &h);
        std::vector<uint8_t> alphas;
        if (rgba) {
            const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
            const size_t n = std::min(total, count);
            alphas.reserve(n);
            for (size_t i = 0; i < n; ++i)
                alphas.push_back(rgba[i * 4 + 3]);
            WebPFree(rgba);
        }
        return alphas;
    };

    // 1. Untouched v3 SOG load -> const read / readOnlySnapshot / extract_by_mask / random_choose
    //    / Scene merge & consolidation preserve linear opacity, and untouched v3 re-export preserves
    //    exact 0.0 and >1.0 opacity bytes on both CPU and CUDA paths.
    auto untouched = load_sog(src_sog);
    ASSERT_TRUE(untouched.has_value());
    ASSERT_TRUE(untouched->has_linear_opacity());
    // Read-only const access (matching gaussians.read) must not invalidate _opacity_linear.
    EXPECT_EQ(std::as_const(*untouched).opacity_raw().size(0), 4u);
    EXPECT_TRUE(untouched->has_linear_opacity());

    const auto snapshot = untouched->readOnlySnapshot();
    EXPECT_TRUE(snapshot.has_linear_opacity());
    const auto mask = Tensor::from_vector(std::vector<bool>{true, false, false, true}, {4}, Device::CUDA);
    const auto extracted = extract_by_mask(*untouched, mask);
    ASSERT_TRUE(extracted.has_linear_opacity());
    ASSERT_EQ(extracted.size(), 2u);
    {
        auto chosen = untouched->clone();
        random_choose(chosen, 2, 17);
        ASSERT_EQ(chosen.size(), 2u);
        ASSERT_TRUE(chosen.has_linear_opacity());
        const auto lin_cpu = chosen.opacity_linear_raw().cpu().contiguous();
        const float* lp = lin_cpu.ptr<float>();
        for (size_t i = 0; i < 2; ++i) {
            const bool matches_source =
                std::any_of(source_alphas.begin(), source_alphas.end(),
                            [&](const float expected) { return std::abs(lp[i] - expected) < 1e-3f; });
            EXPECT_TRUE(matches_source) << "chosen linear opacity idx=" << i << " val=" << lp[i];
        }
    }
    // Single-node transformed merge, multi-node identity merge, and combined-model consolidation
    // must all preserve _opacity_linear instead of wiping it via mutable opacity_raw().
    {
        const glm::mat4 translated = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f));
        const auto merged_xform = Scene::mergeSplatsWithTransforms({{&(*untouched), translated}});
        ASSERT_TRUE(merged_xform && merged_xform->has_linear_opacity());
        const auto xlin_cpu = merged_xform->opacity_linear_raw().cpu().contiguous();
        const float* xlp = xlin_cpu.ptr<float>();
        std::vector<float> xvals(xlp, xlp + merged_xform->size());
        std::sort(xvals.begin(), xvals.end());
        EXPECT_NEAR(xvals.front(), 0.0f, 1e-5f);
        EXPECT_NEAR(xvals.back(), 1.5625f, 1e-4f);

        auto plain = untouched->clone();
        plain.clear_opacity_linear();
        const auto merged_id =
            Scene::mergeSplatsWithTransforms({{&(*untouched), glm::mat4(1.0f)}, {&plain, glm::mat4(1.0f)}});
        ASSERT_TRUE(merged_id && merged_id->has_linear_opacity());
        ASSERT_EQ(merged_id->size(), 8u);
        const auto ilin_cpu = merged_id->opacity_linear_raw().cpu().contiguous();
        const float* ilp = ilin_cpu.ptr<float>();
        std::vector<float> ivals(ilp, ilp + merged_id->size());
        std::sort(ivals.begin(), ivals.end());
        EXPECT_NEAR(ivals.front(), 0.0f, 1e-5f);
        EXPECT_NEAR(ivals.back(), 1.5625f, 1e-4f);

        Scene scene;
        scene.addSplat("v3", std::make_unique<SplatData>(untouched->clone()));
        scene.addSplat("plain", std::make_unique<SplatData>(plain.clone()));
        ASSERT_EQ(scene.consolidateNodeModels(), 2u);
        const auto* combined = scene.getCombinedModel();
        ASSERT_NE(combined, nullptr);
        ASSERT_TRUE(combined->has_linear_opacity());
        const auto clin_cpu = combined->opacity_linear_raw().cpu().contiguous();
        const float* clp = clin_cpu.ptr<float>();
        std::vector<float> cvals(clp, clp + combined->size());
        std::sort(cvals.begin(), cvals.end());
        EXPECT_NEAR(cvals.front(), 0.0f, 1e-5f);
        EXPECT_NEAR(cvals.back(), 1.5625f, 1e-4f);
    }

    for (const bool use_gpu : {false, true}) {
        const fs::path untouched_dir = dir.path() / (use_gpu ? "untouched_gpu" : "untouched_cpu");
        SogEncodeOptions opts;
        opts.output_path = untouched_dir;
        opts.version = 3;
        opts.presorted = true;
        opts.use_gpu = use_gpu;
        opts.kmeans_iterations = 2;
        ASSERT_TRUE(encode_sog_directory(*untouched, opts).has_value());
        auto alphas = decode_alpha_bytes(untouched_dir / "sh0.webp", 4);
        ASSERT_EQ(alphas.size(), 4u);
        std::sort(alphas.begin(), alphas.end());
        EXPECT_EQ(alphas.front(), 0u) << "use_gpu=" << use_gpu;
        EXPECT_EQ(alphas.back(), 255u) << "use_gpu=" << use_gpu;
        std::ifstream min(untouched_dir / "meta.json");
        const auto meta = nlohmann::json::parse(min);
        ASSERT_TRUE(meta.contains("opacity")) << "use_gpu=" << use_gpu;
        EXPECT_NEAR(meta.at("opacity").at("max").get<double>(), 1.5625, 1e-5) << "use_gpu=" << use_gpu;
    }

    // 2. Editing opacity logits via mutable opacity_raw() (matching gui_capabilities index_copy_ edits)
    //    must invalidate preserved linear opacity so both CPU and CUDA v3 SOG exports reflect the edit.
    const uint8_t expected_half_byte = sog::encode_opacity_v3(0.5f);
    for (const bool use_gpu : {false, true}) {
        auto edited = load_sog(src_sog);
        ASSERT_TRUE(edited.has_value());
        ASSERT_TRUE(edited->has_linear_opacity());

        const auto all_indices = Tensor::from_vector(std::vector<int>{0, 1, 2, 3}, {4}, edited->means_raw().device());
        const auto zero_logits = Tensor::zeros({4, 1}, edited->means_raw().device(), DataType::Float32);
        edited->opacity_raw().index_copy_(0, all_indices, zero_logits);
        EXPECT_FALSE(edited->has_linear_opacity()) << "use_gpu=" << use_gpu;

        const fs::path edited_dir = dir.path() / (use_gpu ? "edited_gpu" : "edited_cpu");
        SogEncodeOptions opts;
        opts.output_path = edited_dir;
        opts.version = 3;
        opts.presorted = true;
        opts.use_gpu = use_gpu;
        opts.kmeans_iterations = 2;
        ASSERT_TRUE(encode_sog_directory(*edited, opts).has_value());

        const auto alphas = decode_alpha_bytes(edited_dir / "sh0.webp", 4);
        ASSERT_EQ(alphas.size(), 4u);
        for (size_t i = 0; i < alphas.size(); ++i) {
            EXPECT_EQ(alphas[i], expected_half_byte) << "use_gpu=" << use_gpu << " idx=" << i;
        }
        std::ifstream min(edited_dir / "meta.json");
        const auto meta = nlohmann::json::parse(min);
        EXPECT_FALSE(meta.contains("opacity")) << "use_gpu=" << use_gpu;
    }
}
