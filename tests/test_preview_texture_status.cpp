/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_codecs.hpp"
#include "core/image_io.hpp"
#include "core/path_utils.hpp"
#include "core/uuid.hpp"
#include "gui/rmlui/rml_preview_texture.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <numbers>
#include <thread>

using lfs::vis::gui::PreviewTextureLoader;
using lfs::vis::gui::PreviewTexturePixels;
using lfs::vis::gui::PreviewTextureStatus;

namespace {
    auto decode(const std::filesystem::path& path, int max_size, bool overlay) {
        return lfs::vis::gui::decodePreviewTexture(path, max_size, false, overlay);
    }
    auto decodeMask(const std::shared_ptr<const std::vector<std::byte>>& encoded, int max_size) {
        return lfs::vis::gui::decodePreviewTexture({}, max_size, false, true, encoded);
    }
    auto decodeUndistorted(const std::filesystem::path& path, int max_size,
                           const lfs::core::UndistortParams& params) {
        return lfs::vis::gui::decodePreviewTexture(path, max_size, false, false, {}, params);
    }

    // Handles are opaque to the loader; the upload callback stands in for a renderer.
    PreviewTextureStatus loadAndSettle(PreviewTextureLoader& loader, Rml::TextureHandle texture,
                                       const std::string& source, bool accept_upload) {
        const auto request = lfs::vis::gui::parsePreviewTextureRequest(source);
        EXPECT_TRUE(request);
        if (!request)
            return PreviewTextureStatus::Unknown;
        loader.load(texture, source, *request);
        EXPECT_EQ(loader.status(source), PreviewTextureStatus::Pending);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (loader.status(source) == PreviewTextureStatus::Pending && std::chrono::steady_clock::now() < deadline) {
            loader.uploadReady([accept_upload](Rml::TextureHandle, const Rml::String&, PreviewTexturePixels&) {
                return accept_upload;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return loader.status(source);
    }
} // namespace

class PreviewOverlayDecode : public ::testing::Test {
protected:
    void SetUp() override {
        directory = std::filesystem::temp_directory_path() / ("lfs-preview-" + lfs::core::generate_uuid_v4().to_string());
        ASSERT_TRUE(std::filesystem::create_directory(directory));
    }
    void TearDown() override {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    std::filesystem::path directory;
};

TEST_F(PreviewOverlayDecode, ExpiredMemoryProposalIsNotADecodeFailure) {
    const auto expired = decodeMask({}, 64);
    EXPECT_TRUE(expired.expired);
    EXPECT_TRUE(expired.pixels.empty());
    const auto corrupt = decodeMask(
        std::make_shared<const std::vector<std::byte>>(3, std::byte{0}), 64);
    EXPECT_FALSE(corrupt.expired);
    EXPECT_TRUE(corrupt.pixels.empty());
}

TEST_F(PreviewOverlayDecode, GrayscaleCoverageIsPremultipliedButOrdinaryPhotoStaysOpaque) {
    const auto path = directory / "gray.png";
    const std::array<unsigned char, 3> source{0, 128, 255};
    ASSERT_TRUE(lfs::core::save_png(path, source.data(), 3, 1, 1, 8, 1));
    const auto mask = decode(path, 64, true);
    ASSERT_EQ(mask.pixels.size(), 12u);
    for (std::size_t i = 0; i < source.size(); ++i)
        for (std::size_t c = 0; c < 4; ++c)
            EXPECT_EQ(mask.pixels[i * 4 + c], source[i]);
    const auto photo = decode(path, 64, false);
    ASSERT_EQ(photo.pixels.size(), 12u);
    for (std::size_t i = 0; i < source.size(); ++i)
        EXPECT_EQ(photo.pixels[i * 4 + 3], 255);
    const auto small = decode(path, 1, true);
    EXPECT_EQ(small.width, 1);
    EXPECT_EQ(small.height, 1);
    EXPECT_EQ(small.pixels, (std::vector<Rml::byte>{128, 128, 128, 128}));
    const auto encoded = std::make_shared<const std::vector<std::byte>>(
        lfs::core::image_codecs::encode_png(source, 3, 1, 1));
    ASSERT_FALSE(encoded->empty());
    const auto memory_mask = decodeMask(encoded, 64);
    EXPECT_EQ(memory_mask.width, mask.width);
    EXPECT_EQ(memory_mask.height, mask.height);
    EXPECT_EQ(memory_mask.pixels, mask.pixels);
    EXPECT_EQ(decodeMask(encoded, 1).pixels, small.pixels);
}

TEST_F(PreviewOverlayDecode, RgbaDownscaleDoesNotBleedTransparentColor) {
    const auto path = directory / "rgba.png";
    const std::array<unsigned char, 8> source{255, 0, 0, 0, 0, 0, 255, 128};
    ASSERT_TRUE(lfs::core::save_png(path, source.data(), 2, 1, 4, 8, 1));
    const auto original = decode(path, 64, true);
    EXPECT_EQ(original.pixels, (std::vector<Rml::byte>{0, 0, 0, 0, 0, 0, 128, 128}));
    const auto small = decode(path, 1, true);
    EXPECT_EQ(small.pixels, (std::vector<Rml::byte>{0, 0, 64, 64}));
}

TEST_F(PreviewOverlayDecode, GrayAlphaRetainsItsAlphaInsteadOfUsingGrayAsCoverage) {
    const auto path = directory / "gray-alpha.png";
    const std::array<unsigned char, 4> source{200, 0, 100, 128};
    ASSERT_TRUE(lfs::core::save_png(path, source.data(), 2, 1, 2, 8, 1));
    const auto decoded = decode(path, 64, true);
    EXPECT_EQ(decoded.pixels, (std::vector<Rml::byte>{0, 0, 0, 0, 50, 50, 50, 128}));
}

TEST_F(PreviewOverlayDecode, StatusFollowsLiveSourceAndRetirement) {
    const auto path = directory / "status.png";
    const std::array<unsigned char, 1> pixel{255};
    ASSERT_TRUE(lfs::core::save_png(path, pixel.data(), 1, 1, 1, 8, 1));
    const std::string source = "preview://path=" + lfs::core::path_to_utf8(path) + "&mode=mask&thumb=8&rev=1";

    PreviewTextureLoader loader;
    EXPECT_EQ(loader.status(source), PreviewTextureStatus::Unknown);
    EXPECT_EQ(loadAndSettle(loader, 1, source, true), PreviewTextureStatus::Ready);
    // A retired handle for the same source must not clear the live texture's status.
    EXPECT_EQ(loadAndSettle(loader, 2, source, false), PreviewTextureStatus::Error);
    loader.cancel(1);
    EXPECT_EQ(loader.status(source), PreviewTextureStatus::Error);
    loader.cancel(2);
    EXPECT_EQ(loader.status(source), PreviewTextureStatus::Unknown);
}

TEST_F(PreviewOverlayDecode, SameSourceHasIndependentRendererReadiness) {
    const auto path = directory / "shared.png";
    const std::array<unsigned char, 1> pixel{255};
    ASSERT_TRUE(lfs::core::save_png(path, pixel.data(), 1, 1, 1, 8, 1));
    const std::string source = "preview://path=" + lfs::core::path_to_utf8(path) + "&mode=mask&thumb=8&rev=1";

    PreviewTextureLoader main;
    PreviewTextureLoader external;
    EXPECT_EQ(loadAndSettle(main, 1, source, true), PreviewTextureStatus::Ready);
    EXPECT_EQ(external.status(source), PreviewTextureStatus::Unknown);
    EXPECT_EQ(loadAndSettle(external, 1, source, false), PreviewTextureStatus::Error);
    EXPECT_EQ(main.status(source), PreviewTextureStatus::Ready);
}

TEST_F(PreviewOverlayDecode, ExpiredMemoryPayloadReturnsToUnknown) {
    const std::string source = "preview://memory=proposal-1&mode=mask&thumb=8";
    PreviewTextureLoader loader;
    loader.setMemoryProvider([](std::string_view) { return std::weak_ptr<const std::vector<std::byte>>{}; });
    EXPECT_EQ(loadAndSettle(loader, 1, source, true), PreviewTextureStatus::Unknown);
}

TEST(PreviewTextureRequest, MemorySourcesAreBoundedMaskOverlays) {
    using lfs::vis::gui::parsePreviewTextureRequest;
    const auto mask = parsePreviewTextureRequest("preview://memory=a%2Fb&mode=mask&thumb=64");
    ASSERT_TRUE(mask);
    EXPECT_EQ(mask->memory_key, "a/b");
    EXPECT_TRUE(mask->mask_overlay);
    EXPECT_EQ(mask->max_size, 64);
    EXPECT_FALSE(parsePreviewTextureRequest("preview://memory=a&thumb=64"));
    EXPECT_FALSE(parsePreviewTextureRequest("preview://memory=a&mode=mask"));
    EXPECT_FALSE(parsePreviewTextureRequest("preview://memory=a&path=b&mode=mask&thumb=64"));
    EXPECT_FALSE(parsePreviewTextureRequest("preview://memory=a&kind=licht&mode=mask&thumb=64"));
}

TEST_F(PreviewOverlayDecode, UndistortParamsRemapsFisheyePinholeFacesAndRespectsMaxSize) {
    constexpr int kSize = 256;
    std::vector<unsigned char> source(static_cast<size_t>(kSize) * kSize * 3, 0);
    // Left half = red (240, 20, 20), right half = green (20, 240, 20).
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            const size_t idx = (static_cast<size_t>(y) * kSize + static_cast<size_t>(x)) * 3;
            if (x < kSize / 2) {
                source[idx + 0] = 240;
                source[idx + 1] = 20;
                source[idx + 2] = 20;
            } else {
                source[idx + 0] = 20;
                source[idx + 1] = 240;
                source[idx + 2] = 20;
            }
        }
    }
    const auto path = directory / "fisheye_split.png";
    ASSERT_TRUE(lfs::core::save_png(path, source.data(), kSize, kSize, 3, 8, 1));

    // Build fisheye +/-X pinhole view parameters directly on CPU (avoiding CUDA allocations in Camera).
    constexpr double kDeg = std::numbers::pi / 180.0;
    constexpr float kFocal = 70.0f;
    constexpr double kTilt = 60.0 * kDeg;
    constexpr double kOuter = 0.5773502691896257; // tan(30 deg) for a 90 deg hemisphere reach
    const int along_size = static_cast<int>(std::floor(kFocal * (std::tan(45.0 * kDeg) + kOuter)));
    const int across_size = static_cast<int>(std::floor(2.0 * kFocal * std::tan(51.0 * kDeg)));
    auto make_side_face = [&](const int sign) {
        const float c = static_cast<float>(std::cos(kTilt));
        const float t = static_cast<float>(sign * std::sin(kTilt));
        const float centre = sign > 0 ? static_cast<float>(along_size - kFocal * kOuter)
                                      : static_cast<float>(kFocal * kOuter);
        return lfs::core::UndistortParams{
            .src_fx = kFocal,
            .src_fy = kFocal,
            .src_cx = kSize * 0.5f,
            .src_cy = kSize * 0.5f,
            .dst_fx = kFocal,
            .dst_fy = kFocal,
            .dst_cx = centre,
            .dst_cy = across_size * 0.5f,
            .src_width = kSize,
            .src_height = kSize,
            .dst_width = along_size,
            .dst_height = across_size,
            .model_type = lfs::core::CameraModelType::FISHEYE,
            .distortion = {},
            .num_distortion = 0,
            .view = true,
            .view_rotation = {c, 0.0f, t, 0.0f, 1.0f, 0.0f, -t, 0.0f, c},
        };
    };
    const auto plus_x_params = make_side_face(1);
    const auto minus_x_params = make_side_face(-1);

    const auto plus_x = decodeUndistorted(path, 128, plus_x_params);
    const auto minus_x = decodeUndistorted(path, 128, minus_x_params);
    ASSERT_GT(plus_x.width, 0);
    ASSERT_GT(plus_x.height, 0);
    EXPECT_LE(std::max(plus_x.width, plus_x.height), 128);
    EXPECT_EQ(plus_x.pixels.size(), static_cast<size_t>(plus_x.width) * plus_x.height * 4u);
    const double expected_aspect =
        static_cast<double>(plus_x_params.dst_width) / static_cast<double>(plus_x_params.dst_height);
    const double decoded_aspect =
        static_cast<double>(plus_x.width) / static_cast<double>(plus_x.height);
    EXPECT_NEAR(decoded_aspect, expected_aspect, 0.05);

    auto mean_channel = [](const auto& decoded, const int channel) {
        double sum = 0.0;
        const size_t count = static_cast<size_t>(decoded.width) * decoded.height;
        for (size_t i = 0; i < count; ++i) {
            sum += static_cast<double>(decoded.pixels[i * 4 + static_cast<size_t>(channel)]);
        }
        return sum / static_cast<double>(count);
    };
    // +X face looks right -> green-dominant; -X face looks left -> red-dominant.
    EXPECT_GT(mean_channel(plus_x, 1), mean_channel(plus_x, 0) + 100.0);
    EXPECT_GT(mean_channel(minus_x, 0), mean_channel(minus_x, 1) + 100.0);
    EXPECT_DOUBLE_EQ(mean_channel(plus_x, 3), 255.0);
    EXPECT_DOUBLE_EQ(mean_channel(minus_x, 3), 255.0);
}
