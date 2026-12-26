/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/shared_image_ops.hpp"
#include <gtest/gtest.h>

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/failure_report.hpp"
#include "core/logger.hpp"
#include "io/pipelined_image_loader.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stb_image.h>
#include <tuple>
#include <vector>

#include "core/image_io.hpp"

namespace {

    float srgb_from_linear(const float v) {
        if (v <= 0.0031308f) {
            return v * 12.92f;
        }
        return 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    }

} // namespace

TEST(NormalPriorDecodeTest, SrgbEncodingToLinearRoundTrips) {
    for (const float v : {0.0f, 0.01f, 0.25f, 0.5f, 0.7354f, 0.9f, 1.0f}) {
        EXPECT_NEAR(lfs::core::srgb_encoding_to_linear(srgb_from_linear(v)), v, 1e-5f);
    }
    // The value that misled the linear decode: sRGB(0.5) encodes a zero
    // normal component but decodes linearly to 0.459.
    EXPECT_NEAR(lfs::core::srgb_encoding_to_linear(0.7354f), 0.5f, 1e-3f);
}

TEST(NormalPriorDecodeTest, SrgbNormalPriorToLinearChwFixesUnitNorm) {
    // Axis-aligned unit normals written through the sRGB display transform,
    // decoded with the (wrong) linear assumption first.
    const std::array<std::array<float, 3>, 3> normals = {{{0.f, 0.f, 1.f},
                                                          {0.f, 1.f, 0.f},
                                                          {-1.f, 0.f, 0.f}}};
    const size_t pixel_count = normals.size();
    std::vector<float> chw(pixel_count * 3);
    for (size_t i = 0; i < pixel_count; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            const float encoded = srgb_from_linear(normals[i][c] * 0.5f + 0.5f);
            chw[c * pixel_count + i] = encoded * 2.0f - 1.0f; // linear decode of sRGB data
        }
    }

    for (size_t i = 0; i < pixel_count; ++i) {
        const float x = chw[i];
        const float y = chw[pixel_count + i];
        const float z = chw[2 * pixel_count + i];
        EXPECT_GT(std::abs(std::sqrt(x * x + y * y + z * z) - 1.0f), 0.15f)
            << "linear decode of sRGB data should be visibly non-unit";
    }

    lfs::core::srgb_normal_prior_to_linear_chw(chw.data(), chw.size());

    for (size_t i = 0; i < pixel_count; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            EXPECT_NEAR(chw[c * pixel_count + i], normals[i][c], 2e-3f);
        }
    }
}

TEST(NormalPriorDecodeTest, IsNeutralNormalPriorRejectsNeutralGreyAndAcceptsUnitVectors) {
    // 8-bit 128/255 neutral grey (encoded in [0, 1]) has norm ~0.0068 < 0.1 -> neutral.
    EXPECT_TRUE(lfs::core::is_neutral_normal_prior(0.5f, 0.5f, 0.5f));
    EXPECT_TRUE(lfs::core::is_neutral_normal_prior(128.0f / 255.0f, 128.0f / 255.0f, 128.0f / 255.0f));
    // Valid encoded unit normals (both linear and sRGB-encoded) must not be dropped as neutral.
    EXPECT_FALSE(lfs::core::is_neutral_normal_prior(0.5f, 0.5f, 1.0f));
    EXPECT_FALSE(lfs::core::is_neutral_normal_prior(0.5f, 0.5f, 0.0f));
    EXPECT_FALSE(lfs::core::is_neutral_normal_prior(0.7354f, 0.7354f, 1.0f));
}

namespace {
    constexpr int normal_width = 64;
    constexpr int normal_height = 64;
    constexpr size_t normal_pixels = normal_width * normal_height;

    enum class NormalEncoding { Png8,
                                Png16,
                                Jpeg8,
                                Tiff8,
                                Tiff16,
                                TiffFloat };

    class PipelinedNormalDecode : public ::testing::TestWithParam<std::tuple<NormalEncoding, bool>> {
    protected:
        void SetUp() override {
            directory_ = std::filesystem::temp_directory_path() /
                         ("lfs_normal_decode_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            std::filesystem::create_directories(directory_);
        }
        void TearDown() override {
            std::error_code ec;
            std::filesystem::remove_all(directory_, ec);
        }

        // Independent uncompressed RGB TIFF with native sample precision.
        void write_tiff(const std::filesystem::path& path, int bits, bool floating,
                        const std::vector<uint32_t>& samples) {
            std::ofstream file(path, std::ios::binary);
            const auto put = [&](uint32_t value, int bytes) {
                for (int i = 0; i < bytes; ++i) {
                    file.put(static_cast<char>(value & 255));
                    value >>= 8;
                }
            };
            file.write("II", 2);
            put(42, 2);
            put(8, 4);
            put(10, 2);
            const auto tag = [&](uint16_t id, uint16_t type, uint32_t count, uint32_t value) {
                put(id, 2);
                put(type, 2);
                put(count, 4);
                put(value, 4);
            };
            tag(256, 4, 1, normal_width);
            tag(257, 4, 1, normal_height);
            tag(258, 3, 3, 134); // RGB bits per sample
            tag(259, 3, 1, 1);
            tag(262, 3, 1, 2);
            tag(273, 4, 1, 146);
            tag(277, 3, 1, 3);
            tag(278, 4, 1, normal_height);
            tag(279, 4, 1, samples.size() * (bits / 8));
            tag(339, 3, 3, 140); // sample formats
            put(0, 4);
            for (int i = 0; i < 3; ++i)
                put(bits, 2);
            for (int i = 0; i < 3; ++i)
                put(floating ? 3 : 1, 2);
            for (auto value : samples)
                put(value, bits / 8);
            ASSERT_TRUE(file.good());
        }
        std::filesystem::path directory_;
    };
} // namespace

TEST_P(PipelinedNormalDecode, PreservesSamplesTransformsAndCache) {
    using namespace lfs::core;
    const auto [encoding, transform] = GetParam();
    const bool png = encoding == NormalEncoding::Png8 || encoding == NormalEncoding::Png16;
    const bool jpeg = encoding == NormalEncoding::Jpeg8;
    const bool floating = encoding == NormalEncoding::TiffFloat;
    const int bits = floating ? 32 : (encoding == NormalEncoding::Png16 || encoding == NormalEncoding::Tiff16 ? 16 : 8);
    const auto rgb_path = directory_ / "image.png";
    const auto normal_path = directory_ / (png ? "normal.PNG" : jpeg     ? "normal.jpg"
                                                            : bits == 16 ? "normal.tif"
                                                                         : "normal.TIFF");
    const std::array<uint16_t, 8> pattern{0, 1, 257, 12345, 32768, 48001, 65534, 65535};
    std::vector<uint8_t> u8;
    std::vector<uint16_t> u16;
    std::vector<uint32_t> samples;
    std::vector<float> encoded;
    for (size_t i = 0; i < normal_pixels * 3; ++i) {
        const auto value = pattern[i % pattern.size()];
        u8.push_back(static_cast<uint8_t>(value >> 8));
        u16.push_back(value);
        const float v = floating ? (static_cast<float>(i % 96) + 0.125f) / 97.0f : bits == 16 ? value / 65535.0f
                                                                                              : u8.back() / 255.0f;
        encoded.push_back(v);
        samples.push_back(floating ? std::bit_cast<uint32_t>(v) : bits == 16 ? value
                                                                             : u8.back());
    }
    ASSERT_TRUE(save_png(rgb_path, u8.data(), normal_width, normal_height, 3, 8, 1));
    if (png) {
        ASSERT_TRUE(save_png(normal_path, bits == 16 ? static_cast<void*>(u16.data()) : static_cast<void*>(u8.data()), normal_width, normal_height, 3, bits, 1));
    } else if (jpeg) {
        ASSERT_TRUE(save_img_data(normal_path, {u8.data(), normal_width, normal_height, 3}));
        int w, h, c;
        auto* decoded = stbi_load(normal_path.string().c_str(), &w, &h, &c, 3);
        ASSERT_NE(decoded, nullptr);
        // The loader decodes through load_image. Its rounding may differ from stb's, but by no more than a few steps.
        auto [samples8, width8, height8, channels8] = load_image(normal_path, 1, 0);
        ASSERT_NE(samples8, nullptr);
        ASSERT_EQ((std::array{width8, height8, channels8}), (std::array{normal_width, normal_height, 3}));
        int decoder_gap = 0;
        for (size_t i = 0; i < encoded.size(); ++i) {
            encoded[i] = samples8[i] / 255.0f;
            decoder_gap = std::max(decoder_gap, std::abs(int(samples8[i]) - int(decoded[i])));
        }
        free_image(samples8);
        stbi_image_free(decoded);
        EXPECT_LE(decoder_gap, 3);
    } else {
        write_tiff(normal_path, bits, floating, samples);
    }
    std::vector<float> expected(normal_pixels * 3);
    const std::array<float, 9> rotation{0, -1, 0, 1, 0, 0, 0, 0, 1};
    for (size_t i = 0; i < normal_pixels; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            const float v = encoded[i * 3 + c];
            expected[c * normal_pixels + i] = (transform ? srgb_encoding_to_linear(v) : v) * 2.0f - 1.0f;
        }
    }
    if (transform) {
        flip_normal_prior_yz_chw(expected.data(), normal_pixels);
        transform_normal_prior_world_to_camera_chw(expected.data(), normal_pixels, rotation);
    }
    lfs::io::PipelinedLoaderConfig config;
    config.backend = lfs::core::default_gpu_backend();
    config.io_threads = 1;
    config.cold_process_threads = 1;
    config.decoder_pool_size = 1;
    config.output_queue_size = 2;
    config.prefetch_count = 2;
    lfs::io::PipelinedImageLoader loader(config);
    lfs::io::ImageRequest request;
    request.path = rgb_path;
    request.normal_path = normal_path;
    request.sequence_id = 1;
    request.normal_srgb = transform;
    request.normal_flip_yz = transform;
    request.normal_transform_world_to_camera = transform;
    request.normal_world_to_camera = rotation;
    request.aux_target_width = transform ? normal_width / 2 : normal_width;
    request.aux_target_height = transform ? normal_height / 2 : normal_height;
    // A prior larger than its target is resized to it by the loader, which caches the result;
    // one no larger travels at its own size and the loss enlarges it.
    const bool own_size = !transform;
    request.normal_own_size = own_size;
    // What the loader delivers for a larger prior, and what its cache gives on later visits:
    // (n+1)/2 rounded to 16 bits after the resize, decoded as n = 2v - 1 and, normals alone
    // taking the unpaired path, renormalized by a same-size prior pass (zero below length 0.5).
    const auto reference = resize_normal_prior(Tensor::from_vector(expected, {3, normal_height, normal_width}, Device::GPU),
                                               request.aux_target_height, request.aux_target_width)
                               .cpu()
                               .to_vector();
    std::vector<float> old_cached(reference.size());
    const size_t target_pixels = reference.size() / 3;
    for (size_t i = 0; i < target_pixels; ++i) {
        float n[3];
        float norm2 = 0.0f;
        for (size_t c = 0; c < 3; ++c) {
            const float v = std::clamp(reference[c * target_pixels + i] * 0.5f + 0.5f, 0.0f, 1.0f);
            n[c] = std::floor(v * 65535.0f + 0.5f) * (1.0f / 65535.0f) * 2.0f - 1.0f;
            norm2 += n[c] * n[c];
        }
        for (size_t c = 0; c < 3; ++c)
            old_cached[c * target_pixels + i] = norm2 >= 0.25f ? n[c] / std::sqrt(norm2) : 0.0f;
    }
    std::vector<float> first_visit;
    for (int pass = 0; pass < 2; ++pass) {
        SCOPED_TRACE(pass);
        loader.prefetch({request});
        auto ready = loader.try_get_for(std::chrono::seconds(20));
        ASSERT_TRUE(ready.has_value());
        ASSERT_TRUE(ready->normal.has_value());
        if (ready->normal_ready)
            ready->normal_ready->wait();
        EXPECT_EQ(ready->normal_own_size, own_size);
        if (!own_size) {
            ASSERT_EQ(ready->normal->shape(), (TensorShape({3, size_t(request.aux_target_height),
                                                            size_t(request.aux_target_width)})));
            const auto values = ready->normal->cpu().to_vector();
            const auto& visit_reference = pass == 0 ? reference : old_cached;
            for (size_t i = 0; i < values.size(); ++i)
                ASSERT_NEAR(values[i], visit_reference[i], 2e-6f) << "sample " << i;
            std::filesystem::remove(normal_path);
            ++request.sequence_id;
            continue;
        }
        // The normals arrive transformed at their own size, with the size to enlarge them to.
        ASSERT_EQ(ready->normal->shape(), (TensorShape({3, normal_height, normal_width})));
        EXPECT_EQ(ready->prior_target_width, request.aux_target_width);
        EXPECT_EQ(ready->prior_target_height, request.aux_target_height);
        const auto delivered = ready->normal->cpu().to_vector();
        if (pass == 0)
            first_visit = delivered;
        else
            ASSERT_EQ(delivered, first_visit) << "a cached visit must deliver what the first visit delivered";
        const auto values = lfs::core::fit_image_prior(*ready->normal, request.aux_target_height, request.aux_target_width,
                                                       request.aux_target_height, request.aux_target_width, true)
                                .cpu()
                                .to_vector();
        ASSERT_EQ(values.size(), reference.size());
        float old_cache_gap = 0.0f;
        for (size_t i = 0; i < values.size(); ++i) {
            ASSERT_NEAR(values[i], reference[i], 2e-6f) << "sample " << i;
            old_cache_gap = std::max(old_cache_gap, std::abs(values[i] - old_cached[i]));
        }
        // One 16-bit step of the (n+1)/2 encoding is 2/65535 in normal units.
        EXPECT_LE(old_cache_gap, 2.0f / 65535.0f);
        RecordProperty(pass == 0 ? "old_cache_gap_first" : "old_cache_gap_cached", std::to_string(old_cache_gap));
        // A second successful read must come from the cache.
        std::filesystem::remove(normal_path);
        ++request.sequence_id;
    }
    EXPECT_GT(loader.get_stats().hot_path_hits, 0u);
    EXPECT_EQ(loader.get_stats().aggregate_sidecar_tally.normal.failed, 0u);
}

INSTANTIATE_TEST_SUITE_P(Formats, PipelinedNormalDecode,
                         ::testing::Combine(::testing::Values(NormalEncoding::Png8, NormalEncoding::Png16, NormalEncoding::Jpeg8,
                                                              NormalEncoding::Tiff8, NormalEncoding::Tiff16, NormalEncoding::TiffFloat),
                                            ::testing::Bool()));

TEST(NormalPriorDecodeTest, Truncated16BitPngRejectedByProbeAndDegradesAtWarnLevel) {
    using namespace lfs::core;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("lfs_normal_truncated_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    struct DirCleanup {
        std::filesystem::path path;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } cleanup{dir};

    std::vector<uint8_t> rgb8(normal_pixels * 3, 128);
    std::vector<uint16_t> rgb16(normal_pixels * 3, 32768);
    const auto rgb_path = dir / "image.png";
    const auto normal_path = dir / "normal16.png";
    ASSERT_TRUE(save_png(rgb_path, rgb8.data(), normal_width, normal_height, 3, 8, 1));
    ASSERT_TRUE(save_png(normal_path, rgb16.data(), normal_width, normal_height, 3, 16, 1));

    // Complete 16-bit PNG probes cleanly.
    const auto [w, h, c] = get_image_info(normal_path);
    EXPECT_EQ(w, normal_width);
    EXPECT_EQ(h, normal_height);
    EXPECT_EQ(c, 3);

    // Truncate the tail (removing the PNG IEND chunk and part of IDAT) to simulate
    // an interrupted write. Probing must reject it so auto-generate can replace it.
    const auto full_size = std::filesystem::file_size(normal_path);
    ASSERT_GT(full_size, 128u);
    std::filesystem::resize_file(normal_path, full_size / 2);
    EXPECT_THROW((void)get_image_info(normal_path), std::runtime_error);

    // In PipelinedImageLoader with optional sidecar policy, decoding the truncated
    // 16-bit normal map must degrade cleanly at Warn level (not Error) and flag normal_failed.
    reset_failure_report_dedup_for_testing();
    std::atomic<int> warn_reports{0};
    std::atomic<int> error_reports{0};
    const auto log_token = Logger::get().add_log_handler(
        [&](const LogLevel level, const SourceSite&, const std::string_view message) {
            if (message.find("optional sidecar degradation") == std::string_view::npos) {
                return;
            }
            if (level == LogLevel::Warn) {
                warn_reports.fetch_add(1, std::memory_order_relaxed);
            } else if (level >= LogLevel::Error) {
                error_reports.fetch_add(1, std::memory_order_relaxed);
            }
        });
    struct LogGuard {
        LogHandlerToken token;
        ~LogGuard() { Logger::get().remove_log_handler(token); }
    } log_guard{log_token};

    lfs::io::PipelinedLoaderConfig cfg;
    cfg.io_threads = 1;
    cfg.cold_process_threads = 1;
    cfg.decoder_pool_size = 1;
    cfg.output_queue_size = 2;
    cfg.prefetch_count = 2;
    lfs::io::PipelinedImageLoader loader(cfg);
    lfs::io::ImageRequest req;
    req.path = rgb_path;
    req.normal_path = normal_path;
    req.sequence_id = 1;
    loader.prefetch({req});

    auto ready = loader.try_get_for(std::chrono::seconds(20));
    ASSERT_TRUE(ready.has_value());
    EXPECT_FALSE(ready->normal.has_value());
    EXPECT_TRUE(ready->normal_failed);
    EXPECT_EQ(loader.get_stats().aggregate_sidecar_tally.normal.failed, 1u);
    EXPECT_EQ(warn_reports.load(std::memory_order_relaxed), 1);
    EXPECT_EQ(error_reports.load(std::memory_order_relaxed), 0);
}

TEST(NormalPriorDecodeTest, LoadImageU16PngMatrixPreservesChannelsAndSamples) {
    using namespace lfs::core;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("lfs_png_u16_matrix_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    struct DirCleanup {
        std::filesystem::path path;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } cleanup{dir};

    constexpr int W = 17;
    constexpr int H = 13;
    // 1. 16-bit grayscale PNG -> load_image_u16 expands to 3-channel RGB identically.
    {
        std::vector<uint16_t> gray(W * H);
        for (size_t i = 0; i < gray.size(); ++i)
            gray[i] = static_cast<uint16_t>((i * 257u + 19u) & 0xFFFFu);
        const auto p = dir / "gray16.png";
        ASSERT_TRUE(save_png(p, gray.data(), W, H, 1, 16, 1));
        auto [data, w, h, c] = load_image_u16(p);
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(w, W);
        EXPECT_EQ(h, H);
        EXPECT_EQ(c, 3);
        for (size_t i = 0; i < gray.size(); ++i) {
            EXPECT_EQ(data[3 * i + 0], gray[i]);
            EXPECT_EQ(data[3 * i + 1], gray[i]);
            EXPECT_EQ(data[3 * i + 2], gray[i]);
        }
        free_image(data);

        // High-bitdepth grayscale helper reads compact 1-channel float32 normalized by 65535.
        auto [gdata, gw, gh] = load_image_gray_high_bitdepth(p);
        ASSERT_NE(gdata, nullptr);
        EXPECT_EQ(gw, W);
        EXPECT_EQ(gh, H);
        for (size_t i = 0; i < gray.size(); ++i)
            EXPECT_NEAR(gdata[i], static_cast<float>(gray[i]) / 65535.0f, 1e-6f);
        free_image(gdata);
    }

    // 2. 16-bit RGB and RGBA PNGs -> load_image_u16 strips alpha and preserves RGB bit-for-bit.
    for (const int src_c : {3, 4}) {
        std::vector<uint16_t> pixels(W * H * src_c);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = static_cast<uint16_t>((i * 521u + 7u) & 0xFFFFu);
        const auto p = dir / (src_c == 3 ? "rgb16.png" : "rgba16.png");
        ASSERT_TRUE(save_png(p, pixels.data(), W, H, src_c, 16, 1));
        auto [data, w, h, c] = load_image_u16(p);
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(w, W);
        EXPECT_EQ(h, H);
        EXPECT_EQ(c, 3);
        for (int i = 0; i < W * H; ++i) {
            for (int ch = 0; ch < 3; ++ch)
                EXPECT_EQ(data[3 * i + ch], pixels[src_c * i + ch]);
        }
        free_image(data);
    }

    // 3. 8-bit RGB PNG decoded through load_image_u16 expands 8->16 cleanly (v * 257).
    {
        std::vector<uint8_t> rgb8(W * H * 3);
        for (size_t i = 0; i < rgb8.size(); ++i)
            rgb8[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
        const auto p = dir / "rgb8.png";
        ASSERT_TRUE(save_png(p, rgb8.data(), W, H, 3, 8, 1));
        auto [data, w, h, c] = load_image_u16(p);
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(w, W);
        EXPECT_EQ(h, H);
        EXPECT_EQ(c, 3);
        for (size_t i = 0; i < rgb8.size(); ++i)
            EXPECT_EQ(data[i], static_cast<uint16_t>(rgb8[i]) * 257u);
        free_image(data);
    }

    // 4. Truncated 16-bit PNG fails cleanly instead of returning partial rows.
    {
        std::vector<uint16_t> rgb16(W * H * 3, 40000);
        const auto p = dir / "trunc16.png";
        ASSERT_TRUE(save_png(p, rgb16.data(), W, H, 3, 16, 1));
        const auto full_size = std::filesystem::file_size(p);
        std::filesystem::resize_file(p, full_size / 2);
        EXPECT_THROW((void)load_image_u16(p), std::runtime_error);
    }
}
