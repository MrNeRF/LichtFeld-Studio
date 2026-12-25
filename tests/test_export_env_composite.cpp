/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Each GPU export environment composite must match the shared CPU reference
// math (environment_math.hpp) that also drives the software video composite,
// and banded application must equal a single full-image pass.

#include "cuda_backend_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <vector>

#include "core/environment_math.hpp"
#include "core/image_io.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "environment_image.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/export_post_process.hpp"
#include "tensor_test_support.hpp"
#include <optional>

namespace {

    using lfs::core::Tensor;
    namespace envmath = lfs::core::envmath;

    TEST(EnvironmentMathTest, EquirectangularUvUsesForwardCenterAndUpTop) {
        const auto forward = envmath::equirectDirectionForUv(0.5f, 0.5f);
        EXPECT_NEAR(forward.x, 0.0f, 1e-6f);
        EXPECT_NEAR(forward.y, 0.0f, 1e-6f);
        EXPECT_NEAR(forward.z, -1.0f, 1e-6f);

        const auto top = envmath::equirectDirectionForUv(0.5f, 0.0f);
        EXPECT_NEAR(top.y, 1.0f, 1e-6f);
        const auto bottom = envmath::equirectDirectionForUv(0.5f, 1.0f);
        EXPECT_NEAR(bottom.y, -1.0f, 1e-6f);

        const auto left = envmath::equirectDirectionForUv(0.25f, 0.5f);
        const auto right = envmath::equirectDirectionForUv(0.75f, 0.5f);
        EXPECT_LT(left.x, 0.0f);
        EXPECT_GT(right.x, 0.0f);

        const auto seam = envmath::equirectUvForDirection({0.0f, 0.0f, 1.0f});
        EXPECT_NEAR(std::min(seam.u, 1.0f - seam.u), 0.0f, 1e-6f);
        EXPECT_NEAR(seam.v, 0.5f, 1e-6f);
    }

    TEST(EnvironmentImageLoadTest, MetadataProbeAllowsHeaderOnlyButEnvironmentValidationRequiresPixels) {
        const auto path = std::filesystem::temp_directory_path() / "lfs_environment_header.hdr";
        {
            std::ofstream file(path, std::ios::binary);
            file << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4096 +X 8192\n";
        }
        // Generic metadata probing remains header-only. HDR admission rejects an incomplete scanline payload.
        EXPECT_EQ(lfs::core::probe_image_info(path), (std::tuple{8192, 4096, 3}));
        EXPECT_THROW(lfs::rendering::probeEnvironmentImage(path), std::runtime_error);
        std::filesystem::remove(path);
        EXPECT_THROW(lfs::rendering::probeEnvironmentImage(path), std::runtime_error);
        EXPECT_THROW(lfs::rendering::probeEnvironmentImage({}), std::runtime_error);
        lfs::rendering::releaseEnvironmentImageCache();
    }

    TEST(EnvironmentImageLoadTest, ExtractsRgbFromRgbaSource) {
        const auto path = std::filesystem::temp_directory_path() / "lfs_rgba_environment_test.png";
        const std::vector<uint8_t> rgba = {10, 20, 30, 255, 40, 50, 60, 128};
        ASSERT_TRUE(lfs::core::save_png(path, rgba.data(), 2, 1, 4, 8, 0));

        const auto loaded = lfs::rendering::loadEnvironmentImage(path);
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (!loaded)
            FAIL() << loaded.error();
        ASSERT_EQ(loaded->pixels, (std::vector<float>{10.0f / 255.0f, 20.0f / 255.0f,
                                                      30.0f / 255.0f, 40.0f / 255.0f,
                                                      50.0f / 255.0f, 60.0f / 255.0f}));
    }

    TEST(EnvironmentImageLoadTest, PreservesUnicodePath) {
        const auto directory = std::filesystem::temp_directory_path() /
                               lfs::core::utf8_to_path("lfs_environment_環境");
        const auto path = directory / lfs::core::utf8_to_path("背景_é.png");
        std::error_code ec;
        std::filesystem::remove_all(directory, ec);
        ASSERT_TRUE(std::filesystem::create_directories(directory, ec)) << ec.message();

        const std::vector<uint8_t> rgb = {10, 20, 30};
        ASSERT_TRUE(lfs::core::save_png(path, rgb.data(), 1, 1, 3, 8, 0));

        const auto loaded = lfs::rendering::loadEnvironmentImage(path);
        lfs::rendering::releaseEnvironmentImageCache();
        std::filesystem::remove_all(directory, ec);

        ASSERT_TRUE(loaded.has_value()) << (loaded ? "" : loaded.error());
        EXPECT_EQ(loaded->path, path);
        EXPECT_EQ(loaded->pixels, (std::vector<float>{10.0f / 255.0f,
                                                      20.0f / 255.0f,
                                                      30.0f / 255.0f}));
    }

    TEST(EnvironmentImageLoadTest, ReportsMissingUnicodePathAsUtf8) {
        const auto path = std::filesystem::temp_directory_path() /
                          lfs::core::utf8_to_path("missing_environment_環境.hdr");
        std::error_code ec;
        std::filesystem::remove(path, ec);

        const auto loaded = lfs::rendering::loadEnvironmentImage(path);

        ASSERT_FALSE(loaded.has_value());
        EXPECT_NE(loaded.error().find(lfs::core::path_to_utf8(path)), std::string::npos);
    }

    const auto kEnvironmentAsset = std::filesystem::path(PROJECT_ROOT_PATH) /
                                   "src/visualizer/gui/assets/environments/alps_field_1k.hdr";
    constexpr int WIDTH = 96;
    constexpr int HEIGHT = 64;
    constexpr float FOCAL_LENGTH_MM = 26.0f;
    constexpr float EXPOSURE_EV = 0.7f;
    constexpr float ROTATION_DEGREES = 33.0f;

    [[nodiscard]] glm::mat3 testCameraRotation() {
        return glm::mat3(glm::rotate(glm::mat4(1.0f), glm::radians(25.0f), glm::vec3(0.3f, 0.9f, 0.1f)));
    }

    [[nodiscard]] std::vector<float> makeRgbChw() {
        std::vector<float> rgb(3u * HEIGHT * WIDTH);
        for (int y = 0; y < HEIGHT; ++y) {
            for (int x = 0; x < WIDTH; ++x) {
                const size_t idx = static_cast<size_t>(y) * WIDTH + x;
                rgb[idx] = static_cast<float>(x) / (WIDTH - 1);
                rgb[HEIGHT * WIDTH + idx] = static_cast<float>(y) / (HEIGHT - 1);
                rgb[2u * HEIGHT * WIDTH + idx] = 0.25f + 0.5f * static_cast<float>((x + y) % 7) / 6.0f;
            }
        }
        return rgb;
    }

    [[nodiscard]] std::vector<float> makeAlpha() {
        std::vector<float> alpha(static_cast<size_t>(HEIGHT) * WIDTH);
        for (size_t i = 0; i < alpha.size(); ++i) {
            alpha[i] = static_cast<float>(i % 256) / 255.0f;
        }
        return alpha;
    }

    [[nodiscard]] uint8_t quantizeU8(const float value) {
        const float clamped = std::min(std::max(value, 0.0f), 1.0f);
        return static_cast<uint8_t>(clamped * 255.0f + 0.5f);
    }

    [[nodiscard]] std::vector<uint8_t> cpuReferenceComposite(const lfs::rendering::EnvironmentImage& env,
                                                             const std::vector<float>& rgb_chw,
                                                             const std::vector<float>& alpha,
                                                             const bool equirectangular_view) {
        const glm::mat3 rotation = testCameraRotation();
        const auto [focal_x, focal_y] =
            lfs::rendering::computePixelFocalLengths({WIDTH, HEIGHT}, FOCAL_LENGTH_MM);
        const float exposure_factor = std::exp2(EXPOSURE_EV);
        const float rotation_radians = glm::radians(ROTATION_DEGREES);

        const auto fetch = [&](const int px, const int py) -> envmath::Vec3 {
            const size_t index =
                (static_cast<size_t>(py) * static_cast<size_t>(env.width) + static_cast<size_t>(px)) * 3u;
            return {env.pixels[index], env.pixels[index + 1], env.pixels[index + 2]};
        };

        std::vector<uint8_t> out(static_cast<size_t>(HEIGHT) * WIDTH * 3u);
        const size_t plane = static_cast<size_t>(HEIGHT) * WIDTH;
        for (int y = 0; y < HEIGHT; ++y) {
            for (int x = 0; x < WIDTH; ++x) {
                envmath::Vec3 dir = envmath::environmentWorldDirection(
                    static_cast<float>(x), static_cast<float>(y),
                    static_cast<float>(WIDTH), static_cast<float>(HEIGHT),
                    equirectangular_view, focal_x, focal_y,
                    static_cast<float>(WIDTH) * 0.5f, static_cast<float>(HEIGHT) * 0.5f,
                    &rotation[0][0]);
                dir = envmath::normalized(envmath::rotateAroundY(dir, rotation_radians));
                const auto uv = envmath::equirectUvForDirection(dir);
                const envmath::Vec3 hdr =
                    envmath::sampleEnvironmentBilinear(fetch, uv.u, uv.v, env.width, env.height);
                const envmath::Vec3 background = envmath::shadeEnvironmentRadiance(hdr, exposure_factor);

                const size_t idx = static_cast<size_t>(y) * WIDTH + x;
                const envmath::Vec3 rgb{rgb_chw[idx], rgb_chw[plane + idx], rgb_chw[2u * plane + idx]};
                const envmath::Vec3 blended = envmath::mix(background, rgb, alpha[idx]);
                out[idx * 3u] = quantizeU8(blended.x);
                out[idx * 3u + 1u] = quantizeU8(blended.y);
                out[idx * 3u + 2u] = quantizeU8(blended.z);
            }
        }
        return out;
    }

    [[nodiscard]] lfs::rendering::EnvironmentCompositeBandParams makeParams(const bool equirectangular_view) {
        const auto [focal_x, focal_y] =
            lfs::rendering::computePixelFocalLengths({WIDTH, HEIGHT}, FOCAL_LENGTH_MM);
        lfs::rendering::EnvironmentCompositeBandParams params;
        params.camera_rotation = testCameraRotation();
        params.full_size = {WIDTH, HEIGHT};
        params.y_offset = 0;
        params.focal_x = focal_x;
        params.focal_y = focal_y;
        params.center_x = static_cast<float>(WIDTH) * 0.5f;
        params.center_y = static_cast<float>(HEIGHT) * 0.5f;
        params.equirectangular_view = equirectangular_view;
        params.exposure = EXPOSURE_EV;
        params.rotation_degrees = ROTATION_DEGREES;
        return params;
    }

    class ExportEnvCompositeTest : public ::testing::TestWithParam<lfs::core::GpuBackend> {
    protected:
        void SetUp() override {
            if (!lfs::core::gpu_backend_available(GetParam()))
                GTEST_SKIP() << "Requested GPU backend unavailable";
            backend_scope_.emplace(GetParam());
            ASSERT_TRUE(std::filesystem::exists(kEnvironmentAsset)) << kEnvironmentAsset;
            auto loaded = lfs::rendering::getOrLoadEnvironmentMap(kEnvironmentAsset, GetParam());
            ASSERT_TRUE(loaded.has_value()) << loaded.error();
            env_map_ = *loaded;
            auto cpu = lfs::rendering::loadEnvironmentImage(kEnvironmentAsset);
            ASSERT_TRUE(cpu.has_value()) << cpu.error();
            env_cpu_ = std::move(*cpu);

            rgb_host_ = makeRgbChw();
            alpha_host_ = makeAlpha();
            rgb_ = Tensor::from_vector(rgb_host_, {3, HEIGHT, WIDTH}, lfs::core::Device::GPU);
            alpha_ = Tensor::from_vector(alpha_host_, {HEIGHT, WIDTH}, lfs::core::Device::GPU);
            ASSERT_TRUE(rgb_.is_valid());
            ASSERT_TRUE(alpha_.is_valid());
        }

        void TearDown() override {
            lfs::rendering::releaseEnvironmentMapCaches();
            env_map_.reset();
            rgb_ = {};
            alpha_ = {};
            if (GetParam() == lfs::core::GpuBackend::Vulkan) {
                EXPECT_TRUE(lfs::core::shutdown_gpu_backend(lfs::core::GpuBackend::Vulkan));
                for (const auto& message : lfs::test::vulkan_validation_messages())
                    ADD_FAILURE() << message;
            }
        }

        [[nodiscard]] std::vector<uint8_t> runComposite(const bool equirectangular_view, const int band_rows) {
            std::vector<uint8_t> out(static_cast<size_t>(HEIGHT) * WIDTH * 3u);
            auto params = makeParams(equirectangular_view);
            for (int y0 = 0; y0 < HEIGHT; y0 += band_rows) {
                const int band_height = std::min(band_rows, HEIGHT - y0);
                const auto rgb_band = rgb_.slice(1, y0, y0 + band_height).contiguous();
                const auto alpha_band = alpha_.slice(0, y0, y0 + band_height).contiguous();
                params.y_offset = y0;
                Tensor band_u8;
                auto composited = lfs::rendering::compositeEnvironmentBand(
                    *env_map_, params, rgb_band, alpha_band, band_u8);
                EXPECT_TRUE(composited.has_value()) << (composited ? "" : composited.error());
                const auto band_cpu = band_u8.cpu();
                std::memcpy(out.data() + static_cast<size_t>(y0) * WIDTH * 3u,
                            band_cpu.ptr<uint8_t>(),
                            static_cast<size_t>(band_height) * WIDTH * 3u);
            }
            return out;
        }

        std::shared_ptr<const lfs::rendering::EnvironmentMap> env_map_;
        lfs::rendering::EnvironmentImage env_cpu_;
        std::vector<float> rgb_host_;
        std::vector<float> alpha_host_;
        Tensor rgb_;
        Tensor alpha_;
        std::optional<lfs::core::GpuBackendScope> backend_scope_;
    };

    TEST_P(ExportEnvCompositeTest, PerspectiveMatchesCpuReference) {
        const auto gpu = runComposite(false, HEIGHT);
        const auto cpu = cpuReferenceComposite(env_cpu_, rgb_host_, alpha_host_, false);

        ASSERT_EQ(gpu.size(), cpu.size());
        int max_diff = 0;
        for (size_t i = 0; i < gpu.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(static_cast<int>(gpu[i]) - static_cast<int>(cpu[i])));
        }
        EXPECT_LE(max_diff, 1);
    }

    TEST_P(ExportEnvCompositeTest, EquirectangularViewMatchesCpuReference) {
        const auto gpu = runComposite(true, HEIGHT);
        const auto cpu = cpuReferenceComposite(env_cpu_, rgb_host_, alpha_host_, true);

        ASSERT_EQ(gpu.size(), cpu.size());
        int max_diff = 0;
        for (size_t i = 0; i < gpu.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(static_cast<int>(gpu[i]) - static_cast<int>(cpu[i])));
        }
        EXPECT_LE(max_diff, 1);
    }

    TEST_P(ExportEnvCompositeTest, BandedEqualsFullImage) {
        const auto full = runComposite(false, HEIGHT);
        const auto banded = runComposite(false, 13);

        EXPECT_EQ(full, banded);
    }

    TEST_P(ExportEnvCompositeTest, UnpackPackRoundtripIsExact) {
        std::vector<uint8_t> pixels(static_cast<size_t>(HEIGHT) * WIDTH * 4u);
        for (size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = static_cast<uint8_t>((i * 7u + 3u) % 256u);
        }
        auto band = Tensor::from_blob(pixels.data(), {HEIGHT, WIDTH, 4},
                                      lfs::core::Device::CPU, lfs::core::DataType::UInt8)
                        .gpu();

        Tensor rgb_chw;
        Tensor alpha;
        auto unpacked = lfs::rendering::unpackU8HwcBandToChwFloat(band, rgb_chw, &alpha);
        ASSERT_TRUE(unpacked.has_value()) << (unpacked ? "" : unpacked.error());

        Tensor repacked;
        auto packed = lfs::rendering::packChwFloatBandToU8Hwc(rgb_chw, &alpha, repacked);
        ASSERT_TRUE(packed.has_value()) << (packed ? "" : packed.error());

        const auto original_cpu = band.cpu();
        const auto repacked_cpu = repacked.cpu();
        ASSERT_EQ(repacked_cpu.numel(), original_cpu.numel());
        EXPECT_EQ(std::memcmp(original_cpu.ptr<uint8_t>(), repacked_cpu.ptr<uint8_t>(), pixels.size()), 0);
    }

    TEST_P(ExportEnvCompositeTest, RetainsStorageBackendWhenTheDefaultChanges) {
        const lfs::core::GpuBackendScope other(GetParam() == lfs::core::GpuBackend::CUDA
                                                   ? lfs::core::GpuBackend::Vulkan
                                                   : lfs::core::GpuBackend::CUDA);
        Tensor output;
        const auto status = lfs::rendering::compositeEnvironmentBand(*env_map_, makeParams(false), rgb_, alpha_, output);
        ASSERT_TRUE(status) << status.error();
        EXPECT_EQ(lfs::core::gpu_backend_of(output), GetParam());
        const auto expected = cpuReferenceComposite(env_cpu_, rgb_host_, alpha_host_, false);
        const auto actual = output.to_vector_uint8();
        ASSERT_EQ(expected.size(), actual.size());
        int max_diff = 0;
        for (size_t i = 0; i < actual.size(); ++i)
            max_diff = std::max(max_diff, std::abs(static_cast<int>(actual[i]) - expected[i]));
        EXPECT_LE(max_diff, 1);
    }

    TEST_P(ExportEnvCompositeTest, RejectsMalformedEnvironmentAndBand) {
        auto malformed = *env_map_;
        malformed.width += 1;
        Tensor output;
        EXPECT_FALSE(lfs::rendering::compositeEnvironmentBand(malformed, makeParams(false), rgb_, alpha_, output));
        auto params = makeParams(false);
        params.y_offset = HEIGHT;
        EXPECT_FALSE(lfs::rendering::compositeEnvironmentBand(*env_map_, params, rgb_, alpha_, output));
    }

    class ExportEnvironmentCudaCache : public lfs::test::CudaBackendTest {};

    TEST_F(ExportEnvironmentCudaCache, PublishedMapOutlivesItsUploadStream) {
        lfs::rendering::releaseEnvironmentMapCaches();
        cudaStream_t producer = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking), cudaSuccess);
        std::shared_ptr<const lfs::rendering::EnvironmentMap> map;
        {
            const lfs::core::CUDAStreamGuard guard(producer);
            const auto loaded = lfs::rendering::getOrLoadEnvironmentMap(kEnvironmentAsset, lfs::core::GpuBackend::CUDA);
            ASSERT_TRUE(loaded);
            map = *loaded;
        }
        EXPECT_EQ(map->pixels.stream(), nullptr);
        lfs::core::release_cuda_stream(producer);
        ASSERT_EQ(cudaStreamDestroy(producer), cudaSuccess);
        auto rgb = Tensor::full({3, 1, 1}, 0.2f, lfs::core::Device::GPU);
        auto alpha = Tensor::ones({1, 1}, lfs::core::Device::GPU);
        lfs::rendering::EnvironmentCompositeBandParams params;
        params.full_size = {1, 1};
        params.focal_x = params.focal_y = 1;
        Tensor output;
        ASSERT_TRUE(lfs::rendering::compositeEnvironmentBand(*map, params, rgb, alpha, output));
        EXPECT_EQ(output.to_vector_uint8(), (std::vector<uint8_t>{51, 51, 51}));
        lfs::rendering::releaseEnvironmentMapCaches();
    }

    TEST(ExportEnvironmentCache, KeepsCudaAndVulkanMapsSeparate) {
        using namespace lfs::core;
        if (!gpu_backend_available(GpuBackend::CUDA) || !gpu_backend_available(GpuBackend::Vulkan))
            GTEST_SKIP() << "Requires both GPU backends";
        auto cuda = lfs::rendering::getOrLoadEnvironmentMap(kEnvironmentAsset, GpuBackend::CUDA);
        auto vulkan = lfs::rendering::getOrLoadEnvironmentMap(kEnvironmentAsset, GpuBackend::Vulkan);
        ASSERT_TRUE(cuda) << cuda.error();
        ASSERT_TRUE(vulkan) << vulkan.error();
        EXPECT_NE(*cuda, *vulkan);
        EXPECT_EQ(gpu_backend_of((*cuda)->pixels), GpuBackend::CUDA);
        EXPECT_EQ(gpu_backend_of((*vulkan)->pixels), GpuBackend::Vulkan);
        EXPECT_EQ((*cuda)->pixels.to_vector(), (*vulkan)->pixels.to_vector());
        EXPECT_EQ(*lfs::rendering::getOrLoadEnvironmentMap(kEnvironmentAsset, GpuBackend::CUDA), *cuda);
        EXPECT_EQ(*lfs::rendering::getOrLoadEnvironmentMap(kEnvironmentAsset, GpuBackend::Vulkan), *vulkan);
        lfs::rendering::releaseEnvironmentMapCaches();
        // Active users retain their maps across a cache release.
        EXPECT_EQ((*cuda)->pixels.to_vector(), (*vulkan)->pixels.to_vector());
    }

    INSTANTIATE_TEST_SUITE_P(Backends, ExportEnvCompositeTest,
                             ::testing::ValuesIn(lfs::core::kCompiledGpuBackends),
                             [](const ::testing::TestParamInfo<lfs::core::GpuBackend>& info) {
                                 return info.param == lfs::core::GpuBackend::CUDA ? "CUDA" : info.param == lfs::core::GpuBackend::Vulkan ? "Vulkan"
                                                                                                                                         : "Metal";
                             });

    // The skybox composite runs on CUDA only.
    class ExportEnvCompositeSkyboxTest : public lfs::test::CudaBackendTest {};

    TEST_F(ExportEnvCompositeSkyboxTest, SkyboxBandMatchesCpuReferenceForPerspectiveOrthoAndBanded) {
        lfs::core::SkyboxSHSnapshot sky{};
        sky.degree = 1;
        sky.revision = 9;
        constexpr float inv_c0 = 1.0f / 0.28209479177387814f;
        constexpr float inv_c1 = 1.0f / 0.4886025119029199f;
        sky.coeffs[0] = (0.35f - 0.5f) * inv_c0;
        sky.coeffs[1] = (0.45f - 0.5f) * inv_c0;
        sky.coeffs[2] = (0.55f - 0.5f) * inv_c0;
        sky.coeffs[3] = 0.30f * inv_c1;
        sky.coeffs[4] = 0.35f * inv_c1;
        sky.coeffs[5] = 0.40f * inv_c1;

        const auto rgb_host = makeRgbChw();
        const auto alpha_host = makeAlpha();
        const auto rgb_gpu = Tensor::from_vector(rgb_host, {3, HEIGHT, WIDTH}, lfs::core::Device::GPU);
        const auto alpha_gpu = Tensor::from_vector(alpha_host, {HEIGHT, WIDTH}, lfs::core::Device::GPU);

        for (const bool ortho : {false, true}) {
            auto params = makeParams(false);
            params.orthographic = ortho;
            params.center_y = static_cast<float>(HEIGHT) * 0.25f; // Off-center top-origin cy

            Tensor full_u8;
            ASSERT_TRUE(lfs::rendering::compositeSkyboxBand(sky, params, rgb_gpu, alpha_gpu, full_u8));
            const auto full_cpu = full_u8.cpu();
            const auto* gpu_px = full_cpu.ptr<uint8_t>();

            // Banded composite must match full-image composite bit-identically.
            std::vector<uint8_t> banded_out(static_cast<size_t>(HEIGHT) * WIDTH * 3u);
            for (int y0 = 0; y0 < HEIGHT; y0 += 13) {
                const int bh = std::min(13, HEIGHT - y0);
                params.y_offset = y0;
                Tensor band_u8;
                ASSERT_TRUE(lfs::rendering::compositeSkyboxBand(
                    sky, params, rgb_gpu.slice(1, y0, y0 + bh).contiguous(),
                    alpha_gpu.slice(0, y0, y0 + bh).contiguous(), band_u8));
                const auto band_cpu = band_u8.cpu();
                std::memcpy(banded_out.data() + static_cast<size_t>(y0) * WIDTH * 3u,
                            band_cpu.ptr<uint8_t>(), static_cast<size_t>(bh) * WIDTH * 3u);
            }
            EXPECT_EQ(std::memcmp(gpu_px, banded_out.data(), banded_out.size()), 0);

            // Compare against CPU math reference.
            const float exposure_factor = std::exp2(params.exposure);
            const float rot_rad = glm::radians(params.rotation_degrees);
            const size_t plane = static_cast<size_t>(HEIGHT) * WIDTH;
            int max_diff = 0;
            for (int y = 0; y < HEIGHT; ++y) {
                for (int x = 0; x < WIDTH; ++x) {
                    auto dir = envmath::environmentWorldDirection(
                        static_cast<float>(x), static_cast<float>(y),
                        static_cast<float>(WIDTH), static_cast<float>(HEIGHT),
                        false, params.focal_x, params.focal_y, params.center_x, params.center_y,
                        &params.camera_rotation[0][0], ortho);
                    dir = envmath::rotateAroundY(dir, rot_rad);
                    const glm::vec3 data_dir = glm::normalize(
                        params.skybox_world_to_data * glm::vec3(dir.x, dir.y, dir.z));
                    const auto sky_rgb = lfs::core::eval_skybox_sh_rgb(sky, data_dir.x, data_dir.y, data_dir.z);
                    const envmath::Vec3 bg{
                        std::max(sky_rgb[0] * exposure_factor, 0.0f),
                        std::max(sky_rgb[1] * exposure_factor, 0.0f),
                        std::max(sky_rgb[2] * exposure_factor, 0.0f)};
                    const size_t idx = static_cast<size_t>(y) * WIDTH + x;
                    const envmath::Vec3 fg{rgb_host[idx], rgb_host[plane + idx], rgb_host[2u * plane + idx]};
                    const envmath::Vec3 blended = envmath::mix(bg, fg, alpha_host[idx]);
                    const uint8_t ref[3] = {quantizeU8(blended.x), quantizeU8(blended.y), quantizeU8(blended.z)};
                    for (int c = 0; c < 3; ++c)
                        max_diff = std::max(max_diff, std::abs(static_cast<int>(gpu_px[idx * 3u + c]) -
                                                               static_cast<int>(ref[c])));
                }
            }
            EXPECT_LE(max_diff, 1) << "ortho=" << ortho;
        }
    }

    TEST_F(ExportEnvCompositeSkyboxTest, SkyboxOverRgbaFloatMatchesCpuReferenceForHwcChwAndFlipY) {
        lfs::core::SkyboxSHSnapshot sky{};
        sky.degree = 1;
        sky.revision = 11;
        constexpr float inv_c0 = 1.0f / 0.28209479177387814f;
        constexpr float inv_c1 = 1.0f / 0.4886025119029199f;
        sky.coeffs[0] = (0.40f - 0.5f) * inv_c0;
        sky.coeffs[1] = (0.50f - 0.5f) * inv_c0;
        sky.coeffs[2] = (0.65f - 0.5f) * inv_c0;
        sky.coeffs[3] = 0.25f * inv_c1;
        sky.coeffs[4] = 0.30f * inv_c1;
        sky.coeffs[5] = 0.35f * inv_c1;

        const auto rgb_host = makeRgbChw();
        const auto alpha_host = makeAlpha();
        const size_t plane = static_cast<size_t>(HEIGHT) * WIDTH;

        std::vector<float> rgba_hwc(plane * 4u);
        std::vector<float> rgba_chw(plane * 4u);
        for (size_t i = 0; i < plane; ++i) {
            const float r = rgb_host[i];
            const float g = rgb_host[plane + i];
            const float b = rgb_host[2u * plane + i];
            const float a = alpha_host[i];
            rgba_hwc[i * 4u + 0u] = r;
            rgba_hwc[i * 4u + 1u] = g;
            rgba_hwc[i * 4u + 2u] = b;
            rgba_hwc[i * 4u + 3u] = a;
            rgba_chw[0u * plane + i] = r;
            rgba_chw[1u * plane + i] = g;
            rgba_chw[2u * plane + i] = b;
            rgba_chw[3u * plane + i] = a;
        }

        const Tensor hwc_gpu = Tensor::from_vector(rgba_hwc, {HEIGHT, WIDTH, 4}, lfs::core::Device::GPU);
        const Tensor chw_gpu = Tensor::from_vector(rgba_chw, {4, HEIGHT, WIDTH}, lfs::core::Device::GPU);

        auto params = makeParams(false);
        params.focal_x *= 1.1f;
        params.center_x = static_cast<float>(WIDTH) * 0.42f;
        params.center_y = static_cast<float>(HEIGHT) * 0.31f;

        for (const bool flip_y : {false, true}) {
            auto out_hwc_res = lfs::rendering::compositeSkyboxOverRgbaFloat(sky, params, hwc_gpu, flip_y);
            ASSERT_TRUE(out_hwc_res.has_value()) << out_hwc_res.error();
            auto out_chw_res = lfs::rendering::compositeSkyboxOverRgbaFloat(sky, params, chw_gpu, flip_y);
            ASSERT_TRUE(out_chw_res.has_value()) << out_chw_res.error();

            const auto hwc_cpu = out_hwc_res->cpu();
            const auto chw_cpu = out_chw_res->cpu();
            ASSERT_EQ(hwc_cpu.shape(), lfs::core::TensorShape({HEIGHT, WIDTH, 3}));
            ASSERT_EQ(chw_cpu.shape(), lfs::core::TensorShape({3, HEIGHT, WIDTH}));
            const float* hp = hwc_cpu.ptr<float>();
            const float* cp = chw_cpu.ptr<float>();

            const float exposure_factor = std::exp2(params.exposure);
            const float rot_rad = glm::radians(params.rotation_degrees);
            for (int y = 0; y < HEIGHT; ++y) {
                const float sample_y = flip_y ? static_cast<float>(HEIGHT - 1 - y) : static_cast<float>(y);
                for (int x = 0; x < WIDTH; ++x) {
                    auto dir = envmath::environmentWorldDirection(
                        static_cast<float>(x), sample_y,
                        static_cast<float>(WIDTH), static_cast<float>(HEIGHT),
                        false, params.focal_x, params.focal_y, params.center_x, params.center_y,
                        &params.camera_rotation[0][0], false);
                    dir = envmath::rotateAroundY(dir, rot_rad);
                    const glm::vec3 data_dir = glm::normalize(
                        params.skybox_world_to_data * glm::vec3(dir.x, dir.y, dir.z));
                    const auto sky_rgb = lfs::core::eval_skybox_sh_rgb(sky, data_dir.x, data_dir.y, data_dir.z);
                    const envmath::Vec3 bg{
                        std::max(sky_rgb[0] * exposure_factor, 0.0f),
                        std::max(sky_rgb[1] * exposure_factor, 0.0f),
                        std::max(sky_rgb[2] * exposure_factor, 0.0f)};
                    const size_t idx = static_cast<size_t>(y) * WIDTH + x;
                    const envmath::Vec3 fg{rgb_host[idx], rgb_host[plane + idx], rgb_host[2u * plane + idx]};
                    const envmath::Vec3 ref = envmath::mix(bg, fg, alpha_host[idx]);
                    EXPECT_NEAR(hp[idx * 3u + 0u], ref.x, 1e-5f);
                    EXPECT_NEAR(hp[idx * 3u + 1u], ref.y, 1e-5f);
                    EXPECT_NEAR(hp[idx * 3u + 2u], ref.z, 1e-5f);
                    EXPECT_NEAR(cp[0u * plane + idx], ref.x, 1e-5f);
                    EXPECT_NEAR(cp[1u * plane + idx], ref.y, 1e-5f);
                    EXPECT_NEAR(cp[2u * plane + idx], ref.z, 1e-5f);
                }
            }
        }
    }

    TEST_F(ExportEnvCompositeSkyboxTest, SkyboxBandAndRgbaFloatIncludeHighResResidualMap) {
        lfs::core::SkyboxSHSnapshot sky{};
        sky.degree = 1;
        sky.revision = 42;
        constexpr float inv_c0 = 1.0f / 0.28209479177387814f;
        sky.coeffs[0] = (0.35f - 0.5f) * inv_c0;
        sky.coeffs[1] = (0.45f - 0.5f) * inv_c0;
        sky.coeffs[2] = (0.55f - 0.5f) * inv_c0;
        sky.res_width = 64;
        sky.res_height = 32;
        sky.res_el_min = -0.04f;
        sky.res_e1 = {1.0f, 0.0f, 0.0f};
        sky.res_e2 = {0.0f, 0.0f, 1.0f};
        sky.res_u = {0.0f, 1.0f, 0.0f};
        sky.res_rgb.resize(static_cast<size_t>(sky.res_width * sky.res_height * 3));
        for (int y = 0; y < sky.res_height; ++y) {
            for (int x = 0; x < sky.res_width; ++x) {
                const size_t idx = (static_cast<size_t>(y) * sky.res_width + x) * 3u;
                sky.res_rgb[idx + 0] = 0.30f * std::sin(static_cast<float>(x) * 0.2f);
                sky.res_rgb[idx + 1] = 0.25f * static_cast<float>(y) / static_cast<float>(sky.res_height - 1);
                sky.res_rgb[idx + 2] = 0.20f * std::cos(static_cast<float>(x) * 0.15f);
            }
        }
        ASSERT_TRUE(sky.has_residual());

        const auto rgb_host = makeRgbChw();
        const std::vector<float> alpha_host(static_cast<size_t>(HEIGHT) * WIDTH, 0.0f);
        const size_t plane = static_cast<size_t>(HEIGHT) * WIDTH;
        std::vector<float> rgba_hwc(plane * 4u, 0.0f);
        const Tensor rgb_gpu = Tensor::from_vector(rgb_host, {3, HEIGHT, WIDTH}, lfs::core::Device::GPU);
        const Tensor alpha_gpu = Tensor::from_vector(alpha_host, {HEIGHT, WIDTH}, lfs::core::Device::GPU);
        const Tensor rgba_gpu = Tensor::from_vector(rgba_hwc, {HEIGHT, WIDTH, 4}, lfs::core::Device::GPU);

        auto params = makeParams(false);
        Tensor band_out;
        ASSERT_TRUE(lfs::rendering::compositeSkyboxBand(sky, params, rgb_gpu, alpha_gpu, band_out).has_value());
        auto float_out = lfs::rendering::compositeSkyboxOverRgbaFloat(sky, params, rgba_gpu, false);
        ASSERT_TRUE(float_out.has_value()) << float_out.error();

        const auto band_cpu = band_out.cpu();
        const auto float_cpu = float_out->cpu();
        const uint8_t* bp = band_cpu.ptr<uint8_t>();
        const float* fp = float_cpu.ptr<float>();

        const float exposure_factor = std::exp2(params.exposure);
        const float rot_rad = glm::radians(params.rotation_degrees);
        int max_u8_diff = 0;
        float max_f_diff = 0.0f;
        int residual_active_pixels = 0;
        for (int y = 0; y < HEIGHT; ++y) {
            for (int x = 0; x < WIDTH; ++x) {
                auto dir = envmath::environmentWorldDirection(
                    static_cast<float>(x), static_cast<float>(y),
                    static_cast<float>(WIDTH), static_cast<float>(HEIGHT),
                    false, params.focal_x, params.focal_y, params.center_x, params.center_y,
                    &params.camera_rotation[0][0], false);
                dir = envmath::rotateAroundY(dir, rot_rad);
                const glm::vec3 data_dir = glm::normalize(
                    params.skybox_world_to_data * glm::vec3(dir.x, dir.y, dir.z));
                const auto sky_rgb = lfs::core::eval_skybox_sh_rgb(sky, data_dir.x, data_dir.y, data_dir.z);
                float sh_only[3];
                lfs::core::eval_skybox_sh_rgb_raw(sky.coeffs.data(), sky.degree, data_dir.x, data_dir.y, data_dir.z,
                                                  sh_only);
                if (std::abs(sky_rgb[0] - sh_only[0]) > 0.05f || std::abs(sky_rgb[1] - sh_only[1]) > 0.05f) {
                    ++residual_active_pixels;
                }
                const size_t idx = static_cast<size_t>(y) * WIDTH + x;
                for (int c = 0; c < 3; ++c) {
                    const float ref_f = std::max(sky_rgb[c] * exposure_factor, 0.0f);
                    max_f_diff = std::max(max_f_diff, std::abs(fp[idx * 3u + c] - ref_f));
                    max_u8_diff = std::max(
                        max_u8_diff, std::abs(static_cast<int>(bp[idx * 3u + c]) - static_cast<int>(quantizeU8(ref_f))));
                }
            }
        }
        EXPECT_GT(residual_active_pixels, 100);
        EXPECT_LE(max_u8_diff, 1);
        EXPECT_LT(max_f_diff, 1e-4f);
        lfs::rendering::releaseEnvironmentMapCaches();
    }

} // namespace
