/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/tensor.hpp"
#include "io/cache_image_loader.hpp"
#include "io/exporter.hpp"
#include "io/filesystem_utils.hpp"
#include "licht_test_support.hpp"
#include "training/kernels/mask_preprocess.hpp"
#include "training/metrics/eval_mask.hpp"
#include "training/metrics/metrics.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <initializer_list>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using lfs::core::Camera;
using lfs::core::CameraModelType;
using lfs::core::DataType;
using lfs::core::Device;
using lfs::core::Tensor;
using lfs::core::UndistortParams;
using lfs::core::param::MaskMode;
using lfs::training::classify_keep_mask_for_metrics;
using lfs::training::load_alpha_masked_metrics_inputs;
using lfs::training::load_eval_mask;
using lfs::training::load_external_mask_for_metrics;
using lfs::training::LoadedMetricsMask;
using lfs::training::MetricsEvaluator;
using lfs::training::MetricsMaskLoadConfig;

namespace {

    constexpr std::array<uint8_t, 6> kBandBytes{127, 128, 200, 250, 251, 255};
    constexpr std::array<uint8_t, 6> kExpectedKeep{0, 0, 0, 0, 1, 1};
    constexpr int kBandW = 3;
    constexpr int kBandH = 2;

    class UniqueTempDir {
    public:
        explicit UniqueTempDir(const std::string_view prefix) {
            static std::atomic<uint64_t> seq{0};
            path_ = std::filesystem::temp_directory_path() /
                    std::format("{}_{}_{}", prefix,
                                std::chrono::steady_clock::now().time_since_epoch().count(),
                                seq.fetch_add(1, std::memory_order_relaxed));
            std::filesystem::create_directories(path_);
        }

        ~UniqueTempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }

        UniqueTempDir(const UniqueTempDir&) = delete;
        UniqueTempDir& operator=(const UniqueTempDir&) = delete;

        const std::filesystem::path& path() const { return path_; }

    private:
        std::filesystem::path path_;
    };

    bool cuda_available() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    void install_cache_image_loader() {
        lfs::io::CacheLoader::getInstance(false);
        lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
            return lfs::io::CacheLoader::getInstance().load_cached_image(
                p.path,
                {.resize_factor = p.resize_factor,
                 .max_width = p.max_width,
                 .cuda_stream = p.stream,
                 .output_uint8 = p.output_uint8,
                 .mask_grayscale = p.mask_grayscale});
        });
    }

    void ensure_image_loader() {
        static bool initialized = false;
        if (initialized) {
            return;
        }
        install_cache_image_loader();
        initialized = true;
    }

    struct RestoreCacheImageLoader {
        ~RestoreCacheImageLoader() { install_cache_image_loader(); }
    };

    MetricsMaskLoadConfig sai_config() {
        MetricsMaskLoadConfig cfg;
        cfg.mask_mode = MaskMode::SegmentAndIgnore;
        cfg.mask_threshold = 0.5f;
        cfg.invert_masks = false;
        cfg.resize_factor = -1;
        cfg.max_width = 0;
        return cfg;
    }

    std::shared_ptr<Camera> make_camera(const std::filesystem::path& image_path,
                                        const std::filesystem::path& mask_path,
                                        const int width,
                                        const int height,
                                        const Tensor& radial = Tensor(),
                                        const std::filesystem::path& depth_path = {},
                                        const std::filesystem::path& normal_path = {}) {
        auto R = Tensor::eye(3, Device::CPU);
        auto T = Tensor::from_vector({0.0f, 0.0f, 1.0f}, {3}, Device::CPU);
        const float fx = static_cast<float>(width);
        const float fy = static_cast<float>(height);
        const float cx = 0.5f * static_cast<float>(width);
        const float cy = 0.5f * static_cast<float>(height);
        return std::make_shared<Camera>(
            R, T, fx, fy, cx, cy,
            radial, Tensor(), CameraModelType::PINHOLE,
            image_path.filename().string(), image_path, mask_path,
            width, height, 0, 0, depth_path, normal_path);
    }

    void write_gray_png(const std::filesystem::path& path,
                        const std::vector<uint8_t>& hw,
                        const int height,
                        const int width) {
        ASSERT_EQ(hw.size(), static_cast<size_t>(height) * static_cast<size_t>(width));
        ASSERT_TRUE(lfs::core::save_png(path, hw.data(), width, height, 1, 8, 0));
    }

    void write_rgb_png(const std::filesystem::path& path,
                       const int height,
                       const int width,
                       const uint8_t value = 128) {
        std::vector<uint8_t> hwc(static_cast<size_t>(height) * static_cast<size_t>(width) * 3, value);
        ASSERT_TRUE(lfs::core::save_png(path, hwc.data(), width, height, 3, 8, 0));
    }

    void write_rgba_png(const std::filesystem::path& path,
                        const std::vector<uint8_t>& alpha_hw,
                        const int height,
                        const int width) {
        ASSERT_EQ(alpha_hw.size(), static_cast<size_t>(height) * static_cast<size_t>(width));
        std::vector<uint8_t> rgba(static_cast<size_t>(height) * static_cast<size_t>(width) * 4);
        for (size_t i = 0; i < alpha_hw.size(); ++i) {
            rgba[i * 4 + 0] = 64;
            rgba[i * 4 + 1] = 96;
            rgba[i * 4 + 2] = 160;
            rgba[i * 4 + 3] = alpha_hw[i];
        }
        ASSERT_TRUE(lfs::core::save_png(path, rgba.data(), width, height, 4, 8, 0));
    }

    std::vector<uint8_t> mask_bytes(const Tensor& mask) {
        EXPECT_TRUE(mask.is_valid());
        EXPECT_EQ(mask.dtype(), DataType::UInt8);
        auto cpu = mask.cpu().contiguous();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return cpu.to_vector_uint8();
    }

    std::vector<uint8_t> normalized_bytes(const Tensor& mask) {
        const auto values = mask.to(DataType::Float32).cpu().to_vector();
        std::vector<uint8_t> bytes(values.size());
        std::transform(values.begin(), values.end(), bytes.begin(), [](const float value) {
            return static_cast<uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
        });
        return bytes;
    }

    uint8_t canonical_three_class_byte(const uint8_t value) {
        const int semantic_class = lfs::core::classify_three_class(value);
        return semantic_class == 0 ? uint8_t{0} : (semantic_class == 1 ? uint8_t{128} : uint8_t{255});
    }

    void expect_keep(const Tensor& mask, const std::vector<uint8_t>& expected, const char* where) {
        const auto got = mask_bytes(mask);
        ASSERT_EQ(got.size(), expected.size()) << where;
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(got[i], expected[i]) << where << " pixel " << i
                                           << " authored=" << static_cast<int>(kBandBytes[i % kBandBytes.size()]);
        }
    }

    Tensor uint8_hw(const std::vector<uint8_t>& hw, const int height, const int width) {
        auto t = Tensor::empty(
            {static_cast<size_t>(height), static_cast<size_t>(width)},
            Device::CPU, DataType::UInt8);
        std::copy(hw.begin(), hw.end(), t.ptr<uint8_t>());
        return t;
    }

    void write_placeholder(const std::filesystem::path& path) {
        std::ofstream file(path, std::ios::binary);
        file.put('\0');
    }

    struct PriorLoaderState {
        std::filesystem::path depth_path;
        std::filesystem::path alternate_depth_path;
        std::filesystem::path normal_path;
        std::filesystem::path alternate_normal_path;
        int depth_calls = 0;
        int normal_calls = 0;
        bool fail_depth = false;
        bool invalid_normal = false;

        Tensor load(const lfs::core::ImageLoadParams& params) {
            constexpr int source_width = 12;
            constexpr int source_height = 8;
            if (params.path == depth_path || params.path == alternate_depth_path) {
                ++depth_calls;
                if (fail_depth)
                    throw std::runtime_error("requested depth failure");
                const float value = params.path == alternate_depth_path ? 0.75f : 0.25f;
                return Tensor::full({1, source_height, source_width}, value, Device::CPU);
            }
            if (params.path == normal_path || params.path == alternate_normal_path) {
                ++normal_calls;
                if (invalid_normal)
                    return {};
                const size_t plane = static_cast<size_t>(source_width * source_height);
                std::vector<float> values(3 * plane);
                const std::array<float, 3> encoded = params.path == alternate_normal_path
                                                         ? std::array<float, 3>{0.6f, 0.8f, 0.9f}
                                                         : std::array<float, 3>{0.8f, 0.6f, 0.9f};
                for (size_t channel = 0; channel < encoded.size(); ++channel)
                    std::fill_n(values.begin() + channel * plane, plane, encoded[channel]);
                return Tensor::from_vector(values, {3, source_height, source_width}, Device::CPU);
            }
            return lfs::io::CacheLoader::getInstance().load_cached_image(
                params.path,
                {.resize_factor = params.resize_factor,
                 .max_width = params.max_width,
                 .cuda_stream = params.stream,
                 .output_uint8 = params.output_uint8,
                 .mask_grayscale = params.mask_grayscale});
        }
    };

    UndistortParams prior_undistort_params() {
        UndistortParams params{};
        params.src_fx = 10.0f;
        params.src_fy = 10.0f;
        params.src_cx = 6.0f;
        params.src_cy = 4.0f;
        params.dst_fx = 8.0f;
        params.dst_fy = 8.0f;
        params.dst_cx = 5.0f;
        params.dst_cy = 3.0f;
        params.src_width = 12;
        params.src_height = 8;
        params.dst_width = 10;
        params.dst_height = 6;
        params.model_type = CameraModelType::PINHOLE;
        return params;
    }

    std::array<float, 3> first_normal(const Tensor& normal) {
        const auto values = normal.cpu().to_vector();
        const size_t plane = normal.shape()[1] * normal.shape()[2];
        return {values[0], values[plane], values[2 * plane]};
    }

    void expect_tensor_shape(const Tensor& tensor, const std::initializer_list<size_t> expected) {
        ASSERT_TRUE(tensor.is_valid());
        ASSERT_EQ(tensor.ndim(), expected.size());
        size_t axis = 0;
        for (const size_t extent : expected)
            EXPECT_EQ(tensor.shape()[axis++], extent);
    }

    float first_tensor_value(const Tensor& tensor) {
        const auto values = tensor.cpu().to_vector();
        EXPECT_FALSE(values.empty());
        return values.empty() ? 0.0f : values.front();
    }

} // namespace

TEST(CameraPriorCacheKey, EqualityIncludesAllIdentityFields) {
    const lfs::core::PriorCacheKey base{.resize_factor = 2, .max_width = 640, .undistorted = true};
    EXPECT_EQ(base, (lfs::core::PriorCacheKey{.resize_factor = 2, .max_width = 640, .undistorted = true}));
    EXPECT_NE(base, (lfs::core::PriorCacheKey{.resize_factor = 1, .max_width = 640, .undistorted = true}));
    EXPECT_NE(base, (lfs::core::PriorCacheKey{.resize_factor = 2, .max_width = 320, .undistorted = true}));
    EXPECT_NE(base, (lfs::core::PriorCacheKey{.resize_factor = 2, .max_width = 640, .undistorted = false}));

    const Camera::NormalPriorDecode decode{};
    auto changed = decode;
    changed.srgb = true;
    EXPECT_NE(decode, changed);
    changed = decode;
    changed.flip_yz = true;
    EXPECT_NE(decode, changed);
    changed = decode;
    changed.world_space = true;
    EXPECT_NE(decode, changed);
    changed = decode;
    changed.world_rotation[1] = 0.25f;
    EXPECT_NE(decode, changed);
}

TEST(CameraPriorCache, DepthReloadsForEveryKeyAndKeepsTensorAndKeyTogether) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_depth_prior_cache");
    const auto image_path = tmp.path() / "image.png";
    const auto depth_path = tmp.path() / "depth.bin";
    const auto alternate_depth_path = tmp.path() / "depth_alternate.bin";
    write_rgb_png(image_path, 8, 12);
    write_placeholder(depth_path);
    write_placeholder(alternate_depth_path);

    PriorLoaderState state{
        .depth_path = depth_path,
        .alternate_depth_path = alternate_depth_path,
    };
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&state](const lfs::core::ImageLoadParams& params) {
        return state.load(params);
    });

    auto camera = make_camera(image_path, {}, 12, 8, Tensor(), depth_path);
    const int image_width_before = camera->image_width();
    const int image_height_before = camera->image_height();
    const bool image_size_loaded_before = camera->image_size_loaded();
    const auto original = camera->load_and_get_depth(-1, 0);
    expect_tensor_shape(original, {8, 12});
    EXPECT_FLOAT_EQ(first_tensor_value(original), 0.25f);
    EXPECT_EQ(state.depth_calls, 1);
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {8, 12});
    EXPECT_EQ(state.depth_calls, 1) << "an identical key must reuse the cache";

    expect_tensor_shape(camera->load_and_get_depth(2, 0), {4, 6});
    EXPECT_EQ(state.depth_calls, 2);
    EXPECT_EQ(camera->image_width(), image_width_before);
    EXPECT_EQ(camera->image_height(), image_height_before);
    EXPECT_EQ(camera->image_size_loaded(), image_size_loaded_before);
    expect_tensor_shape(camera->load_and_get_depth(-1, 5), {3, 5});
    EXPECT_EQ(state.depth_calls, 3);

    camera->set_depth_path(alternate_depth_path);
    const auto alternate = camera->load_and_get_depth(-1, 5);
    EXPECT_EQ(state.depth_calls, 4);
    EXPECT_FLOAT_EQ(first_tensor_value(alternate), 0.75f);

    state.fail_depth = true;
    EXPECT_THROW(camera->load_and_get_depth(4, 0), std::runtime_error);
    EXPECT_EQ(state.depth_calls, 5);
    state.fail_depth = false;
    expect_tensor_shape(camera->load_and_get_depth(4, 0), {2, 3});
    EXPECT_EQ(state.depth_calls, 6) << "a failed load must not publish its key";

    camera->adopt_undistortion(prior_undistort_params());
    camera->prepare_undistortion();
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {6, 10});
    EXPECT_EQ(state.depth_calls, 7);
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {6, 10});
    EXPECT_EQ(state.depth_calls, 7);

    Camera moved(std::move(*camera));
    expect_tensor_shape(moved.load_and_get_depth(-1, 0), {6, 10});
    EXPECT_EQ(state.depth_calls, 7) << "move construction must carry tensor and key together";
    Camera assigned;
    assigned = std::move(moved);
    expect_tensor_shape(assigned.load_and_get_depth(-1, 0), {6, 10});
    EXPECT_EQ(state.depth_calls, 7) << "move assignment must carry tensor and key together";

    Camera transformed(assigned, assigned.world_view_transform());
    expect_tensor_shape(transformed.load_and_get_depth(-1, 0), {6, 10});
    EXPECT_EQ(state.depth_calls, 8) << "a transformed copy must start with no prior cache";
    expect_tensor_shape(transformed.read_depth_prior(-1, 5), {3, 5});
    EXPECT_EQ(state.depth_calls, 9);
    expect_tensor_shape(transformed.load_and_get_depth(-1, 0), {6, 10});
    EXPECT_EQ(state.depth_calls, 9) << "a preview read must not evict the training cache";
}

// Catches a preview source swap that readers on other threads see half done, or that keeps the priors of the
// photograph it replaced.
TEST(CameraPriorCache, ImageSourceSwapsPathAndAvailabilityTogether) {
    UniqueTempDir tmp("lfs_image_source_swap");
    const auto image_path = tmp.path() / "image.png";
    const auto next_image_path = tmp.path() / "next.png";
    const auto depth_path = tmp.path() / "depth.bin";
    write_rgb_png(image_path, 8, 12);
    write_rgb_png(next_image_path, 8, 12);
    write_placeholder(depth_path);
    PriorLoaderState state{.depth_path = depth_path};
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&state](const lfs::core::ImageLoadParams& params) {
        return state.load(params);
    });

    auto camera = make_camera(image_path, {}, 12, 8, Tensor(), depth_path);
    const auto initial = camera->source_state();
    ASSERT_TRUE(initial.has_image);
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {8, 12});
    ASSERT_EQ(state.depth_calls, 1);

    camera->set_image_source(image_path, true);
    EXPECT_EQ(camera->source_state().generation, initial.generation);
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {8, 12});
    EXPECT_EQ(state.depth_calls, 1) << "an unchanged source keeps its priors";

    camera->set_image_source(next_image_path, true);
    auto source = camera->source_state();
    EXPECT_EQ(source.image_path, next_image_path);
    EXPECT_TRUE(source.has_image);
    EXPECT_GT(source.generation, initial.generation);
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {8, 12});
    EXPECT_EQ(state.depth_calls, 2) << "another photograph invalidates the priors of the last";

    const auto available_generation = source.generation;
    camera->set_has_image(false);
    source = camera->source_state();
    EXPECT_FALSE(source.has_image);
    EXPECT_FALSE(camera->has_image());
    EXPECT_GT(source.generation, available_generation);
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {8, 12});
    EXPECT_EQ(state.depth_calls, 3);

    camera->set_image_source({}, false);
    std::atomic<bool> stop{false};
    std::atomic<size_t> torn{0};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_acquire)) {
            const auto snapshot = camera->source_state();
            if (snapshot.has_image == snapshot.image_path.empty())
                ++torn;
        }
    });
    for (int i = 0; i < 2000; ++i)
        camera->set_image_source(i % 2 ? next_image_path : std::filesystem::path{}, i % 2 == 1);
    stop.store(true, std::memory_order_release);
    reader.join();
    EXPECT_EQ(torn.load(), 0u);
}

TEST(CameraPriorCache, NormalReloadsForEveryKeyDecodeAndPoseDependency) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_normal_prior_cache");
    const auto image_path = tmp.path() / "image.png";
    const auto normal_path = tmp.path() / "normal.bin";
    const auto alternate_normal_path = tmp.path() / "normal_alternate.bin";
    write_rgb_png(image_path, 8, 12);
    write_placeholder(normal_path);
    write_placeholder(alternate_normal_path);

    PriorLoaderState state{
        .normal_path = normal_path,
        .alternate_normal_path = alternate_normal_path,
    };
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&state](const lfs::core::ImageLoadParams& params) {
        return state.load(params);
    });

    auto camera = make_camera(image_path, {}, 12, 8, Tensor(), {}, normal_path);
    const int image_width_before = camera->image_width();
    const int image_height_before = camera->image_height();
    const bool image_size_loaded_before = camera->image_size_loaded();
    const Camera::NormalPriorDecode decode{};
    const auto original = camera->load_and_get_normal(-1, 0, decode, false);
    const auto original_vector = first_normal(original);
    expect_tensor_shape(original, {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 1);
    expect_tensor_shape(camera->load_and_get_normal(-1, 0, decode, false), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 1) << "an identical key must reuse the cache";

    expect_tensor_shape(camera->load_and_get_normal(2, 0, decode, false), {3, 4, 6});
    EXPECT_EQ(state.normal_calls, 2);
    EXPECT_EQ(camera->image_width(), image_width_before);
    EXPECT_EQ(camera->image_height(), image_height_before);
    EXPECT_EQ(camera->image_size_loaded(), image_size_loaded_before);
    expect_tensor_shape(camera->load_and_get_normal(-1, 5, decode, false), {3, 3, 5});
    EXPECT_EQ(state.normal_calls, 3);
    expect_tensor_shape(camera->load_and_get_normal(-1, 0, decode, false), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 4);
    expect_tensor_shape(camera->load_and_get_normal(-1, 0, decode, true), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 5) << "apply_undistortion is part of the key even before preparation";

    auto srgb_decode = decode;
    srgb_decode.srgb = true;
    const auto srgb_vector = first_normal(camera->load_and_get_normal(-1, 0, srgb_decode, false));
    EXPECT_EQ(state.normal_calls, 6);
    EXPECT_NE(srgb_vector, original_vector);

    auto flipped_decode = decode;
    flipped_decode.flip_yz = true;
    const auto flipped_vector = first_normal(camera->load_and_get_normal(-1, 0, flipped_decode, false));
    EXPECT_EQ(state.normal_calls, 7);
    EXPECT_NEAR(flipped_vector[0], original_vector[0], 1e-5f);
    EXPECT_NEAR(flipped_vector[1], -original_vector[1], 1e-5f);
    EXPECT_NEAR(flipped_vector[2], -original_vector[2], 1e-5f);

    auto world_decode = decode;
    world_decode.world_space = true;
    const auto world_identity = first_normal(camera->load_and_get_normal(-1, 0, world_decode, false));
    EXPECT_EQ(state.normal_calls, 8);
    EXPECT_NEAR(world_identity[0], original_vector[0], 1e-5f);
    EXPECT_NEAR(world_identity[1], original_vector[1], 1e-5f);
    EXPECT_NEAR(world_identity[2], original_vector[2], 1e-5f);

    auto rotated_decode = world_decode;
    rotated_decode.world_rotation = {0.0f, -1.0f, 0.0f,
                                     1.0f, 0.0f, 0.0f,
                                     0.0f, 0.0f, 1.0f};
    const auto prior_rotated = first_normal(camera->load_and_get_normal(-1, 0, rotated_decode, false));
    EXPECT_EQ(state.normal_calls, 9);
    EXPECT_NEAR(prior_rotated[0], -world_identity[1], 1e-5f);
    EXPECT_NEAR(prior_rotated[1], world_identity[0], 1e-5f);
    EXPECT_NEAR(prior_rotated[2], world_identity[2], 1e-5f);

    camera->load_and_get_normal(-1, 0, world_decode, false);
    EXPECT_EQ(state.normal_calls, 10);
    const auto pose_rotation = Tensor::from_vector(
        {0.0f, -1.0f, 0.0f,
         1.0f, 0.0f, 0.0f,
         0.0f, 0.0f, 1.0f},
        {3, 3}, Device::CPU);
    const auto pose_translation = Tensor::zeros({3}, Device::CPU);
    camera->set_pose(pose_rotation, pose_translation, nullptr);
    const auto pose_rotated = first_normal(camera->load_and_get_normal(-1, 0, world_decode, false));
    EXPECT_EQ(state.normal_calls, 11) << "a host pose rotation must invalidate world-space normals";
    EXPECT_NEAR(pose_rotated[0], -world_identity[1], 1e-5f);
    EXPECT_NEAR(pose_rotated[1], world_identity[0], 1e-5f);
    EXPECT_NEAR(pose_rotated[2], world_identity[2], 1e-5f);

    camera->set_normal_path(alternate_normal_path);
    const auto alternate = first_normal(camera->load_and_get_normal(-1, 0, decode, false));
    EXPECT_EQ(state.normal_calls, 12);
    EXPECT_NE(alternate, original_vector);

    state.invalid_normal = true;
    EXPECT_FALSE(camera->load_and_get_normal(4, 0, decode, false).is_valid());
    EXPECT_EQ(state.normal_calls, 13);
    state.invalid_normal = false;
    expect_tensor_shape(camera->load_and_get_normal(4, 0, decode, false), {3, 2, 3});
    EXPECT_EQ(state.normal_calls, 14) << "a failed load must not publish its key";

    camera->adopt_undistortion(prior_undistort_params());
    camera->prepare_undistortion();
    expect_tensor_shape(camera->load_and_get_normal(-1, 0, decode, true), {3, 6, 10});
    EXPECT_EQ(state.normal_calls, 15);
    expect_tensor_shape(camera->load_and_get_normal(-1, 0, decode, true), {3, 6, 10});
    EXPECT_EQ(state.normal_calls, 15);
    expect_tensor_shape(camera->load_and_get_normal(-1, 0, decode, false), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 16);

    Camera moved(std::move(*camera));
    expect_tensor_shape(moved.load_and_get_normal(-1, 0, decode, false), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 16) << "move construction must carry tensor and key together";
    Camera assigned;
    assigned = std::move(moved);
    expect_tensor_shape(assigned.load_and_get_normal(-1, 0, decode, false), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 16) << "move assignment must carry tensor and key together";

    Camera transformed(assigned, assigned.world_view_transform());
    expect_tensor_shape(transformed.load_and_get_normal(-1, 0, decode, false), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 17) << "a transformed copy must start with no prior cache";
    expect_tensor_shape(transformed.read_normal_prior(-1, 5, decode, false), {3, 3, 5});
    EXPECT_EQ(state.normal_calls, 18);
    expect_tensor_shape(transformed.load_and_get_normal(-1, 0, decode, false), {3, 8, 12});
    EXPECT_EQ(state.normal_calls, 18) << "a preview read must not evict the training cache";
}

TEST(CameraPriorCache, ReentrantLoaderDoesNotHoldPriorMutex) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_prior_reentrant");
    const auto image_path = tmp.path() / "image.png";
    const auto depth_path = tmp.path() / "depth.bin";
    write_rgb_png(image_path, 8, 12);
    write_placeholder(depth_path);

    auto camera = make_camera(image_path, {}, 12, 8, Tensor(), depth_path);
    int depth_calls = 0;
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& params) {
        if (params.path == depth_path) {
            ++depth_calls;
            EXPECT_NO_THROW((void)camera->depth_prior_quantization_step());
            EXPECT_NO_THROW(camera->release_normal_cache());
            EXPECT_EQ(camera->depth_path(), depth_path);
            return Tensor::full({1, 8, 12}, 0.25f, Device::CPU);
        }
        return lfs::io::CacheLoader::getInstance().load_cached_image(
            params.path,
            {.resize_factor = params.resize_factor,
             .max_width = params.max_width,
             .cuda_stream = params.stream,
             .output_uint8 = params.output_uint8,
             .mask_grayscale = params.mask_grayscale});
    });

    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {8, 12});
    expect_tensor_shape(camera->load_and_get_depth(-1, 0), {8, 12});
    EXPECT_EQ(depth_calls, 1) << "normal-cache invalidation must not suppress depth publication";
}

TEST(CameraPriorCache, InvalidationDuringLoadReturnsSnapshotWithoutPublishing) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_prior_invalidation_during_load");
    const auto image_path = tmp.path() / "image.png";
    const auto first_depth_path = tmp.path() / "depth_first.bin";
    const auto second_depth_path = tmp.path() / "depth_second.bin";
    const auto normal_path = tmp.path() / "normal.bin";
    write_rgb_png(image_path, 8, 12);
    write_placeholder(first_depth_path);
    write_placeholder(second_depth_path);
    write_placeholder(normal_path);

    auto depth_camera = make_camera(image_path, {}, 12, 8, Tensor(), first_depth_path);
    auto normal_camera = make_camera(image_path, {}, 12, 8, Tensor(), {}, normal_path);
    int depth_calls = 0;
    int normal_calls = 0;
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& params) {
        if (params.path == first_depth_path) {
            ++depth_calls;
            depth_camera->set_depth_path(second_depth_path);
            return Tensor::full({1, 8, 12}, 0.25f, Device::CPU);
        }
        if (params.path == second_depth_path) {
            ++depth_calls;
            return Tensor::full({1, 8, 12}, 0.75f, Device::CPU);
        }
        if (params.path == normal_path) {
            ++normal_calls;
            if (normal_calls == 1) {
                const auto rotation = Tensor::from_vector(
                    {0.0f, -1.0f, 0.0f,
                     1.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 1.0f},
                    {3, 3}, Device::CPU);
                normal_camera->set_pose(
                    rotation, Tensor::zeros({3}, Device::CPU),
                    static_cast<cudaStream_t>(params.stream));
            }
            const size_t plane = 8 * 12;
            std::vector<float> encoded(3 * plane, 0.5f);
            std::fill_n(encoded.begin(), plane, 1.0f);
            return Tensor::from_vector(encoded, {3, 8, 12}, Device::CPU);
        }
        return Tensor{};
    });

    const auto first_depth = depth_camera->load_and_get_depth(-1, 0);
    EXPECT_FLOAT_EQ(first_tensor_value(first_depth), 0.25f);
    const auto second_depth = depth_camera->load_and_get_depth(-1, 0);
    EXPECT_FLOAT_EQ(first_tensor_value(second_depth), 0.75f);
    EXPECT_FLOAT_EQ(first_tensor_value(depth_camera->load_and_get_depth(-1, 0)), 0.75f);
    EXPECT_EQ(depth_calls, 2);

    Camera::NormalPriorDecode decode;
    decode.world_space = true;
    const auto first_vector = first_normal(normal_camera->load_and_get_normal(-1, 0, decode, false));
    const auto second_vector = first_normal(normal_camera->load_and_get_normal(-1, 0, decode, false));
    (void)normal_camera->load_and_get_normal(-1, 0, decode, false);
    EXPECT_EQ(normal_calls, 2);
    EXPECT_NEAR(first_vector[0], 1.0f, 1e-5f);
    EXPECT_NEAR(first_vector[1], 0.0f, 1e-5f);
    EXPECT_NEAR(second_vector[0], 0.0f, 1e-5f);
    EXPECT_NEAR(second_vector[1], 1.0f, 1e-5f);
}

TEST(CameraPriorCache, ConcurrentFirstUseSharesOneCameraStream) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_camera_stream_first_use");
    const auto image_path = tmp.path() / "image.png";
    const auto mask_path = tmp.path() / "mask.bin";
    const auto depth_path = tmp.path() / "depth.bin";
    write_rgb_png(image_path, 4, 6);
    write_placeholder(mask_path);
    write_placeholder(depth_path);
    auto camera = make_camera(image_path, mask_path, 6, 4, Tensor(), depth_path);

    std::mutex streams_mutex;
    std::set<cudaStream_t> streams;
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& params) {
        {
            const std::lock_guard lock(streams_mutex);
            streams.insert(static_cast<cudaStream_t>(params.stream));
        }
        if (params.path == image_path)
            return Tensor::full({3, 4, 6}, 0.5f, Device::CPU);
        return Tensor::full({1, 4, 6}, 1.0f, Device::CPU);
    });

    std::barrier<> start(4);
    std::array<std::exception_ptr, 3> failures{};
    Tensor image;
    Tensor mask;
    Tensor depth;
    std::thread image_thread([&] {
        start.arrive_and_wait();
        try {
            image = camera->load_and_get_image(-1, 0, false, false);
        } catch (...) {
            failures[0] = std::current_exception();
        }
    });
    std::thread mask_thread([&] {
        start.arrive_and_wait();
        try {
            mask = camera->load_and_get_mask(-1, 0, false, 0.0f, false, false);
        } catch (...) {
            failures[1] = std::current_exception();
        }
    });
    std::thread depth_thread([&] {
        start.arrive_and_wait();
        try {
            depth = camera->load_and_get_depth(-1, 0);
        } catch (...) {
            failures[2] = std::current_exception();
        }
    });
    start.arrive_and_wait();
    image_thread.join();
    mask_thread.join();
    depth_thread.join();

    for (const auto& failure : failures) {
        if (!failure)
            continue;
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception& error) {
            FAIL() << error.what();
        }
    }
    EXPECT_TRUE(image.is_valid());
    EXPECT_TRUE(mask.is_valid());
    EXPECT_TRUE(depth.is_valid());
    ASSERT_EQ(streams.size(), 1u);
    EXPECT_NE(*streams.begin(), nullptr);
}

TEST(CameraPriorCache, ExtremeMaxWidthClampsNarrowPriorToOnePixel) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_prior_narrow_clamp");
    const auto image_path = tmp.path() / "narrow.png";
    const auto depth_path = tmp.path() / "depth.bin";
    write_rgb_png(image_path, 100, 1);
    write_placeholder(depth_path);
    auto camera = make_camera(image_path, {}, 1, 100, Tensor(), depth_path);

    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& params) {
        EXPECT_EQ(params.path, depth_path);
        return Tensor::full({1, 8, 12}, 0.5f, Device::CPU);
    });
    expect_tensor_shape(camera->load_and_get_depth(-1, 1), {1, 1});
}

TEST(CameraPriorCache, UnsupportedResizeFactorMatchesImageDimensionContract) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    UniqueTempDir tmp("lfs_prior_resize_contract");
    const auto image_path = tmp.path() / "image.png";
    write_rgb_png(image_path, 8, 12);
    auto camera = make_camera(image_path, {}, 12, 8);

    const auto expected = lfs::core::resized_image_dimensions(12, 8, 3, 0);
    EXPECT_EQ(expected, std::make_pair(12, 8));
    camera->load_image_size(3, 0);
    EXPECT_EQ(camera->image_width(), expected.first);
    EXPECT_EQ(camera->image_height(), expected.second);
}

TEST(MetricsEvalMask, ClassifyKeepBandMatchesTrainingContract) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    auto u8 = uint8_hw({kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW).to(Device::CUDA);
    auto f32 = u8.to(DataType::Float32) / 255.0f;
    expect_keep(classify_keep_mask_for_metrics(u8), {kExpectedKeep.begin(), kExpectedKeep.end()}, "u8");
    expect_keep(classify_keep_mask_for_metrics(f32), {kExpectedKeep.begin(), kExpectedKeep.end()}, "f32");
    EXPECT_GT(lfs::training::kernels::kMaskKeepMin, 250.0f / 255.0f);
    EXPECT_LT(lfs::training::kernels::kMaskKeepMin, 251.0f / 255.0f);
}

TEST(MetricsEvalMask, PngSidecarThroughEvalAndInteractiveLoaders) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_sidecar");
    const auto image_path = tmp.path() / "gt.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgb_png(image_path, kBandH, kBandW);
    write_gray_png(mask_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);

    auto cam = make_camera(image_path, mask_path, kBandW, kBandH);
    ASSERT_TRUE(cam->has_mask());
    const auto cfg = sai_config();
    Tensor gt;

    auto eval_mask = load_eval_mask(cam.get(), gt, false, cfg);
    expect_keep(eval_mask, {kExpectedKeep.begin(), kExpectedKeep.end()}, "load_eval_mask sidecar");

    auto interactive = load_external_mask_for_metrics(*cam, cfg);
    ASSERT_TRUE(interactive.has_value()) << interactive.error();
    expect_keep(*interactive, {kExpectedKeep.begin(), kExpectedKeep.end()},
                "load_external_mask_for_metrics");
}

TEST(MetricsEvalMask, RgbaAlphaThroughEvalAndInteractiveLoaders) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    UniqueTempDir tmp("lfs_eval_mask_alpha");
    const auto image_path = tmp.path() / "rgba.png";
    write_rgba_png(image_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);

    auto cam = make_camera(image_path, {}, kBandW, kBandH);
    cam->set_has_alpha(true);
    ASSERT_FALSE(cam->has_mask());
    const auto cfg = sai_config();
    Tensor gt;

    auto eval_mask = load_eval_mask(cam.get(), gt, true, cfg);
    expect_keep(eval_mask, {kExpectedKeep.begin(), kExpectedKeep.end()}, "load_eval_mask alpha");
    ASSERT_TRUE(gt.is_valid());
    EXPECT_EQ(gt.dtype(), DataType::UInt8);

    auto interactive = load_alpha_masked_metrics_inputs(*cam, cfg);
    ASSERT_TRUE(interactive.has_value()) << interactive.error();
    expect_keep(interactive->mask, {kExpectedKeep.begin(), kExpectedKeep.end()},
                "load_alpha_masked_metrics_inputs");
}

TEST(MetricsEvalMask, KeepsSourceMaskAndTargetWhenUndistortionIsDisabled) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    UniqueTempDir tmp("lfs_eval_mask_source_space");
    const auto image_path = tmp.path() / "rgba.png";
    write_rgba_png(image_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);
    auto cam = make_camera(image_path, {}, kBandW, kBandH);
    cam->set_has_alpha(true);

    UndistortParams params{};
    params.src_fx = params.src_fy = 20.0f;
    params.src_cx = static_cast<float>(kBandW) * 0.5f;
    params.src_cy = static_cast<float>(kBandH) * 0.5f;
    params.dst_fx = params.src_fx;
    params.dst_fy = params.src_fy;
    params.dst_cx = params.src_cx + 1.0f;
    params.dst_cy = params.src_cy;
    params.src_width = params.dst_width = kBandW;
    params.src_height = params.dst_height = kBandH;
    params.model_type = CameraModelType::PINHOLE;
    cam->adopt_undistortion(params);
    cam->prepare_undistortion();

    auto cfg = sai_config();
    cfg.apply_undistortion = false;
    cfg.replace_gt_image = false;
    auto gt = Tensor::zeros({3, kBandH, kBandW}, Device::CUDA, DataType::UInt8);
    const auto mask = load_eval_mask(cam.get(), gt, true, cfg);
    expect_keep(mask, {kExpectedKeep.begin(), kExpectedKeep.end()}, "source-space alpha mask");
    EXPECT_FLOAT_EQ(gt.to(DataType::Float32).sum().item<float>(), 0.0f);
}

TEST(MetricsEvalMask, ErosionRemovesIncompleteMetricWindows) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    std::vector<float> values(49, 1.0f);
    values[3 * 7 + 3] = 0;
    auto mask = Tensor::from_vector(values, lfs::core::TensorShape({7, 7}), Device::CUDA)
                    .to(DataType::UInt8);
    const auto eroded = lfs::training::erode_metrics_mask(mask, 1, nullptr);
    const auto cpu = eroded.cpu().contiguous();
    const uint8_t* const actual = cpu.ptr<uint8_t>();
    EXPECT_EQ(actual[1 * 7 + 1], 1);
    EXPECT_EQ(actual[1 * 7 + 5], 1);
    EXPECT_EQ(actual[3 * 7 + 2], 0);
    EXPECT_EQ(actual[3 * 7 + 3], 0);
    EXPECT_EQ(actual[3 * 7 + 4], 0);
    EXPECT_EQ(actual[0 * 7 + 3], 0);
}

TEST(MetricsEvalMask, DefaultThresholdDoesNotPromoteSegmentBand) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_threshold");
    const auto image_path = tmp.path() / "gt.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgb_png(image_path, kBandH, kBandW);
    write_gray_png(mask_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);

    auto cam = make_camera(image_path, mask_path, kBandW, kBandH);
    auto cfg = sai_config();
    ASSERT_FLOAT_EQ(cfg.mask_threshold, 0.5f);
    Tensor gt;
    auto mask = load_eval_mask(cam.get(), gt, false, cfg);
    // 128 and 200 are >= 0.5 in [0,1] but are segment, not keep.
    const auto got = mask_bytes(mask);
    ASSERT_EQ(got.size(), 6u);
    EXPECT_EQ(got[1], 0) << "byte 128 must not be keep";
    EXPECT_EQ(got[2], 0) << "byte 200 must not be keep";
    EXPECT_EQ(got[3], 0) << "byte 250 must not be keep";
    EXPECT_EQ(got[4], 1) << "byte 251 must be keep";
}

TEST(MetricsEvalMask, InvertHappensBeforeKeepClassification) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_invert");
    const auto image_path = tmp.path() / "gt.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgb_png(image_path, kBandH, kBandW);
    write_gray_png(mask_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);

    auto cam = make_camera(image_path, mask_path, kBandW, kBandH);
    auto cfg = sai_config();
    cfg.invert_masks = true;
    Tensor gt;
    auto eval_mask = load_eval_mask(cam.get(), gt, false, cfg);
    // 255-v for {127,128,200,250,251,255} is {128,127,55,5,4,0}: none > 250.
    expect_keep(eval_mask, {0, 0, 0, 0, 0, 0}, "inverted sidecar");

    auto interactive = load_external_mask_for_metrics(*cam, cfg);
    ASSERT_TRUE(interactive.has_value()) << interactive.error();
    expect_keep(*interactive, {0, 0, 0, 0, 0, 0}, "inverted interactive sidecar");

    UniqueTempDir tmp_alpha("lfs_eval_mask_invert_alpha");
    const auto rgba_path = tmp_alpha.path() / "rgba.png";
    write_rgba_png(rgba_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);
    auto alpha_cam = make_camera(rgba_path, {}, kBandW, kBandH);
    alpha_cam->set_has_alpha(true);
    auto alpha = load_alpha_masked_metrics_inputs(*alpha_cam, cfg);
    ASSERT_TRUE(alpha.has_value()) << alpha.error();
    expect_keep(alpha->mask, {0, 0, 0, 0, 0, 0}, "inverted alpha");
}

TEST(MetricsEvalMask, ThreeClassInversionUsesAuthoredBandsBeforeResize) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_three_class_inverted_bands");
    constexpr std::array<uint8_t, 8> authored{0, 4, 5, 127, 128, 250, 251, 255};
    std::vector<uint8_t> expected(authored.size());
    std::transform(authored.begin(), authored.end(), expected.begin(), [](const uint8_t value) {
        return canonical_three_class_byte(static_cast<uint8_t>(255 - value));
    });

    for (const int scale : {1, 2}) {
        SCOPED_TRACE(scale);
        const int source_width = static_cast<int>(authored.size()) * scale;
        const int source_height = scale;
        std::vector<uint8_t> source(static_cast<size_t>(source_width) * source_height);
        for (int y = 0; y < source_height; ++y) {
            for (int x = 0; x < source_width; ++x)
                source[static_cast<size_t>(y) * source_width + x] = authored[static_cast<size_t>(x / scale)];
        }

        const auto image_path = tmp.path() / std::format("image_{}.png", scale);
        const auto mask_path = tmp.path() / std::format("mask_{}.png", scale);
        const auto rgba_path = tmp.path() / std::format("rgba_{}.png", scale);
        write_rgb_png(image_path, source_height, source_width);
        write_gray_png(mask_path, source, source_height, source_width);
        write_rgba_png(rgba_path, source, source_height, source_width);

        auto sidecar = make_camera(image_path, mask_path, source_width, source_height);
        EXPECT_EQ(normalized_bytes(sidecar->load_and_get_mask(
                      scale, 0, true, 0.0f, false, false,
                      lfs::core::MaskSampling::ThreeClass)),
                  expected);

        auto in_memory = make_camera(image_path, {}, source_width, source_height);
        in_memory->set_mask_tensor(uint8_hw(source, source_height, source_width));
        EXPECT_EQ(normalized_bytes(in_memory->load_and_get_mask(
                      scale, 0, true, 0.0f, false, false,
                      lfs::core::MaskSampling::ThreeClass)),
                  expected);

        const auto rgba = lfs::io::load_rgba_image_cpu_decoded(
            rgba_path, scale, 0, nullptr, false, true, nullptr,
            lfs::core::MaskSampling::ThreeClass, true);
        EXPECT_EQ(normalized_bytes(rgba.slice(0, 3, 4).squeeze(0).contiguous()), expected);
        const auto noninverted_rgba = lfs::io::load_rgba_image_cpu_decoded(
            rgba_path, scale, 0, nullptr, false, true, nullptr,
            lfs::core::MaskSampling::ThreeClass, false);
        EXPECT_EQ(rgba.slice(0, 0, 3).contiguous().cpu().to_vector(),
                  noninverted_rgba.slice(0, 0, 3).contiguous().cpu().to_vector());
    }
}

TEST(MetricsEvalMask, ContinuousInversionRemainsPostResample) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_continuous_invert_order");
    const auto image_path = tmp.path() / "image.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgb_png(image_path, 1, 4);
    write_gray_png(mask_path, {0, 64, 192, 255}, 1, 4);
    auto camera = make_camera(image_path, mask_path, 4, 1);

    const auto plain = camera->load_and_get_mask(
                                 2, 0, false, 0.0f, false, false,
                                 lfs::core::MaskSampling::Continuous)
                           .cpu()
                           .to_vector();
    const auto inverted = camera->load_and_get_mask(
                                    2, 0, true, 0.0f, false, false,
                                    lfs::core::MaskSampling::Continuous)
                              .cpu()
                              .to_vector();
    ASSERT_EQ(inverted.size(), plain.size());
    for (size_t i = 0; i < plain.size(); ++i)
        EXPECT_EQ(std::bit_cast<uint32_t>(inverted[i]), std::bit_cast<uint32_t>(1.0f - plain[i])) << i;
}

TEST(MetricsEvalMask, CameraThreeClassCacheSeparatesInversionInBothOrders) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    const std::vector<uint8_t> authored(4, 0);
    for (const bool inverted_first : {false, true}) {
        SCOPED_TRACE(inverted_first);
        auto camera = make_camera({}, {}, 2, 2);
        camera->set_mask_tensor(uint8_hw(authored, 2, 2));
        const auto first = normalized_bytes(camera->load_and_get_mask(
            1, 0, inverted_first, 0.0f, false, false,
            lfs::core::MaskSampling::ThreeClass));
        const auto second = normalized_bytes(camera->load_and_get_mask(
            1, 0, !inverted_first, 0.0f, false, false,
            lfs::core::MaskSampling::ThreeClass));
        ASSERT_EQ(first.size(), authored.size());
        ASSERT_EQ(second.size(), authored.size());
        EXPECT_EQ(first.front(), inverted_first ? 255 : 0);
        EXPECT_EQ(second.front(), inverted_first ? 0 : 255);
        EXPECT_EQ(camera->raw_mask_tensor().to_vector_uint8(), authored);
    }
}

TEST(MetricsEvalMask, SidecarWinsOverAlpha) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_precedence");
    const auto image_path = tmp.path() / "rgba.png";
    const auto mask_path = tmp.path() / "mask.png";
    // Alpha would keep every pixel (255); sidecar is the band fixture.
    write_rgba_png(image_path, std::vector<uint8_t>(6, 255), kBandH, kBandW);
    write_gray_png(mask_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);

    auto cam = make_camera(image_path, mask_path, kBandW, kBandH);
    cam->set_has_alpha(true);
    ASSERT_TRUE(cam->has_mask());
    Tensor gt;
    auto mask = load_eval_mask(cam.get(), gt, true, sai_config());
    expect_keep(mask, {kExpectedKeep.begin(), kExpectedKeep.end()}, "sidecar precedence");
}

// Fails if the evaluation alpha is binarised like a keep mask (soft edges composite wrongly), is not Float32
// (the composite rejects it and every view is skipped) or if a sidecar mask replaces the image's own alpha.
TEST(MetricsEvalMask, EvalAlphaKeepsSoftCoverage) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    UniqueTempDir tmp("lfs_eval_alpha_soft");
    const auto image_path = tmp.path() / "rgba.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgba_png(image_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);
    write_gray_png(mask_path, std::vector<uint8_t>(6, 0), kBandH, kBandW);
    auto cam = make_camera(image_path, mask_path, kBandW, kBandH);
    cam->set_has_alpha(true);

    const auto alpha = lfs::training::load_eval_alpha(*cam, MetricsMaskLoadConfig{});
    ASSERT_EQ(alpha.dtype(), DataType::Float32);
    ASSERT_EQ(alpha.ndim(), 2u);
    ASSERT_EQ(alpha.shape()[0], static_cast<size_t>(kBandH));
    ASSERT_EQ(alpha.shape()[1], static_cast<size_t>(kBandW));
    const auto values = alpha.cpu().to_vector();
    for (size_t i = 0; i < kBandBytes.size(); ++i)
        EXPECT_NEAR(values[i], kBandBytes[i] / 255.0f, 1e-6f) << "pixel " << i;
}

TEST(MetricsEvalMask, InMemoryMaskAndCacheKeying) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    UniqueTempDir tmp("lfs_eval_mask_inmemory");
    const auto image_path = tmp.path() / "gt.png";
    write_rgb_png(image_path, kBandH, kBandW);
    auto cam = make_camera(image_path, {}, kBandW, kBandH);
    cam->set_mask_tensor(uint8_hw({kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW));
    ASSERT_TRUE(cam->has_in_memory_mask());
    ASSERT_TRUE(cam->has_mask());

    // A 0.5 binarize must not poison a later SegmentAndIgnore classify.
    auto poisoned = cam->load_and_get_mask(-1, 0, false, 0.5f, true);
    ASSERT_TRUE(poisoned.is_valid());
    const auto binary = mask_bytes(poisoned);
    ASSERT_EQ(binary.size(), 6u);
    EXPECT_EQ(binary[1], 1) << "byte 128 is keep under binary 0.5";
    EXPECT_EQ(binary[2], 1) << "byte 200 is keep under binary 0.5";

    const auto cfg = sai_config();
    Tensor gt;
    auto eval_mask = load_eval_mask(cam.get(), gt, false, cfg);
    expect_keep(eval_mask, {kExpectedKeep.begin(), kExpectedKeep.end()},
                "in-memory load_eval_mask after binary cache");

    auto interactive = load_external_mask_for_metrics(*cam, cfg);
    ASSERT_TRUE(interactive.has_value()) << interactive.error();
    expect_keep(*interactive, {kExpectedKeep.begin(), kExpectedKeep.end()},
                "in-memory load_external_mask_for_metrics after binary cache");
}

TEST(CameraTensorAssignment, ReplacingInMemoryMaskRebindsAnExistingView) {
    Camera camera;
    auto first_storage = Tensor::from_vector({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, Device::CPU);
    auto second_storage = Tensor::from_vector({5.0f, 6.0f, 7.0f, 8.0f}, {2, 2}, Device::CPU);

    camera.set_mask_tensor(first_storage.slice(0, 0, 2));
    camera.set_mask_tensor(second_storage.slice(0, 0, 2));

    EXPECT_EQ(first_storage.to_vector(), (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));
    EXPECT_EQ(second_storage.to_vector(), (std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f}));
}

TEST(CameraTensorAssignment, TranslateRebindsAnExistingTranslationView) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";

    auto translation_storage = Tensor::from_vector(
        {0.0f, 0.0f, 1.0f, 9.0f, 9.0f, 9.0f}, {2, 3}, Device::CPU);
    auto rotation = Tensor::eye(3, Device::CPU);
    auto camera = Camera(rotation, translation_storage.slice(0, 0, 1).squeeze(0),
                         2.0f, 2.0f, 1.0f, 1.0f, Tensor(), Tensor(),
                         CameraModelType::PINHOLE, "", {}, {}, 2, 2, 0);
    camera.translate(Tensor::from_vector({1.0f, 0.0f, 0.0f}, {3}, Device::CPU));

    EXPECT_EQ(translation_storage.to_vector(),
              (std::vector<float>{0.0f, 0.0f, 1.0f, 9.0f, 9.0f, 9.0f}));
}

TEST(CameraTensorAssignment, MoveAssignmentRebindsExistingTensorViews) {
    Camera target;
    Camera source;
    auto target_storage = Tensor::zeros({2, 2}, Device::CPU);
    target.set_mask_tensor(target_storage.slice(0, 0, 2));
    source.set_mask_tensor(Tensor::full({2, 2}, 17.0f, Device::CPU));

    target = std::move(source);

    EXPECT_EQ(target_storage.to_vector(), std::vector<float>(4, 0.0f));
}

TEST(MetricsEvalMask, UndistortClassifiesFloatKeepBand) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_undistort");
    constexpr int kW = 32;
    constexpr int kH = 32;
    const auto image_path = tmp.path() / "gt.png";
    const auto mask200 = tmp.path() / "mask200.png";
    const auto mask251 = tmp.path() / "mask251.png";
    write_rgb_png(image_path, kH, kW);
    write_gray_png(mask200, std::vector<uint8_t>(static_cast<size_t>(kW * kH), 200), kH, kW);
    write_gray_png(mask251, std::vector<uint8_t>(static_cast<size_t>(kW * kH), 251), kH, kW);

    auto radial = Tensor::from_vector({-0.1f, 0.02f}, {2}, Device::CPU);
    auto cam200 = make_camera(image_path, mask200, kW, kH, radial);
    cam200->prepare_undistortion();
    ASSERT_TRUE(cam200->is_undistort_prepared());

    const auto cfg = sai_config();
    Tensor gt;
    auto m200 = load_eval_mask(cam200.get(), gt, false, cfg);
    const auto bytes200 = mask_bytes(m200);
    ASSERT_FALSE(bytes200.empty());
    EXPECT_EQ(*std::max_element(bytes200.begin(), bytes200.end()), 0)
        << "uniform 200 must stay not-keep after undistort; 0.5 snap would keep it";

    auto cam251 = make_camera(image_path, mask251, kW, kH, radial);
    cam251->prepare_undistortion();
    auto m251 = load_eval_mask(cam251.get(), gt, false, cfg);
    const auto bytes251 = mask_bytes(m251);
    ASSERT_FALSE(bytes251.empty());
    EXPECT_EQ(*std::max_element(bytes251.begin(), bytes251.end()), 1)
        << "uniform 251 must stay keep; gt(250) on [0,1] floats would empty the mask";

    auto ext200 = load_external_mask_for_metrics(*cam200, cfg);
    ASSERT_TRUE(ext200.has_value()) << ext200.error();
    const auto ext200_bytes = mask_bytes(*ext200);
    EXPECT_EQ(*std::max_element(ext200_bytes.begin(), ext200_bytes.end()), 0);

    const auto rgba200 = tmp.path() / "rgba200.png";
    write_rgba_png(rgba200, std::vector<uint8_t>(static_cast<size_t>(kW * kH), 200), kH, kW);
    auto alpha_cam = make_camera(rgba200, {}, kW, kH, radial);
    alpha_cam->set_has_alpha(true);
    alpha_cam->prepare_undistortion();
    auto alpha = load_alpha_masked_metrics_inputs(*alpha_cam, cfg);
    ASSERT_TRUE(alpha.has_value()) << alpha.error();
    const auto alpha_bytes = mask_bytes(alpha->mask);
    EXPECT_EQ(*std::max_element(alpha_bytes.begin(), alpha_bytes.end()), 0)
        << "alpha 200 must stay not-keep after undistort";
}

TEST(MetricsEvalMask, UndistortedBinaryAlphaThresholdsFinalAreaValues) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    UniqueTempDir tmp("lfs_eval_mask_area_threshold");
    constexpr int width = 32;
    constexpr int height = 32;
    std::vector<uint8_t> alpha(static_cast<size_t>(width * height), 176);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if ((x + 2 * y) % 4 == 0)
                alpha[static_cast<size_t>(y) * width + x] = 255;
        }
    }
    const auto image_path = tmp.path() / "rgba.png";
    write_rgba_png(image_path, alpha, height, width);
    auto camera = make_camera(
        image_path, {}, width, height,
        Tensor::from_vector({-0.1f, 0.02f}, {2}, Device::CPU));
    camera->set_has_alpha(true);
    camera->prepare_undistortion();

    auto config = sai_config();
    config.mask_mode = MaskMode::Segment;
    config.mask_threshold = 0.7f;
    auto loaded = load_alpha_masked_metrics_inputs(*camera, config);
    ASSERT_TRUE(loaded.has_value()) << loaded.error();

    std::vector<float> normalized(alpha.size());
    std::transform(alpha.begin(), alpha.end(), normalized.begin(),
                   [](const uint8_t value) { return static_cast<float>(value) / 255.0f; });
    const auto scaled = lfs::core::prepare_undistort_params(
        camera->undistort_params(), width, height,
        config.resize_factor, config.max_width);
    const auto expected = lfs::core::undistort_mask_area(
                              Tensor::from_vector(normalized, {height, width}, Device::CUDA),
                              scaled, nullptr)
                              .ge(config.mask_threshold)
                              .to(DataType::UInt8)
                              .contiguous();
    EXPECT_EQ(mask_bytes(loaded->mask), mask_bytes(expected));
}

TEST(MetricsEvalMask, SegmentModeStillUsesBinaryThreshold) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_segment");
    const auto image_path = tmp.path() / "gt.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgb_png(image_path, kBandH, kBandW);
    write_gray_png(mask_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);
    auto cam = make_camera(image_path, mask_path, kBandW, kBandH);
    auto cfg = sai_config();
    cfg.mask_mode = MaskMode::Segment;
    Tensor gt;
    auto mask = load_eval_mask(cam.get(), gt, false, cfg);
    const auto got = mask_bytes(mask);
    ASSERT_EQ(got.size(), 6u);
    EXPECT_EQ(got[0], 0) << "byte 127 is below 0.5";
    EXPECT_EQ(got[1], 1) << "byte 128 is keep in binary Segment mode";
    EXPECT_EQ(got[2], 1) << "byte 200 is keep in binary Segment mode";
}

TEST(MetricsEvalMask, BatchEvaluatorIgnoresPhotometricErrorInSegmentBand) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_evaluator");
    constexpr size_t size = 32;
    std::vector<uint8_t> bands(size * size, 255);
    std::vector<float> prediction(3 * size * size);
    constexpr std::array<float, 3> color{64.0f / 255, 96.0f / 255, 160.0f / 255};
    for (size_t y = 0; y < size; ++y) {
        for (size_t x = 0; x < size; ++x) {
            if (x < size / 2)
                bands[y * size + x] = 200;
            for (size_t c = 0; c < 3; ++c)
                prediction[c * size * size + y * size + x] = x < size / 2 ? 0.0f : color[c];
        }
    }
    const auto image_path = tmp.path() / "gt.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgba_png(image_path, bands, size, size);
    write_gray_png(mask_path, bands, size, size);
    auto predicted = Tensor::from_vector(prediction, {3, size, size}, Device::CUDA);
    lfs::core::SplatData splat(
        0, Tensor::zeros({1, 3}, Device::CUDA),
        Tensor::zeros({1, 1, 3}, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
        Tensor::full({1, 3}, -2.0f, Device::CUDA),
        Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
        Tensor::full({1, 1}, 2.0f, Device::CUDA), 1.0f);
    auto background = Tensor::zeros({3}, Device::CUDA);
    for (const bool sidecar : {false, true}) {
        SCOPED_TRACE(sidecar ? "sidecar" : "alpha");
        auto cam = make_camera(image_path, sidecar ? mask_path : std::filesystem::path{}, size, size);
        cam->set_has_alpha(true);
        auto dataset = std::make_shared<lfs::training::CameraDataset>(
            std::vector<std::shared_ptr<Camera>>{cam}, lfs::training::DatasetConfig{},
            lfs::training::CameraDataset::Split::ALL);
        for (const auto mode : {MaskMode::SegmentAndIgnore, MaskMode::Ignore}) {
            SCOPED_TRACE(static_cast<int>(mode));
            lfs::core::param::TrainingParameters params;
            params.optimization.enable_eval = true;
            params.optimization.headless = true;
            params.optimization.mask_mode = mode;
            params.optimization.mask_threshold = 0.5f;
            params.optimization.use_alpha_as_mask = true;
            params.dataset.resize_factor = -1;
            params.dataset.max_width = 0;
            params.dataset.output_path = tmp.path();
            MetricsEvaluator evaluator(params);
            evaluator.set_appearance([&](const Tensor&, const Camera&) { return predicted; });
            const auto metrics = evaluator.evaluate(1, splat, dataset, background);
            ASSERT_TRUE(metrics.valid);
            // The only prediction error is in authored band 200. Binary Ignore
            // includes it; SegmentAndIgnore must exclude it from reported PSNR.
            if (mode == MaskMode::SegmentAndIgnore)
                EXPECT_NEAR(metrics.psnr, 100.0f, 0.5f);
            else
                EXPECT_LT(metrics.psnr, 20.0f);
        }
    }
}

TEST(MetricsEvalMask, EvalMaskLoadKeepsNoMaskItCachedAndADroppedMaskLoadsAgain) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_release");
    constexpr size_t size = 32;
    std::vector<uint8_t> keep_all(size * size, 255);
    std::vector<uint8_t> keep_right(size * size, 255);
    for (size_t y = 0; y < size; ++y)
        for (size_t x = 0; x < size / 2; ++x)
            keep_right[y * size + x] = 0;
    const auto image_path = tmp.path() / "gt.png";
    const auto mask_path = tmp.path() / "mask.png";
    write_rgba_png(image_path, keep_all, size, size);
    write_gray_png(mask_path, keep_right, size, size);
    std::vector<float> prediction(3 * size * size);
    constexpr std::array<float, 3> color{64.0f / 255, 96.0f / 255, 160.0f / 255};
    for (size_t c = 0; c < 3; ++c)
        std::fill_n(prediction.begin() + c * size * size, size * size, color[c]);
    auto predicted = Tensor::from_vector(prediction, {3, size, size}, Device::CUDA);
    lfs::core::SplatData splat(
        0, Tensor::zeros({1, 3}, Device::CUDA),
        Tensor::zeros({1, 1, 3}, Device::CUDA), Tensor::zeros({1, 0, 3}, Device::CUDA),
        Tensor::full({1, 3}, -2.0f, Device::CUDA),
        Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
        Tensor::full({1, 1}, 2.0f, Device::CUDA), 1.0f);
    auto background = Tensor::zeros({3}, Device::CUDA);

    lfs::core::param::TrainingParameters params;
    params.optimization.enable_eval = true;
    params.optimization.headless = true;
    params.optimization.mask_mode = MaskMode::Ignore;
    params.optimization.mask_threshold = 0.5f;
    params.dataset.resize_factor = -1;
    params.dataset.max_width = 0;
    params.dataset.output_path = tmp.path();
    const auto config = lfs::training::metrics_mask_config_from(params);
    Tensor gt;

    auto evaluated = make_camera(image_path, mask_path, size, size);
    auto loaded_directly = make_camera(image_path, mask_path, size, size);
    auto cached_before = make_camera(image_path, mask_path, size, size);
    const auto right_half = mask_bytes(load_eval_mask(loaded_directly.get(), gt, false, config));
    ASSERT_TRUE(cached_before
                    ->load_and_get_mask(config.resize_factor, config.max_width, config.invert_masks,
                                        config.mask_threshold, true, config.apply_undistortion)
                    .is_valid());
    auto dataset = std::make_shared<lfs::training::CameraDataset>(
        std::vector<std::shared_ptr<Camera>>{evaluated, cached_before}, lfs::training::DatasetConfig{},
        lfs::training::CameraDataset::Split::ALL);
    MetricsEvaluator evaluator(params);
    evaluator.set_appearance([&](const Tensor&, const Camera&) { return predicted; });
    ASSERT_TRUE(evaluator.evaluate(1, splat, dataset, background).valid);

    write_gray_png(mask_path, keep_all, size, size);
    lfs::io::CacheLoader::getInstance().clear_cpu_cache();
    const auto everything = mask_bytes(load_eval_mask(make_camera(image_path, mask_path, size, size).get(), gt, false,
                                                      config));
    ASSERT_NE(everything, right_half);
    EXPECT_EQ(mask_bytes(load_eval_mask(evaluated.get(), gt, false, config)), everything)
        << "the evaluation kept the mask it loaded instead of loading the file again";
    EXPECT_EQ(mask_bytes(load_eval_mask(loaded_directly.get(), gt, false, config)), everything)
        << "load_eval_mask kept the mask it loaded instead of loading the file again";
    EXPECT_EQ(mask_bytes(load_eval_mask(cached_before.get(), gt, false, config)), right_half)
        << "a mask cached before the evaluation stays";
}

TEST(MetricsEvalMask, MovedCameraPreservesMaskCacheProcessingKey) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    for (const bool assignment : {false, true}) {
        SCOPED_TRACE(assignment);
        auto source = make_camera({}, {}, 2, 2);
        source->set_mask_tensor(uint8_hw({255, 0, 255, 0}, 2, 2));
        expect_keep(source->load_and_get_mask(0, 0, true, 0.5f, true),
                    {0, 1, 0, 1}, "source inverted cache");
        auto destination = make_camera({}, {}, 2, 2);
        if (assignment) {
            *destination = std::move(*source);
        } else {
            destination = std::make_shared<Camera>(std::move(*source));
        }
        expect_keep(destination->load_and_get_mask(0, 0, false, 0.5f, true),
                    {1, 0, 1, 0}, "non-inverted load after move");
    }
}

// Catches folder masks that miss the dataset name variants or diverge from the camera's own mask processing.
TEST(MetricsEvalMask, FolderMaskMatchesSidecarProcessingAndNameVariants) {
    if (!cuda_available())
        GTEST_SKIP() << "CUDA not available";
    ensure_image_loader();
    UniqueTempDir tmp("lfs_eval_mask_folder");
    const auto image_path = tmp.path() / "gt.png";
    const auto sidecar_path = tmp.path() / "sidecar.png";
    const auto folder = tmp.path() / "eval_masks";
    std::filesystem::create_directories(folder);
    write_rgb_png(image_path, kBandH, kBandW);
    write_gray_png(sidecar_path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);
    write_gray_png(folder / "gt.mask.png", {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);

    auto cam = make_camera(image_path, sidecar_path, kBandW, kBandH);
    const auto found = lfs::io::MaskDirCache::for_folder(folder).find(cam->image_name());
    ASSERT_EQ(found, folder / "gt.mask.png");
    EXPECT_TRUE(lfs::io::MaskDirCache::for_folder(tmp.path() / "missing").find(cam->image_name()).empty());

    const auto from_folder = mask_bytes(cam->load_mask_file(found, -1, 0, false, 0.5f, true, false));
    const auto from_sidecar = mask_bytes(cam->load_and_get_mask(-1, 0, false, 0.5f, true, false));
    EXPECT_EQ(from_folder, from_sidecar);
    const auto inverted = mask_bytes(cam->load_mask_file(found, -1, 0, true, 0.5f, true, false));
    ASSERT_EQ(inverted.size(), from_sidecar.size());
    for (size_t i = 0; i < inverted.size(); ++i)
        EXPECT_EQ(inverted[i], 1 - from_sidecar[i]) << i;
}

// Catches a points file read in the wrong frame or with points lost: positions saved as a point cloud PLY and as a
// splat PLY must come back unchanged except for the shift by the training origin.
TEST(MetricsEvalMask, PointsFileLoadsPositionsInTheTrainingFrame) {
    constexpr size_t count = 64;
    std::vector<float> positions;
    positions.reserve(count * 3);
    for (size_t i = 0; i < count; ++i)
        positions.insert(positions.end(), {0.1f * static_cast<float>(i), std::sin(0.3f * static_cast<float>(i)),
                                           2.0f - 0.05f * static_cast<float>(i)});
    const lfs::test::licht::TemporaryDirectory temp("lfs-eval-points-file");
    const auto cloud_path = temp.path / "cloud.ply";
    const lfs::core::PointCloud cloud(lfs::core::Tensor::from_vector(positions, {count, 3}, lfs::core::Device::CPU),
                                      lfs::core::Tensor::zeros({count, 3}, lfs::core::Device::CPU,
                                                               lfs::core::DataType::UInt8));
    ASSERT_TRUE(lfs::io::save_ply(cloud, {.output_path = cloud_path}).has_value());
    const auto splat = lfs::test::licht::make_splat(count);
    const auto splat_path = temp.path / "splat.ply";
    ASSERT_TRUE(lfs::io::save_ply(*splat, {.output_path = splat_path}).has_value());

    const std::array<float, 3> origin{0.25f, -1.5f, 3.0f};
    for (const auto& [path, expected] : {std::pair{cloud_path, positions},
                                         std::pair{splat_path, splat->means().cpu().to_vector()}}) {
        const auto means = lfs::training::load_evaluation_points(path, origin);
        ASSERT_TRUE(means.has_value()) << means.error().detail();
        ASSERT_EQ(means->shape()[0], count);
        const auto actual = means->cpu().to_vector();
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i)
            ASSERT_NEAR(actual[i], expected[i] - origin[i % 3], 1e-5f) << path << " value " << i;
    }
}
