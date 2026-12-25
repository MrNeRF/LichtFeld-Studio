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
#include "core/tensor_cuda_interop.hpp"
#include "core/tensor_upload.hpp"
#include "cuda_backend_test.hpp"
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

    void install_cache_image_loader() {
        lfs::io::CacheLoader::getInstance(false);
        lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
            return lfs::io::CacheLoader::getInstance().load_cached_image(
                p.path, {.resize_factor = p.resize_factor, .max_width = p.max_width, .cuda_stream = p.stream, .output_uint8 = p.output_uint8, .mask_grayscale = p.mask_grayscale});
        });
    }
    void ensure_image_loader() {
        static bool initialized = false;
        if (!initialized)
            install_cache_image_loader(), initialized = true;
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
        const auto v = mask.to(DataType::Float32).cpu().to_vector();
        std::vector<uint8_t> out(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            out[i] = static_cast<uint8_t>(std::lround(std::clamp(v[i], 0.0f, 1.0f) * 255.0f));
        return out;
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

    Tensor constant_normal_cpu(std::array<float, 3> rgb) {
        std::vector<float> v(3 * 96);
        for (size_t c = 0; c < 3; ++c)
            std::fill_n(v.begin() + c * 96, 96, rgb[c]);
        return Tensor::from_vector(v, {3, 8, 12}, Device::CPU);
    }
    std::array<float, 3> first_normal(const Tensor& n) {
        const auto v = n.cpu().to_vector();
        const size_t p = n.shape()[1] * n.shape()[2];
        return {v[0], v[p], v[2 * p]};
    }
} // namespace

class CameraPriorCache : public lfs::test::CudaBackendTest {};
class MetricsEvalMask : public lfs::test::CudaBackendTest {};

TEST_F(CameraPriorCache, KeyIdentityAndDepthNormalReloadContract) {
    using S = lfs::core::TensorShape;
    const lfs::core::PriorCacheKey base{2, 640, true};
    EXPECT_TRUE(base == (lfs::core::PriorCacheKey{2, 640, true}) && base != (lfs::core::PriorCacheKey{1, 640, true}) && base != (lfs::core::PriorCacheKey{2, 320, true}) && base != (lfs::core::PriorCacheKey{2, 640, false}));
    const Camera::NormalPriorDecode decode{};
    for (auto fn : {+[](Camera::NormalPriorDecode& d) { d.srgb = true; }, +[](Camera::NormalPriorDecode& d) { d.flip_yz = true; },
                    +[](Camera::NormalPriorDecode& d) { d.world_space = true; }, +[](Camera::NormalPriorDecode& d) { d.world_rotation[1] = 0.25f; }}) {
        auto c = decode;
        fn(c);
        EXPECT_NE(decode, c);
    }
    ensure_image_loader();
    UniqueTempDir tmp("lfs_prior_cache_contract");
    const auto img_p = tmp.path() / "i.png", d_p = tmp.path() / "d.bin", d_alt = tmp.path() / "d2.bin", n_p = tmp.path() / "n.bin", n_alt = tmp.path() / "n2.bin";
    write_rgb_png(img_p, 8, 12);
    for (const auto& p : {d_p, d_alt, n_p, n_alt})
        std::ofstream(p, std::ios::binary).put('\0');

    int d_calls = 0, n_calls = 0;
    bool fail_depth = false, invalid_normal = false;
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& p) {
        if (p.path == d_p || p.path == d_alt) {
            if (++d_calls, fail_depth)
                throw std::runtime_error("requested depth failure");
            return Tensor::full({1, 8, 12}, p.path == d_alt ? 0.75f : 0.25f, Device::CPU);
        }
        return ++n_calls, invalid_normal ? Tensor{} : constant_normal_cpu(p.path == n_alt ? std::array{0.6f, 0.8f, 0.9f} : std::array{0.8f, 0.6f, 0.9f});
    });
    const UndistortParams u{.src_fx = 10, .src_fy = 10, .src_cx = 6, .src_cy = 4, .dst_fx = 8, .dst_fy = 8, .dst_cx = 5, .dst_cy = 3, .src_width = 12, .src_height = 8, .dst_width = 10, .dst_height = 6, .model_type = CameraModelType::PINHOLE};
    const auto check_lifecycle = [](Camera& cam, auto load, auto preview, S main_s, S prev_s, int& calls, int after_move) {
        Camera moved(std::move(cam)), assigned;
        assigned = std::move(moved);
        EXPECT_TRUE(load(assigned).shape() == main_s && calls == after_move);
        Camera xform(assigned, assigned.world_view_transform());
        EXPECT_TRUE(load(xform).shape() == main_s && preview(xform).shape() == prev_s && load(xform).shape() == main_s && calls == after_move + 2);
    };

    auto dcam = make_camera(img_p, {}, 12, 8, Tensor(), d_p);
    const auto img_state = std::tuple{dcam->image_width(), dcam->image_height(), dcam->image_size_loaded()};
    EXPECT_TRUE(dcam->load_and_get_depth(-1, 0).cpu().to_vector().front() == 0.25f && dcam->load_and_get_depth(-1, 0).shape() == (S{8, 12}) && d_calls == 1);
    EXPECT_TRUE(dcam->load_and_get_depth(2, 0).shape() == (S{4, 6}) && (std::tuple{dcam->image_width(), dcam->image_height(), dcam->image_size_loaded()} == img_state) && dcam->load_and_get_depth(-1, 5).shape() == (S{3, 5}));
    dcam->set_depth_path(d_alt);
    EXPECT_FLOAT_EQ(dcam->load_and_get_depth(-1, 5).cpu().to_vector().front(), 0.75f);
    fail_depth = true;
    // A failed load warns, returns nothing and is not cached.
    EXPECT_FALSE(dcam->load_and_get_depth(4, 0).is_valid());
    fail_depth = false;
    EXPECT_EQ(dcam->load_and_get_depth(4, 0).shape(), (S{2, 3}));
    dcam->adopt_undistortion(u), dcam->prepare_undistortion();
    EXPECT_EQ(dcam->load_and_get_depth(-1, 0).shape(), (S{6, 10}));
    check_lifecycle(*dcam, [](Camera& c) { return c.load_and_get_depth(-1, 0); }, [](Camera& c) { return c.read_depth_prior(-1, 5); }, {6, 10}, {3, 5}, d_calls, 7);

    auto ncam = make_camera(img_p, {}, 12, 8, Tensor(), {}, n_p);
    const auto ln = [&](int rf, int mw, Camera::NormalPriorDecode d, bool und) { return ncam->load_and_get_normal(rf, mw, d, und); };
    const auto v0 = first_normal(ln(-1, 0, decode, false));
    EXPECT_TRUE(ln(-1, 0, decode, false).shape() == (S{3, 8, 12}) && n_calls == 1);
    EXPECT_TRUE(ln(2, 0, decode, false).shape() == (S{3, 4, 6}) && (std::tuple{ncam->image_width(), ncam->image_height(), ncam->image_size_loaded()} == img_state));
    EXPECT_TRUE(ln(-1, 5, decode, false).shape() == (S{3, 3, 5}) && ln(-1, 0, decode, false).shape() == (S{3, 8, 12}) && ln(-1, 0, decode, true).shape() == (S{3, 8, 12}));
    auto srgb = decode, flip = decode, world = decode, wrot = decode;
    srgb.srgb = flip.flip_yz = world.world_space = wrot.world_space = true, wrot.world_rotation = {0, -1, 0, 1, 0, 0, 0, 0, 1};
    const auto vf = first_normal(ln(-1, 0, flip, false)), vw = first_normal(ln(-1, 0, world, false));
    EXPECT_TRUE(first_normal(ln(-1, 0, srgb, false)) != v0 && std::abs(vf[1] + v0[1]) < 1e-5f && std::abs(vf[2] + v0[2]) < 1e-5f);
    EXPECT_NEAR(first_normal(ln(-1, 0, wrot, false))[0], -vw[1], 1e-5f);
    (void)ln(-1, 0, world, false);
    ncam->set_pose(Tensor::from_vector({0.f, -1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU), Tensor::zeros({3}, Device::CPU), nullptr);
    EXPECT_TRUE(std::abs(first_normal(ln(-1, 0, world, false))[0] + vw[1]) < 1e-5f && n_calls == 11);
    ncam->set_normal_path(n_alt);
    EXPECT_NE(first_normal(ln(-1, 0, decode, false)), v0);
    invalid_normal = true;
    EXPECT_FALSE(ln(4, 0, decode, false).is_valid());
    invalid_normal = false;
    EXPECT_EQ(ln(4, 0, decode, false).shape(), (S{3, 2, 3}));
    ncam->adopt_undistortion(u), ncam->prepare_undistortion();
    EXPECT_TRUE(ln(-1, 0, decode, true).shape() == (S{3, 6, 10}) && ln(-1, 0, decode, true).shape() == (S{3, 6, 10}) && ln(-1, 0, decode, false).shape() == (S{3, 8, 12}));
    check_lifecycle(*ncam, [&](Camera& c) { return c.load_and_get_normal(-1, 0, decode, false); }, [&](Camera& c) { return c.read_normal_prior(-1, 5, decode, false); }, {3, 8, 12}, {3, 3, 5}, n_calls, 16);
}

TEST_F(CameraPriorCache, SourceSwapReentrancyInvalidationAndConcurrency) {
    ensure_image_loader();
    UniqueTempDir tmp("lfs_prior_safety");
    const auto img1 = tmp.path() / "i1.png", img2 = tmp.path() / "i2.png", mask_p = tmp.path() / "m.bin", d1 = tmp.path() / "d1.bin", d2 = tmp.path() / "d2.bin", n_p = tmp.path() / "n.bin";
    write_rgb_png(img1, 8, 12), write_rgb_png(img2, 8, 12);
    for (const auto& p : {mask_p, d1, d2, n_p})
        std::ofstream(p, std::ios::binary).put('\0');
    RestoreCacheImageLoader reset_loader;

    auto dcam = make_camera(img1, {}, 12, 8, Tensor(), d1), ncam = make_camera(img1, {}, 12, 8, Tensor(), {}, n_p);
    int d_calls = 0, n_calls = 0;
    bool swap_on_d1 = false;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& p) {
        if (p.path == d1) {
            ++d_calls;
            EXPECT_NO_THROW({ (void)dcam->depth_prior_quantization_step(); dcam->release_normal_cache(); });
            if (swap_on_d1)
                dcam->set_depth_path(d2);
            return Tensor::full({1, 8, 12}, 0.25f, Device::CPU);
        }
        if (p.path == d2)
            return ++d_calls, Tensor::full({1, 8, 12}, 0.75f, Device::CPU);
        if (++n_calls == 1)
            ncam->set_pose(Tensor::from_vector({0.f, -1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU), Tensor::zeros({3}, Device::CPU));
        return constant_normal_cpu({1.0f, 0.5f, 0.5f});
    });
    const auto gen0 = dcam->source_state().generation;
    EXPECT_TRUE(dcam->load_and_get_depth(-1, 0).is_valid());
    dcam->set_image_source(img1, true);
    EXPECT_TRUE(dcam->source_state().generation == gen0 && dcam->load_and_get_depth(-1, 0).is_valid() && d_calls == 1);
    dcam->set_image_source(img2, true);
    EXPECT_TRUE(dcam->source_state().generation > gen0 && dcam->load_and_get_depth(-1, 0).is_valid());
    dcam->set_has_image(false), swap_on_d1 = true;
    EXPECT_TRUE(!dcam->has_image() && dcam->load_and_get_depth(-1, 0).cpu().to_vector().front() == 0.25f && dcam->load_and_get_depth(-1, 0).cpu().to_vector().front() == 0.75f && dcam->load_and_get_depth(-1, 0).cpu().to_vector().front() == 0.75f && d_calls == 4);
    Camera::NormalPriorDecode wdec{.world_space = true};
    EXPECT_TRUE(std::abs(first_normal(ncam->load_and_get_normal(-1, 0, wdec, false))[0] - 1.0f) < 1e-5f && std::abs(first_normal(ncam->load_and_get_normal(-1, 0, wdec, false))[1] - 1.0f) < 1e-5f && ncam->load_and_get_normal(-1, 0, wdec, false).is_valid() && n_calls == 2);

    dcam->set_image_source({}, false);
    std::atomic<bool> stop{false};
    std::atomic<size_t> torn{0};
    std::thread reader([&] { while (!stop.load(std::memory_order_acquire)) if (const auto s = dcam->source_state(); s.has_image == s.image_path.empty()) ++torn; });
    for (int i = 0; i < 2000; ++i)
        dcam->set_image_source(i % 2 ? img2 : std::filesystem::path{}, i % 2 == 1);
    stop.store(true, std::memory_order_release), reader.join();
    EXPECT_EQ(torn.load(), 0u);

    auto ccam = make_camera(img1, mask_p, 12, 8, Tensor(), d1);
    std::mutex smux;
    std::set<cudaStream_t> streams;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& p) {
        std::lock_guard lock(smux);
        return streams.insert(static_cast<cudaStream_t>(p.stream)), Tensor::full(p.path == img1 ? lfs::core::TensorShape{3, 8, 12} : lfs::core::TensorShape{1, 8, 12}, 0.5f, Device::CPU);
    });
    std::barrier<> start(4);
    std::array<std::exception_ptr, 3> errs{};
    std::array<Tensor, 3> out;
    auto spawn = [&](size_t i, auto fn) { return std::thread([&, i, fn] { start.arrive_and_wait(); try { out[i] = fn(); } catch (...) { errs[i] = std::current_exception(); } }); };
    std::array ts{spawn(0, [&] { return ccam->load_and_get_image(-1, 0, false, false); }), spawn(1, [&] { return ccam->load_and_get_mask(-1, 0, false, 0.0f, false, false); }), spawn(2, [&] { return ccam->load_and_get_depth(-1, 0); })};
    start.arrive_and_wait();
    for (size_t i = 0; i < 3; ++i) {
        ts[i].join();
        EXPECT_TRUE(!errs[i] && out[i].is_valid());
    }
    EXPECT_TRUE(streams.size() == 1u && *streams.begin() != nullptr);
}

TEST_F(CameraPriorCache, ExtremeWidthAndResizeFactorBounds) {
    ensure_image_loader();
    UniqueTempDir tmp("lfs_prior_bounds");
    const auto narrow_p = tmp.path() / "n.png", img_p = tmp.path() / "i.png", depth_p = tmp.path() / "d.bin";
    write_rgb_png(narrow_p, 100, 1), write_rgb_png(img_p, 8, 12), std::ofstream(depth_p, std::ios::binary).put('\0');
    RestoreCacheImageLoader reset_loader;
    lfs::core::set_image_loader([&](const lfs::core::ImageLoadParams& p) { EXPECT_EQ(p.path, depth_p); return Tensor::full({1, 8, 12}, 0.5f, Device::CPU); });
    EXPECT_EQ(make_camera(narrow_p, {}, 1, 100, Tensor(), depth_p)->load_and_get_depth(-1, 1).shape(), (lfs::core::TensorShape{1, 1}));
    auto cam = make_camera(img_p, {}, 12, 8);
    cam->load_image_size(3, 0);
    EXPECT_TRUE(lfs::core::resized_image_dimensions(12, 8, 3, 0) == std::make_pair(12, 8) && cam->image_width() == 12 && cam->image_height() == 8);
}

TEST_F(MetricsEvalMask, ClassifyKeepBandMatchesTrainingContract) {
    auto u8 = uint8_hw({kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW).to(Device::CUDA);
    auto f32 = u8.to(DataType::Float32) / 255.0f;
    expect_keep(classify_keep_mask_for_metrics(u8), {kExpectedKeep.begin(), kExpectedKeep.end()}, "u8");
    expect_keep(classify_keep_mask_for_metrics(f32), {kExpectedKeep.begin(), kExpectedKeep.end()}, "f32");
    EXPECT_GT(lfs::training::kernels::kMaskKeepMin, 250.0f / 255.0f);
    EXPECT_LT(lfs::training::kernels::kMaskKeepMin, 251.0f / 255.0f);
}

TEST_F(MetricsEvalMask, PngSidecarThroughEvalAndInteractiveLoaders) {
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

TEST_F(MetricsEvalMask, RgbaAlphaThroughEvalAndInteractiveLoaders) {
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

TEST_F(MetricsEvalMask, KeepsSourceMaskAndTargetWhenUndistortionIsDisabled) {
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

TEST_F(MetricsEvalMask, ErosionRemovesIncompleteMetricWindows) {
    std::vector<float> values(49, 1.0f);
    values[3 * 7 + 3] = 0;
    auto mask = Tensor::from_vector(values, lfs::core::TensorShape({7, 7}), Device::CUDA)
                    .to(DataType::UInt8);
    const auto eroded = lfs::training::erode_metrics_mask(mask, 1);
    const auto cpu = eroded.cpu().contiguous();
    const uint8_t* const actual = cpu.ptr<uint8_t>();
    EXPECT_EQ(actual[1 * 7 + 1], 1);
    EXPECT_EQ(actual[1 * 7 + 5], 1);
    EXPECT_EQ(actual[3 * 7 + 2], 0);
    EXPECT_EQ(actual[3 * 7 + 3], 0);
    EXPECT_EQ(actual[3 * 7 + 4], 0);
    EXPECT_EQ(actual[0 * 7 + 3], 0);
}

TEST_F(MetricsEvalMask, DefaultThresholdDoesNotPromoteSegmentBand) {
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

TEST_F(MetricsEvalMask, InvertHappensBeforeKeepClassification) {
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

TEST_F(MetricsEvalMask, ThreeClassAndContinuousMaskInversionContracts) {
    using S = lfs::core::MaskSampling;
    ensure_image_loader();
    UniqueTempDir tmp("lfs_mask_invert_contracts");
    constexpr std::array<uint8_t, 8> authored{0, 4, 5, 127, 128, 250, 251, 255};
    std::vector<uint8_t> expected(8);
    for (size_t i = 0; i < 8; ++i)
        expected[i] = std::array<uint8_t, 3>{0, 128, 255}[static_cast<size_t>(lfs::core::classify_three_class(static_cast<uint8_t>(255 - authored[i])))];
    for (const int scale : {1, 2}) {
        const int w = 8 * scale, h = scale;
        std::vector<uint8_t> src(static_cast<size_t>(w) * h);
        for (int i = 0; i < w * h; ++i)
            src[static_cast<size_t>(i)] = authored[static_cast<size_t>((i % w) / scale)];
        const auto img_p = tmp.path() / std::format("i{}.png", scale), m_p = tmp.path() / std::format("m{}.png", scale), a_p = tmp.path() / std::format("a{}.png", scale);
        write_rgb_png(img_p, h, w), write_gray_png(m_p, src, h, w), write_rgba_png(a_p, src, h, w);
        auto in_mem = make_camera(img_p, {}, w, h);
        in_mem->set_mask_tensor(uint8_hw(src, h, w));
        EXPECT_EQ(normalized_bytes(make_camera(img_p, m_p, w, h)->load_and_get_mask(scale, 0, true, 0.0f, false, false, S::ThreeClass)), expected);
        EXPECT_EQ(normalized_bytes(in_mem->load_and_get_mask(scale, 0, true, 0.0f, false, false, S::ThreeClass)), expected);
        const auto rgba = lfs::io::load_rgba_image_cpu_decoded(a_p, scale, 0, nullptr, false, true, nullptr, S::ThreeClass, true);
        const auto rgba_plain = lfs::io::load_rgba_image_cpu_decoded(a_p, scale, 0, nullptr, false, true, nullptr, S::ThreeClass, false);
        EXPECT_EQ(normalized_bytes(rgba.slice(0, 3, 4).squeeze(0).contiguous()), expected);
        EXPECT_EQ(rgba.slice(0, 0, 3).contiguous().cpu().to_vector(), rgba_plain.slice(0, 0, 3).contiguous().cpu().to_vector());
    }
    const auto c_img = tmp.path() / "ci.png", c_m = tmp.path() / "cm.png";
    write_rgb_png(c_img, 1, 4), write_gray_png(c_m, {0, 64, 192, 255}, 1, 4);
    auto ccam = make_camera(c_img, c_m, 4, 1);
    const auto plain = ccam->load_and_get_mask(2, 0, false, 0.0f, false, false, S::Continuous).cpu().to_vector();
    const auto inv = ccam->load_and_get_mask(2, 0, true, 0.0f, false, false, S::Continuous).cpu().to_vector();
    ASSERT_EQ(inv.size(), plain.size());
    for (size_t i = 0; i < plain.size(); ++i)
        EXPECT_EQ(std::bit_cast<uint32_t>(inv[i]), std::bit_cast<uint32_t>(1.0f - plain[i]));
    const std::vector<uint8_t> zeros(4, 0);
    for (const bool inv_first : {false, true}) {
        auto cam = make_camera({}, {}, 2, 2);
        cam->set_mask_tensor(uint8_hw(zeros, 2, 2));
        EXPECT_EQ(normalized_bytes(cam->load_and_get_mask(1, 0, inv_first, 0.0f, false, false, S::ThreeClass)).front(), inv_first ? 255 : 0);
        EXPECT_EQ(normalized_bytes(cam->load_and_get_mask(1, 0, !inv_first, 0.0f, false, false, S::ThreeClass)).front(), inv_first ? 0 : 255);
        EXPECT_EQ(cam->raw_mask_tensor().to_vector_uint8(), zeros);
    }
}

TEST_F(MetricsEvalMask, SidecarWinsOverAlpha) {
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
TEST_F(MetricsEvalMask, EvalAlphaKeepsSoftCoverage) {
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

TEST_F(MetricsEvalMask, InMemoryMaskAndCacheKeying) {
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

TEST_F(MetricsEvalMask, UndistortClassifiesFloatKeepBand) {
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

TEST_F(MetricsEvalMask, UndistortedBinaryAlphaThresholdsFinalAreaValues) {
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
    ASSERT_EQ(loaded->mask.dtype(), DataType::Float32);
    EXPECT_EQ(mask_bytes(loaded->mask.to(DataType::UInt8)), mask_bytes(expected));
}

TEST_F(MetricsEvalMask, SegmentModeStillUsesBinaryThreshold) {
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

TEST_F(MetricsEvalMask, BatchEvaluatorIgnoresPhotometricErrorInSegmentBand) {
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

TEST_F(MetricsEvalMask, EvalMaskLoadKeepsNoMaskItCachedAndADroppedMaskLoadsAgain) {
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
    auto predicted = Tensor::from_vector(prediction, {3, size, size}, Device::GPU);
    lfs::core::SplatData splat(
        0, Tensor::zeros({1, 3}, Device::GPU),
        Tensor::zeros({1, 1, 3}, Device::GPU), Tensor::zeros({1, 0, 3}, Device::GPU),
        Tensor::full({1, 3}, -2.0f, Device::GPU),
        Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::GPU),
        Tensor::full({1, 1}, 2.0f, Device::GPU), 1.0f);
    auto background = Tensor::zeros({3}, Device::GPU);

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
    EXPECT_FALSE(evaluated->has_cached_mask());
    EXPECT_FALSE(loaded_directly->has_cached_mask());
    EXPECT_TRUE(cached_before->has_cached_mask()) << "a mask cached before the evaluation stays";

    write_gray_png(mask_path, keep_all, size, size);
    lfs::io::CacheLoader::getInstance().clear_cpu_cache();
    const auto everything = mask_bytes(load_eval_mask(make_camera(image_path, mask_path, size, size).get(), gt, false,
                                                      config));
    ASSERT_NE(everything, right_half);
    EXPECT_EQ(mask_bytes(load_eval_mask(evaluated.get(), gt, false, config)), everything)
        << "the evaluation kept the mask it loaded instead of loading the file again";
    EXPECT_EQ(mask_bytes(load_eval_mask(loaded_directly.get(), gt, false, config)), everything)
        << "load_eval_mask kept the mask it loaded instead of loading the file again";
    EXPECT_EQ(mask_bytes(load_eval_mask(cached_before.get(), gt, false, config)), everything)
        << "a cached mask is loaded again once its file changed";
}

TEST_F(MetricsEvalMask, MovedCameraPreservesMaskCacheProcessingKey) {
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

// The move constructor and move assignment used to drop the model type and the alpha flag, so a
// moved fisheye camera became a pinhole camera that still had fisheye coefficients.
TEST(CameraMove, KeepsModelTypeAndAlpha) {
    const auto make = [] {
        auto camera = std::make_unique<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::from_vector({0.0f, 0.0f, 1.0f}, {3}, Device::CPU),
            40.0f, 40.0f, 48.0f, 32.0f,
            Tensor::from_vector({0.035f, 0.007f, 0.0006f, -0.0003f}, {4}, Device::CPU),
            Tensor::from_vector({0.001f, -0.002f, 0.0003f, -0.0004f}, {4}, Device::CPU),
            CameraModelType::THIN_PRISM_FISHEYE, "thin_prism", std::filesystem::path{}, std::filesystem::path{},
            96, 64, 0);
        camera->set_has_alpha(true);
        return camera;
    };

    auto source = make();
    const Camera constructed(std::move(*source));
    EXPECT_EQ(constructed.camera_model_type(), CameraModelType::THIN_PRISM_FISHEYE);
    EXPECT_TRUE(constructed.has_alpha());

    source = make();
    Camera assigned;
    assigned = std::move(*source);
    EXPECT_EQ(assigned.camera_model_type(), CameraModelType::THIN_PRISM_FISHEYE);
    EXPECT_TRUE(assigned.has_alpha());

    const Camera transformed(constructed, Tensor::eye(4, Device::CPU));
    EXPECT_EQ(transformed.camera_model_type(), CameraModelType::THIN_PRISM_FISHEYE);
    EXPECT_TRUE(transformed.has_alpha());
}

TEST_F(MetricsEvalMask, RgbaPreprocessingUsesExecutionQueue) {
    lfs::core::TensorWorkQueue queue(lfs::core::GpuBackend::CUDA);
    lfs::core::TensorWorkQueue::Scope scope(queue);
    UniqueTempDir tmp("lfs_eval_mask_stream");
    const auto path = tmp.path() / "rgba.png";
    write_rgba_png(path, {kBandBytes.begin(), kBandBytes.end()}, kBandH, kBandW);
    auto camera = make_camera(path, {}, kBandW, kBandH);
    const auto loaded = load_alpha_masked_metrics_inputs(*camera, sai_config());
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    EXPECT_EQ(loaded->gt_image.stream(), queue.native_handle());
    EXPECT_EQ(loaded->mask.stream(), queue.native_handle());
    expect_keep(loaded->mask, {kExpectedKeep.begin(), kExpectedKeep.end()}, "scoped RGBA");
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
    if (!lfs::core::gpu_backend_available(lfs::core::default_gpu_backend()))
        GTEST_SKIP() << "GPU backend not available";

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

// Catches folder masks that miss the dataset name variants or diverge from the camera's own mask processing.
TEST_F(MetricsEvalMask, FolderMaskMatchesSidecarProcessingAndNameVariants) {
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
TEST_F(MetricsEvalMask, PointsFileLoadsPositionsInTheTrainingFrame) {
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
