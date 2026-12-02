/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/nn.hpp"
#include "core/nn/models/moge.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::core::TensorShape;
    using lfs::core::nn::models::Moge;
    namespace fs = std::filesystem;

    fs::path root() { return PROJECT_ROOT_PATH; }

    fs::path fixture_path() {
        const char* path = std::getenv("LFS_MOGE_FIXTURE");
        return path && *path ? fs::path(path) : root() / "tests/data/nn/moge_real_frames.json";
    }

    nlohmann::json fixture() {
        std::ifstream stream(fixture_path());
        if (!stream)
            throw std::runtime_error("missing real-frame MoGe fixture");
        nlohmann::json value;
        stream >> value;
        return value;
    }

    fs::path data_path(const std::string& path) {
        const fs::path value(path);
        return value.is_absolute() ? value : root() / value;
    }

    std::vector<float> npy_f32(const fs::path& path, std::size_t count) {
        std::ifstream stream(path, std::ios::binary);
        if (!stream)
            throw std::runtime_error("missing real-frame tensor: " + path.string());
        std::array<unsigned char, 8> prefix{};
        stream.read(reinterpret_cast<char*>(prefix.data()), prefix.size());
        if (!stream || prefix[0] != 0x93 || prefix[1] != 'N' || prefix[2] != 'U' ||
            prefix[3] != 'M' || prefix[4] != 'P' || prefix[5] != 'Y' || prefix[6] != 1)
            throw std::runtime_error("unsupported NPY header: " + path.string());
        std::array<unsigned char, 2> size{};
        stream.read(reinterpret_cast<char*>(size.data()), size.size());
        const std::size_t header_size = std::size_t(size[0]) | (std::size_t(size[1]) << 8);
        if (!stream || header_size > (1u << 20))
            throw std::runtime_error("bad NPY header size");
        std::string header(header_size, '\0');
        stream.read(header.data(), static_cast<std::streamsize>(header.size()));
        if (!stream || header.find("'descr': '<f4'") == std::string::npos ||
            header.find("'fortran_order': False") == std::string::npos)
            throw std::runtime_error("real-frame tensor must be contiguous little-endian float32");
        std::vector<float> values(count);
        stream.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
        if (!stream || stream.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("real-frame tensor payload size differs from fixture");
        return values;
    }

    std::vector<float> host_f32(const Tensor& tensor) {
        return tensor.to(DataType::Float32).to(Device::CPU).contiguous().to_vector();
    }

    Tensor image_from(const nlohmann::json& frame) {
        const int h = frame.at("height");
        const int w = frame.at("width");
        return Tensor::from_vector(npy_f32(data_path(frame.at("input")), 3ull * h * w),
                                   TensorShape({1, 3, std::size_t(h), std::size_t(w)}), Device::CUDA);
    }

    std::vector<float> reference(const nlohmann::json& frame, const char* name, std::size_t count) {
        return npy_f32(data_path(frame.at("reference").at(name).at("file")), count);
    }
} // namespace

TEST(MogeTest, TokenGridMatchesTorchConfig) {
    int h = 0, w = 0;
    Moge::token_grid(390, 894, 1800, h, w);
    EXPECT_EQ(h, 28);
    EXPECT_EQ(w, 64);
    Moge::token_grid(518, 518, 1800, h, w);
    EXPECT_EQ(h, 42);
    EXPECT_EQ(w, 42);
}

TEST(MogeTest, RealFrameManifestIsSmall) {
    const auto path = fixture_path();
    if (!fs::is_regular_file(path))
        GTEST_SKIP() << "missing MoGe real-frame fixture";
    EXPECT_LT(fs::file_size(path), 2u * 1024u * 1024u);
    const auto data = fixture();
    EXPECT_EQ(data.at("schema"), "moge3_vitl_base_real_frames_v1");
    EXPECT_EQ(data.at("requested_tokens"), 1800);
    EXPECT_EQ(data.at("refine_steps"), 0);
    ASSERT_EQ(data.at("frames").size(), 10u);
    for (const auto& frame : data.at("frames")) {
        EXPECT_EQ(frame.at("input_sha256").get<std::string>().size(), 64u);
        EXPECT_TRUE(frame.at("reference").contains("camera_depth"));
    }
}

TEST(MogeTest, FullModelTorchParityIsOptIn) {
    const char* weights = std::getenv("LFS_MOGE_WEIGHTS");
    if (!weights || !*weights)
        GTEST_SKIP() << "set LFS_MOGE_WEIGHTS";
    if (!fs::is_regular_file(fixture_path()))
        GTEST_SKIP() << "missing MoGe real-frame fixture";
    auto model = Moge::load(weights, Device::CUDA, DataType::Float16);
    ASSERT_TRUE(model.has_value()) << std::string(model.error().detail());
    const auto data = fixture();
    ASSERT_EQ(data.at("frames").size(), 10u);
    for (const auto& frame : data.at("frames")) {
        const std::size_t pixels = std::size_t(frame.at("height").get<int>()) *
                                   std::size_t(frame.at("width").get<int>());
        auto output = model->forward(image_from(frame), 1800);
        ASSERT_TRUE(output.has_value()) << std::string(output.error().detail());
        const auto points = host_f32(output->points);
        const auto normal = host_f32(output->normal);
        const auto mask = host_f32(output->mask);
        const auto scale = host_f32(output->metric_scale);
        ASSERT_EQ(points.size(), pixels * 3);
        ASSERT_EQ(normal.size(), pixels * 3);
        ASSERT_EQ(mask.size(), pixels);
        ASSERT_EQ(scale.size(), 1u);
        const auto ref_depth = reference(frame, "camera_depth", pixels);
        const auto ref_normal = reference(frame, "normal", pixels * 3);
        const auto ref_mask = reference(frame, "mask", pixels);
        const auto ref_scale = reference(frame, "metric_scale", 1);
        ASSERT_GT(ref_scale[0], 0.f);
        EXPECT_LE(std::abs(scale[0] / ref_scale[0] - 1.f), .005f);
        double normal_max = 0, mask_max = 0;
        std::vector<double> depth_error;
        depth_error.reserve(pixels);
        std::size_t validity_mismatch = 0;
        const double shift = frame.at("camera_shift").get<double>();
        for (std::size_t i = 0; i < pixels; ++i) {
            for (int axis = 0; axis < 3; ++axis)
                normal_max = std::max(normal_max, double(std::abs(normal[3 * i + axis] - ref_normal[3 * i + axis])));
            mask_max = std::max(mask_max, double(std::abs(mask[i] - ref_mask[i])));
            if ((mask[i] >= .5f) != (ref_mask[i] >= .5f))
                ++validity_mismatch;
            const double z = (double(points[3 * i + 2]) + shift) * scale[0];
            if (mask[i] >= .5f && ref_mask[i] >= .5f && std::isfinite(z) && z > 0 &&
                std::isfinite(ref_depth[i]) && ref_depth[i] > 0)
                depth_error.push_back(std::abs(std::log(z / ref_depth[i])) * 100.0);
        }
        ASSERT_EQ(validity_mismatch, 0u) << frame.at("id");
        ASSERT_EQ(depth_error.size(), frame.at("valid_pixels").get<std::size_t>());
        std::sort(depth_error.begin(), depth_error.end());
        const auto quantile = [&](double q) { return depth_error[std::size_t(q * (depth_error.size() - 1))]; };
        EXPECT_LE(quantile(.5), .2) << frame.at("id");
        EXPECT_LE(quantile(.99), 1.0) << frame.at("id");
        EXPECT_LE(depth_error.back(), 2.0) << frame.at("id");
        EXPECT_LE(mask_max, .003) << frame.at("id");
        EXPECT_LE(normal_max, .010) << frame.at("id");
    }
}

TEST(MogeTest, BaseArchiveOmitsSparseRefiner) {
    const char* weights = std::getenv("LFS_MOGE_WEIGHTS");
    if (!weights || !*weights)
        GTEST_SKIP() << "set LFS_MOGE_WEIGHTS";
    auto file = lfs::core::nn::WeightFile::open(weights);
    ASSERT_TRUE(file.has_value()) << std::string(file.error().detail());
    EXPECT_EQ(file->meta().at("architecture"), "moge3");
    EXPECT_FALSE(file->meta().at("refiner").at("enabled").get<bool>());
    for (const auto& name : file->names())
        EXPECT_NE(name.rfind("refiner.", 0), 0u);
    auto loaded = Moge::load(*file, Device::CUDA, DataType::Float16);
    ASSERT_TRUE(loaded.has_value()) << std::string(loaded.error().detail());
    EXPECT_GT(loaded->weights_bytes(), 0u);
}

TEST(MogeTest, DeviceFootprintStaysUnderBudget) {
    const char* weights = std::getenv("LFS_MOGE_WEIGHTS");
    if (!weights || !*weights)
        GTEST_SKIP() << "set LFS_MOGE_WEIGHTS";
    if (!fs::is_regular_file(fixture_path()))
        GTEST_SKIP() << "missing MoGe real-frame fixture";
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::size_t free_before = 0, total = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_before, &total), cudaSuccess);
    auto model = Moge::load(weights, Device::CUDA, DataType::Float16);
    ASSERT_TRUE(model.has_value()) << std::string(model.error().detail());
    const auto data = fixture();
    auto output = model->forward(image_from(data.at("frames").at(0)), 1800);
    ASSERT_TRUE(output.has_value()) << std::string(output.error().detail());
    (void)host_f32(output->normal);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::size_t free_after = 0;
    ASSERT_EQ(cudaMemGetInfo(&free_after, &total), cudaSuccess);
    constexpr std::size_t budget = 4ull * 1024ull * 1024ull * 1024ull;
    EXPECT_LE(free_before > free_after ? free_before - free_after : 0, budget);
    EXPECT_LE(model->weights_bytes() + model->arena_bytes() + model->workspace_bytes(), budget);
}
