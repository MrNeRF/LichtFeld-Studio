/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/point_cloud.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "io/formats/colmap.hpp"

#include <algorithm>
#include <filesystem>
#include <glm/glm.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <vector>

namespace {
    std::optional<lfs::core::PointCloud> first_real_point_cloud() {
        std::error_code error;
        std::vector<std::filesystem::path> models;
        for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::path(PROJECT_ROOT_PATH) / "data", error)) {
            if (std::filesystem::is_regular_file(entry.path() / "sparse/0/points3D.bin", error))
                models.push_back(entry.path() / "sparse/0");
        }
        std::sort(models.begin(), models.end());
        for (const auto& model : models) {
            auto loaded = lfs::io::read_colmap_point_cloud(model);
            if (loaded && loaded->value.size() > 10000)
                return std::move(loaded->value);
        }
        return std::nullopt;
    }
} // namespace

TEST(PercentileBounds, MatchSortedOrderStatisticsOnRealPoints) {
    const auto cloud_points = first_real_point_cloud();
    if (!cloud_points)
        GTEST_SKIP() << "no sparse model with enough points under " << PROJECT_ROOT_PATH << "/data";
    const auto means = cloud_points->means.cpu().contiguous();
    const auto n = static_cast<size_t>(means.size(0));
    const float* data = means.ptr<float>();
    const size_t lo = n / 100;
    const size_t hi = n - 1 - lo;
    constexpr float padding = 0.25f;

    for (const auto device : {lfs::core::Device::CPU, lfs::core::Device::CUDA}) {
        const lfs::core::PointCloud cloud(means.to(device), cloud_points->colors.to(device));
        glm::vec3 min_bounds{0.0f};
        glm::vec3 max_bounds{0.0f};
        ASSERT_TRUE(lfs::core::compute_bounds(cloud, min_bounds, max_bounds, padding, true));
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<float> column(n);
            for (size_t row = 0; row < n; ++row)
                column[row] = data[row * 3 + axis];
            std::sort(column.begin(), column.end());
            EXPECT_EQ(min_bounds[axis], column[lo] - padding) << "axis " << axis;
            EXPECT_EQ(max_bounds[axis], column[hi] + padding) << "axis " << axis;
        }
    }
}

TEST(PercentileBounds, MatchOrderStatisticsForLargeCudaStrideSample) {
    using namespace lfs::core;
    constexpr size_t rows = 786434;
    constexpr size_t stride = 3;
    constexpr size_t samples = (rows + stride - 1) / stride;
    constexpr size_t trim = samples / 100;
    std::vector<float> positions(rows * 3);
    for (size_t row = 0; row < rows; ++row) {
        const float value = static_cast<float>(row);
        positions[row * 3] = value;
        positions[row * 3 + 1] = -value;
        positions[row * 3 + 2] = 15.0f;
    }

    const PointCloud cloud(Tensor::from_vector(positions, {rows, 3}, Device::CUDA),
                           Tensor::zeros({rows, 3}, Device::CUDA));
    glm::vec3 lower{0.0f};
    glm::vec3 upper{0.0f};
    ASSERT_TRUE(compute_bounds(cloud, lower, upper, 0.0f, true));
    const auto first = static_cast<float>(trim * stride);
    const auto last = static_cast<float>((samples - 1 - trim) * stride);
    EXPECT_EQ(lower, glm::vec3(first, -last, 15.0f));
    EXPECT_EQ(upper, glm::vec3(last, -first, 15.0f));

    // Removing three rows crosses the stride threshold. Sampling must
    // use visible row indices and the sample count after masking.
    constexpr size_t deleted_prefix = 3;
    constexpr size_t visible = rows - deleted_prefix;
    constexpr size_t masked_stride = visible / 262144;
    constexpr size_t masked_samples = (visible + masked_stride - 1) / masked_stride;
    constexpr size_t masked_trim = masked_samples / 100;
    SplatData model(0, cloud.means, Tensor::empty({rows, 1, 3}, Device::CUDA),
                    Tensor::empty({rows, 0, 3}, Device::CUDA), Tensor::empty({rows, 3}, Device::CUDA),
                    Tensor::empty({rows, 4}, Device::CUDA), Tensor::empty({rows, 1}, Device::CUDA), 1.0f);
    auto mask = Tensor::zeros({rows}, Device::CPU, DataType::Bool);
    mask.slice(0, 0, deleted_prefix).fill_(1.0f);
    model.deleted() = mask.to(Device::CUDA);
    ASSERT_TRUE(compute_bounds(model, lower, upper, 0.0f, true));
    const auto masked_first = static_cast<float>(deleted_prefix + masked_trim * masked_stride);
    const auto masked_last = static_cast<float>(deleted_prefix + (masked_samples - 1 - masked_trim) * masked_stride);
    EXPECT_EQ(lower, glm::vec3(masked_first, -masked_last, 15.0f));
    EXPECT_EQ(upper, glm::vec3(masked_last, -masked_first, 15.0f));
}

TEST(PercentileBounds, ReadsTransposedCudaPositions) {
    using namespace lfs::core;
    constexpr size_t rows = 200;
    const PointCloud cloud(Tensor::arange(0, rows * 3, 1, Device::CUDA).reshape({3, rows}).transpose(0, 1),
                           Tensor::zeros({rows, 3}, Device::CUDA));
    ASSERT_FALSE(cloud.means.is_contiguous());
    for (const auto backend : {BoundsBackend::Auto, BoundsBackend::Host}) {
        glm::vec3 lower{}, upper{};
        ASSERT_TRUE(compute_bounds(cloud, lower, upper, 0.0f, true, backend));
        EXPECT_EQ(lower, glm::vec3(2.0f, 202.0f, 402.0f));
        EXPECT_EQ(upper, glm::vec3(197.0f, 397.0f, 597.0f));
    }
}

TEST(PercentileBounds, HostBackendMatchesCudaForMaskedAndBroadcastInputs) {
    using namespace lfs::core;
    constexpr size_t rows = 104;
    std::vector<float> positions(rows * 3);
    for (size_t row = 0; row < rows; ++row) {
        const auto value = static_cast<float>(row);
        positions[row * 3] = value;
        positions[row * 3 + 1] = -value;
        positions[row * 3 + 2] = 15.0f;
    }
    positions[3] = std::numeric_limits<float>::quiet_NaN();
    positions[6] = std::numeric_limits<float>::infinity();

    SplatData cuda_model(0, Tensor::from_vector(positions, {rows, 3}, Device::CUDA),
                         Tensor::zeros({rows, 1, 3}, Device::CUDA), Tensor::zeros({rows, 0, 3}, Device::CUDA),
                         Tensor::zeros({rows, 3}, Device::CUDA), Tensor::zeros({rows, 4}, Device::CUDA),
                         Tensor::zeros({rows, 1}, Device::CUDA), 1.0f);
    cuda_model.deleted() = Tensor::zeros({rows}, Device::CUDA, DataType::Bool);
    cuda_model.deleted().slice(0, 0, 1).fill_(1.0f);

    glm::vec3 lower{}, upper{};
    ASSERT_TRUE(compute_bounds(cuda_model, lower, upper, 0.0f, true, BoundsBackend::Host));
    EXPECT_EQ(lower, glm::vec3(4.0f, -102.0f, 15.0f));
    EXPECT_EQ(upper, glm::vec3(102.0f, -4.0f, 15.0f));

    // Exercise small-count (<= 100) and broadcast (stride 0) CUDA views through the host download path.
    const auto single_row = Tensor::from_vector(std::vector<float>{3.0f, -5.0f, 7.0f}, {1, 3}, Device::CUDA);
    const PointCloud broadcast_cloud(single_row.expand({32, 3}), Tensor::zeros({32, 3}, Device::CUDA));
    ASSERT_TRUE(compute_bounds(broadcast_cloud, lower, upper, 0.25f, true, BoundsBackend::Host));
    EXPECT_EQ(lower, glm::vec3(2.75f, -5.25f, 6.75f));
    EXPECT_EQ(upper, glm::vec3(3.25f, -4.75f, 7.25f));
}

TEST(PercentileBounds, HostBoundsSkipDeletedAndNonFiniteRows) {
    using namespace lfs::core;
    constexpr size_t rows = 104;
    std::vector<float> positions(rows * 3);
    for (size_t row = 0; row < rows; ++row) {
        const auto value = static_cast<float>(row);
        positions[row * 3] = value;
        positions[row * 3 + 1] = -value;
        positions[row * 3 + 2] = 15.0f;
    }
    positions[3] = std::numeric_limits<float>::quiet_NaN();
    positions[6] = std::numeric_limits<float>::infinity();

    SplatData model(0, Tensor::from_vector(positions, {rows, 3}, Device::CPU),
                    Tensor::zeros({rows, 1, 3}, Device::CPU), Tensor::zeros({rows, 0, 3}, Device::CPU),
                    Tensor::zeros({rows, 3}, Device::CPU), Tensor::zeros({rows, 4}, Device::CPU),
                    Tensor::zeros({rows, 1}, Device::CPU), 1.0f);
    model.deleted() = Tensor::zeros({rows}, Device::CPU, DataType::Bool);
    model.deleted().slice(0, 0, 1).fill_(1.0f);

    glm::vec3 lower{}, upper{};
    ASSERT_TRUE(compute_bounds(model, lower, upper, 0.0f, true));
    EXPECT_EQ(lower, glm::vec3(4.0f, -102.0f, 15.0f));
    EXPECT_EQ(upper, glm::vec3(102.0f, -4.0f, 15.0f));
}

TEST(SplatBounds, CudaReductionSkipsDeletedAndNonFiniteRows) {
    using namespace lfs::core;
    constexpr size_t n = 300000;
    std::vector<float> means(n * 3);
    for (size_t i = 0; i < means.size(); ++i)
        means[i] = static_cast<float>(i % 9973) / 100.0f - 40.0f;
    means[3 * 7] = -1000.0f;
    means[3 * 11 + 1] = 2000.0f;
    means[3 * 13 + 2] = std::numeric_limits<float>::quiet_NaN();
    means[3 * 17] = std::numeric_limits<float>::infinity();
    const std::vector<int> deleted_rows{7, 11};

    glm::vec3 expected_min(std::numeric_limits<float>::max());
    glm::vec3 expected_max(std::numeric_limits<float>::lowest());
    for (size_t row = 0; row < n; ++row) {
        if (row == 7 || row == 11 || row == 13 || row == 17)
            continue;
        for (int axis = 0; axis < 3; ++axis) {
            expected_min[axis] = std::min(expected_min[axis], means[row * 3 + axis]);
            expected_max[axis] = std::max(expected_max[axis], means[row * 3 + axis]);
        }
    }

    SplatData model(0, Tensor::from_vector(means, {n, 3}, Device::CUDA),
                    Tensor::zeros({n, 1, 3}, Device::CUDA), Tensor::zeros({n, 0, 3}, Device::CUDA),
                    Tensor::zeros({n, 3}, Device::CUDA), Tensor::zeros({n, 4}, Device::CUDA),
                    Tensor::zeros({n, 1}, Device::CUDA), 1.0f);
    model.deleted() = Tensor::zeros({n}, Device::CUDA, DataType::Bool);
    const auto index = Tensor::from_vector(deleted_rows, TensorShape({2}), Device::CUDA).to(DataType::Int64);
    model.deleted().index_put_(index, Tensor::ones_bool({2}, Device::CUDA));

    constexpr float padding = 0.5f;
    glm::vec3 min_bounds{0.0f};
    glm::vec3 max_bounds{0.0f};
    ASSERT_TRUE(compute_bounds(model, min_bounds, max_bounds, padding));
    for (int axis = 0; axis < 3; ++axis) {
        EXPECT_EQ(min_bounds[axis], expected_min[axis] - padding) << "axis " << axis;
        EXPECT_EQ(max_bounds[axis], expected_max[axis] + padding) << "axis " << axis;
    }

    model.deleted().fill_(1.0f);
    EXPECT_FALSE(compute_bounds(model, min_bounds, max_bounds));
}
