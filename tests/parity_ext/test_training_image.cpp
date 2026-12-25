/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Coarse-to-fine downsampling and the camera loss records, on every backend that implements them, against the same
// arithmetic on the host.

#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "joint_moments.hpp"
#include "lfs/training/ops/registry.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {
    using namespace parity_ext;
    namespace ops = lfs::gpu_ops;
    using lfs::core::GpuBackend;
    using lfs::core::GpuBackendScope;
    using ops::DownsampleKind;

    struct Size {
        size_t planes, h, w, out_h, out_w;
    };

    bool counts(const float v, const DownsampleKind kind) { return kind != DownsampleKind::Depth || (v > 0.f && std::isfinite(v)); }

    // The mean of every footprint. Its edges are single-precision like those of the backends: where holes leave only a
    // sliver of a pixel, the sliver decides the result.
    std::vector<double> area_means(const std::vector<float>& source, const Size& s, const DownsampleKind kind) {
        std::vector<double> means(s.planes * s.out_h * s.out_w);
        const float scale_y = float(s.h) / float(s.out_h), scale_x = float(s.w) / float(s.out_w);
        for (size_t plane = 0; plane < s.planes; ++plane)
            for (size_t y = 0; y < s.out_h; ++y)
                for (size_t x = 0; x < s.out_w; ++x) {
                    const float y0 = float(y) * scale_y, y1 = float(y + 1) * scale_y, x0 = float(x) * scale_x, x1 = float(x + 1) * scale_x;
                    double sum = 0, weights = 0;
                    for (size_t iy = size_t(y0); iy < std::min(s.h, size_t(std::ceil(y1))); ++iy)
                        for (size_t ix = size_t(x0); ix < std::min(s.w, size_t(std::ceil(x1))); ++ix) {
                            const float v = source[(plane * s.h + iy) * s.w + ix];
                            const float wy = std::min(y1, float(iy + 1)) - std::max(y0, float(iy)), wx = std::min(x1, float(ix + 1)) - std::max(x0, float(ix));
                            const double w = std::max(0.f, wy) * double(std::max(0.f, wx));
                            if (counts(v, kind)) {
                                sum += w * double(v);
                                weights += w;
                            }
                        }
                    means[(plane * s.out_h + y) * s.out_w + x] = weights > 0 ? sum / weights : 0;
                }
        return means;
    }

    // The smallest value under every footprint, as a mask reads it.
    std::vector<float> area_minima(const std::vector<float>& source, const Size& s) {
        std::vector<float> minima(s.planes * s.out_h * s.out_w);
        const float scale_y = float(s.h) / float(s.out_h), scale_x = float(s.w) / float(s.out_w);
        for (size_t plane = 0; plane < s.planes; ++plane)
            for (size_t y = 0; y < s.out_h; ++y)
                for (size_t x = 0; x < s.out_w; ++x) {
                    const float y0 = float(y) * scale_y, y1 = float(y + 1) * scale_y, x0 = float(x) * scale_x, x1 = float(x + 1) * scale_x;
                    float smallest = std::numeric_limits<float>::infinity();
                    for (size_t iy = size_t(y0); iy < std::min(s.h, size_t(std::ceil(y1))); ++iy)
                        for (size_t ix = size_t(x0); ix < std::min(s.w, size_t(std::ceil(x1))); ++ix) {
                            const float v = source[(plane * s.h + iy) * s.w + ix];
                            smallest = std::min(smallest, std::isfinite(v) && v > 0.f ? v : 0.f);
                        }
                    minima[(plane * s.out_h + y) * s.out_w + x] = smallest;
                }
        return minima;
    }

    Tensor packed(const std::vector<float>& values, const lfs::core::TensorShape& shape, const DataType type) {
        auto t = Tensor::empty(shape, Device::CPU, type);
        for (size_t i = 0; i < values.size(); ++i)
            static_cast<uint8_t*>(t.data_ptr())[i] = uint8_t(values[i]);
        return t.gpu();
    }

    class ParityExtTrainingImage : public testing::TestWithParam<GpuBackend> {
    protected:
        const ops::TrainingImageOps& table() const { return *lfs::training::training_ops(GetParam()).training_image; }
        bool available() const { return lfs::core::gpu_backend_available(GetParam()); }
    };

    TEST_P(ParityExtTrainingImage, CoarseDownsampleMatchesItsFootprints) {
        if (!available())
            GTEST_SKIP() << "Backend unavailable";
        const GpuBackendScope scope(GetParam());
        if (!table().downsample) {
            ASSERT_NE(GetParam(), GpuBackend::Vulkan);
            GTEST_SKIP() << "This backend has no downsample";
        }
        // Halves and quarters take a path of their own; the others have fractional footprints in one or both directions.
        for (const Size s : {Size{3, 66, 98, 33, 49}, Size{3, 64, 100, 16, 25}, Size{3, 97, 131, 40, 53}, Size{3, 50, 90, 25, 31}, Size{3, 33, 47, 33, 20}}) {
            SCOPED_TRACE(std::to_string(s.h) + "x" + std::to_string(s.w) + " to " + std::to_string(s.out_h) + "x" + std::to_string(s.out_w));
            const size_t count = s.planes * s.h * s.w;
            const lfs::core::TensorShape from{s.planes, s.h, s.w}, to{s.planes, s.out_h, s.out_w};

            {
                const auto values = uniform(count, 0.f, 1.f, 31);
                auto out = Tensor::empty(to, Device::GPU);
                table().downsample(gpu(values, from), out, DownsampleKind::Color);
                const auto expected = area_means(values, s, DownsampleKind::Color);
                const auto d = compare(host(out), std::vector<float>(expected.begin(), expected.end()), 2e-6);
                EXPECT_EQ(d.above, 0u) << "largest difference " << d.largest;
            }
            {
                auto values = uniform(count, 0.f, 256.f, 32);
                for (float& v : values)
                    v = std::floor(std::min(v, 255.f));
                auto out = Tensor::empty(to, Device::GPU, DataType::UInt8);
                table().downsample(packed(values, from, DataType::UInt8), out, DownsampleKind::Color);
                const auto expected = area_means(values, s, DownsampleKind::Color);
                const auto got = bytes(out);
                size_t wrong = 0;
                for (size_t i = 0; i < expected.size(); ++i) {
                    const double exact = expected[i];
                    // Ties go to the even value. Fractional footprints may round a near tie either way.
                    const bool tie = std::abs(exact - std::floor(exact) - 0.5) < 1e-4;
                    const bool halves = s.h == 2 * s.out_h && s.w == 2 * s.out_w;
                    const double difference = std::abs(double(uint8_t(got[i])) - std::nearbyint(exact));
                    wrong += tie && !halves ? difference > 1 : difference != 0;
                }
                EXPECT_EQ(wrong, 0u);
            }
            {
                // One masked-out pixel masks the whole coarse pixel: a mean would let it bleed into the supervision.
                auto values = uniform(count, 0.f, 1.f, 33);
                for (float& v : values)
                    v = v < 0.06f ? 0.f : 1.f;
                auto out = Tensor::empty(to, Device::GPU, DataType::Bool);
                table().downsample(packed(values, from, DataType::Bool), out, DownsampleKind::Mask);
                EXPECT_EQ(host(out), area_minima(values, s));

                // Ignored, segmented and kept pixels never blend into one another.
                const auto shares = uniform(count, 0.f, 1.f, 36);
                for (size_t i = 0; i < count; ++i)
                    values[i] = shares[i] < 0.04f ? 0.f : shares[i] < 0.12f ? 128.f
                                                                            : 255.f;
                auto segments = Tensor::empty(to, Device::GPU, DataType::UInt8);
                table().downsample(packed(values, from, DataType::UInt8), segments, DownsampleKind::Mask);
                EXPECT_EQ(host(segments), area_minima(values, s));

                // Negative and non-finite weights count as masked out.
                values = uniform(count, 0.f, 1.f, 37);
                constexpr std::array holes{-0.5f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity()};
                for (size_t i = 0; i < count; i += 41)
                    values[i] = holes[i / 41 % holes.size()];
                auto weights = Tensor::empty(to, Device::GPU);
                table().downsample(gpu(values, from), weights, DownsampleKind::Mask);
                EXPECT_EQ(host(weights), area_minima(values, s));
            }
            {
                // Holes of every kind, and one corner without any depth.
                auto values = uniform(count, 0.5f, 20.f, 34);
                constexpr std::array holes{0.f, -1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
                for (size_t i = 0; i < count; ++i)
                    if (i % 5 < 2 || (i / s.w % s.h < s.h / 4 && i % s.w < s.w / 4))
                        values[i] = holes[i % holes.size()];
                auto out = Tensor::empty(to, Device::GPU);
                table().downsample(gpu(values, from), out, DownsampleKind::Depth);
                const auto expected = area_means(values, s, DownsampleKind::Depth);
                const auto got = host(out);
                EXPECT_EQ(got[0], 0.f);
                size_t wrong = 0;
                for (size_t i = 0; i < expected.size(); ++i)
                    wrong += !(std::abs(double(got[i]) - expected[i]) <= 4e-6 * (1 + expected[i]));
                EXPECT_EQ(wrong, 0u);
            }
            {
                auto values = uniform(count, -1.f, 1.f, 35);
                const size_t plane = s.h * s.w, out_plane = s.out_h * s.out_w;
                for (size_t i = 0; i < plane; ++i) // a corner without normals
                    if (i / s.w < s.h / 4 && i % s.w < s.w / 4)
                        values[i] = values[plane + i] = values[2 * plane + i] = 0.f;
                auto out = Tensor::empty(to, Device::GPU);
                table().downsample(gpu(values, from), out, DownsampleKind::Normal);
                const auto expected = area_means(values, s, DownsampleKind::Normal);
                const auto got = host(out);
                EXPECT_EQ(got[0], 0.f);
                size_t wrong = 0;
                for (size_t i = 0; i < out_plane; ++i) {
                    const double x = expected[i], y = expected[out_plane + i], z = expected[2 * out_plane + i], length = std::sqrt(x * x + y * y + z * z);
                    // A mean that almost cancels turns with the last bits.
                    if (length > 0 && length < 1e-2)
                        continue;
                    for (size_t c = 0; c < 3; ++c)
                        wrong += !(std::abs(double(got[c * out_plane + i]) - (length > 0 ? expected[c * out_plane + i] / length : 0)) <= 1e-4);
                }
                EXPECT_EQ(wrong, 0u);
            }
        }
    }

    struct Record {
        float latest, ema, fast, slow;
        uint32_t visits;
    };
    static_assert(sizeof(Record) == ops::CameraLossUpdate::kRecordBytes);

    std::vector<Record> records_of(const Tensor& t) {
        const auto b = bytes(t);
        std::vector<Record> records(b.size() / sizeof(Record));
        std::memcpy(records.data(), b.data(), b.size());
        return records;
    }

    TEST_P(ParityExtTrainingImage, CameraLossRecordsFollowTheLosses) {
        if (!available())
            GTEST_SKIP() << "Backend unavailable";
        const GpuBackendScope scope(GetParam());
        if (!table().camera_loss) {
            ASSERT_NE(GetParam(), GpuBackend::Vulkan);
            GTEST_SKIP() << "This backend has no camera_loss";
        }
        ASSERT_NE(table().reset_camera_loss_trends, nullptr);
        constexpr size_t kViews = 7;
        std::vector<Record> expected(kViews, Record{-1.f, -1.f, -1.f, -1.f, 0u});
        auto start = Tensor::empty({kViews * sizeof(Record)}, Device::CPU, DataType::UInt8);
        std::memcpy(start.data_ptr(), expected.data(), start.bytes());
        Tensor records = start.gpu();
        const auto follow = [](float average, float alpha, float loss) { return average + alpha * (loss - average); };
        const auto losses = uniform(200, 0.01f, 0.4f, 41);
        const float infinite = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();

        for (int step = 0; step < 60; ++step) {
            const ops::CameraLossUpdate update{.slot = int(step * 5 % kViews)};
            const float total = losses[size_t(step)];
            float image = losses[size_t(60 + step)];
            const float penalty = losses[size_t(120 + step)] * 0.05f;
            if (step % 9 == 4) // none of these may touch the trends
                image = step % 3 == 0 ? nan : step % 3 == 1 ? infinite
                                                            : -0.3f;
            const bool has_image = step % 7 != 3, has_penalty = step % 2 == 0;
            table().camera_loss(gpu({total}, {1}), has_image ? gpu({image}, {1}) : Tensor{},
                                has_penalty ? gpu({penalty}, {1}) : Tensor{}, records, update);

            Record& r = expected[size_t(update.slot)];
            r.latest = total;
            r.ema = r.ema >= 0.f ? follow(r.ema, update.ema, total) : total;
            const float loss = has_penalty ? image - penalty : image;
            if (has_image && std::isfinite(loss) && loss >= 0.f) {
                r.fast = r.visits > 0 ? follow(r.fast, update.fast, loss) : loss;
                r.slow = r.visits > 0 ? follow(r.slow, update.slow, loss) : loss;
                ++r.visits;
            }
        }
        const auto expect_records = [&] {
            const auto got = records_of(records);
            ASSERT_EQ(got.size(), kViews);
            for (size_t i = 0; i < kViews; ++i) {
                SCOPED_TRACE("view " + std::to_string(i));
                EXPECT_EQ(got[i].latest, expected[i].latest);
                EXPECT_NEAR(got[i].ema, expected[i].ema, 1e-7f);
                EXPECT_NEAR(got[i].fast, expected[i].fast, 1e-7f);
                EXPECT_NEAR(got[i].slow, expected[i].slow, 1e-7f);
                EXPECT_EQ(got[i].visits, expected[i].visits);
            }
        };
        expect_records();

        table().reset_camera_loss_trends(records);
        for (Record& r : expected)
            r = {.latest = r.latest, .ema = r.ema, .fast = 0.f, .slow = 0.f, .visits = 0u};
        expect_records();

        // The visit after a reset starts new trends.
        table().camera_loss(gpu({0.5f}, {1}), gpu({0.25f}, {1}), Tensor{}, records, {.slot = 2});
        expected[2] = {0.5f, follow(expected[2].ema, 0.2f, 0.5f), 0.25f, 0.25f, 1u};
        expect_records();
    }

    INSTANTIATE_TEST_SUITE_P(Backends, ParityExtTrainingImage, testing::Values(GpuBackend::Vulkan, GpuBackend::CUDA),
                             [](const auto& info) { return info.param == GpuBackend::Vulkan ? "Vulkan" : "CUDA"; });
} // namespace
