/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/camera_views.hpp"
#include "core/logger.hpp"
#include "core/tensor.hpp"
#include "cuda_backend_test.hpp"
#include "training/camera_outlier_detector.hpp"
#include "training/dataset.hpp"
#include "training/kernels/camera_loss_heatmap.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

    using namespace lfs::training;

    constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;

    // A ring of cameras looking inward, followed by `isolated` views far outside of it.
    std::vector<CameraPoseMeta> make_ring(const std::size_t ring, const std::size_t isolated = 0) {
        std::vector<CameraPoseMeta> cameras;
        const auto add = [&](const std::array<float, 3> position, const std::array<float, 3> forward) {
            const int uid = static_cast<int>(cameras.size());
            cameras.push_back({.uid = uid,
                               .photograph_uid = uid,
                               .position = position,
                               .forward = forward,
                               .image_name = std::format("photo_{}.jpg", uid)});
        };
        for (std::size_t i = 0; i < ring; ++i) {
            const float angle = kTwoPi * static_cast<float>(i) / static_cast<float>(ring);
            add({5.0f * std::cos(angle), 0.0f, 5.0f * std::sin(angle)}, {-std::cos(angle), 0.0f, -std::sin(angle)});
        }
        for (std::size_t k = 0; k < isolated; ++k) {
            const float angle = kTwoPi * static_cast<float>(k) / static_cast<float>(isolated) + 0.31f;
            const float radius = 30.0f + 12.0f * static_cast<float>(k);
            add({radius * std::cos(angle), 18.0f + 5.0f * static_cast<float>(k), radius * std::sin(angle)},
                {-std::cos(angle), -0.35f, -std::sin(angle)});
        }
        return cameras;
    }

    // The loss of one view after a number of visits to every view.
    using LossAt = std::function<float(std::size_t view, int round)>;

    std::size_t check_interval(const CameraOutlierDetector& detector) {
        return std::max<std::size_t>(detector.camera_count(), 128u);
    }

    // Runs the checks of rounds [first, last), in which every view gets one more visit.
    void run_checks(CameraOutlierDetector& detector, const int first, const int last, const LossAt& loss) {
        std::vector<CameraLossSample> samples(detector.camera_count());
        for (int round = first; round < last; ++round) {
            for (std::size_t view = 0; view < samples.size(); ++view)
                samples[view] = {.ema_fast = loss(view, round),
                                 .ema_slow = loss(view, std::max(0, round - 2)),
                                 .visit_count = static_cast<std::uint32_t>(round + 2)};
            const std::size_t iter = check_interval(detector) * static_cast<std::size_t>(round + 1);
            ASSERT_TRUE(detector.check_due(iter));
            detector.evaluate(samples, iter);
            ASSERT_FALSE(detector.check_due(iter));
        }
    }

    std::vector<std::size_t> flagged_views(const CameraOutlierDetector& detector) {
        std::vector<std::size_t> views;
        for (std::size_t view = 0; view < detector.camera_count(); ++view) {
            if (detector.confirmed_outlier_flags()[view] != 0u)
                views.push_back(view);
        }
        return views;
    }

    // A view that trains like all others.
    float healthy_loss(const std::size_t view, const int round) {
        return 0.05f * std::exp(-0.05f * static_cast<float>(round)) *
               (1.0f + 0.04f * std::sin(0.7f * static_cast<float>(view)));
    }

    class SummaryCapture {
    public:
        SummaryCapture()
            : token_(lfs::core::Logger::get().add_log_handler(
                  [this](lfs::core::LogLevel, const lfs::core::SourceSite&, const std::string_view message) {
                      if (message.starts_with("[CameraOutlier]"))
                          lines.emplace_back(message);
                  })) {}
        ~SummaryCapture() { lfs::core::Logger::get().remove_log_handler(token_); }
        SummaryCapture(const SummaryCapture&) = delete;
        SummaryCapture& operator=(const SummaryCapture&) = delete;

        std::vector<std::string> lines;

    private:
        lfs::core::LogHandlerToken token_;
    };

    TEST(CameraOutlierGuardTest, FlagsCorruptedViewsAndSparesHardAndIsolatedOnes) {
        constexpr std::size_t kRing = 157;
        constexpr std::size_t kIsolated = 5;
        // Single bad photos and a burst of four, whose neighbors are as bad as they are.
        const std::vector<std::size_t> corrupted = {5, 15, 22, 40, 41, 42, 43, 60, 77, 95, 118, 130, 145};
        CameraOutlierDetector detector(make_ring(kRing, kIsolated));
        ASSERT_EQ(detector.camera_count(), kRing + kIsolated);

        const auto loss = [&](const std::size_t view, const int round) {
            const float jitter = 1.0f + 0.04f * std::sin(0.7f * static_cast<float>(view));
            if (std::ranges::contains(corrupted, view))
                return 0.145f * jitter; // training cannot fit these photos
            // A stretch of dense foliage and the views far outside are hard, but they improve.
            const bool hard = (view >= 80 && view < 95) || view >= kRing;
            return (hard ? 0.088f : 0.055f) * std::exp(-0.22f * static_cast<float>(round)) * jitter;
        };

        ASSERT_NO_FATAL_FAILURE(run_checks(detector, 0, 1, loss));
        EXPECT_TRUE(flagged_views(detector).empty()) << "one check must not be enough";
        for (int round = 1; round < 10; ++round) {
            SCOPED_TRACE(round);
            ASSERT_NO_FATAL_FAILURE(run_checks(detector, round, round + 1, loss));
            EXPECT_EQ(flagged_views(detector), corrupted);
        }
    }

    TEST(CameraOutlierGuardTest, CleanCaptureHasNoOutliers) {
        constexpr std::size_t kViews = 162;
        CameraOutlierDetector detector(make_ring(kViews));
        for (int round = 0; round < 12; ++round) {
            SCOPED_TRACE(round);
            // The scene is harder on some sides of the ring than on others.
            ASSERT_NO_FATAL_FAILURE(run_checks(detector, round, round + 1, [](const std::size_t view, const int r) {
                const float angle = kTwoPi * static_cast<float>(view) / static_cast<float>(kViews);
                return 0.05f * (1.0f + 0.35f * std::sin(angle) + 0.15f * std::cos(2.0f * angle)) *
                       std::exp(-0.18f * static_cast<float>(r));
            }));
            EXPECT_TRUE(flagged_views(detector).empty());
        }
    }

    TEST(CameraOutlierGuardTest, OneHighCheckIsNotEnoughAndARecoveredViewLosesItsFlag) {
        constexpr std::size_t kBad = 50;
        CameraOutlierDetector detector(make_ring(162));
        const auto bad_during = [](const int first, const int last) {
            return [=](const std::size_t view, const int round) {
                return view == kBad && round >= first && round < last ? 0.145f : healthy_loss(view, round);
            };
        };

        ASSERT_NO_FATAL_FAILURE(run_checks(detector, 0, 10, bad_during(6, 7)));
        EXPECT_TRUE(flagged_views(detector).empty());

        ASSERT_NO_FATAL_FAILURE(run_checks(detector, 10, 14, bad_during(10, 14)));
        EXPECT_EQ(flagged_views(detector), std::vector{kBad});
        EXPECT_EQ(std::ranges::count(detector.confirmed_outlier_flags(), std::uint8_t{1}), 1);

        ASSERT_NO_FATAL_FAILURE(run_checks(detector, 14, 15, healthy_loss));
        EXPECT_TRUE(flagged_views(detector).empty());
    }

    // The views of one blurred photograph stand at the same place and are equally bad. Compared with each other they
    // would look normal.
    TEST(CameraOutlierGuardTest, ViewsOfOnePhotographAreNotComparedWithEachOther) {
        constexpr std::size_t kPhotographs = 40;
        constexpr std::size_t kViewsPerPhotograph = 5;
        constexpr std::size_t kBad = 10;
        std::vector<CameraPoseMeta> cameras;
        for (const auto& photograph : make_ring(kPhotographs)) {
            const float heading = std::atan2(photograph.forward[2], photograph.forward[0]);
            for (std::size_t v = 0; v < kViewsPerPhotograph; ++v) {
                auto view = photograph;
                view.uid = static_cast<int>(cameras.size());
                const float turned = heading + 0.02f * (static_cast<float>(v) - 2.0f);
                view.forward = {std::cos(turned), 0.0f, std::sin(turned)};
                cameras.push_back(view);
            }
        }
        CameraOutlierDetector detector(cameras);
        // They improve like all others, so only the comparison with the neighbors can find them.
        ASSERT_NO_FATAL_FAILURE(run_checks(detector, 0, 4, [](const std::size_t view, const int round) {
            return healthy_loss(view, round) * (view / kViewsPerPhotograph == kBad ? 2.0f : 1.0f);
        }));
        std::vector<std::size_t> expected(kViewsPerPhotograph);
        std::iota(expected.begin(), expected.end(), kBad * kViewsPerPhotograph);
        EXPECT_EQ(flagged_views(detector), expected);
    }

    // The coarse stage of the automatic schedule trains on smaller photos, whose losses do not compare with the later
    // ones.
    TEST(CameraOutlierGuardTest, ChangeOfResolutionStartsTheComparisonOver) {
        constexpr std::size_t kViews = 162;
        CameraOutlierDetector detector(make_ring(kViews));
        EXPECT_FALSE(detector.check_due(kViews - 1));
        EXPECT_TRUE(detector.check_due(kViews));
        EXPECT_FALSE(CameraOutlierDetector(make_ring(20)).check_due(127));
        EXPECT_TRUE(CameraOutlierDetector(make_ring(20)).check_due(128));

        const auto loss = [](const std::size_t view, const int round) {
            return view == 50 ? 0.145f : healthy_loss(view, round);
        };
        ASSERT_NO_FATAL_FAILURE(run_checks(detector, 0, 4, loss));
        ASSERT_EQ(flagged_views(detector), std::vector<std::size_t>{50});

        constexpr std::size_t kSwitch = 700;
        detector.reset_baseline(kSwitch);
        EXPECT_TRUE(flagged_views(detector).empty());
        EXPECT_FALSE(detector.check_due(kSwitch + kViews - 1));
        EXPECT_TRUE(detector.check_due(kSwitch + kViews));

        std::vector<CameraLossSample> samples(kViews);
        for (std::size_t view = 0; view < kViews; ++view)
            samples[view] = {.ema_fast = loss(view, 4), .ema_slow = loss(view, 2), .visit_count = 6};
        // A copy of the losses that was still under way at the switch does not count.
        detector.evaluate(samples, kSwitch - 1);
        EXPECT_TRUE(detector.check_due(kSwitch + kViews));
        detector.evaluate(samples, kSwitch + kViews);
        EXPECT_TRUE(flagged_views(detector).empty());
        detector.evaluate(samples, kSwitch + 2 * kViews);
        EXPECT_EQ(flagged_views(detector), std::vector<std::size_t>{50});
    }

    TEST(CameraOutlierGuardTest, SummaryNamesTheFlaggedViewsOnce) {
        const auto bad_until = [](const std::size_t bad_views, const int last) {
            return [=](const std::size_t view, const int round) {
                return view < bad_views && round < last ? 0.145f : healthy_loss(view, round);
            };
        };
        SummaryCapture capture;
        {
            auto cameras = make_ring(60);
            cameras[1].image_name.clear();
            CameraOutlierDetector detector(cameras);
            ASSERT_NO_FATAL_FAILURE(run_checks(detector, 0, 5, bad_until(2, 4)));
            EXPECT_TRUE(flagged_views(detector).empty());
            EXPECT_TRUE(capture.lines.empty());
            detector.log_outlier_summary();
            detector.log_outlier_summary();
        }
        // Views that recovered are still named, and the destructor adds no second line.
        ASSERT_EQ(capture.lines.size(), 1u);
        EXPECT_EQ(capture.lines[0], "[CameraOutlier] Summary: 2/60 views flagged [photo_0.jpg, uid 1] "
                                    "in 5 loss checks, 0 flagged at the last one");

        capture.lines.clear();
        {
            CameraOutlierDetector detector(make_ring(60));
            ASSERT_NO_FATAL_FAILURE(run_checks(detector, 0, 3, healthy_loss));
        }
        ASSERT_EQ(capture.lines.size(), 1u) << "a run that ended early has its summary too";
        EXPECT_EQ(capture.lines[0],
                  "[CameraOutlier] Summary: 0/60 views flagged [] in 3 loss checks, 0 flagged at the last one");

        capture.lines.clear();
        {
            CameraOutlierDetector detector(make_ring(400));
            ASSERT_NO_FATAL_FAILURE(run_checks(detector, 0, 6, bad_until(40, 6)));
            EXPECT_EQ(flagged_views(detector).size(), 40u);
            detector.log_outlier_summary();
        }
        ASSERT_EQ(capture.lines.size(), 1u);
        EXPECT_NE(capture.lines[0].find("40/400 views flagged [photo_0.jpg, "), std::string::npos) << capture.lines[0];
        EXPECT_NE(capture.lines[0].find("photo_31.jpg, +8 more]"), std::string::npos) << capture.lines[0];

        capture.lines.clear();
        { CameraOutlierDetector detector(make_ring(60)); }
        EXPECT_TRUE(capture.lines.empty()) << "nothing was checked";
    }

    TEST(CameraOutlierGuardTest, OneBadPhotoDoesNotSqueezeTheColorsOfTheOthers) {
        std::vector<float> losses;
        for (int i = 0; i < 39; ++i)
            losses.push_back(0.020f + 0.001f * static_cast<float>(i));
        losses.push_back(5.0f);  // damaged photo
        losses.push_back(-1.0f); // never visited

        std::vector<std::array<float, 3>> colors;
        std::vector<std::uint8_t> valid;
        compute_robust_camera_loss_colors(losses, colors, valid);
        ASSERT_EQ(colors.size(), losses.size());
        ASSERT_EQ(valid.size(), losses.size());
        EXPECT_EQ(std::ranges::count(valid, std::uint8_t{1}), 40);
        EXPECT_EQ(valid.back(), 0u);

        const auto is_green = [](const std::array<float, 3>& c) { return c[1] > 0.8f && c[0] < 0.2f; };
        const auto is_red = [](const std::array<float, 3>& c) { return c[0] > 0.8f && c[1] < 0.2f && c[2] < 0.2f; };
        EXPECT_TRUE(is_green(colors[0]));
        EXPECT_TRUE(is_red(colors[38]));
        EXPECT_TRUE(is_red(colors[39])) << "bad, but not confirmed yet";
        for (std::size_t i = 1; i < 40; ++i) {
            EXPECT_GE(colors[i][0], colors[i - 1][0]) << i;
            EXPECT_LE(colors[i][1], colors[i - 1][1]) << i;
        }
        EXPECT_GT(colors[19][0], 0.4f);
        EXPECT_LT(colors[19][0], 0.6f);

        std::vector<std::uint8_t> outliers(losses.size(), 0u);
        outliers[39] = 1u;
        outliers[40] = 1u;
        const auto without_flag = colors;
        compute_robust_camera_loss_colors(losses, colors, valid, outliers);
        EXPECT_GT(colors[39][0], 0.8f);
        EXPECT_LT(colors[39][1], 0.3f);
        EXPECT_GT(colors[39][2], 0.8f);
        EXPECT_TRUE(is_green(colors[0]) && is_red(colors[38]));
        EXPECT_GE(colors[19][0], without_flag[19][0]) << "a flagged view leaves the range";
        EXPECT_EQ(valid[40], 0u) << "a view without a loss has no color, flagged or not";
    }

    TEST(CameraOutlierGuardTest, LossKernelTracksTheHeatmapAndTwoTrendsPerView) {
        LFS_CUDA_CASE_OR_SKIP();
        using lfs::core::Device;
        using lfs::core::Tensor;
        using namespace lfs::training::kernels;
        using lfs::training::kernels::CameraLossRecord; // the GPU record, not the detector's

        constexpr std::size_t kSlots = 8;
        constexpr std::size_t kSlot = 3;
        std::vector<CameraLossRecord> host(kSlots);
        Tensor storage = Tensor::empty({kSlots * sizeof(CameraLossRecord)}, Device::CUDA, lfs::core::DataType::UInt8);
        auto* const records = reinterpret_cast<CameraLossRecord*>(storage.data_ptr());
        ASSERT_EQ(cudaMemcpy(records, host.data(), storage.bytes(), cudaMemcpyHostToDevice), cudaSuccess);
        const auto read = [&] {
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(host.data(), records, storage.bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
        };
        const auto update = [&](const float total, const std::optional<float> image, const float mask_penalty) {
            const auto scalar = [](const float loss) { return Tensor::full({1}, loss, Device::CUDA); };
            const Tensor total_loss = scalar(total);
            const Tensor image_loss = scalar(image.value_or(0.0f));
            const Tensor penalty = scalar(mask_penalty);
            launch_update_camera_loss(total_loss.ptr<float>(), image ? image_loss.ptr<float>() : nullptr,
                                      mask_penalty > 0.0f ? penalty.ptr<float>() : nullptr, records + kSlot, nullptr);
            ASSERT_NO_FATAL_FAILURE(read());
        };

        ASSERT_NO_FATAL_FAILURE(update(1.0f, 0.40f, 0.0f));
        ASSERT_NO_FATAL_FAILURE(update(0.5f, 0.45f, 0.25f)); // 0.20 without the mask penalty
        constexpr CameraLossAlphas alphas;
        const float ema = 1.0f - 0.5f * alphas.ema;
        const auto expect_trends = [&] {
            EXPECT_EQ(host[kSlot].photometric.visit_count, 2u);
            EXPECT_NEAR(host[kSlot].photometric.ema_fast, 0.40f - 0.20f * alphas.fast, 1e-6f);
            EXPECT_NEAR(host[kSlot].photometric.ema_slow, 0.40f - 0.20f * alphas.slow, 1e-6f);
        };
        expect_trends();
        EXPECT_EQ(host[kSlot].latest_loss, 0.5f);
        EXPECT_NEAR(host[kSlot].ema_loss, ema, 1e-6f);

        // Without a usable image loss only the heatmap moves.
        ASSERT_NO_FATAL_FAILURE(update(ema, std::nullopt, 0.0f));
        ASSERT_NO_FATAL_FAILURE(update(ema, std::numeric_limits<float>::quiet_NaN(), 0.0f));
        ASSERT_NO_FATAL_FAILURE(update(ema, 0.1f, 0.2f));
        expect_trends();
        EXPECT_NEAR(host[kSlot].latest_loss, ema, 1e-6f);

        reset_camera_loss_trends(records, kSlots, nullptr);
        ASSERT_NO_FATAL_FAILURE(read());
        for (std::size_t slot = 0; slot < kSlots; ++slot) {
            EXPECT_EQ(host[slot].photometric.visit_count, 0u);
            EXPECT_NEAR(host[slot].latest_loss, slot == kSlot ? ema : -1.0f, 1e-6f);
            EXPECT_NEAR(host[slot].ema_loss, slot == kSlot ? ema : -1.0f, 1e-6f);
        }
        ASSERT_NO_FATAL_FAILURE(update(0.5f, 0.3f, 0.0f));
        EXPECT_EQ(host[kSlot].photometric.visit_count, 1u);
        EXPECT_EQ(host[kSlot].photometric.ema_fast, 0.3f);
        EXPECT_EQ(host[kSlot].photometric.ema_slow, 0.3f);
    }

    // A photograph split into several views is trained as often as a plain one, also when some of its views are not
    // drawn.
    TEST(CameraOutlierGuardTest, SplitPhotographsAreDrawnAsOftenAsPlainOnes) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        const auto photograph = [](const CameraModelType model, const int uid) {
            const bool plain = model == CameraModelType::PINHOLE;
            const auto name = std::format("photo{}.png", uid);
            return std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                                            plain ? 200.f : 0.f, plain ? 200.f : 0.f, plain ? 128.f : 0.f,
                                            plain ? 64.f : 0.f, Tensor{}, Tensor{}, model, name, name,
                                            std::filesystem::path{}, 256, 128, uid);
        };

        std::vector<std::shared_ptr<Camera>> cameras;
        for (int uid = 0; uid < 2; ++uid) {
            const auto panorama = photograph(CameraModelType::EQUIRECTANGULAR, uid);
            const auto views = lfs::core::make_camera_views(*panorama, lfs::core::plan_camera_views_default(*panorama),
                                                            100 * (uid + 1));
            ASSERT_EQ(views.size(), 6u);
            cameras.insert(cameras.end(), views.begin(), views.end());
        }
        for (int uid = 2; uid < 5; ++uid)
            cameras.push_back(photograph(CameraModelType::PINHOLE, uid));
        const CameraDataset dataset(cameras, DatasetConfig{}, CameraDataset::Split::ALL);
        ASSERT_EQ(dataset.size(), 15u);

        std::vector<std::size_t> expected_counts(12, 6u);
        expected_counts.insert(expected_counts.end(), 3, 1u);
        EXPECT_EQ(photograph_view_counts(dataset), expected_counts);

        // All views, then only two of the six views of the second panorama and two of the three plain photos.
        const std::vector<std::size_t> some = {0, 1, 2, 3, 4, 5, 7, 10, 12, 14};
        EXPECT_EQ(photograph_view_counts(dataset, some), (std::vector<std::size_t>{6, 6, 6, 6, 6, 6, 2, 2, 1, 1}));
        for (const auto& drawn : {std::vector<std::size_t>{}, some}) {
            SCOPED_TRACE(drawn.size());
            const std::size_t photographs = drawn.empty() ? 5 : 4;
            constexpr std::size_t kDrawsPerPhotograph = 60;
            auto sampler = photograph_sampler(dataset, 2026, 0, drawn);
            std::vector<std::size_t> photo_draws(5, 0u);
            std::vector<std::size_t> view_draws(dataset.size(), 0u);
            for (std::size_t i = 0; i < photographs * kDrawsPerPhotograph; ++i) {
                const auto next = sampler.next(1);
                ASSERT_TRUE(next && next->size() == 1u);
                ++view_draws.at(next->front());
                ++photo_draws.at(static_cast<std::size_t>(cameras.at(next->front())->photograph_uid()));
            }
            for (std::size_t p = 0; p < photo_draws.size(); ++p)
                EXPECT_EQ(photo_draws[p], !drawn.empty() && p == 3 ? 0u : kDrawsPerPhotograph) << "photograph " << p;
            for (std::size_t view = 0; view < 6; ++view)
                EXPECT_EQ(view_draws[view], kDrawsPerPhotograph / 6) << "view " << view;
        }
    }

} // namespace
