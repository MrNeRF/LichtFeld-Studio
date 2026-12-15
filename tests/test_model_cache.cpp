/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/native_fs.hpp"
#include "core/nn/models/anycalib_default.hpp"
#include "core/nn/models/da3_default.hpp"
#include "core/nn/weight_file.hpp"
#include "core/path_utils.hpp"
#include "licht_test_support.hpp"
#include "preprocessing/preprocess.hpp"

#include <chrono>
#include <future>
#include <gtest/gtest.h>
#include <optional>
#include <vector>

namespace {
    using namespace lfs::preprocessing;
    namespace fs = lfs::core::native_fs;

    class ModelCacheTest : public ::testing::Test {
    protected:
        lfs::test::licht::TemporaryDirectory home{"lfs-model-cache"};
        lfs::test::licht::ScopedEnvironmentVariable clear_lfs_home{"LFS_HOME", std::nullopt};
        lfs::test::licht::ScopedEnvironmentVariable environment{
#ifdef _WIN32
            "USERPROFILE",
#else
            "HOME",
#endif
            lfs::core::path_to_utf8(home.path)};
        fs::path path;

        void SetUp() override {
            const auto state = inspect_cached_model(CachedModel::Sam2);
            ASSERT_TRUE(state);
            path = state->path;
            // Verify isolation before any write or removal can touch the cache.
            ASSERT_EQ(path.parent_path(), home.path / ".lichtfeld" / "onnx");
            ASSERT_TRUE(fs::create_directories(path.parent_path()));
            std::ofstream output;
            ASSERT_TRUE(lfs::core::open_file_for_write(path, std::ios::binary, output));
            output << "unverified weights";
            ASSERT_TRUE(output.good());
        }
    };

    TEST_F(ModelCacheTest, PresenceDoesNotImplyIntegrityAndVerificationKeepsTheFile) {
        const auto state = inspect_cached_model(CachedModel::Sam2);
        ASSERT_TRUE(state);
        EXPECT_TRUE(state->present);
        EXPECT_GT(state->bytes, 0);
        std::vector<std::pair<std::uintmax_t, std::uintmax_t>> progress;
        const auto verified = prepare_cached_model(CachedModel::Sam2, false, {}, [&](ModelPreparationPhase phase, auto done, auto total) {
            if (phase == ModelPreparationPhase::Verifying)
                progress.emplace_back(done, total);
        });
        EXPECT_FALSE(verified);
        ASSERT_GE(progress.size(), 2u);
        EXPECT_EQ(progress.front().first, 0u);
        EXPECT_EQ(progress.back().first, state->bytes);
        EXPECT_EQ(progress.back().second, state->bytes);
        EXPECT_EQ(fs::file_size(path), state->bytes);
    }

    TEST_F(ModelCacheTest, RemovalOnlyDeletesTheManagedArchive) {
        const auto neighbor = path.parent_path() / "custom.lfw";
        std::ofstream output;
        ASSERT_TRUE(lfs::core::open_file_for_write(neighbor, std::ios::binary, output));
        output << "custom weights";
        output.close();
        const auto removed = remove_cached_model(CachedModel::Sam2);
        ASSERT_TRUE(removed);
        EXPECT_TRUE(*removed);
        EXPECT_FALSE(fs::exists(path));
        EXPECT_TRUE(fs::exists(neighbor));
    }

    TEST_F(ModelCacheTest, Da3AndAnyCalibUseUnifiedUserPathsAndHonorLfsHome) {
        const auto da3_state = inspect_cached_model(CachedModel::Da3Metric);
        ASSERT_TRUE(da3_state);
        EXPECT_FALSE(da3_state->present);
        EXPECT_EQ(da3_state->path, lfs::core::nn::models::defaultDa3WeightsPath());
        EXPECT_EQ(da3_state->path, home.path / ".lichtfeld" / "onnx" /
                                       std::string(lfs::core::nn::models::kDa3MetricArchive));

        const auto ac_state = inspect_cached_model(CachedModel::AnyCalib);
        ASSERT_TRUE(ac_state);
        EXPECT_FALSE(ac_state->present);
        EXPECT_EQ(ac_state->path, lfs::core::nn::models::defaultAnyCalibWeightsPath());
        EXPECT_EQ(ac_state->path, home.path / ".lichtfeld" / "onnx" /
                                      std::string(lfs::core::nn::models::kAnyCalibGenArchive));
        bool found_da3_desc = false;
        bool found_ac_desc = false;
        for (const auto& desc : model_catalog()) {
            if (desc.id == CachedModel::Da3Metric) {
                found_da3_desc = true;
                EXPECT_EQ(desc.category_key, "preferences.models.depth");
            } else if (desc.id == CachedModel::AnyCalib) {
                found_ac_desc = true;
                EXPECT_EQ(desc.category_key, "preferences.models.calibration");
            }
        }
        EXPECT_TRUE(found_da3_desc);
        EXPECT_TRUE(found_ac_desc);

        // Offline acquisition fails cleanly without creating or leaving a file.
        const auto offline_da3 = ensure_da3_weights(false);
        EXPECT_FALSE(offline_da3);
        EXPECT_FALSE(fs::exists(da3_state->path));
        const auto offline_ac = ensure_anycalib_weights(false);
        EXPECT_FALSE(offline_ac);
        EXPECT_FALSE(fs::exists(ac_state->path));

        // Portable/custom LFS_HOME roots resolve identically between model cache and SLAM defaults.
        const auto portable_root = home.path / "portable_root";
        const lfs::test::licht::ScopedEnvironmentVariable lfs_home{
            "LFS_HOME", lfs::core::path_to_utf8(portable_root)};
        const auto portable_da3 = inspect_cached_model(CachedModel::Da3Metric);
        ASSERT_TRUE(portable_da3);
        EXPECT_EQ(portable_da3->path, lfs::core::nn::models::defaultDa3WeightsPath());
        EXPECT_EQ(portable_da3->path,
                  portable_root / "onnx" /
                      std::string(lfs::core::nn::models::kDa3MetricArchive));
        const auto portable_ac = inspect_cached_model(CachedModel::AnyCalib);
        ASSERT_TRUE(portable_ac);
        EXPECT_EQ(portable_ac->path, lfs::core::nn::models::defaultAnyCalibWeightsPath());
        EXPECT_EQ(portable_ac->path,
                  portable_root / "onnx" /
                      std::string(lfs::core::nn::models::kAnyCalibGenArchive));
    }

    TEST_F(ModelCacheTest, DirectoryAtTheWeightPathIsReportedAndPreserved) {
        ASSERT_TRUE(fs::remove(path));
        ASSERT_TRUE(fs::create_directory(path));
        const auto state = inspect_cached_model(CachedModel::Sam2);
        ASSERT_FALSE(state);
        EXPECT_EQ(state.error().code(), lfs::ErrorCode::Unsupported);
        const auto prepared = prepare_cached_model(CachedModel::Sam2, false);
        ASSERT_FALSE(prepared);
        EXPECT_EQ(prepared.error().code(), lfs::ErrorCode::Unsupported);
        const auto removed = remove_cached_model(CachedModel::Sam2);
        ASSERT_FALSE(removed);
        EXPECT_EQ(removed.error().code(), lfs::ErrorCode::Unsupported);
        EXPECT_TRUE(fs::is_directory(path));
    }

    TEST_F(ModelCacheTest, WaitingCallerCanCancelWithoutReleasingAnotherOperation) {
        const auto operation = lfs::core::nn::WeightFile::source_operation(path);
        std::unique_lock lock(*operation);
        auto waiting = std::async(std::launch::async, [] {
            int checks = 0;
            return prepare_cached_model(CachedModel::Sam2, false, [&] { return ++checks > 2; });
        });
        if (waiting.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            lock.unlock();
            FAIL() << "Waiting model preparation did not honor cancellation";
        }
        const auto canceled = waiting.get();
        ASSERT_FALSE(canceled);
        EXPECT_EQ(canceled.error().code(), lfs::ErrorCode::Cancelled);
        // Observe from another thread, just as UI inspection observes a worker's gate.
        const auto blocked = std::async(std::launch::async, [] {
                                 return std::pair{inspect_cached_model(CachedModel::Sam2), remove_cached_model(CachedModel::Sam2)};
                             }).get();
        const auto& state = blocked.first;
        const auto& removed = blocked.second;
        ASSERT_TRUE(state);
        EXPECT_TRUE(state->busy);
        ASSERT_FALSE(removed);
        EXPECT_EQ(removed.error().code(), lfs::ErrorCode::FailedPrecondition);
        EXPECT_TRUE(fs::exists(path));
    }

    TEST_F(ModelCacheTest, CancellationBeforePreparationDoesNotReadOrDownloadAnyModel) {
        for (const auto& model : model_catalog()) {
            const auto result = prepare_cached_model(model.id, true, [] { return true; });
            ASSERT_FALSE(result);
            EXPECT_EQ(result.error().code(), lfs::ErrorCode::Cancelled);
        }
        EXPECT_TRUE(fs::exists(path));
    }
} // namespace
