/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/parameters.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/temporal_playback.hpp"
#include "cuda_backend_test.hpp"
#include "gui/utils/splat_transfer.hpp"
#include "io/exporter.hpp"
#include "io/formats/ply.hpp"
#include "io/formats/spz.hpp"
#include "io/loader.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "training/training_setup.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <sstream>
#include <vector>

using namespace lfs::core;
using namespace lfs::training;

namespace {

    constexpr size_t kN = 600; // ≥ 2 q16 blocks
    constexpr int kShDegree = 3;

    [[nodiscard]] size_t rest_coeffs_for_degree(const int sh_degree) {
        if (sh_degree <= 0)
            return 0;
        if (sh_degree == 1)
            return 3;
        if (sh_degree == 2)
            return 8;
        return 15;
    }

    SplatData make_random_model(const size_t n, const int sh_degree, const uint32_t seed = 42) {
        const size_t rest = rest_coeffs_for_degree(sh_degree);
        auto means = Tensor::zeros({n, size_t{3}}, Device::GPU, DataType::Float32);
        auto sh0 = Tensor::zeros({n, size_t{1}, size_t{3}}, Device::GPU, DataType::Float32);
        auto shN_can = Tensor::zeros({n, rest, size_t{3}}, Device::GPU, DataType::Float32);
        auto scaling = Tensor::zeros({n, size_t{3}}, Device::GPU, DataType::Float32);
        auto rotation = Tensor::zeros({n, size_t{4}}, Device::GPU, DataType::Float32);
        auto opacity = Tensor::zeros({n, size_t{1}}, Device::GPU, DataType::Float32);

        {
            std::mt19937 rng(seed);
            std::normal_distribution<float> nd(0.0f, 0.15f);
            if (rest > 0) {
                auto cpu = shN_can.cpu();
                auto* p = cpu.ptr<float>();
                for (size_t i = 0; i < n * rest * 3; ++i)
                    p[i] = nd(rng);
                shN_can = cpu.to(Device::GPU);
            }

            auto rcpu = rotation.cpu();
            auto* r = rcpu.ptr<float>();
            for (size_t i = 0; i < n; ++i)
                r[i * 4] = 1.0f;
            rotation = rcpu.to(Device::GPU);
        }

        return SplatData(sh_degree, means, sh0, shN_can, scaling, rotation, opacity, 1.0f);
    }

    SplatData make_random_sh3(const size_t n, const uint32_t seed = 42) {
        return make_random_model(n, kShDegree, seed);
    }

    [[nodiscard]] bool tensors_equal(const Tensor& a, const Tensor& b) {
        if (!a.is_valid() || !b.is_valid()) {
            return a.is_valid() == b.is_valid();
        }
        if (a.dtype() != b.dtype() || a.shape() != b.shape()) {
            return false;
        }
        auto ac = a.cpu().contiguous();
        auto bc = b.cpu().contiguous();
        return std::memcmp(ac.data_ptr(), bc.data_ptr(), ac.bytes()) == 0;
    }

    struct ShValueQuantGuard {
        explicit ShValueQuantGuard(const bool enabled) {
            sh_value::set_sh_value_quant_enabled_for_testing(enabled);
        }
        ~ShValueQuantGuard() {
            sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt);
        }
    };
} // namespace

class SplatDataCloneTest : public lfs::test::CudaBackendTest {};

TEST_F(SplatDataCloneTest, Q16CloneCarriesBounds) {
    const ShValueQuantGuard quant_guard{true};
    auto model = make_random_sh3(kN);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    ASSERT_TRUE(model.shN_value_quantized());

    const auto canonical_before = model.shN_canonical();
    const void* const src_means_ptr = model.means_raw().data_ptr();
    const float src_mean0 = model.means_raw().cpu().ptr<float>()[0];

    auto copy = model.clone();

    EXPECT_TRUE(copy.shN_value_quantized());
    ASSERT_TRUE(copy.shN_value_bounds().is_valid());
    EXPECT_EQ(copy.shN_value_bounds().numel(), model.shN_value_bounds().numel());

    EXPECT_NO_THROW(copy.set_active_sh_degree(1));
    EXPECT_NO_THROW(copy.set_active_sh_degree(3));
    EXPECT_NO_THROW(copy.set_max_sh_degree(3));

    EXPECT_TRUE(tensors_equal(copy.shN_canonical(), canonical_before));

    EXPECT_NE(copy.means_raw().data_ptr(), src_means_ptr);
    copy.means_raw().fill_(123.0f);
    EXPECT_FLOAT_EQ(model.means_raw().cpu().ptr<float>()[0], src_mean0);
}

TEST(SplatDataMoveAssignmentTest, RebindsTensorMembersThatAreViews) {
    auto make_model = [](Tensor means) {
        return SplatData(0,
                         std::move(means),
                         Tensor::zeros({1, 1, 3}, Device::CPU),
                         Tensor::empty({0}, Device::CPU),
                         Tensor::zeros({1, 3}, Device::CPU),
                         Tensor::zeros({1, 4}, Device::CPU),
                         Tensor::zeros({1, 1}, Device::CPU),
                         1.0f);
    };

    auto target_storage = Tensor::zeros({1, 3}, Device::CPU);
    auto target = make_model(target_storage.slice(0, 0, 1));
    auto source = make_model(Tensor::full({1, 3}, 17.0f, Device::CPU));

    target = std::move(source);

    EXPECT_EQ(target_storage.to_vector(), (std::vector<float>{0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(target.means().to_vector(), (std::vector<float>{17.0f, 17.0f, 17.0f}));
}

TEST_F(SplatDataCloneTest, Fp32CloneUnchangedBehavior) {
    const ShValueQuantGuard quant_guard{false};
    auto model = make_random_sh3(kN);
    ASSERT_FALSE(model.shN_value_quantized());

    const auto canonical_before = model.shN_canonical();
    auto copy = model.clone();

    EXPECT_FALSE(model.shN_value_quantized());
    EXPECT_FALSE(copy.shN_value_quantized());
    EXPECT_NO_THROW(copy.set_active_sh_degree(1));
    EXPECT_NO_THROW(copy.set_active_sh_degree(3));
    EXPECT_TRUE(tensors_equal(copy.shN_canonical(), canonical_before));
}

TEST_F(SplatDataCloneTest, CloneCarriesDeletedMask) {
    auto model = make_random_sh3(64);
    std::vector<bool> deleted(64, false);
    deleted[1] = true;
    deleted[17] = true;
    deleted[63] = true;
    model.deleted() = Tensor::from_vector(deleted, {deleted.size()}, Device::CPU).to(Device::GPU);
    model.refresh_deleted_count();
    ASSERT_TRUE(model.has_deleted_mask());
    ASSERT_EQ(model.deleted_count(), 3u);

    auto copy = model.clone();

    ASSERT_TRUE(copy.has_deleted_mask());
    EXPECT_EQ(copy.deleted_count(), model.deleted_count());
    EXPECT_EQ(copy.deleted().cpu().to_vector_bool(), model.deleted().cpu().to_vector_bool());
}

TEST_F(SplatDataCloneTest, SnapshotMigrationPreservesTemporalPlayback) {
    auto model = make_random_sh3(kN);
    model.temporal_rows = std::make_shared<std::vector<TemporalSplatRow>>(kN);
    model.temporal_time_range = TemporalSplatTimeRange{0.0, 1.0};
    auto timeline = std::make_shared<TemporalPlaybackTimeline>();
    timeline->fps = 24.0;
    timeline->frames = 25;
    model.playback_timeline = timeline;
    auto restored = model.clone();

    int allocations = 0;
    const SplatTensorAllocator allocator = [&](TensorShape shape, size_t capacity, DataType dtype, std::string_view) {
        ++allocations;
        return Tensor::zeros_direct(std::move(shape), capacity, Device::GPU, dtype);
    };
    param::TrainingParameters params;
    params.optimization.max_cap = 0;
    const auto migrated = migrateTrainingModelToAllocator(params, restored, allocator);
    ASSERT_TRUE(migrated.has_value()) << migrated.error();
    EXPECT_GT(allocations, 0);
    EXPECT_TRUE(restored.has_temporal_motion());
    EXPECT_EQ(restored.temporal_rows, model.temporal_rows);
    ASSERT_TRUE(restored.temporal_time_range);
    EXPECT_DOUBLE_EQ(restored.temporal_time_range->first_seconds, 0.0);
    EXPECT_DOUBLE_EQ(restored.temporal_time_range->last_seconds, 1.0);
    EXPECT_EQ(restored.playback_timeline, model.playback_timeline);
}

TEST_F(SplatDataCloneTest, Q16CloneMigratesToExportableAllocator) {
    const ShValueQuantGuard quant_guard{true};
    auto model = make_random_sh3(kN);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    ASSERT_TRUE(model.shN_value_quantized());

    auto copy = model.clone();
    ASSERT_TRUE(copy.shN_value_quantized());
    const auto canonical_before = copy.shN_canonical();

    constexpr size_t kCap = 1024;
    auto storage_result = SplatExportableStorage::create(kCap, kShDegree, /*device=*/0, kCap * 4);
    if (!storage_result) {
        GTEST_SKIP() << "exportable create failed: " << storage_result.error();
    }
    auto storage = std::make_shared<SplatExportableStorage>(std::move(*storage_result));

    param::TrainingParameters params;
    params.optimization.max_cap = static_cast<int>(kCap);
    const auto result = migrateTrainingModelToAllocator(params, copy, storage->make_allocator());
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_TRUE(copy.shN_value_quantized());
    EXPECT_TRUE(tensors_equal(copy.shN_canonical(), canonical_before));
}

TEST_F(SplatDataCloneTest, WritebackClearsQ16Pair) {
    const ShValueQuantGuard quant_guard{true};

    // Degree 2: q16 cell count equals ieee-f16 swizzle count. Degree 3 does not.
    for (const int sh_degree : {2, 3}) {
        auto model = make_random_model(kN, sh_degree);
        ASSERT_TRUE(sh_value::apply_shN_value_quant(model)) << "degree=" << sh_degree;
        ASSERT_TRUE(model.shN_value_quantized()) << "degree=" << sh_degree;

        const auto captured = model.shN_canonical();
        const size_t cap = model.means().is_valid()
                               ? std::max(model.means().capacity(), static_cast<size_t>(model.size()))
                               : static_cast<size_t>(model.size());
        model.shN_set_from_canonical(captured, cap);

        EXPECT_FALSE(model.shN_value_quantized()) << "degree=" << sh_degree;
        EXPECT_TRUE(!model.shN_value_bounds().is_valid() ||
                    model.shN_value_bounds().numel() == 0)
            << "degree=" << sh_degree;
        ASSERT_TRUE(model.shN().is_valid()) << "degree=" << sh_degree;
        EXPECT_EQ(model.shN().dtype(), DataType::Float32) << "degree=" << sh_degree;
        EXPECT_TRUE(tensors_equal(model.shN_canonical(), captured)) << "degree=" << sh_degree;
    }
}

TEST_F(SplatDataCloneTest, ReserveCapacityRebuildsCudaDirect) {
    const size_t n = 64;
    auto means = Tensor::zeros_direct({n, size_t{3}}, n, Device::GPU, DataType::Float32);
    auto sh0 = Tensor::zeros_direct({n, size_t{1}, size_t{3}}, n, Device::GPU, DataType::Float32);
    auto shN_can = Tensor::zeros_direct({n, size_t{15}, size_t{3}}, n, Device::GPU, DataType::Float32);
    auto scaling = Tensor::zeros_direct({n, size_t{3}}, n, Device::GPU, DataType::Float32);
    auto rotation = Tensor::zeros_direct({n, size_t{4}}, n, Device::GPU, DataType::Float32);
    auto opacity = Tensor::zeros_direct({n, size_t{1}}, n, Device::GPU, DataType::Float32);
    means.fill_(1.25f);
    shN_can.fill_(0.05f);

    auto model = SplatData(kShDegree, std::move(means), std::move(sh0), std::move(shN_can),
                           std::move(scaling), std::move(rotation), std::move(opacity), 1.0f);
    ASSERT_EQ(model.means().external_storage_kind(), "cuda.direct");
    ASSERT_EQ(model.shN().external_storage_kind(), "cuda.direct");

    const auto means_before = model.means().clone();
    const auto shN_before = model.shN_canonical();
    const size_t old_means_cap = model.means().capacity();
    const size_t old_shN_cap = model.shN().capacity();
    const size_t new_cap = old_means_cap + 256;
    model.reserve_capacity(new_cap);

    EXPECT_GE(model.means().capacity(), new_cap);
    EXPECT_GT(model.shN().capacity(), old_shN_cap);
    EXPECT_EQ(model.means().external_storage_kind(), "cuda.direct");
    EXPECT_TRUE(tensors_equal(model.means(), means_before));
    EXPECT_TRUE(tensors_equal(model.shN_canonical(), shN_before));
}

TEST_F(SplatDataCloneTest, ReserveCapacitySkipsRendererStorage) {
    const ShValueQuantGuard quant_guard{true};
    auto model = make_random_sh3(kN);
    ASSERT_TRUE(sh_value::apply_shN_value_quant(model));
    ASSERT_TRUE(model.shN_value_quantized());

    constexpr size_t kCap = 1024;
    auto storage_result = SplatExportableStorage::create(kCap, kShDegree, /*device=*/0, kCap * 4);
    if (!storage_result) {
        GTEST_SKIP() << "exportable create failed: " << storage_result.error();
    }
    auto storage = std::make_shared<SplatExportableStorage>(std::move(*storage_result));

    param::TrainingParameters params;
    params.optimization.max_cap = static_cast<int>(kCap);
    const auto result = migrateTrainingModelToAllocator(params, model, storage->make_allocator());
    ASSERT_TRUE(result.has_value()) << result.error();

    const auto means_kind = model.means().external_storage_kind();
    const auto shN_kind = model.shN_raw().external_storage_kind();
    ASSERT_TRUE(means_kind == "splat.exportable" || means_kind == "vulkan_external_buffer")
        << "means kind=" << means_kind;
    ASSERT_TRUE(shN_kind == "splat.exportable" || shN_kind == "vulkan_external_buffer")
        << "shN kind=" << shN_kind;

    const void* const means_ptr = model.means().data_ptr();
    const void* const shN_ptr = model.shN_raw().data_ptr();
    const size_t means_cap = model.means().capacity();
    const size_t shN_cap = model.shN_raw().capacity();
    const auto means_before = model.means().clone();
    const auto shN_before = model.shN_canonical();

    const size_t new_cap = std::max(means_cap, shN_cap) + 256;
    model.reserve_capacity(new_cap);

    EXPECT_EQ(model.means().data_ptr(), means_ptr);
    EXPECT_EQ(model.shN_raw().data_ptr(), shN_ptr);
    EXPECT_EQ(model.means().capacity(), means_cap);
    EXPECT_EQ(model.shN_raw().capacity(), shN_cap);
    EXPECT_EQ(model.means().external_storage_kind(), means_kind);
    EXPECT_EQ(model.shN_raw().external_storage_kind(), shN_kind);
    EXPECT_TRUE(model.shN_value_quantized());
    EXPECT_TRUE(tensors_equal(model.means(), means_before));
    EXPECT_TRUE(tensors_equal(model.shN_canonical(), shN_before));
}

TEST_F(SplatDataCloneTest, AntialiasedMetadataPreservedAcrossInitCopyExtractAndSceneMerge) {
    // 1. init_model_from_pointcloud tracks optimization.mip_filter.
    PointCloud pcd(
        Tensor::from_vector(std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {4, 3}, Device::CUDA),
        Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}, {4, 3}, Device::CUDA));
    Tensor center = Tensor::zeros({3}, Device::CUDA);
    param::TrainingParameters params;
    params.optimization.sh_degree = 0;
    params.optimization.mip_filter = true;
    auto mip_init = init_model_from_pointcloud(params, center, pcd);
    ASSERT_TRUE(mip_init.has_value()) << mip_init.error();
    EXPECT_TRUE(mip_init->is_antialiased());

    params.optimization.mip_filter = false;
    auto def_init = init_model_from_pointcloud(params, center, pcd);
    ASSERT_TRUE(def_init.has_value()) << def_init.error();
    EXPECT_FALSE(def_init->is_antialiased());

    // 2. clone, to, clone_async, render_pose, render_with_deleted_mask, extract_by_mask, and move preserve antialiased.
    EXPECT_TRUE(mip_init->clone().is_antialiased());
    EXPECT_TRUE(mip_init->to(Device::CPU).is_antialiased());
    EXPECT_TRUE(mip_init->clone_async(nullptr).is_antialiased());
    EXPECT_TRUE(mip_init->render_pose(mip_init->means_raw(), mip_init->rotation_raw(), mip_init->opacity_raw()).is_antialiased());
    EXPECT_TRUE(mip_init->render_with_deleted_mask(Tensor::zeros_bool({4}, Device::CUDA), 1).is_antialiased());
    EXPECT_TRUE(extract_by_mask(*mip_init, Tensor::ones_bool({4}, Device::CUDA)).is_antialiased());

    SplatData moved = std::move(*mip_init);
    EXPECT_TRUE(moved.is_antialiased());
    EXPECT_FALSE(mip_init->is_antialiased());

    // 3. Scene::mergeSplatsWithTransforms preserves antialiased for single/all-mip and clears for mixed scenes.
    auto merged_single = Scene::mergeSplatsWithTransforms({{&moved, glm::mat4(1.0f)}});
    ASSERT_NE(merged_single, nullptr);
    EXPECT_TRUE(merged_single->is_antialiased());

    auto merged_borrow = Scene::mergeSplatsWithTransforms(
        {{&moved, glm::mat4(1.0f)}}, Scene::MergeStorageMode::BorrowSingleIdentity);
    ASSERT_NE(merged_borrow, nullptr);
    EXPECT_TRUE(merged_borrow->is_antialiased());

    auto moved2 = moved.clone();
    auto merged_both_mip = Scene::mergeSplatsWithTransforms(
        {{&moved, glm::mat4(1.0f)}, {&moved2, glm::mat4(1.0f)}});
    ASSERT_NE(merged_both_mip, nullptr);
    EXPECT_TRUE(merged_both_mip->is_antialiased());

    auto merged_mixed = Scene::mergeSplatsWithTransforms(
        {{&moved, glm::mat4(1.0f)}, {&(*def_init), glm::mat4(1.0f)}});
    ASSERT_NE(merged_mixed, nullptr);
    EXPECT_FALSE(merged_mixed->is_antialiased());

    // 4. Scene consolidation preserves per-node antialiased state upon extraction.
    Scene scene;
    const NodeId n_mip = scene.addSplat("mip_node", std::make_unique<SplatData>(moved.clone()));
    const NodeId n_def = scene.addSplat("def_node", std::make_unique<SplatData>(def_init->clone()));
    const Uuid u_mip = scene.getNodeById(n_mip)->uuid;
    const Uuid u_def = scene.getNodeById(n_def)->uuid;
    ASSERT_NE(scene.getCombinedModel(), nullptr);
    ASSERT_EQ(scene.consolidateNodeModels(), 2u);
    auto ext_mip = scene.extractConsolidatedNodeModel(u_mip);
    auto ext_def = scene.extractConsolidatedNodeModel(u_def);
    ASSERT_NE(ext_mip, nullptr);
    ASSERT_NE(ext_def, nullptr);
    EXPECT_TRUE(ext_mip->is_antialiased());
    EXPECT_FALSE(ext_def->is_antialiased());
}

TEST_F(SplatDataCloneTest, AntialiasedPreservedAcrossRendererMigrationStorageRebindCompactionSnapshotsAndDrag) {
    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "lfs_antialiased_pipeline_regressions";
    std::error_code ec;
    fs::remove_all(temp_dir, ec);
    fs::create_directories(temp_dir, ec);
    struct DirCleanup {
        fs::path path;
        ~DirCleanup() {
            std::error_code cleanup_ec;
            fs::remove_all(path, cleanup_ec);
        }
    } cleanup{temp_dir};

    // 1. Storage rebind and training allocator migration preserve antialiased.
    auto model = make_random_model(64, 1, 77);
    model.set_antialiased(true);
    {
        auto storage_result = SplatExportableStorage::create(128, 1, /*device=*/0, 512);
        if (storage_result) {
            auto storage = std::make_shared<SplatExportableStorage>(std::move(*storage_result));
            const auto alloc = storage->make_allocator();
            (void)model.soft_delete(Tensor::ones_bool({64}, Device::CUDA));
            ASSERT_EQ(model.deleted_count(), 64u);
            ASSERT_TRUE(storage->rebindSplatData(model, alloc).has_value());
            EXPECT_TRUE(model.is_antialiased());
            EXPECT_EQ(model.deleted_count(), 64u);
            model.clear_deleted();

            auto train_model = make_random_model(64, 1, 78);
            train_model.set_antialiased(true);
            param::TrainingParameters params;
            params.optimization.max_cap = 128;
            auto migrated = migrateTrainingModelToAllocator(params, train_model, alloc);
            ASSERT_TRUE(migrated.has_value()) << migrated.error();
            EXPECT_TRUE(train_model.is_antialiased());

            // 2. Renderer-allocator-backed SOG and SPZ imports preserve antialiased through PLY export.
            const fs::path sog_path = temp_dir / "mip.sog";
            const fs::path spz_path = temp_dir / "mip.spz";
            ASSERT_TRUE(lfs::io::save_sog(model, {.output_path = sog_path, .kmeans_iterations = 2}).has_value());
            ASSERT_TRUE(lfs::io::save_spz(model, {.output_path = spz_path, .version = 4}).has_value());

            auto loader = lfs::io::Loader::create();
            for (const fs::path& src_path : {sog_path, spz_path}) {
                lfs::io::LoadOptions opts;
                opts.splat_tensor_allocator = alloc;
                auto loaded = loader->load(src_path, opts);
                ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
                auto* splat_ptr = std::get_if<std::shared_ptr<SplatData>>(&loaded->data);
                ASSERT_NE(splat_ptr, nullptr);
                ASSERT_NE(*splat_ptr, nullptr);
                EXPECT_TRUE((*splat_ptr)->is_antialiased()) << src_path.string();

                const fs::path exported_ply = temp_dir / (src_path.stem().string() + "_reexport.ply");
                ASSERT_TRUE(lfs::io::save_ply(**splat_ptr, {.output_path = exported_ply, .binary = true}).has_value());
                auto reloaded = lfs::io::load_ply(exported_ply);
                ASSERT_TRUE(reloaded.has_value()) << reloaded.error().detail();
                EXPECT_TRUE(reloaded->value.is_antialiased()) << src_path.string();
            }
        }
    }

    // 3. Mixed consolidated scene: snapshotVisibleSplats, node removal + compaction, and extraction.
    {
        auto mip_a = make_random_model(16, 0, 101);
        mip_a.set_antialiased(true);
        auto def_b = make_random_model(16, 0, 102);
        def_b.set_antialiased(false);

        Scene scene;
        const NodeId n_mip = scene.addSplat("mip_node", std::make_unique<SplatData>(mip_a.clone()));
        const NodeId n_def = scene.addSplat("def_node", std::make_unique<SplatData>(def_b.clone()));
        const Uuid u_mip = scene.getNodeById(n_mip)->uuid;
        ASSERT_NE(scene.getCombinedModel(), nullptr);
        EXPECT_FALSE(scene.getCombinedModel()->is_antialiased());
        ASSERT_EQ(scene.consolidateNodeModels(), 2u);

        const auto snapshots_mixed = scene.snapshotVisibleSplats();
        ASSERT_EQ(snapshots_mixed.size(), 2u);
        EXPECT_TRUE(snapshots_mixed[0].materialize()->is_antialiased());
        EXPECT_FALSE(snapshots_mixed[1].materialize()->is_antialiased());

        scene.removeNode("def_node");
        auto compact_snap = scene.captureConsolidatedCompaction();
        ASSERT_TRUE(compact_snap.has_value());
        std::vector<Scene::ConsolidatedNodeSlot> compacted_slots;
        auto compacted_model = Scene::compactConsolidatedSnapshot(*compact_snap, compacted_slots);
        ASSERT_NE(compacted_model, nullptr);
        ASSERT_EQ(compacted_slots.size(), 1u);
        EXPECT_TRUE(compacted_slots[0].antialiased);
        EXPECT_TRUE(compacted_model->is_antialiased());
        ASSERT_TRUE(scene.installConsolidatedCompaction(compacted_model, std::move(compacted_slots), compact_snap->generation));

        ASSERT_NE(scene.getCombinedModel(), nullptr);
        EXPECT_TRUE(scene.getCombinedModel()->is_antialiased());
        auto extracted = scene.extractConsolidatedNodeModel(u_mip);
        ASSERT_NE(extracted, nullptr);
        EXPECT_TRUE(extracted->is_antialiased());
        const auto snapshots_after = scene.snapshotVisibleSplats();
        ASSERT_EQ(snapshots_after.size(), 1u);
        EXPECT_TRUE(snapshots_after[0].materialize()->is_antialiased());
    }

    // 4. soft_delete / undelete keep deleted_count fresh without manual refresh, and
    //    all-deleted default models do not poison combined, compacted, or transformed merges.
    {
        auto mip_visible = make_random_model(8, 0, 201);
        mip_visible.set_antialiased(true);
        auto def_all_deleted = make_random_model(8, 0, 202);
        def_all_deleted.set_antialiased(false);
        (void)def_all_deleted.soft_delete(Tensor::ones_bool({8}, Device::CUDA));
        EXPECT_EQ(def_all_deleted.deleted_count(), 8u);

        Scene scene;
        scene.addSplat("mip_vis", std::make_unique<SplatData>(mip_visible.clone()));
        const NodeId del_id = scene.addSplat("def_del", std::make_unique<SplatData>(def_all_deleted.clone()));
        ASSERT_NE(scene.getCombinedModel(), nullptr);
        EXPECT_TRUE(scene.getCombinedModel()->is_antialiased());

        // Undelete restores participation and flips combined model back to false.
        scene.getMutableNode(scene.getNodeById(del_id)->name)->model->undelete(Tensor::ones_bool({8}, Device::CUDA));
        EXPECT_EQ(scene.getNodeById(del_id)->model->deleted_count(), 0u);
        scene.invalidateCache();
        ASSERT_NE(scene.getCombinedModel(), nullptr);
        EXPECT_FALSE(scene.getCombinedModel()->is_antialiased());

        // Re-delete interactively on consolidated combined model and verify combined metadata updates
        // even without compaction, as well as after compaction.
        scene.addSplat("extra_removed", std::make_unique<SplatData>(mip_visible.clone()));
        scene.invalidateCache();
        ASSERT_EQ(scene.consolidateNodeModels(), 3u);
        ASSERT_NE(scene.getCombinedModel(), nullptr);
        EXPECT_FALSE(scene.getCombinedModel()->is_antialiased());
        {
            std::vector<bool> delete_second_slot(24, false);
            for (size_t i = 8; i < 16; ++i) {
                delete_second_slot[i] = true;
            }
            auto* combined = const_cast<SplatData*>(scene.getCombinedModel());
            (void)combined->soft_delete(Tensor::from_vector(delete_second_slot, {24}, Device::CUDA));
            scene.notifyMutation(Scene::MutationType::MODEL_CHANGED);
            ASSERT_NE(scene.getCombinedModel(), nullptr);
            EXPECT_TRUE(scene.getCombinedModel()->is_antialiased());
        }
        scene.removeNode("extra_removed");
        auto compact_snap = scene.captureConsolidatedCompaction();
        ASSERT_TRUE(compact_snap.has_value());
        std::vector<Scene::ConsolidatedNodeSlot> compacted_slots;
        auto compacted_model = Scene::compactConsolidatedSnapshot(*compact_snap, compacted_slots);
        ASSERT_NE(compacted_model, nullptr);
        EXPECT_TRUE(compacted_model->is_antialiased());

        // setConsolidatedAntialiased advances consolidated_generation_ so stale compaction is rejected.
        scene.setConsolidatedAntialiased(false);
        EXPECT_FALSE(scene.installConsolidatedCompaction(
            compacted_model, std::move(compacted_slots), compact_snap->generation,
            compact_snap->deleted_mask_version));

        // Concurrent soft-delete initializes/mutates the live deletion tensor while compaction reads
        // only its independent snapshot, and advances deleted_mask_version so stale compaction is rejected.
        {
            Scene race_scene;
            race_scene.addSplat("mip_keep", std::make_unique<SplatData>(mip_visible.clone()));
            race_scene.addSplat("def_keep", std::make_unique<SplatData>(def_all_deleted.clone()));
            race_scene.addSplat("removed", std::make_unique<SplatData>(mip_visible.clone()));
            ASSERT_EQ(race_scene.consolidateNodeModels(), 3u);
            race_scene.removeNode("removed");
            auto snap = race_scene.captureConsolidatedCompaction();
            ASSERT_TRUE(snap.has_value());
            // Mutate live combined model BEFORE compactConsolidatedSnapshot runs to prove snapshot isolation.
            auto* combined = const_cast<SplatData*>(race_scene.getCombinedModel());
            (void)combined->soft_delete(Tensor::ones_bool({static_cast<size_t>(combined->size())}, Device::CUDA));
            std::vector<Scene::ConsolidatedNodeSlot> race_slots;
            auto race_compacted = Scene::compactConsolidatedSnapshot(*snap, race_slots);
            ASSERT_NE(race_compacted, nullptr);
            EXPECT_TRUE(race_compacted->is_antialiased());
            EXPECT_EQ(race_compacted->deleted_count(), 8u);
            EXPECT_FALSE(race_scene.installConsolidatedCompaction(
                race_compacted, std::move(race_slots), snap->generation, snap->deleted_mask_version));
        }

        // First-ever soft_delete (initially no deletion mask) also stays isolated from compaction.
        {
            Scene first_del_scene;
            first_del_scene.addSplat("mip_keep", std::make_unique<SplatData>(mip_visible.clone()));
            first_del_scene.addSplat("removed", std::make_unique<SplatData>(mip_visible.clone()));
            ASSERT_EQ(first_del_scene.consolidateNodeModels(), 2u);
            first_del_scene.removeNode("removed");
            auto snap = first_del_scene.captureConsolidatedCompaction();
            ASSERT_TRUE(snap.has_value());
            EXPECT_FALSE(snap->deleted_mask.is_valid());
            auto* combined = const_cast<SplatData*>(first_del_scene.getCombinedModel());
            (void)combined->soft_delete(Tensor::ones_bool({static_cast<size_t>(combined->size())}, Device::CUDA));
            std::vector<Scene::ConsolidatedNodeSlot> first_slots;
            auto first_compacted = Scene::compactConsolidatedSnapshot(*snap, first_slots);
            ASSERT_NE(first_compacted, nullptr);
            EXPECT_FALSE(first_compacted->has_deleted_mask());
            EXPECT_TRUE(first_compacted->is_antialiased());
            EXPECT_FALSE(first_del_scene.installConsolidatedCompaction(
                first_compacted, std::move(first_slots), snap->generation, snap->deleted_mask_version));
        }

        // Pre-deleted default node consolidated alongside visible mip node keeps deleted_count
        // so subsequent MODEL_CHANGED recomputation still yields true.
        {
            Scene pre_del_scene;
            pre_del_scene.addSplat("mip_vis", std::make_unique<SplatData>(mip_visible.clone()));
            pre_del_scene.addSplat("def_del", std::make_unique<SplatData>(def_all_deleted.clone()));
            ASSERT_NE(pre_del_scene.getCombinedModel(), nullptr);
            EXPECT_TRUE(pre_del_scene.getCombinedModel()->is_antialiased());
            EXPECT_EQ(pre_del_scene.getCombinedModel()->deleted_count(), 8u);
            ASSERT_EQ(pre_del_scene.consolidateNodeModels(), 2u);
            pre_del_scene.notifyMutation(Scene::MutationType::MODEL_CHANGED);
            ASSERT_NE(pre_del_scene.getCombinedModel(), nullptr);
            EXPECT_TRUE(pre_del_scene.getCombinedModel()->is_antialiased());
        }

        const glm::mat4 shifted = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 0.0f, 0.0f));
        auto merged_id = Scene::mergeSplatsWithTransforms(
            {{&mip_visible, glm::mat4(1.0f)}, {&def_all_deleted, glm::mat4(1.0f)}});
        ASSERT_NE(merged_id, nullptr);
        EXPECT_TRUE(merged_id->is_antialiased());

        auto merged_xform = Scene::mergeSplatsWithTransforms(
            {{&mip_visible, shifted}, {&def_all_deleted, glm::mat4(1.0f)}});
        ASSERT_NE(merged_xform, nullptr);
        EXPECT_TRUE(merged_xform->is_antialiased());

        // Deserializing an untagged LFSP stream into an antialiased SplatData resets the flag.
        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        auto plain = make_random_model(4, 0, 203);
        plain.set_antialiased(false);
        plain.serialize(stream);
        stream.seekg(0);
        auto target = make_random_model(4, 0, 204);
        target.set_antialiased(true);
        target.deserialize(stream);
        EXPECT_FALSE(target.is_antialiased());
    }

    // 5. Drag-and-drop splat transfer preserves antialiased for PLY and SPZ exports.
    {
        auto drag_model = make_random_model(12, 0, 301);
        drag_model.set_antialiased(true);
        auto cancelled = std::make_shared<std::atomic<bool>>(false);
        std::vector<lfs::vis::gui::SplatTransferSource> sources;
        sources.push_back({
            .model = &drag_model,
            .world = glm::mat4(1.0f),
            .options = {.format = "ply", .name = "drag_mip", .staging_root = temp_dir / "drag"},
        });
        sources.push_back({
            .model = &drag_model,
            .world = glm::mat4(1.0f),
            .options = {.format = "spz", .name = "drag_mip", .staging_root = temp_dir / "drag"},
        });
        auto files = lfs::vis::gui::prepareSplatTransferBatch(sources, cancelled).get();
        ASSERT_EQ(files.size(), 2u);
        auto loaded_ply = lfs::io::load_ply(files[0]);
        ASSERT_TRUE(loaded_ply.has_value()) << loaded_ply.error().detail();
        EXPECT_TRUE(loaded_ply->value.is_antialiased());
        auto loaded_spz = lfs::io::load_spz(files[1]);
        ASSERT_TRUE(loaded_spz.has_value()) << loaded_spz.error();
        EXPECT_TRUE(loaded_spz->is_antialiased());
    }
}
