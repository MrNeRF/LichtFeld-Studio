/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "combined_model_worker_fixture.hpp"
#include "core/camera.hpp"
#include "core/editor_context.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/events.hpp"
#include "core/image_io.hpp"
#include "core/parameter_manager.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/temporal_playback.hpp"
#include "core/tensor.hpp"
#include "core/training_manager.hpp"
#include "cuda_backend_test.hpp"
#include "licht_test_support.hpp"
#include "operation/ops/edit_ops.hpp"
#include "operation/pipeline.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "screen/screen_service.hpp"
#include "training/trainer.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/gui_capabilities.hpp"

#include <algorithm>
#include <any>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <future>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using lfs::core::DataType;
using lfs::core::Device;
using lfs::core::Tensor;

namespace {

    class CountingEntry final : public lfs::vis::op::UndoEntry {
    public:
        CountingEntry(std::string name, int& value, int delta, size_t estimated_bytes = 0)
            : name_(std::move(name)),
              value_(value),
              delta_(delta),
              estimated_bytes_(estimated_bytes) {}

        void undo() override { value_ -= delta_; }
        void redo() override { value_ += delta_; }
        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] size_t estimatedBytes() const override { return estimated_bytes_; }

    private:
        std::string name_;
        int& value_;
        int delta_ = 0;
        size_t estimated_bytes_ = 0;
    };

    class ReentrantUndoEntry final : public lfs::vis::op::UndoEntry {
    public:
        explicit ReentrantUndoEntry(bool& queried) : queried_(queried) {}

        void undo() override { queried_ = lfs::vis::op::undoHistory().canUndo(); }
        void redo() override {}
        [[nodiscard]] std::string name() const override { return "reentrant.undo"; }

    private:
        bool& queried_;
    };

    class ThrowingUndoEntry final : public lfs::vis::op::UndoEntry {
    public:
        void undo() override { throw std::runtime_error("undo failed"); }
        void redo() override {}
        [[nodiscard]] std::string name() const override { return "throwing.undo"; }
    };

    class UndoSucceedsRedoThrowsEntry final : public lfs::vis::op::UndoEntry {
    public:
        void undo() override {}
        void redo() override { throw std::runtime_error("redo failed"); }
        [[nodiscard]] std::string name() const override { return "undo.ok.redo.throws"; }
    };

    class BlockingUndoEntry final : public lfs::vis::op::UndoEntry {
    public:
        BlockingUndoEntry(std::mutex& mutex, std::condition_variable& cv, bool& started, bool& released)
            : mutex_(mutex),
              cv_(cv),
              started_(started),
              released_(released) {}

        void undo() override {
            {
                std::lock_guard lock(mutex_);
                started_ = true;
            }
            cv_.notify_all();

            std::unique_lock lock(mutex_);
            cv_.wait(lock, [this]() { return released_; });
        }

        void redo() override {}
        [[nodiscard]] std::string name() const override { return "blocking.undo"; }

    private:
        std::mutex& mutex_;
        std::condition_variable& cv_;
        bool& started_;
        bool& released_;
    };

    class TensorResidencyEntry final : public lfs::vis::op::UndoEntry {
    public:
        explicit TensorResidencyEntry(std::string name, const size_t estimated_bytes = 0)
            : name_(std::move(name)),
              tensor_(Tensor::ones({16}, Device::GPU, DataType::Float32)),
              estimated_bytes_(estimated_bytes == 0 ? tensor_.bytes() : estimated_bytes) {}

        void undo() override {
            undo_device_ = tensor_.device();
        }

        void redo() override {
            redo_device_ = tensor_.device();
        }

        [[nodiscard]] std::string name() const override { return name_; }
        [[nodiscard]] size_t estimatedBytes() const override { return estimated_bytes_; }
        [[nodiscard]] lfs::vis::op::UndoMemoryBreakdown memoryBreakdown() const override {
            return tensor_.device() == Device::GPU
                       ? lfs::vis::op::UndoMemoryBreakdown{.cpu_bytes = 0, .gpu_bytes = tensor_.bytes()}
                       : lfs::vis::op::UndoMemoryBreakdown{.cpu_bytes = tensor_.bytes(), .gpu_bytes = 0};
        }
        void offloadToCPU() override {
            if (tensor_.device() != Device::CPU) {
                tensor_ = tensor_.to(Device::CPU).contiguous();
            }
        }
        void restoreToPreferredDevice() override {
            if (tensor_.device() != Device::GPU) {
                tensor_ = tensor_.to(Device::GPU).contiguous();
            }
        }

        [[nodiscard]] Device device() const { return tensor_.device(); }
        [[nodiscard]] Device undoDevice() const { return undo_device_; }

    private:
        std::string name_;
        Tensor tensor_;
        size_t estimated_bytes_ = 0;
        Device undo_device_ = Device::CPU;
        Device redo_device_ = Device::CPU;
    };

    std::unique_ptr<lfs::core::SplatData> make_test_splat(const std::vector<float>& xyz) {
        const size_t count = xyz.size() / 3;
        auto means = Tensor::from_vector(xyz, {count, size_t{3}}, Device::GPU).to(DataType::Float32);
        auto sh0 = Tensor::zeros({count, size_t{1}, size_t{3}}, Device::GPU, DataType::Float32);
        auto shN = Tensor::zeros({count, size_t{3}, size_t{3}}, Device::GPU, DataType::Float32);
        auto scaling = Tensor::zeros({count, size_t{3}}, Device::GPU, DataType::Float32);

        std::vector<float> rotation_data(count * 4, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            rotation_data[i * 4] = 1.0f;
        }
        auto rotation = Tensor::from_vector(rotation_data, {count, size_t{4}}, Device::GPU).to(DataType::Float32);
        auto opacity = Tensor::zeros({count, size_t{1}}, Device::GPU, DataType::Float32);

        return std::make_unique<lfs::core::SplatData>(
            1,
            std::move(means),
            std::move(sh0),
            std::move(shN),
            std::move(scaling),
            std::move(rotation),
            std::move(opacity),
            1.0f);
    }

    std::unique_ptr<lfs::core::SplatData> make_linear_test_splat(const size_t count) {
        std::vector<float> xyz;
        xyz.reserve(count * 3);
        for (size_t i = 0; i < count; ++i) {
            xyz.push_back(static_cast<float>(i));
            xyz.push_back(0.0f);
            xyz.push_back(0.0f);
        }
        return make_test_splat(xyz);
    }

    std::unique_ptr<lfs::core::SplatData> make_patterned_sh_rest_splat(const size_t count) {
        std::vector<float> means;
        means.reserve(count * 3);
        std::vector<float> shN;
        shN.reserve(count * 3 * 3);
        for (size_t row = 0; row < count; ++row) {
            means.push_back(static_cast<float>(row));
            means.push_back(0.0f);
            means.push_back(0.0f);
            for (size_t coeff = 0; coeff < 3; ++coeff) {
                for (size_t channel = 0; channel < 3; ++channel) {
                    shN.push_back(static_cast<float>(100 * row + 10 * coeff + channel));
                }
            }
        }

        auto sh0 = Tensor::zeros({count, size_t{1}, size_t{3}}, Device::GPU, DataType::Float32);
        auto scaling = Tensor::zeros({count, size_t{3}}, Device::GPU, DataType::Float32);
        std::vector<float> rotation_data(count * 4, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            rotation_data[i * 4] = 1.0f;
        }
        auto opacity = Tensor::zeros({count, size_t{1}}, Device::GPU, DataType::Float32);

        auto result = std::make_unique<lfs::core::SplatData>(
            1,
            Tensor::from_vector(means, {count, size_t{3}}, Device::GPU).to(DataType::Float32),
            std::move(sh0),
            Tensor::from_vector(shN, {count, size_t{3}, size_t{3}}, Device::GPU).to(DataType::Float32),
            std::move(scaling),
            Tensor::from_vector(rotation_data, {count, size_t{4}}, Device::GPU).to(DataType::Float32),
            std::move(opacity),
            1.0f);
        result->set_active_sh_degree(1);
        return result;
    }

    std::vector<bool> deleted_mask_values(const lfs::core::SplatData& splat) {
        if (!splat.has_deleted_mask()) {
            return {};
        }
        return splat.deleted().cpu().to_vector_bool();
    }

    Tensor make_uint8_mask(const std::vector<uint8_t>& values) {
        auto tensor = Tensor::empty({values.size()}, Device::CPU, DataType::UInt8);
        std::copy(values.begin(), values.end(), tensor.ptr<uint8_t>());
        return tensor.gpu();
    }

    std::vector<uint8_t> selection_mask_values(const lfs::core::Scene& scene) {
        auto mask = scene.getSelectionMask();
        if (!mask || !mask->is_valid()) {
            return {};
        }
        return mask->cpu().to_vector_uint8();
    }

    std::vector<float> mean_x_values(const lfs::core::SplatData& splat) {
        const auto means = splat.means_raw().cpu().to_vector();
        std::vector<float> xs;
        xs.reserve(static_cast<size_t>(splat.size()));
        for (size_t i = 0; i < static_cast<size_t>(splat.size()); ++i) {
            xs.push_back(means[i * 3]);
        }
        return xs;
    }

    std::vector<float> sh_rest_row_values(const lfs::core::SplatData& splat, const size_t row) {
        const auto shN = splat.shN_canonical_cpu().contiguous();
        const auto flat = shN.to_vector();
        const size_t stride = static_cast<size_t>(shN.size(1) * shN.size(2));
        return std::vector<float>(
            flat.begin() + static_cast<ptrdiff_t>(row * stride),
            flat.begin() + static_cast<ptrdiff_t>((row + 1) * stride));
    }

    std::shared_ptr<lfs::core::Camera> make_test_camera(const std::string& image_name, const int uid) {
        return std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            100.0f,
            100.0f,
            32.0f,
            32.0f,
            Tensor{},
            Tensor{},
            lfs::core::CameraModelType::PINHOLE,
            image_name,
            std::filesystem::path{},
            std::filesystem::path{},
            64,
            64,
            uid);
    }

} // namespace

class UndoHistoryTest : public lfs::test::CudaBackendTest {
protected:
    void SetUp() override {
        lfs::event::EventBridge::instance().clear_all();
        lfs::vis::services().clear();
        lfs::vis::op::undoHistory().clear();
        lfs::vis::op::undoHistory().setMaxBytes(lfs::vis::op::UndoHistory::MAX_BYTES);
    }

    void TearDown() override {
        lfs::vis::op::undoHistory().clear();
        lfs::vis::op::undoHistory().setMaxBytes(lfs::vis::op::UndoHistory::MAX_BYTES);
        lfs::vis::services().clear();
        lfs::event::EventBridge::instance().clear_all();
    }
};

TEST_F(UndoHistoryTest, EmptyPipelineIsNotReadyAndCannotExecute) {
    lfs::vis::SceneManager scene;
    lfs::vis::op::Pipeline pipeline;

    EXPECT_FALSE(pipeline.poll(scene));
    const auto result = pipeline.execute(scene);
    EXPECT_FALSE(result.ok());
    EXPECT_EQ(result.error, "Empty pipeline");
}

TEST_F(UndoHistoryTest, TransactionCommitGroupsEntriesIntoSingleUndoStep) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.beginTransaction("grouped.change");
    history.push(std::make_unique<CountingEntry>("change.one", value, 2));
    value += 2;
    history.push(std::make_unique<CountingEntry>("change.two", value, 3));
    value += 3;
    history.commitTransaction();

    EXPECT_EQ(value, 5);
    EXPECT_EQ(history.undoCount(), 1u);
    EXPECT_EQ(history.undoName(), "grouped.change");

    history.undo();
    EXPECT_EQ(value, 0);
    EXPECT_EQ(history.redoCount(), 1u);

    history.redo();
    EXPECT_EQ(value, 5);
}

TEST_F(UndoHistoryTest, TransactionRollbackRestoresAppliedStateWithoutCreatingHistory) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 1;

    history.beginTransaction("rolled.back");
    history.push(std::make_unique<CountingEntry>("change.one", value, 4));
    value += 4;
    history.push(std::make_unique<CountingEntry>("change.two", value, -2));
    value -= 2;
    history.rollbackTransaction();

    EXPECT_EQ(value, 1);
    EXPECT_EQ(history.undoCount(), 0u);
    EXPECT_EQ(history.redoCount(), 0u);
}

TEST_F(UndoHistoryTest, EmptyTransactionCommitCreatesNoUndoEntry) {
    auto& history = lfs::vis::op::undoHistory();

    history.beginTransaction("empty.transaction");
    history.commitTransaction();

    EXPECT_EQ(history.undoCount(), 0u);
    EXPECT_EQ(history.redoCount(), 0u);
    EXPECT_FALSE(history.canUndo());
    EXPECT_FALSE(history.canRedo());
    EXPECT_FALSE(history.hasActiveTransaction());
}

TEST_F(UndoHistoryTest, TransactionGuardCommitsAndRollsBackSafely) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    {
        lfs::vis::op::TransactionGuard guard("guard.commit");
        history.push(std::make_unique<CountingEntry>("guard.step", value, 1));
        value += 1;
        guard.commit();
    }

    EXPECT_EQ(history.undoCount(), 1u);
    EXPECT_EQ(history.undoName(), "guard.commit");

    history.undo();
    EXPECT_EQ(value, 0);

    history.clear();
    value = 0;

    {
        lfs::vis::op::TransactionGuard guard("guard.rollback");
        history.push(std::make_unique<CountingEntry>("guard.step", value, 2));
        value += 2;
    }

    EXPECT_EQ(value, 0);
    EXPECT_EQ(history.undoCount(), 0u);
    EXPECT_FALSE(history.hasActiveTransaction());
}

TEST_F(UndoHistoryTest, NestedTransactionsCollapseIntoSingleUndoStep) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.beginTransaction("outer.group");
    history.beginTransaction("inner.group");
    history.push(std::make_unique<CountingEntry>("change.one", value, 1));
    value += 1;
    history.commitTransaction();
    history.push(std::make_unique<CountingEntry>("change.two", value, 2));
    value += 2;
    history.commitTransaction();

    ASSERT_EQ(history.undoCount(), 1u);
    EXPECT_EQ(history.undoName(), "outer.group");

    const auto result = history.undo();
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.steps_performed, 1u);
    EXPECT_EQ(value, 0);
}

TEST_F(UndoHistoryTest, EstimatedByteBudgetEvictsOldestUndoEntries) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.push(std::make_unique<CountingEntry>("large.one", value, 1, 200ull * 1024ull * 1024ull));
    history.push(std::make_unique<CountingEntry>("large.two", value, 1, 200ull * 1024ull * 1024ull));
    history.push(std::make_unique<CountingEntry>("large.three", value, 1, 200ull * 1024ull * 1024ull));

    EXPECT_EQ(history.undoCount(), 2u);
    EXPECT_EQ(history.undoNames(), (std::vector<std::string>{"large.three", "large.two"}));
    EXPECT_LE(history.undoBytes(), lfs::vis::op::UndoHistory::MAX_BYTES);
}

TEST_F(UndoHistoryTest, ConfigurableByteBudgetTrimsHistoryAndUpdatesGetter) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.setMaxBytes(256u);
    EXPECT_EQ(history.maxBytes(), 256u);

    history.push(std::make_unique<CountingEntry>("budget.one", value, 1, 128u));
    history.push(std::make_unique<CountingEntry>("budget.two", value, 1, 128u));
    history.push(std::make_unique<CountingEntry>("budget.three", value, 1, 128u));

    EXPECT_EQ(history.undoCount(), 2u);
    EXPECT_EQ(history.undoNames(), (std::vector<std::string>{"budget.three", "budget.two"}));
    EXPECT_LE(history.undoBytes(), 256u);
}

TEST_F(UndoHistoryTest, OversizedSingleUndoEntryIsRetained) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.push(std::make_unique<CountingEntry>("huge.entry", value, 1, 600ull * 1024ull * 1024ull));

    EXPECT_EQ(history.undoCount(), 1u);
    EXPECT_EQ(history.undoName(), "huge.entry");
    EXPECT_EQ(history.undoBytes(), 600ull * 1024ull * 1024ull);
}

TEST_F(UndoHistoryTest, OversizedSingleUndoEntryIsDemotedToCpu) {
    auto& history = lfs::vis::op::undoHistory();
    auto entry = std::make_unique<TensorResidencyEntry>(
        "huge.tensor.entry", lfs::vis::op::UndoHistory::MAX_BYTES + 1);
    auto* entry_ptr = entry.get();

    history.push(std::move(entry));

    ASSERT_NE(entry_ptr, nullptr);
    EXPECT_EQ(history.undoCount(), 1u);
    EXPECT_EQ(entry_ptr->device(), Device::CPU);
    EXPECT_EQ(history.undoMemory().gpu_bytes, 0u);
    EXPECT_GT(history.undoMemory().cpu_bytes, 0u);
}

TEST_F(UndoHistoryTest, UndoAndRedoNamesReturnNewestFirst) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.push(std::make_unique<CountingEntry>("first", value, 1));
    history.push(std::make_unique<CountingEntry>("second", value, 1));
    history.undo();

    EXPECT_EQ(history.undoNames(), (std::vector<std::string>{"first"}));
    EXPECT_EQ(history.redoNames(), (std::vector<std::string>{"second"}));
}

TEST_F(UndoHistoryTest, StackItemsExposeStructuredMetadataAndTransactionState) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.beginTransaction("Grouped Transaction");
    EXPECT_TRUE(history.hasActiveTransaction());
    EXPECT_EQ(history.transactionDepth(), 1u);
    EXPECT_EQ(history.activeTransactionName(), "Grouped Transaction");

    history.push(std::make_unique<CountingEntry>("first.change", value, 1, 128));
    history.commitTransaction();

    const auto items = history.undoItems();
    ASSERT_EQ(items.size(), 1u);
    EXPECT_EQ(items.front().metadata.id, "history.transaction.grouped_transaction");
    EXPECT_EQ(items.front().metadata.label, "Grouped Transaction");
    EXPECT_EQ(items.front().metadata.source, "history");
    EXPECT_EQ(items.front().metadata.scope, "grouped");
    EXPECT_EQ(items.front().estimated_bytes, 128u);
    EXPECT_FALSE(history.hasActiveTransaction());
    EXPECT_EQ(history.transactionDepth(), 0u);
    EXPECT_TRUE(history.activeTransactionName().empty());
}

TEST_F(UndoHistoryTest, PropertyChangesCoalesceOnUndoStack) {
    auto& history = lfs::vis::op::undoHistory();
    float value = 0.0f;
    auto applier = [&value](const std::any& applied) { value = std::any_cast<float>(applied); };

    value = 0.5f;
    history.push(std::make_unique<lfs::vis::op::PropertyChangeUndoEntry>(
        "scene_node.model.opacity", 0.0f, 0.5f, applier));
    value = 1.0f;
    history.push(std::make_unique<lfs::vis::op::PropertyChangeUndoEntry>(
        "scene_node.model.opacity", 0.5f, 1.0f, applier));

    ASSERT_EQ(history.undoCount(), 1u);

    const auto undo_result = history.undo();
    EXPECT_TRUE(undo_result.success);
    EXPECT_FLOAT_EQ(value, 0.0f);

    const auto redo_result = history.redo();
    EXPECT_TRUE(redo_result.success);
    EXPECT_FLOAT_EQ(value, 1.0f);
}

TEST_F(UndoHistoryTest, PropertyChangeRejectsTopologyChangedReplayWithoutCallingApplier) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    ASSERT_NE(scene_manager->getScene().addGroup("original"), lfs::core::NULL_NODE);

    float value = 1.0f;
    lfs::vis::op::PropertyChangeUndoEntry entry(
        "scene_node.original.opacity",
        0.0f,
        1.0f,
        [&value](const std::any& applied) {
            value = std::any_cast<float>(applied);
        },
        scene_manager.get());
    ASSERT_NE(scene_manager->getScene().addGroup("unexpected"), lfs::core::NULL_NODE);

    EXPECT_THROW(entry.undo(), lfs::vis::op::HistoryCorruptionError);
    EXPECT_FLOAT_EQ(value, 1.0f);
}

TEST_F(UndoHistoryTest, PropertyChangesCoalesceInsideActiveTransaction) {
    auto& history = lfs::vis::op::undoHistory();
    float value = 0.0f;
    auto applier = [&value](const std::any& applied) { value = std::any_cast<float>(applied); };

    history.beginTransaction("drag.opacity");
    value = 0.5f;
    history.push(std::make_unique<lfs::vis::op::PropertyChangeUndoEntry>(
        "scene_node.model.opacity", 0.0f, 0.5f, applier));
    value = 1.0f;
    history.push(std::make_unique<lfs::vis::op::PropertyChangeUndoEntry>(
        "scene_node.model.opacity", 0.5f, 1.0f, applier));

    EXPECT_GT(history.transactionBytes(), 0u);

    const auto rollback = history.rollbackTransaction();
    EXPECT_TRUE(rollback.success);
    EXPECT_EQ(rollback.steps_performed, 1u);
    EXPECT_FLOAT_EQ(value, 0.0f);
    EXPECT_EQ(history.transactionBytes(), 0u);
}

TEST_F(UndoHistoryTest, TotalBytesIncludesActiveTransactionBytes) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.beginTransaction("memory.visible");
    history.push(std::make_unique<CountingEntry>("pending.step", value, 1, 4096));

    EXPECT_EQ(history.undoBytes(), 0u);
    EXPECT_EQ(history.redoBytes(), 0u);
    EXPECT_EQ(history.transactionBytes(), 4096u);
    EXPECT_EQ(history.totalBytes(), 4096u);

    history.commitTransaction();
    EXPECT_EQ(history.transactionBytes(), 0u);
    EXPECT_EQ(history.totalBytes(), history.undoBytes());
}

TEST_F(UndoHistoryTest, UndoAndRedoMultipleSupportHistoryNavigationChains) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    for (int i = 0; i < 5; ++i) {
        history.push(std::make_unique<CountingEntry>("step", value, 1));
        value += 1;
    }

    auto undo_result = history.undoMultiple(3);
    EXPECT_TRUE(undo_result.success);
    EXPECT_TRUE(undo_result.changed);
    EXPECT_EQ(undo_result.steps_performed, 3u);
    EXPECT_EQ(value, 2);

    auto redo_result = history.redoMultiple(2);
    EXPECT_TRUE(redo_result.success);
    EXPECT_EQ(redo_result.steps_performed, 2u);
    EXPECT_EQ(value, 4);

    auto single_undo = history.undo();
    EXPECT_TRUE(single_undo.success);
    EXPECT_EQ(value, 3);
}

TEST_F(UndoHistoryTest, UndoCallbacksCanQueryHistoryState) {
    auto& history = lfs::vis::op::undoHistory();
    bool queried = false;

    history.push(std::make_unique<ReentrantUndoEntry>(queried));
    history.undo();

    EXPECT_FALSE(queried);
    EXPECT_EQ(history.redoCount(), 1u);
}

TEST_F(UndoHistoryTest, FailedUndoLeavesEntryOnUndoStack) {
    auto& history = lfs::vis::op::undoHistory();

    history.push(std::make_unique<ThrowingUndoEntry>());
    history.undo();

    EXPECT_TRUE(history.canUndo());
    EXPECT_FALSE(history.canRedo());
    EXPECT_EQ(history.undoName(), "throwing.undo");
}

TEST_F(UndoHistoryTest, FailedUndoReturnsStructuredFailureResult) {
    auto& history = lfs::vis::op::undoHistory();

    history.push(std::make_unique<ThrowingUndoEntry>());
    const auto result = history.undo();

    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.changed);
    EXPECT_EQ(result.steps_performed, 0u);
    EXPECT_FALSE(result.error.empty());
    EXPECT_TRUE(history.canUndo());
}

TEST_F(UndoHistoryTest, FailedGroupedUndoCompensatesAlreadyUndoneChildren) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.beginTransaction("compound.failure");
    history.push(std::make_unique<ThrowingUndoEntry>());
    history.push(std::make_unique<CountingEntry>("change.one", value, 1));
    value += 1;
    history.commitTransaction();

    const auto result = history.undo();
    EXPECT_FALSE(result.success);
    EXPECT_EQ(value, 1);
    EXPECT_TRUE(history.canUndo());
    EXPECT_FALSE(history.canRedo());
}

TEST_F(UndoHistoryTest, RollbackFailureRestoresActiveTransactionWhenCompensationSucceeds) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 1;

    history.beginTransaction("rollback.failure");
    history.push(std::make_unique<ThrowingUndoEntry>());
    history.push(std::make_unique<CountingEntry>("change.one", value, 1));
    value += 1;

    const auto result = history.rollbackTransaction();
    EXPECT_FALSE(result.success);
    EXPECT_EQ(value, 2);
    EXPECT_TRUE(history.hasActiveTransaction());
    EXPECT_EQ(history.transactionDepth(), 1u);
    EXPECT_EQ(history.activeTransactionName(), "rollback.failure");

    history.commitTransaction();
    EXPECT_EQ(history.undoCount(), 1u);
}

TEST_F(UndoHistoryTest, RollbackFailureClearsHistoryAfterCompensationFailure) {
    auto& history = lfs::vis::op::undoHistory();

    history.beginTransaction("rollback.fatal");
    history.push(std::make_unique<ThrowingUndoEntry>());
    history.push(std::make_unique<UndoSucceedsRedoThrowsEntry>());

    const auto result = history.rollbackTransaction();
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.error.find("history cleared"), std::string::npos);
    EXPECT_FALSE(history.hasActiveTransaction());
    EXPECT_EQ(history.undoCount(), 0u);
    EXPECT_EQ(history.redoCount(), 0u);
}

TEST_F(UndoHistoryTest, ConcurrentPlaybackIsRejected) {
    auto& history = lfs::vis::op::undoHistory();
    std::mutex mutex;
    std::condition_variable cv;
    bool started = false;
    bool released = false;
    lfs::vis::op::HistoryResult worker_result;

    history.push(std::make_unique<BlockingUndoEntry>(mutex, cv, started, released));

    std::thread worker([&]() { worker_result = history.undo(); });

    {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&]() { return started; });
    }

    const auto result = history.undo();
    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.changed);
    EXPECT_EQ(result.steps_performed, 0u);
    EXPECT_EQ(result.error, "History playback already in progress");

    {
        std::lock_guard lock(mutex);
        released = true;
    }
    cv.notify_all();
    worker.join();

    EXPECT_TRUE(worker_result.success);
    EXPECT_TRUE(history.canRedo());
}

TEST_F(UndoHistoryTest, PushWaitsForPlaybackAndAppliesAfterUndoCompletes) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;
    std::mutex mutex;
    std::condition_variable cv;
    bool started = false;
    bool released = false;
    lfs::vis::op::HistoryResult worker_result;

    history.push(std::make_unique<CountingEntry>("step.one", value, 1));
    value += 1;
    history.push(std::make_unique<BlockingUndoEntry>(mutex, cv, started, released));

    std::thread worker([&]() { worker_result = history.undo(); });

    {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&]() { return started; });
    }

    std::promise<void> push_finished;
    auto push_done = push_finished.get_future();
    std::thread pusher([&]() {
        history.push(std::make_unique<CountingEntry>("step.two", value, 2));
        value += 2;
        push_finished.set_value();
    });

    EXPECT_EQ(push_done.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    {
        std::lock_guard lock(mutex);
        released = true;
    }
    cv.notify_all();

    worker.join();
    pusher.join();

    EXPECT_TRUE(worker_result.success);
    EXPECT_EQ(value, 3);
    EXPECT_EQ(history.redoCount(), 0u);
    EXPECT_EQ(history.undoCount(), 2u);
    EXPECT_EQ(history.undoName(), "step.two");
}

TEST_F(UndoHistoryTest, PushInsideActiveTransactionKeepsRedoUntilCommit) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    history.push(std::make_unique<CountingEntry>("step.one", value, 1));
    value += 1;
    history.push(std::make_unique<CountingEntry>("step.two", value, 1));
    value += 1;
    history.undo();
    ASSERT_TRUE(history.canRedo());

    history.beginTransaction("transactional.change");
    history.push(std::make_unique<CountingEntry>("step.three", value, 5));
    value += 5;
    EXPECT_TRUE(history.canRedo());
    history.commitTransaction();

    EXPECT_FALSE(history.canRedo());
}

TEST_F(UndoHistoryTest, RedoStackStaysWithinConfiguredBoundsAfterUndoingHistory) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;

    for (size_t i = 0; i < lfs::vis::op::UndoHistory::MAX_ENTRIES + 5; ++i) {
        history.push(std::make_unique<CountingEntry>("bounded.step", value, 1));
        value += 1;
    }

    const auto result = history.undoMultiple(history.undoCount());
    EXPECT_TRUE(result.success);
    EXPECT_EQ(history.redoCount(), lfs::vis::op::UndoHistory::MAX_ENTRIES);
    EXPECT_LE(history.redoBytes(), lfs::vis::op::UndoHistory::MAX_BYTES);
}

TEST_F(UndoHistoryTest, OlderTensorEntriesOffloadToCPUAndRestoreBeforePlayback) {
    auto& history = lfs::vis::op::undoHistory();
    std::vector<TensorResidencyEntry*> entries;

    for (size_t i = 0; i < lfs::vis::op::UndoHistory::HOT_ENTRIES + 2; ++i) {
        auto entry = std::make_unique<TensorResidencyEntry>("tensor.entry." + std::to_string(i));
        entries.push_back(entry.get());
        history.push(std::move(entry));
    }

    ASSERT_EQ(history.undoCount(), lfs::vis::op::UndoHistory::HOT_ENTRIES + 2);
    EXPECT_EQ(entries.front()->device(), Device::CPU);
    EXPECT_EQ(entries.back()->device(), Device::GPU);

    const auto memory = history.undoMemory();
    EXPECT_GT(memory.cpu_bytes, 0u);
    EXPECT_GT(memory.gpu_bytes, 0u);

    const auto undo_items = history.undoItems();
    ASSERT_EQ(undo_items.size(), lfs::vis::op::UndoHistory::HOT_ENTRIES + 2);
    EXPECT_EQ(undo_items.front().gpu_bytes, entries.back()->estimatedBytes());
    EXPECT_EQ(undo_items.back().gpu_bytes, 0u);
    EXPECT_GT(undo_items.back().cpu_bytes, 0u);

    const auto result = history.undoMultiple(history.undoCount());
    EXPECT_TRUE(result.success);
    EXPECT_EQ(entries.front()->undoDevice(), Device::GPU);
}

TEST_F(UndoHistoryTest, ShrinkToFitOffloadsHistoryToMeetGpuBudget) {
    auto& history = lfs::vis::op::undoHistory();
    std::vector<TensorResidencyEntry*> entries;

    for (size_t i = 0; i < lfs::vis::op::UndoHistory::HOT_ENTRIES + 2; ++i) {
        auto entry = std::make_unique<TensorResidencyEntry>("tensor.entry." + std::to_string(i));
        entries.push_back(entry.get());
        history.push(std::move(entry));
    }

    const auto generation_before = history.generation();
    ASSERT_GT(history.totalMemory().gpu_bytes, 0u);

    history.shrinkToFit(0u);

    EXPECT_EQ(history.totalMemory().gpu_bytes, 0u);
    EXPECT_EQ(history.undoCount(), lfs::vis::op::UndoHistory::HOT_ENTRIES + 2);
    EXPECT_GT(history.generation(), generation_before);
    for (auto* entry : entries) {
        ASSERT_NE(entry, nullptr);
        EXPECT_EQ(entry->device(), Device::CPU);
    }
}

TEST_F(UndoHistoryTest, TensorUndoEntryRestoresTensorRoundTrip) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);

    const auto before = node->model->sh0().clone();
    auto entry = std::make_unique<lfs::vis::op::TensorUndoEntry>(
        "tensor.edit",
        lfs::vis::op::UndoMetadata{
            .id = "tensor.edit",
            .label = "Tensor Edit",
            .source = "operator",
            .scope = "tensor",
        },
        "model.sh0",
        before.clone(),
        [&]() -> Tensor* { return &node->model->sh0(); });

    node->model->sh0() = Tensor::ones({2, size_t{1}, size_t{3}}, Device::GPU, DataType::Float32);
    const auto after = node->model->sh0().clone();

    entry->captureAfter();
    ASSERT_TRUE(entry->hasChanges());
    lfs::vis::op::undoHistory().push(std::move(entry));

    const auto undo_result = lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(undo_result.success);
    EXPECT_TRUE((node->model->sh0() == before).all().item<bool>());

    const auto redo_result = lfs::vis::op::undoHistory().redo();
    EXPECT_TRUE(redo_result.success);
    EXPECT_TRUE((node->model->sh0() == after).all().item<bool>());
}

TEST_F(UndoHistoryTest, TensorUndoEntryRoundTripsWhenTargetIsAView) {
    Tensor backing = Tensor::zeros({6}, Device::CPU);
    Tensor live = backing.slice(0, 0, 6);
    auto entry = std::make_unique<lfs::vis::op::TensorUndoEntry>(
        "tensor.view.edit",
        lfs::vis::op::UndoMetadata{
            .id = "tensor.view.edit",
            .label = "Tensor View Edit",
            .source = "operator",
            .scope = "tensor",
        },
        "view",
        Tensor::zeros({6}, Device::CPU),
        [&]() -> Tensor* { return &live; });

    live.copy_from(Tensor::ones({6}, Device::CPU));
    entry->captureAfter();
    ASSERT_TRUE(entry->hasChanges());

    entry->undo();
    EXPECT_EQ(live.to_vector(), std::vector<float>(6, 0.0f));
    EXPECT_EQ(backing.to_vector(), std::vector<float>(6, 1.0f));
    backing.fill_(3.0f);
    entry->redo();
    EXPECT_EQ(live.to_vector(), std::vector<float>(6, 1.0f));
}

TEST_F(UndoHistoryTest, TensorUndoEntryRejectsTopologyChangedReplayWithoutMutatingTensor) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);

    auto entry = std::make_unique<lfs::vis::op::TensorUndoEntry>(
        "tensor.edit",
        lfs::vis::op::UndoMetadata{
            .id = "tensor.edit",
            .label = "Tensor Edit",
            .source = "operator",
            .scope = "tensor",
        },
        "model.sh0",
        node->model->sh0().clone(),
        [&]() -> Tensor* { return &node->model->sh0(); },
        scene_manager.get());

    node->model->sh0() =
        Tensor::ones({2, size_t{1}, size_t{3}}, Device::GPU, DataType::Float32);
    entry->captureAfter();
    const auto tensor_before_replay = node->model->sh0().clone();
    ASSERT_NE(scene_manager->getScene().addGroup("unexpected"), lfs::core::NULL_NODE);

    EXPECT_THROW(entry->undo(), lfs::vis::op::HistoryCorruptionError);
    EXPECT_TRUE((node->model->sh0() == tensor_before_replay).all().item<bool>());
}

TEST_F(UndoHistoryTest, ObserversReceiveNotificationsUntilUnsubscribed) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;
    int notifications = 0;

    const auto id = history.subscribe([&notifications]() { ++notifications; });
    history.push(std::make_unique<CountingEntry>("first", value, 1));
    value += 1;
    history.undo();
    history.redo();

    history.unsubscribe(id);
    history.clear();

    EXPECT_GE(notifications, 3);
}

TEST_F(UndoHistoryTest, ThrowingObserversAreAutomaticallyUnsubscribed) {
    auto& history = lfs::vis::op::undoHistory();
    int value = 0;
    int throwing_notifications = 0;
    int healthy_notifications = 0;

    const auto throwing_id = history.subscribe([&]() {
        ++throwing_notifications;
        throw std::runtime_error("observer failed");
    });
    const auto healthy_id = history.subscribe([&]() { ++healthy_notifications; });

    history.push(std::make_unique<CountingEntry>("first", value, 1));
    value += 1;
    history.push(std::make_unique<CountingEntry>("second", value, 1));
    value += 1;

    EXPECT_EQ(throwing_notifications, 1);
    EXPECT_EQ(healthy_notifications, 2);

    history.unsubscribe(throwing_id);
    history.unsubscribe(healthy_id);
}

TEST_F(UndoHistoryTest, SceneGraphMetadataEntryRollsBackEarlierDiffsOnFailure) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());

    scene_manager->getScene().addSplat("first", make_linear_test_splat(1));
    scene_manager->getScene().addSplat("second", make_linear_test_splat(1));

    const auto before = lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"first", "second"});
    ASSERT_EQ(before.size(), 2u);

    auto first_after = before[0];
    first_after.name = "first_renamed";

    auto second_after = before[1];
    second_after.name = "second_renamed";
    second_after.parent_name = "missing_parent";
    do {
        second_after.parent_uuid = lfs::core::generate_uuid_v4();
    } while (scene_manager->getScene().getNodeByUuid(second_after.parent_uuid));

    lfs::vis::op::SceneGraphMetadataEntry entry(
        *scene_manager,
        "Rename Node",
        {
            lfs::vis::op::SceneGraphNodeMetadataDiff{.before = before[0], .after = first_after},
            lfs::vis::op::SceneGraphNodeMetadataDiff{.before = before[1], .after = second_after},
        });

    EXPECT_THROW(entry.redo(), std::runtime_error);
    EXPECT_NE(scene_manager->getScene().getNode("first"), nullptr);
    EXPECT_NE(scene_manager->getScene().getNode("second"), nullptr);
    EXPECT_EQ(scene_manager->getScene().getNode("first_renamed"), nullptr);
    EXPECT_EQ(scene_manager->getScene().getNode("second_renamed"), nullptr);
}

TEST_F(UndoHistoryTest, SceneGraphMetadataEntryRejectsTopologyChangedReplayBeforeMutation) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    const auto model_id = scene.addSplat("model", make_linear_test_splat(1));
    ASSERT_NE(model_id, lfs::core::NULL_NODE);
    auto before =
        lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"model"});
    ASSERT_EQ(before.size(), 1u);
    scene.setNodeVisibility(model_id, false);
    auto after =
        lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"model"});
    ASSERT_EQ(after.size(), 1u);

    lfs::vis::op::SceneGraphMetadataEntry entry(
        *scene_manager,
        "visibility.change",
        {lfs::vis::op::SceneGraphNodeMetadataDiff{
            .before = std::move(before.front()),
            .after = std::move(after.front()),
        }});
    ASSERT_NE(scene.addGroup("unexpected"), lfs::core::NULL_NODE);

    EXPECT_THROW(entry.undo(), lfs::vis::op::HistoryCorruptionError);
    ASSERT_NE(scene.getNode("model"), nullptr);
    EXPECT_FALSE(scene.getNode("model")->visible);
}

TEST_F(UndoHistoryTest, SceneGraphMetadataRestoreAcceptsCameraShellWithoutPayload) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto group = scene.addCameraGroup("Cameras", lfs::core::NULL_NODE, 1);
    const auto camera = scene.addCamera(
        "Shell", group, make_test_camera("shell.png", 99));
    ASSERT_NE(camera, lfs::core::NULL_NODE);
    scene.getMutableNode("Shell")->camera.reset();
    ASSERT_EQ(scene.getNodeById(camera)->camera, nullptr);

    auto before =
        lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"Shell"});
    ASSERT_EQ(before.size(), 1u);
    scene.setCameraTrainingEnabled(camera, false);
    ASSERT_FALSE(scene.getNodeById(camera)->training_enabled);
    scene.setNodeVisibility(camera, false);
    auto after =
        lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"Shell"});
    ASSERT_EQ(after.size(), 1u);

    lfs::vis::op::SceneGraphMetadataEntry entry(
        *scene_manager,
        "camera.shell.metadata",
        {lfs::vis::op::SceneGraphNodeMetadataDiff{
            .before = std::move(before.front()),
            .after = std::move(after.front()),
        }});
    EXPECT_NO_THROW(entry.undo());
    EXPECT_TRUE(scene.getNodeById(camera)->training_enabled);
    EXPECT_TRUE(scene.getNodeById(camera)->visible);
    EXPECT_NO_THROW(entry.redo());
    EXPECT_FALSE(scene.getNodeById(camera)->training_enabled);
    EXPECT_FALSE(scene.getNodeById(camera)->visible);
}

TEST_F(UndoHistoryTest, SceneSnapshotRejectsTopologyChangedReplayWithoutMutatingSelection) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(32));

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.change");
    snapshot->captureSelection();
    scene_manager->getScene().setSelectionMask(std::make_shared<Tensor>(make_uint8_mask(
        [] {
            std::vector<uint8_t> values(32, 0);
            values[3] = 1;
            return values;
        }())));
    snapshot->captureAfter();
    ASSERT_TRUE(snapshot->hasChanges());

    scene_manager->getScene().removeNode("model", false);
    scene_manager->getScene().addSplat("model_replaced", make_linear_test_splat(48));
    scene_manager->getScene().setSelectionMask(std::make_shared<Tensor>(make_uint8_mask(
        [] {
            std::vector<uint8_t> values(48, 0);
            values[17] = 9;
            return values;
        }())));
    const auto selection_before_replay = selection_mask_values(scene_manager->getScene());

    EXPECT_THROW(snapshot->undo(), lfs::vis::op::HistoryCorruptionError);
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()), selection_before_replay);
}

TEST_F(UndoHistoryTest, SelectionUndoSurvivesExternalPreviewGrowthShrinkAndRemoval) {
    auto manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_views;
    auto rendering = std::make_unique<lfs::vis::RenderingManager>(rendering_views);
    lfs::vis::services().set(manager.get());
    lfs::vis::services().set(rendering.get());
    auto& scene = manager->getScene();
    const auto preview = scene.addExternalPreview("Trainer", "Preview");
    const auto uuid = scene.getNodeUuid(preview);
    (void)scene.updateExternalPreview(uuid, make_linear_test_splat(3), glm::mat4(1), {});
    scene.addSplat("Local", make_linear_test_splat(2));
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({0, 0, 0, 1, 0})));
    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*manager, "selection.preview");
    snapshot->captureSelection();
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({0, 0, 0, 0, 1})));
    snapshot->captureAfter();
    snapshot->offloadToCPU();
    lfs::vis::op::undoHistory().push(std::move(snapshot));
    for (const size_t count : {5u, 1u, 0u}) {
        if (count) {
            (void)scene.updateExternalPreview(uuid, make_linear_test_splat(count), glm::mat4(1), {});
            scene.setNodeVisibility(preview, count != 1);
        } else {
            (void)scene.removeExternalPreview(uuid);
        }
        std::vector<uint8_t> expected(count + 2, 0);
        expected[count] = 1;
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(selection_mask_values(scene), expected);
        expected[count] = 0;
        expected[count + 1] = 1;
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(selection_mask_values(scene), expected);
    }
}

TEST_F(UndoHistoryTest, ExternalPreviewDoesNotInvalidateLocalCollisionSource) {
    lfs::vis::SceneManager manager;
    auto& scene = manager.getScene();
    const auto local = scene.addSplat("Local", make_linear_test_splat(2));
    const auto identity = scene.collisionSourceIdentity(local);
    ASSERT_TRUE(identity);
    const auto root = scene.addExternalPreview("Trainer", "Preview");
    const auto uuid = scene.getNodeUuid(root);
    (void)scene.updateExternalPreview(uuid, make_linear_test_splat(3), glm::mat4(1), {});
    EXPECT_EQ(scene.collisionSourceIdentity(local), identity);
    (void)scene.updateExternalPreview(uuid, make_linear_test_splat(5), glm::mat4(1), {});
    EXPECT_EQ(scene.collisionSourceIdentity(local), identity);
    (void)scene.removeExternalPreview(uuid);
    EXPECT_EQ(scene.collisionSourceIdentity(local), identity);
    ASSERT_TRUE(lfs::vis::cap::writeGaussianField(manager, nullptr, "Local", "opacity_raw", {0}, {0.75f}));
    EXPECT_NE(scene.collisionSourceIdentity(local), identity);
}

TEST_F(UndoHistoryTest, GaussianWritesRespectExternalOwnershipAndInheritedLocks) {
    lfs::vis::SceneManager manager;
    auto& scene = manager.getScene();
    const auto root = scene.addExternalPreview("Trainer", "Preview");
    (void)scene.updateExternalPreview(scene.getNodeUuid(root), make_linear_test_splat(2), glm::mat4(1), {});
    const auto group = scene.addGroup("Locked");
    scene.addSplat("Local", make_linear_test_splat(2), group);
    scene.setNodeLocked("Locked", true);
    for (const auto* name : {"Preview", "Local"}) {
        const auto before = scene.getNode(name)->model->opacity_raw().clone();
        EXPECT_FALSE(lfs::vis::cap::writeGaussianField(manager, nullptr, name, "opacity_raw", {0}, {0.75f}));
        EXPECT_TRUE((scene.getNode(name)->model->opacity_raw() == before).all().item<bool>());
    }
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    scene.setNodeLocked("Locked", false);
    EXPECT_TRUE(lfs::vis::cap::writeGaussianField(manager, nullptr, "Local", "opacity_raw", {0}, {0.75f}));
}

TEST_F(UndoHistoryTest, CropBoxUndoEntryRoundTripsAndRejectsDeletedNodeReplay) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    const auto parent_id = scene_manager->getScene().getNodeIdByName("model");
    ASSERT_NE(parent_id, lfs::core::NULL_NODE);

    const auto cropbox_id = scene_manager->getScene().addCropBox("model_cropbox", parent_id);
    ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);
    auto* cropbox_node = scene_manager->getScene().getMutableNode("model_cropbox");
    ASSERT_NE(cropbox_node, nullptr);
    ASSERT_NE(cropbox_node->cropbox, nullptr);

    const auto before_data = *cropbox_node->cropbox;
    const auto before_transform = scene_manager->getNodeTransform(cropbox_node->name);
    auto crop_settings = rendering_manager->getSettings();
    crop_settings.show_crop_box = true;
    crop_settings.use_crop_box = false;
    rendering_manager->updateSettings(crop_settings);
    lfs::vis::op::CropBoxUndoEntry noop(
        *scene_manager,
        rendering_manager.get(),
        cropbox_node->name,
        before_data,
        before_transform,
        crop_settings.show_crop_box,
        crop_settings.use_crop_box);
    EXPECT_FALSE(noop.hasChanges());
    EXPECT_GT(noop.estimatedBytes(), cropbox_node->name.size());

    auto changed_data = before_data;
    changed_data.min = glm::vec3(-2.0f);
    changed_data.max = glm::vec3(3.0f);
    changed_data.enabled = true;
    scene_manager->getScene().setCropBoxData(cropbox_id, changed_data);
    scene_manager->setNodeTransform(cropbox_node->name, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
    scene_manager->setNodeVisibility(cropbox_id, false);

    lfs::vis::op::CropBoxUndoEntry entry(
        *scene_manager,
        rendering_manager.get(),
        cropbox_node->name,
        before_data,
        before_transform,
        true,
        false);
    ASSERT_TRUE(entry.hasChanges());

    entry.undo();
    EXPECT_EQ(cropbox_node->cropbox->min, before_data.min);
    EXPECT_EQ(cropbox_node->cropbox->max, before_data.max);
    EXPECT_EQ(cropbox_node->cropbox->inverse, before_data.inverse);
    EXPECT_EQ(cropbox_node->cropbox->enabled, before_data.enabled);
    EXPECT_EQ(scene_manager->getNodeTransform(cropbox_node->name), before_transform);
    EXPECT_TRUE(cropbox_node->visible);
    crop_settings = rendering_manager->getSettings();
    EXPECT_TRUE(crop_settings.show_crop_box);
    EXPECT_FALSE(crop_settings.use_crop_box);

    entry.redo();
    EXPECT_EQ(cropbox_node->cropbox->min, changed_data.min);
    EXPECT_EQ(cropbox_node->cropbox->max, changed_data.max);
    EXPECT_EQ(cropbox_node->cropbox->inverse, changed_data.inverse);
    EXPECT_EQ(cropbox_node->cropbox->enabled, changed_data.enabled);
    EXPECT_FALSE(cropbox_node->visible);
    crop_settings = rendering_manager->getSettings();
    EXPECT_FALSE(crop_settings.show_crop_box);
    EXPECT_TRUE(crop_settings.use_crop_box);

    scene_manager->getScene().removeNode(cropbox_node->name, false);
    EXPECT_THROW(entry.undo(), lfs::vis::op::HistoryCorruptionError);
    EXPECT_THROW(entry.redo(), lfs::vis::op::HistoryCorruptionError);
}

TEST_F(UndoHistoryTest, EllipsoidUndoEntryRoundTripsAndRejectsDeletedNodeReplay) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    const auto parent_id = scene_manager->getScene().getNodeIdByName("model");
    ASSERT_NE(parent_id, lfs::core::NULL_NODE);

    const auto ellipsoid_id = scene_manager->getScene().addEllipsoid("model_ellipsoid", parent_id);
    ASSERT_NE(ellipsoid_id, lfs::core::NULL_NODE);
    auto* ellipsoid_node = scene_manager->getScene().getMutableNode("model_ellipsoid");
    ASSERT_NE(ellipsoid_node, nullptr);
    ASSERT_NE(ellipsoid_node->ellipsoid, nullptr);

    const auto before_data = *ellipsoid_node->ellipsoid;
    const auto before_transform = scene_manager->getNodeTransform(ellipsoid_node->name);
    auto ellipsoid_settings = rendering_manager->getSettings();
    ellipsoid_settings.show_ellipsoid = true;
    ellipsoid_settings.use_ellipsoid = false;
    rendering_manager->updateSettings(ellipsoid_settings);
    lfs::vis::op::EllipsoidUndoEntry noop(
        *scene_manager,
        rendering_manager.get(),
        ellipsoid_node->name,
        before_data,
        before_transform,
        ellipsoid_settings.show_ellipsoid,
        ellipsoid_settings.use_ellipsoid);
    EXPECT_FALSE(noop.hasChanges());
    EXPECT_GT(noop.estimatedBytes(), ellipsoid_node->name.size());

    auto changed_data = before_data;
    changed_data.radii = glm::vec3(4.0f, 5.0f, 6.0f);
    changed_data.enabled = true;
    scene_manager->getScene().setEllipsoidData(ellipsoid_id, changed_data);
    scene_manager->setNodeTransform(ellipsoid_node->name, glm::translate(glm::mat4(1.0f), glm::vec3(2.0f, 0.0f, 1.0f)));
    scene_manager->setNodeVisibility(ellipsoid_id, false);

    lfs::vis::op::EllipsoidUndoEntry entry(
        *scene_manager,
        rendering_manager.get(),
        ellipsoid_node->name,
        before_data,
        before_transform,
        true,
        false);
    ASSERT_TRUE(entry.hasChanges());

    entry.undo();
    EXPECT_EQ(ellipsoid_node->ellipsoid->radii, before_data.radii);
    EXPECT_EQ(ellipsoid_node->ellipsoid->inverse, before_data.inverse);
    EXPECT_EQ(ellipsoid_node->ellipsoid->enabled, before_data.enabled);
    EXPECT_EQ(scene_manager->getNodeTransform(ellipsoid_node->name), before_transform);
    EXPECT_TRUE(ellipsoid_node->visible);
    ellipsoid_settings = rendering_manager->getSettings();
    EXPECT_TRUE(ellipsoid_settings.show_ellipsoid);
    EXPECT_FALSE(ellipsoid_settings.use_ellipsoid);

    entry.redo();
    EXPECT_EQ(ellipsoid_node->ellipsoid->radii, changed_data.radii);
    EXPECT_EQ(ellipsoid_node->ellipsoid->inverse, changed_data.inverse);
    EXPECT_EQ(ellipsoid_node->ellipsoid->enabled, changed_data.enabled);
    EXPECT_FALSE(ellipsoid_node->visible);
    ellipsoid_settings = rendering_manager->getSettings();
    EXPECT_FALSE(ellipsoid_settings.show_ellipsoid);
    EXPECT_TRUE(ellipsoid_settings.use_ellipsoid);

    scene_manager->getScene().removeNode(ellipsoid_node->name, false);
    EXPECT_THROW(entry.undo(), lfs::vis::op::HistoryCorruptionError);
    EXPECT_THROW(entry.redo(), lfs::vis::op::HistoryCorruptionError);
}

TEST_F(UndoHistoryTest, GaussianFieldWritePushesUndoableTensorEntries) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);

    const auto original_opacity = node->model->opacity_raw().clone();
    auto write_result = lfs::vis::cap::writeGaussianField(
        *scene_manager, rendering_manager.get(), "model", "opacity_raw", {0}, {0.75f});
    ASSERT_TRUE(write_result) << write_result.error();
    EXPECT_EQ(lfs::vis::op::undoHistory().undoName(), "Edit Opacity");
    EXPECT_NE(node->model->opacity_raw().cpu().to_vector()[0], original_opacity.cpu().to_vector()[0]);

    auto undo_result = lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(undo_result.success);
    EXPECT_TRUE((node->model->opacity_raw() == original_opacity).all().item<bool>());

    auto redo_result = lfs::vis::op::undoHistory().redo();
    EXPECT_TRUE(redo_result.success);
    EXPECT_FLOAT_EQ(node->model->opacity_raw().cpu().to_vector()[0], 0.75f);

    const auto original_means = node->model->means_raw().clone();
    write_result = lfs::vis::cap::writeGaussianField(
        *scene_manager,
        rendering_manager.get(),
        "model",
        "means",
        {0},
        {1.5f, 0.0f, 0.0f});
    ASSERT_TRUE(write_result) << write_result.error();
    EXPECT_EQ(lfs::vis::op::undoHistory().undoName(), "Edit Means");

    undo_result = lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(undo_result.success);
    EXPECT_TRUE((node->model->means_raw() == original_means).all().item<bool>());
}

TEST_F(UndoHistoryTest, GaussianFieldUndoWritesIntoTheModelStorage) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(64));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    const auto original = node->model->opacity_raw().clone();
    const float* const storage = node->model->opacity_raw().ptr<float>();

    // One row is replayed as a sparse swap, every row as a dense one.
    std::vector<int> every_row(64);
    std::iota(every_row.begin(), every_row.end(), 0);
    for (const auto& rows : {std::vector<int>{7}, every_row}) {
        auto write_result = lfs::vis::cap::writeGaussianField(
            *scene_manager, rendering_manager.get(), "model", "opacity_raw", rows,
            std::vector<float>(rows.size(), 0.75f));
        ASSERT_TRUE(write_result) << write_result.error();

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(node->model->opacity_raw().ptr<float>(), storage);
        EXPECT_TRUE((node->model->opacity_raw() == original).all().item<bool>());

        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(node->model->opacity_raw().ptr<float>(), storage);
        EXPECT_FLOAT_EQ(node->model->opacity_raw().cpu().to_vector()[rows.back()], 0.75f);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    }
}

TEST_F(UndoHistoryTest, GaussianFieldWriteRejectsInvalidRawStateWithoutMutation) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);

    const auto original_opacity = node->model->opacity_raw().clone();
    const auto original_scaling = node->model->scaling_raw().clone();
    const auto original_rotation = node->model->rotation_raw().clone();
    const auto original_means = node->model->means_raw().clone();

    auto result = lfs::vis::cap::writeGaussianField(
        *scene_manager,
        rendering_manager.get(),
        "model",
        "opacity_raw",
        {0},
        {std::numeric_limits<float>::quiet_NaN()});
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().find("finite"), std::string::npos);

    result = lfs::vis::cap::writeGaussianField(
        *scene_manager, rendering_manager.get(), "model", "scaling_raw", {0}, {81.0f, 0.0f, 0.0f});
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().find("safe range"), std::string::npos);

    result = lfs::vis::cap::writeGaussianField(
        *scene_manager, rendering_manager.get(), "model", "rotation_raw", {0}, {0.0f, 0.0f, 0.0f, 0.0f});
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().find("non-zero"), std::string::npos);

    result = lfs::vis::cap::writeGaussianField(
        *scene_manager, rendering_manager.get(), "model", "means", {0, 0}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    ASSERT_FALSE(result);
    EXPECT_NE(result.error().find("duplicates"), std::string::npos);

    EXPECT_TRUE((node->model->opacity_raw() == original_opacity).all().item<bool>());
    EXPECT_TRUE((node->model->scaling_raw() == original_scaling).all().item<bool>());
    EXPECT_TRUE((node->model->rotation_raw() == original_rotation).all().item<bool>());
    EXPECT_TRUE((node->model->means_raw() == original_means).all().item<bool>());
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
}

TEST_F(UndoHistoryTest, GaussianShWriteScattersOnlySelectedRowsAndIsUndoable) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_patterned_sh_rest_splat(40));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);

    const auto untouched_before = sh_rest_row_values(*node->model, 2);
    const auto row_one_before = sh_rest_row_values(*node->model, 1);
    const auto row_thirty_three_before = sh_rest_row_values(*node->model, 33);
    std::vector<float> replacement(18);
    for (size_t i = 0; i < replacement.size(); ++i)
        replacement[i] = -100.0f - static_cast<float>(i);

    const auto result = lfs::vis::cap::writeGaussianField(
        *scene_manager, rendering_manager.get(), "model", "shN", {1, 33}, replacement);
    ASSERT_TRUE(result) << result.error();
    EXPECT_EQ(sh_rest_row_values(*node->model, 2), untouched_before);
    EXPECT_EQ(sh_rest_row_values(*node->model, 1),
              std::vector<float>(replacement.begin(), replacement.begin() + 9));
    EXPECT_EQ(sh_rest_row_values(*node->model, 33),
              std::vector<float>(replacement.begin() + 9, replacement.end()));

    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(sh_rest_row_values(*node->model, 1), row_one_before);
    EXPECT_EQ(sh_rest_row_values(*node->model, 33), row_thirty_three_before);
    EXPECT_EQ(sh_rest_row_values(*node->model, 2), untouched_before);

    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_EQ(sh_rest_row_values(*node->model, 1),
              std::vector<float>(replacement.begin(), replacement.begin() + 9));
    EXPECT_EQ(sh_rest_row_values(*node->model, 33),
              std::vector<float>(replacement.begin() + 9, replacement.end()));
}

TEST_F(UndoHistoryTest, DeleteSplatUndoRestoresVisibleCropBox) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto splat_id = scene.addSplat("model", make_test_splat({0.0f, 0.0f, 0.0f}));
    const auto cropbox_id = scene.addCropBox("model_cropbox", splat_id);
    ASSERT_NE(splat_id, lfs::core::NULL_NODE);
    ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);
    scene.setNodeVisibility(cropbox_id, true);
    auto* cropbox = scene.getMutableNode("model_cropbox");
    ASSERT_NE(cropbox, nullptr);
    ASSERT_NE(cropbox->cropbox, nullptr);
    cropbox->cropbox->enabled = true;
    const auto expected_data = *cropbox->cropbox;

    ASSERT_TRUE(scene_manager->removeNodeWithResult(splat_id));
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);

    const auto* restored_splat = scene.getNode("model");
    ASSERT_NE(restored_splat, nullptr);
    const auto restored_cropbox_id = scene.getCropBoxForSplat(restored_splat->id);
    ASSERT_NE(restored_cropbox_id, lfs::core::NULL_NODE);
    const auto* restored_cropbox = scene.getNodeById(restored_cropbox_id);
    ASSERT_NE(restored_cropbox, nullptr);
    ASSERT_NE(restored_cropbox->cropbox, nullptr);
    EXPECT_TRUE(restored_cropbox->visible);
    EXPECT_EQ(restored_cropbox->cropbox->min, expected_data.min);
    EXPECT_EQ(restored_cropbox->cropbox->max, expected_data.max);
    EXPECT_EQ(restored_cropbox->cropbox->inverse, expected_data.inverse);
    EXPECT_EQ(restored_cropbox->cropbox->enabled, expected_data.enabled);
}

// An enabled crop box only filters the view until it is applied, so merging must not crop.
TEST_F(UndoHistoryTest, UnappliedCropBoxDoesNotCropMergedGroup) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto group_id = scene.addGroup("group");
    const auto splat_id = scene.addSplat(
        "model",
        make_test_splat({-2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f}),
        group_id);
    const auto cropbox_id = scene.addCropBox("model_cropbox", splat_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(splat_id, lfs::core::NULL_NODE);
    ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);
    auto* cropbox = scene.getMutableNode("model_cropbox");
    ASSERT_NE(cropbox, nullptr);
    ASSERT_NE(cropbox->cropbox, nullptr);
    cropbox->cropbox->min = glm::vec3(-0.5f);
    cropbox->cropbox->max = glm::vec3(0.5f);
    cropbox->cropbox->enabled = true;

    ASSERT_EQ(scene_manager->mergeGroupNode(group_id), "group");
    const auto* merged = scene.getNode("group");
    ASSERT_NE(merged, nullptr);
    ASSERT_NE(merged->model, nullptr);
    EXPECT_EQ(merged->model->size(), 3);
    EXPECT_EQ(merged->model->means_raw().cpu().to_vector(),
              (std::vector<float>{-2.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f}));
}

TEST_F(UndoHistoryTest, CropBoxCapabilityUndoRestoresNodeVisibilityAndEnabledState) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    const auto parent_id = scene_manager->getScene().getNodeIdByName("model");
    ASSERT_NE(parent_id, lfs::core::NULL_NODE);
    const auto cropbox_id = scene_manager->getScene().addCropBox("model_cropbox", parent_id);
    ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);

    auto settings = rendering_manager->getSettings();
    settings.show_crop_box = true;
    settings.use_crop_box = false;
    rendering_manager->updateSettings(settings);

    lfs::vis::cap::CropBoxUpdate update;
    update.translation = glm::vec3(1.0f, 2.0f, 3.0f);
    update.has_show = true;
    update.show = false;
    update.has_use = true;
    update.use = true;
    auto crop_result = lfs::vis::cap::updateCropBox(*scene_manager, rendering_manager.get(), cropbox_id, update);
    ASSERT_TRUE(crop_result) << crop_result.error();

    settings = rendering_manager->getSettings();
    EXPECT_FALSE(settings.show_crop_box);
    EXPECT_TRUE(settings.use_crop_box);
    const auto* cropbox_node = scene_manager->getScene().getNodeById(cropbox_id);
    ASSERT_NE(cropbox_node, nullptr);
    ASSERT_NE(cropbox_node->cropbox, nullptr);
    EXPECT_FALSE(cropbox_node->visible);
    EXPECT_TRUE(cropbox_node->cropbox->enabled);

    auto undo_result = lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(undo_result.success);
    settings = rendering_manager->getSettings();
    EXPECT_TRUE(settings.show_crop_box);
    EXPECT_FALSE(settings.use_crop_box);
    EXPECT_TRUE(cropbox_node->visible);
    EXPECT_FALSE(cropbox_node->cropbox->enabled);

    auto redo_result = lfs::vis::op::undoHistory().redo();
    EXPECT_TRUE(redo_result.success);
    settings = rendering_manager->getSettings();
    EXPECT_FALSE(settings.show_crop_box);
    EXPECT_TRUE(settings.use_crop_box);
    EXPECT_FALSE(cropbox_node->visible);
    EXPECT_TRUE(cropbox_node->cropbox->enabled);
}

TEST_F(UndoHistoryTest, CropBoxResetUndoRestoresBoundsAndTransform) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    const auto parent_id = scene_manager->getScene().getNodeIdByName("model");
    ASSERT_NE(parent_id, lfs::core::NULL_NODE);
    const auto cropbox_id = scene_manager->getScene().addCropBox("model_cropbox", parent_id);
    ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);

    auto settings = rendering_manager->getSettings();
    settings.show_crop_box = false;
    settings.use_crop_box = true;
    rendering_manager->updateSettings(settings);

    auto* cropbox_node = scene_manager->getScene().getMutableNode("model_cropbox");
    ASSERT_NE(cropbox_node, nullptr);
    ASSERT_NE(cropbox_node->cropbox, nullptr);
    const glm::vec3 original_min(-2.0f, -3.0f, -4.0f);
    const glm::vec3 original_max(2.0f, 3.0f, 4.0f);
    const auto original_transform = glm::translate(glm::mat4(1.0f), glm::vec3(0.5f, 0.0f, 0.0f));
    cropbox_node->cropbox->min = original_min;
    cropbox_node->cropbox->max = original_max;
    cropbox_node->cropbox->inverse = true;
    cropbox_node->cropbox->enabled = true;
    scene_manager->setNodeTransform(cropbox_node->name, original_transform);

    auto reset_result = lfs::vis::cap::resetCropBox(*scene_manager, rendering_manager.get(), cropbox_id);
    ASSERT_TRUE(reset_result) << reset_result.error();
    settings = rendering_manager->getSettings();
    EXPECT_TRUE(settings.use_crop_box);
    EXPECT_TRUE(cropbox_node->cropbox->enabled);
    EXPECT_EQ(cropbox_node->cropbox->min, glm::vec3(-1.0f));
    EXPECT_EQ(cropbox_node->cropbox->max, glm::vec3(1.0f));
    EXPECT_FALSE(cropbox_node->cropbox->inverse);
    EXPECT_EQ(scene_manager->getNodeTransform(cropbox_node->name), glm::mat4(1.0f));

    auto undo_result = lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(undo_result.success);
    settings = rendering_manager->getSettings();
    EXPECT_TRUE(settings.use_crop_box);
    EXPECT_TRUE(cropbox_node->cropbox->enabled);
    EXPECT_EQ(cropbox_node->cropbox->min, original_min);
    EXPECT_EQ(cropbox_node->cropbox->max, original_max);
    EXPECT_TRUE(cropbox_node->cropbox->inverse);
    EXPECT_EQ(scene_manager->getNodeTransform(cropbox_node->name), original_transform);

    auto redo_result = lfs::vis::op::undoHistory().redo();
    EXPECT_TRUE(redo_result.success);
    settings = rendering_manager->getSettings();
    EXPECT_TRUE(settings.use_crop_box);
    EXPECT_TRUE(cropbox_node->cropbox->enabled);
    EXPECT_EQ(cropbox_node->cropbox->min, glm::vec3(-1.0f));
    EXPECT_EQ(cropbox_node->cropbox->max, glm::vec3(1.0f));
    EXPECT_FALSE(cropbox_node->cropbox->inverse);
    EXPECT_EQ(scene_manager->getNodeTransform(cropbox_node->name), glm::mat4(1.0f));
}

TEST_F(UndoHistoryTest, TopologyUndoRestoresSoftDeletedMasks) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat(
        "model",
        make_test_splat({
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            0.0f,
        }));

    auto selection = std::make_shared<Tensor>(make_uint8_mask({1, 0}));
    scene_manager->getScene().setSelectionMask(selection);

    scene_manager->deleteSelectedGaussians();

    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    EXPECT_EQ(deleted_mask_values(*node->model), (std::vector<bool>{true, false}));

    lfs::vis::op::undoHistory().undo();
    EXPECT_FALSE(node->model->has_deleted_mask());

    lfs::vis::op::undoHistory().redo();
    EXPECT_EQ(deleted_mask_values(*node->model), (std::vector<bool>{true, false}));
}

TEST_F(UndoHistoryTest, CropMarksPayloadDivergedAndUndoRedoRestoresFlag) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(3));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    ASSERT_FALSE(node->payload_diverged);

    lfs::core::events::cmd::CropPLYEllipsoid{
        .world_transform = glm::mat4(1.0f),
        .radii = glm::vec3(0.5f),
        .inverse = false,
    }
        .emit();

    EXPECT_TRUE(node->payload_diverged);
    EXPECT_EQ(node->model->visible_count(), 1u);

    const auto undo = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo.success) << undo.error;
    EXPECT_FALSE(node->payload_diverged);
    EXPECT_EQ(node->model->visible_count(), 3u);

    const auto redo = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo.success) << redo.error;
    EXPECT_TRUE(node->payload_diverged);
    EXPECT_EQ(node->model->visible_count(), 1u);
}

TEST_F(UndoHistoryTest, CutSelectedGaussiansCopiesAndUndoRestoresDelete) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat(
        "model",
        make_test_splat({
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            0.0f,
        }));

    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 0})));

    EXPECT_TRUE(scene_manager->cutSelectedGaussians());
    EXPECT_TRUE(scene_manager->hasGaussianClipboard());

    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    EXPECT_EQ(deleted_mask_values(*node->model), (std::vector<bool>{true, false}));

    auto undo_result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_result.success) << undo_result.error;
    EXPECT_FALSE(node->model->has_deleted_mask());
    EXPECT_TRUE(scene_manager->hasGaussianClipboard());
}

TEST_F(UndoHistoryTest, GaussianSelectionIgnoresSoftDeletedRowsForAllSelectionSources) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(4));
    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    node->model->soft_delete(make_uint8_mask({0, 1, 0, 1}).to(DataType::Bool));

    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 1, 1, 1})));

    EXPECT_EQ(selection_mask_values(scene_manager->getScene()), (std::vector<uint8_t>{1, 0, 1, 0}));
    EXPECT_TRUE(scene_manager->copySelectedGaussians());

    const auto pasted = scene_manager->pasteGaussians();
    ASSERT_EQ(pasted.size(), 1u);
    const auto* pasted_node = scene_manager->getScene().getNode(pasted.front());
    ASSERT_NE(pasted_node, nullptr);
    ASSERT_NE(pasted_node->model, nullptr);
    EXPECT_EQ(pasted_node->model->size(), 2);
    EXPECT_FALSE(pasted_node->model->has_deleted_mask());
    EXPECT_EQ(mean_x_values(*pasted_node->model), (std::vector<float>{0.0f, 2.0f}));
}

TEST_F(UndoHistoryTest, NodeCopyPasteExcludesSoftDeletedRows) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(4));
    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    node->model->soft_delete(make_uint8_mask({0, 1, 0, 1}).to(DataType::Bool));

    scene_manager->selectNode("model");
    EXPECT_TRUE(scene_manager->copySelectedNodes());

    const auto pasted = scene_manager->pasteNodes();
    ASSERT_EQ(pasted.size(), 1u);
    const auto* pasted_node = scene_manager->getScene().getNode(pasted.front());
    ASSERT_NE(pasted_node, nullptr);
    ASSERT_NE(pasted_node->model, nullptr);
    EXPECT_EQ(pasted_node->model->size(), 2);
    EXPECT_FALSE(pasted_node->model->has_deleted_mask());
    EXPECT_EQ(mean_x_values(*pasted_node->model), (std::vector<float>{0.0f, 2.0f}));
}

TEST_F(UndoHistoryTest, NodeCopyPasteWithoutDeletionsKeepsAllRows) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(3));
    scene_manager->selectNode("model");
    EXPECT_TRUE(scene_manager->copySelectedNodes());

    const auto pasted = scene_manager->pasteNodes();
    ASSERT_EQ(pasted.size(), 1u);
    const auto* pasted_node = scene_manager->getScene().getNode(pasted.front());
    ASSERT_NE(pasted_node, nullptr);
    ASSERT_NE(pasted_node->model, nullptr);
    EXPECT_EQ(pasted_node->model->size(), 3);
    EXPECT_FALSE(pasted_node->model->has_deleted_mask());
}

TEST_F(UndoHistoryTest, PasteNodesCreatesUndoableSceneGraphEntry) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(3));
    scene_manager->selectNode("model");
    EXPECT_TRUE(scene_manager->copySelectedNodes());

    const auto pasted = scene_manager->pasteNodes();
    ASSERT_EQ(pasted.size(), 1u);
    EXPECT_NE(scene_manager->getScene().getNode(pasted.front()), nullptr);

    auto undo_result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_result.success) << undo_result.error;
    EXPECT_EQ(scene_manager->getScene().getNode(pasted.front()), nullptr);

    auto redo_result = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo_result.success) << redo_result.error;
    EXPECT_NE(scene_manager->getScene().getNode(pasted.front()), nullptr);
}

TEST_F(UndoHistoryTest, PasteGaussiansCreatesUndoableSceneGraphEntry) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(3));
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 1, 0})));

    EXPECT_TRUE(scene_manager->copySelectedGaussians());
    const auto pasted = scene_manager->pasteGaussians();
    ASSERT_EQ(pasted.size(), 1u);
    EXPECT_NE(scene_manager->getScene().getNode(pasted.front()), nullptr);

    auto undo_result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_result.success) << undo_result.error;
    EXPECT_EQ(scene_manager->getScene().getNode(pasted.front()), nullptr);
}

TEST_F(UndoHistoryTest, FullSelectionClipboardCopyOwnsItsPayload) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_patterned_sh_rest_splat(3));
    const auto* original = scene_manager->getScene().getNode("model");
    ASSERT_NE(original, nullptr);
    ASSERT_NE(original->model, nullptr);
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 1, 1})));

    const auto selection = scene_manager->getScene().getSelectionMask()->to(DataType::Bool);
    auto reference_extracted = std::make_unique<lfs::core::SplatData>(
        lfs::core::extract_by_mask(*original->model, selection));
    auto reference_merged = lfs::core::Scene::mergeSplatsWithTransforms(
        {{reference_extracted.get(), glm::mat4{1.0f}}});
    ASSERT_NE(reference_merged, nullptr);
    const auto expected_means = mean_x_values(*reference_merged);
    const auto expected_sh = sh_rest_row_values(*reference_merged, 1);

    ASSERT_TRUE(scene_manager->copySelectedGaussians());

    auto* source = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(source, nullptr);
    ASSERT_NE(source->model, nullptr);
    source->model->means_raw() = Tensor::from_vector(
        std::vector<float>{10.0f, 0.0f, 0.0f, 11.0f, 0.0f, 0.0f, 12.0f, 0.0f, 0.0f},
        {3, size_t{3}}, Device::CUDA);

    const auto pasted = scene_manager->pasteGaussians();
    ASSERT_EQ(pasted.size(), 1u);
    const auto* pasted_node = scene_manager->getScene().getNode(pasted.front());
    ASSERT_NE(pasted_node, nullptr);
    ASSERT_NE(pasted_node->model, nullptr);
    EXPECT_EQ(mean_x_values(*pasted_node->model), expected_means);
    EXPECT_EQ(sh_rest_row_values(*pasted_node->model, 1), expected_sh);
}

TEST_F(UndoHistoryTest, TransformedSelectionClipboardCopyPreservesWorldPosition) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(3));
    scene_manager->setNodeTransform(
        "model", glm::translate(glm::mat4(1.0f), glm::vec3(7.0f, 0.0f, 0.0f)));
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 1, 1})));

    ASSERT_TRUE(scene_manager->copySelectedGaussians());
    scene_manager->setNodeTransform(
        "model", glm::translate(glm::mat4(1.0f), glm::vec3(20.0f, 0.0f, 0.0f)));

    const auto pasted = scene_manager->pasteGaussians();
    ASSERT_EQ(pasted.size(), 1u);
    const auto* pasted_node = scene_manager->getScene().getNode(pasted.front());
    ASSERT_NE(pasted_node, nullptr);
    ASSERT_NE(pasted_node->model, nullptr);
    EXPECT_EQ(mean_x_values(*pasted_node->model), (std::vector<float>{7.0f, 8.0f, 9.0f}));
}

TEST_F(UndoHistoryTest, MixedTemporalGaussianClipboardPreservesMotionAndUndoesAsOnePaste) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto moving = make_linear_test_splat(3);
    auto rows = std::make_shared<std::vector<lfs::core::TemporalSplatRow>>(3);
    (*rows)[1][9] = 2.0;
    moving->temporal_rows = rows;
    moving->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
    auto timeline = std::make_shared<lfs::core::TemporalPlaybackTimeline>();
    timeline->fps = 2.0;
    timeline->frames = 3;
    timeline->clips = {{.active_start = 0, .active_end = 3, .core_start = 0, .core_end = 3}};
    timeline->groups = {{.rows = 3, .clip = 0}};
    moving->playback_timeline = timeline;

    auto& scene = scene_manager->getScene();
    const auto moving_id = scene.addSplat("moving", std::move(moving));
    ASSERT_NE(moving_id, lfs::core::NULL_NODE);
    auto still = make_linear_test_splat(3);
    still->lod_tree = std::make_unique<lfs::core::SplatLodTree>();
    still->lod_tree->child_count = {2, 0, 0};
    still->lod_tree->child_start = {1, 0, 0};
    still->lod_tree->lod_level = {1, 0, 0};
    still->lod_tree->centers = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
    still->lod_tree->sizes = {4, 1, 1};
    still->lod_tree->lod_opacity_encoded = true;
    still->opacity_raw() = Tensor::full({3, 1}, 0.25f, still->means_raw().device());
    const auto still_id = scene.addSplat("still", std::move(still));
    ASSERT_NE(still_id, lfs::core::NULL_NODE);
    const auto transform = glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(7, 0, 0)), glm::vec3(2, 1, 1));
    scene.setNodeTransform(moving_id, transform);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({0, 1, 0, 1, 1, 1})));

    ASSERT_TRUE(scene_manager->copySelectedGaussians());
    scene.setNodeTransform(moving_id, glm::mat4(1.0f));
    const auto pasted = scene_manager->pasteGaussians();
    ASSERT_EQ(pasted.size(), 2u);
    const auto check_paste = [&] {
        const auto* animated = scene.getNode(pasted[0]);
        const auto* static_node = scene.getNode(pasted[1]);
        ASSERT_TRUE(animated && animated->model && static_node && static_node->model);
        ASSERT_TRUE(animated->model->has_temporal_motion());
        ASSERT_TRUE(animated->model->playback_timeline);
        EXPECT_EQ(animated->model->temporal_rows->size(), 1u);
        EXPECT_EQ(animated->model->temporal_rows->front(), (*rows)[1]);
        EXPECT_EQ(animated->model->playback_timeline->groups.front().rows, 1u);
        EXPECT_EQ(animated->model->playback_timeline->groups.front().clip, 0);
        EXPECT_EQ(animated->model->playback_timeline->frames, 3u);
        EXPECT_EQ(scene.getNodeTransform(animated->id), transform);
        EXPECT_EQ(mean_x_values(*animated->model), (std::vector<float>{1.0f}));
        EXPECT_FALSE(static_node->model->has_temporal_motion());
        EXPECT_FALSE(static_node->model->lod_tree);
        EXPECT_EQ(mean_x_values(*static_node->model), (std::vector<float>{1.0f, 2.0f}));
        const auto opacity = static_node->model->get_opacity().cpu().to_vector();
        ASSERT_EQ(opacity.size(), 2u);
        EXPECT_NEAR(opacity[0], 0.25f, 1e-6f);
        EXPECT_NEAR(opacity[1], 0.25f, 1e-6f);
    };
    check_paste();
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(scene.getNode(pasted[0]), nullptr);
    EXPECT_EQ(scene.getNode(pasted[1]), nullptr);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    check_paste();

    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({0, 1, 0, 0, 1, 0})));
    ASSERT_TRUE(scene_manager->copySelectedGaussians());
    const auto partial = scene_manager->pasteGaussians();
    ASSERT_EQ(partial.size(), 2u);
    const auto* partial_static = scene.getNode(partial[1]);
    ASSERT_TRUE(partial_static && partial_static->model);
    EXPECT_EQ(mean_x_values(*partial_static->model), (std::vector<float>{1.0f}));
    const auto opacity = partial_static->model->get_opacity().cpu().to_vector();
    ASSERT_EQ(opacity.size(), 1u);
    EXPECT_NEAR(opacity.front(), 0.25f, 1e-6f);
}

TEST_F(UndoHistoryTest, NodeCopyWithAllRowsDeletedProducesNoClipboard) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    node->model->soft_delete(make_uint8_mask({1, 1}).to(DataType::Bool));

    scene_manager->selectNode("model");
    EXPECT_FALSE(scene_manager->copySelectedNodes());
    EXPECT_FALSE(scene_manager->hasClipboard());
}

TEST_F(UndoHistoryTest, SelectingOnlySoftDeletedRowsClearsSelectionAndClipboard) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(4));
    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    node->model->soft_delete(make_uint8_mask({0, 1, 0, 1}).to(DataType::Bool));

    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 1, 0, 1})));

    EXPECT_TRUE(selection_mask_values(scene_manager->getScene()).empty());
    EXPECT_FALSE(scene_manager->copySelectedGaussians());
    EXPECT_FALSE(scene_manager->hasGaussianClipboard());
}

TEST_F(UndoHistoryTest, DeleteAndMirrorUseOnlyLiveRowsFromMixedSelection) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("delete_model", make_linear_test_splat(3));
    auto* delete_node = scene_manager->getScene().getNode("delete_model");
    ASSERT_NE(delete_node, nullptr);
    ASSERT_NE(delete_node->model, nullptr);
    delete_node->model->soft_delete(make_uint8_mask({0, 1, 0}).to(DataType::Bool));
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 1, 1})));

    scene_manager->deleteSelectedGaussians();

    EXPECT_EQ(deleted_mask_values(*delete_node->model), (std::vector<bool>{false, true, true}));

    auto mirror_scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService mirror_rendering_manager_views;
    auto mirror_rendering_manager = std::make_unique<lfs::vis::RenderingManager>(mirror_rendering_manager_views);
    lfs::vis::services().set(mirror_scene_manager.get());
    lfs::vis::services().set(mirror_rendering_manager.get());

    mirror_scene_manager->getScene().addSplat("mirror_model", make_linear_test_splat(3));
    auto* mirror_node = mirror_scene_manager->getScene().getNode("mirror_model");
    ASSERT_NE(mirror_node, nullptr);
    ASSERT_NE(mirror_node->model, nullptr);
    mirror_node->model->soft_delete(make_uint8_mask({0, 1, 0}).to(DataType::Bool));
    mirror_scene_manager->selectNodes({"mirror_model"});
    mirror_scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 1, 1})));

    EXPECT_TRUE(mirror_scene_manager->executeMirror(lfs::core::MirrorAxis::X));

    EXPECT_EQ(mean_x_values(*mirror_node->model), (std::vector<float>{2.0f, 1.0f, 0.0f}));
}

TEST_F(UndoHistoryTest, TopologyUndoRoundTripsVisibleNodeDeleteWithHiddenSibling) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("original", make_linear_test_splat(2));
    const auto copy_id = scene_manager->getScene().addSplat("copy", make_linear_test_splat(2));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);

    const auto original_id = scene_manager->getScene().getNodeIdByName("original");
    ASSERT_NE(original_id, lfs::core::NULL_NODE);
    scene_manager->setNodeVisibility(original_id, false);
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 0, 1, 0})));

    scene_manager->deleteSelectedGaussians();

    auto* original = scene_manager->getScene().getNode("original");
    auto* copy = scene_manager->getScene().getNode("copy");
    ASSERT_NE(original, nullptr);
    ASSERT_NE(copy, nullptr);
    ASSERT_NE(original->model, nullptr);
    ASSERT_NE(copy->model, nullptr);
    EXPECT_FALSE(original->model->has_deleted_mask());
    EXPECT_EQ(deleted_mask_values(*copy->model), (std::vector<bool>{true, false}));

    auto undo_result = lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(undo_result.success);
    EXPECT_FALSE(original->model->has_deleted_mask());
    EXPECT_FALSE(copy->model->has_deleted_mask());
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()), (std::vector<uint8_t>{0, 0, 1, 0}));

    auto redo_result = lfs::vis::op::undoHistory().redo();
    EXPECT_TRUE(redo_result.success);
    EXPECT_FALSE(original->model->has_deleted_mask());
    EXPECT_EQ(deleted_mask_values(*copy->model), (std::vector<bool>{true, false}));
    ASSERT_EQ(copy->model->deleted().numel(), copy->model->opacity_raw().size(0));
}

TEST_F(UndoHistoryTest, FullNodeGaussianDeleteRemovesNodeAndUndoRestoresIt) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 1})));

    scene_manager->deleteSelectedGaussians();

    EXPECT_EQ(scene_manager->getScene().getNode("model"), nullptr);
    EXPECT_TRUE(selection_mask_values(scene_manager->getScene()).empty());

    auto undo_result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_result.success) << undo_result.error;
    auto* restored = scene_manager->getScene().getNode("model");
    ASSERT_NE(restored, nullptr);
    ASSERT_NE(restored->model, nullptr);
    EXPECT_FALSE(restored->model->has_deleted_mask());
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()), (std::vector<uint8_t>{1, 1}));

    auto redo_result = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo_result.success) << redo_result.error;
    EXPECT_EQ(scene_manager->getScene().getNode("model"), nullptr);
}

TEST_F(UndoHistoryTest, FullNodeGaussianDeleteUndoRedoRestoresNodeInMultiNodeScene) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto original_id = scene.addSplat("original", make_linear_test_splat(2));
    const auto sibling_id = scene.addSplat("sibling", make_linear_test_splat(2));
    ASSERT_NE(original_id, lfs::core::NULL_NODE);
    ASSERT_NE(sibling_id, lfs::core::NULL_NODE);
    const auto original_uuid = scene.getNodeUuid(original_id);
    const auto expected_rows = scene.getNodeById(original_id)->model->means_raw().cpu().to_vector();
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, 1, 0, 0})));
    const auto initial_selection = selection_mask_values(scene);
    ASSERT_EQ(initial_selection.size(), 4);
    std::vector<std::pair<lfs::core::Uuid, std::vector<uint8_t>>> selection_by_node;
    const auto initial_roots = scene.getRootNodes();
    ASSERT_EQ(initial_roots.size(), 2);
    for (size_t index = 0; index < initial_roots.size(); ++index) {
        selection_by_node.emplace_back(
            scene.getNodeUuid(initial_roots[index]),
            std::vector<uint8_t>(initial_selection.begin() + static_cast<std::ptrdiff_t>(index * 2),
                                 initial_selection.begin() + static_cast<std::ptrdiff_t>((index + 1) * 2)));
    }

    scene_manager->deleteSelectedGaussians();
    EXPECT_EQ(scene.getNodeByUuid(original_uuid), nullptr);
    ASSERT_NE(scene.getNodeById(sibling_id), nullptr);
    ASSERT_NE(scene.getNodeById(sibling_id)->model, nullptr);
    EXPECT_EQ(scene.getNodeById(sibling_id)->model->size(), 2);

    const auto undo_result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_result.success) << undo_result.error;
    const auto* restored = scene.getNodeByUuid(original_uuid);
    ASSERT_NE(restored, nullptr);
    ASSERT_NE(restored->model, nullptr);
    EXPECT_EQ(restored->model->size(), 2);
    EXPECT_EQ(restored->model->means_raw().cpu().to_vector(), expected_rows);
    EXPECT_EQ(scene.getNodeById(sibling_id)->model->size(), 2);
    const auto restored_selection = selection_mask_values(scene);
    const auto restored_roots = scene.getRootNodes();
    ASSERT_EQ(restored_selection.size(), 4);
    ASSERT_EQ(restored_roots.size(), selection_by_node.size());
    for (size_t index = 0; index < restored_roots.size(); ++index) {
        const auto uuid = scene.getNodeUuid(restored_roots[index]);
        const auto expected = std::find_if(selection_by_node.begin(), selection_by_node.end(),
                                           [&uuid](const auto& entry) { return entry.first == uuid; });
        ASSERT_NE(expected, selection_by_node.end());
        EXPECT_EQ(std::vector<uint8_t>(restored_selection.begin() + static_cast<std::ptrdiff_t>(index * 2),
                                       restored_selection.begin() + static_cast<std::ptrdiff_t>((index + 1) * 2)),
                  expected->second);
    }

    const auto redo_result = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo_result.success) << redo_result.error;
    EXPECT_EQ(scene.getNodeByUuid(original_uuid), nullptr);
    ASSERT_NE(scene.getNodeById(sibling_id), nullptr);
    EXPECT_EQ(scene.getNodeById(sibling_id)->model->size(), 2);
}

TEST_F(UndoHistoryTest, PipelineDeleteRestoresThenStaleSelectionReplayFailsClosed) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("original", make_linear_test_splat(32));

    auto stale_selection = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.stroke");
    stale_selection->captureSelection();
    std::vector<uint8_t> original_selection(32, 0);
    original_selection[3] = 1;
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask(original_selection)));
    stale_selection->captureAfter();
    ASSERT_TRUE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(stale_selection)));
    scene_manager->getScene().clearSelection();

    const auto copy_id = scene_manager->getScene().addSplat("copy", make_linear_test_splat(32));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);
    const auto original_id = scene_manager->getScene().getNodeIdByName("original");
    ASSERT_NE(original_id, lfs::core::NULL_NODE);
    scene_manager->setNodeVisibility(original_id, false);

    std::vector<uint8_t> copy_selection(64, 0);
    std::fill(copy_selection.begin() + 32, copy_selection.end(), 1);
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask(copy_selection)));

    lfs::vis::op::Pipeline delete_pipeline;
    delete_pipeline.add([] { return std::make_unique<lfs::vis::op::EditDelete>(); });
    const auto delete_result = delete_pipeline.execute(*scene_manager);
    ASSERT_TRUE(delete_result.ok()) << delete_result.error;

    EXPECT_EQ(scene_manager->getScene().getNode("copy"), nullptr);

    auto undo_delete = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_delete.success) << undo_delete.error;
    auto* restored_copy = scene_manager->getScene().getNode("copy");
    ASSERT_NE(restored_copy, nullptr);
    ASSERT_NE(restored_copy->model, nullptr);
    EXPECT_FALSE(restored_copy->model->has_deleted_mask());
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()), copy_selection);

    auto undo_visibility = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_visibility.success) << undo_visibility.error;

    const auto selection_before_stale_replay =
        selection_mask_values(scene_manager->getScene());
    auto undo_stale_selection = lfs::vis::op::undoHistory().undo();
    EXPECT_FALSE(undo_stale_selection.success);
    EXPECT_NE(undo_stale_selection.error.find("topology changed"),
              std::string::npos);
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()),
              selection_before_stale_replay);
}

TEST_F(UndoHistoryTest, SceneSnapshotCompactsSparseSelectionMasks) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(16));

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.sparse");
    snapshot->captureSelection();
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})));
    snapshot->captureAfter();

    EXPECT_LT(snapshot->estimatedBytes(), 16u);

    lfs::vis::op::undoHistory().push(std::move(snapshot));
    lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(selection_mask_values(scene_manager->getScene()).empty());

    lfs::vis::op::undoHistory().redo();
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()),
              (std::vector<uint8_t>{0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
}

TEST_F(UndoHistoryTest, PushSceneSnapshotIfChangedSkipsNoOpSnapshots) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(4));

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.noop");
    snapshot->captureSelection();
    snapshot->captureAfter();

    EXPECT_FALSE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(snapshot)));
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
}

TEST_F(UndoHistoryTest, SceneSnapshotSparseSelectionRoundTripsDirectly) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(16));

    lfs::vis::op::SceneSnapshot snapshot(*scene_manager, "selection.direct");
    snapshot.captureSelection();
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})));
    snapshot.captureAfter();

    snapshot.undo();
    EXPECT_TRUE(selection_mask_values(scene_manager->getScene()).empty());

    snapshot.redo();
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()),
              (std::vector<uint8_t>{0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
}

TEST_F(UndoHistoryTest, OffloadedSceneSnapshotRestoresSelectionDuringPlayback) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(16));

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.offloaded");
    snapshot->captureSelection();
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})));
    snapshot->captureAfter();
    ASSERT_TRUE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(snapshot)));

    int value = 0;
    for (size_t i = 0; i < lfs::vis::op::UndoHistory::HOT_ENTRIES; ++i) {
        lfs::vis::op::undoHistory().push(
            std::make_unique<CountingEntry>("padding." + std::to_string(i), value, 1));
        value += 1;
    }

    const auto items = lfs::vis::op::undoHistory().undoItems();
    ASSERT_EQ(items.size(), lfs::vis::op::UndoHistory::HOT_ENTRIES + 1);
    EXPECT_EQ(items.back().metadata.label, "selection.offloaded");
    EXPECT_EQ(items.back().gpu_bytes, 0u);
    EXPECT_GT(items.back().cpu_bytes, 0u);

    const auto undo_result = lfs::vis::op::undoHistory().undoMultiple(lfs::vis::op::undoHistory().undoCount());
    EXPECT_TRUE(undo_result.success);
    EXPECT_TRUE(selection_mask_values(scene_manager->getScene()).empty());

    const auto redo_result = lfs::vis::op::undoHistory().redoMultiple(lfs::vis::op::undoHistory().redoCount());
    EXPECT_TRUE(redo_result.success);
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()),
              (std::vector<uint8_t>{0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
}

TEST_F(UndoHistoryTest, SceneSnapshotEstimatedBytesIncludeTransformMaps) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "transform.bytes");
    snapshot->captureTransforms({"model"});

    glm::mat4 transform(1.0f);
    transform[3].x = 3.0f;
    scene_manager->setNodeTransform("model", transform);
    snapshot->captureAfter();

    const size_t minimum_expected = 2 * (sizeof(glm::mat4) + std::string("model").size());
    EXPECT_GE(snapshot->estimatedBytes(), minimum_expected);
}

TEST_F(UndoHistoryTest, TransformSnapshotInvalidatesRenderWithoutPayloadUpload) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));

    lfs::vis::op::SceneSnapshot snapshot(*scene_manager, "transform.render");
    snapshot.captureTransforms({"model"});
    EXPECT_EQ(snapshot.dirtyFlags() & lfs::vis::DirtyFlag::SPLATS, 0u);
    EXPECT_EQ(snapshot.dirtyFlags() &
                  (lfs::vis::DirtyFlag::MESH | lfs::vis::DirtyFlag::OVERLAY),
              lfs::vis::DirtyFlag::MESH | lfs::vis::DirtyFlag::OVERLAY);

    snapshot.captureSelection();
    EXPECT_NE(snapshot.dirtyFlags() & lfs::vis::DirtyFlag::SELECTION, 0u);
    EXPECT_EQ(snapshot.dirtyFlags() & lfs::vis::DirtyFlag::SPLATS, 0u);

    snapshot.captureTopology();
    EXPECT_NE(snapshot.dirtyFlags() & lfs::vis::DirtyFlag::SPLATS, 0u);
}

TEST_F(UndoHistoryTest, SceneSnapshotDirtyFlagsAreIsolatedByMutationType) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));

    lfs::vis::op::SceneSnapshot selection_only(*scene_manager, "selection.only");
    selection_only.captureSelection();
    EXPECT_EQ(selection_only.dirtyFlags() & lfs::vis::DirtyFlag::SELECTION,
              lfs::vis::DirtyFlag::SELECTION);
    EXPECT_EQ(selection_only.dirtyFlags() & lfs::vis::DirtyFlag::SPLATS, 0u);

    lfs::vis::op::SceneSnapshot transform_only(*scene_manager, "transform.only");
    transform_only.captureTransforms({"model"});
    EXPECT_EQ(transform_only.dirtyFlags() & lfs::vis::DirtyFlag::SPLATS, 0u);
    EXPECT_EQ(transform_only.dirtyFlags() &
                  (lfs::vis::DirtyFlag::MESH | lfs::vis::DirtyFlag::OVERLAY),
              lfs::vis::DirtyFlag::MESH | lfs::vis::DirtyFlag::OVERLAY);

    lfs::vis::op::SceneSnapshot transform_and_topology(*scene_manager, "transform.topology");
    transform_and_topology.captureTransforms({"model"});
    transform_and_topology.captureTopology();
    EXPECT_NE(transform_and_topology.dirtyFlags() & lfs::vis::DirtyFlag::SPLATS, 0u);
}

TEST_F(UndoHistoryTest, SceneSnapshotFallsBackToDenseSelectionStorageForWideChanges) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(16));

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.dense");
    snapshot->captureSelection();
    scene_manager->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})));
    snapshot->captureAfter();

    EXPECT_EQ(snapshot->estimatedBytes(), 16u);

    lfs::vis::op::undoHistory().push(std::move(snapshot));
    lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(selection_mask_values(scene_manager->getScene()).empty());

    lfs::vis::op::undoHistory().redo();
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()),
              (std::vector<uint8_t>{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}));
}

TEST_F(UndoHistoryTest, SceneSnapshotCompactsSparseDeletedMasksAndRestoresPresence) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(16));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "delete.sparse");
    snapshot->captureTopology();
    node->model->soft_delete(make_uint8_mask({0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}).to(DataType::Bool));
    snapshot->captureAfter();

    EXPECT_LE(snapshot->estimatedBytes(),
              16u + sizeof(bool) +
                  2u * (sizeof(lfs::core::Uuid) + sizeof(bool)));

    lfs::vis::op::undoHistory().push(std::move(snapshot));
    EXPECT_TRUE(node->model->has_deleted_mask());

    lfs::vis::op::undoHistory().undo();
    EXPECT_FALSE(node->model->has_deleted_mask());

    lfs::vis::op::undoHistory().redo();
    EXPECT_TRUE(node->model->has_deleted_mask());
    EXPECT_EQ(deleted_mask_values(*node->model),
              (std::vector<bool>{false, false, false, false, false, true, false, false,
                                 false, false, false, false, false, false, false, false}));
}

TEST_F(UndoHistoryTest, SceneSnapshotInvalidatesExistingDeletedMaskOnUndoAndRedo) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    scene_manager->getScene().addSplat("model", make_linear_test_splat(16));
    auto& model = *scene_manager->getScene().getMutableNode("model")->model;
    // Training leaves a resident mask, even when no rows are currently deleted.
    model.deleted() = Tensor::zeros({16}, Device::GPU, DataType::Bool);
    const auto* mask_ptr = model.deleted().data_ptr();
    lfs::vis::op::SceneSnapshot snapshot(*scene_manager, "delete.existing_mask");
    snapshot.captureTopology();
    model.soft_delete(make_uint8_mask({0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}).to(DataType::Bool));
    model.refresh_deleted_count();
    snapshot.captureAfter();

    for (int replay = 0; replay < 3; ++replay) {
        const auto before_undo = model.deleted_mask_version();
        snapshot.undo();
        EXPECT_EQ(model.deleted().data_ptr(), mask_ptr);
        EXPECT_EQ(model.visible_count(), 16u);
        EXPECT_EQ(model.deleted_count(), 0u);
        EXPECT_GT(model.deleted_mask_version(), before_undo);

        const auto before_redo = model.deleted_mask_version();
        snapshot.redo();
        EXPECT_EQ(model.deleted().data_ptr(), mask_ptr);
        EXPECT_EQ(model.visible_count(), 15u);
        EXPECT_EQ(model.deleted_count(), 1u);
        EXPECT_GT(model.deleted_mask_version(), before_redo);
    }
}

TEST_F(UndoHistoryTest, SceneSnapshotTransformReplayUsesUuidAcrossRename) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto node_id = scene.addGroup("Transform Target");
    ASSERT_NE(node_id, lfs::core::NULL_NODE);
    const auto node_uuid = scene.getNodeUuid(node_id);
    const glm::mat4 before{1.0f};
    const glm::mat4 after = glm::translate(glm::mat4{1.0f}, {3.0f, -2.0f, 5.0f});

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "transform.uuid");
    snapshot->captureTransforms({"Transform Target"});
    scene.setNodeTransform(node_id, after);
    ASSERT_TRUE(scene.renameNode(node_id, "Renamed Transform Target"));
    snapshot->captureAfter();
    ASSERT_TRUE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(snapshot)));

    lfs::vis::op::undoHistory().undo();
    const auto* restored = scene.getNodeByUuid(node_uuid);
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->name, "Renamed Transform Target");
    EXPECT_EQ(scene.getNodeTransform(restored->id), before);

    lfs::vis::op::undoHistory().redo();
    EXPECT_EQ(scene.getNodeTransform(scene.getNodeIdByUuid(node_uuid)), after);
}

TEST_F(UndoHistoryTest, SceneSnapshotTransformReplaySurvivesPayloadGrowth) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto node_id = scene.addSplat("model", make_linear_test_splat(32));
    ASSERT_NE(node_id, lfs::core::NULL_NODE);
    const glm::mat4 before{1.0f};
    const glm::mat4 after = glm::translate(glm::mat4{1.0f}, {1.0f, 2.0f, 3.0f});

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "transform.rotate");
    snapshot->captureTransforms({"model"});
    scene.setNodeTransform(node_id, after);
    snapshot->captureAfter();
    ASSERT_TRUE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(snapshot)));

    // Densification grows the node payload without recording history.
    scene.replaceNodeModel("model", make_linear_test_splat(48));

    const auto undo = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo.success) << undo.error;
    EXPECT_EQ(scene.getNodeTransform(node_id), before);

    scene.replaceNodeModel("model", make_linear_test_splat(64));
    const auto redo = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo.success) << redo.error;
    EXPECT_EQ(scene.getNodeTransform(node_id), after);
}

TEST_F(UndoHistoryTest, TopologyProofIgnoresSequencerKeyframeNodes) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    const auto model_id = scene.addSplat("model", make_linear_test_splat(4));
    ASSERT_NE(model_id, lfs::core::NULL_NODE);
    auto before =
        lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"model"});
    ASSERT_EQ(before.size(), 1u);
    ASSERT_TRUE(scene.renameNode(model_id, "renamed"));
    auto after =
        lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"renamed"});
    ASSERT_EQ(after.size(), 1u);
    lfs::vis::op::undoHistory().push(std::make_unique<lfs::vis::op::SceneGraphMetadataEntry>(
        *scene_manager,
        "node.rename",
        std::vector<lfs::vis::op::SceneGraphNodeMetadataDiff>{lfs::vis::op::SceneGraphNodeMetadataDiff{
            .before = std::move(before.front()),
            .after = std::move(after.front()),
        }}));

    // The sequencer projects its timeline into the scene graph outside of history.
    const auto group_id = scene.addKeyframeGroup("Keyframes");
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(scene.addKeyframe("Keyframe 1", group_id, std::make_unique<lfs::core::KeyframeData>()),
              lfs::core::NULL_NODE);

    const auto undo = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo.success) << undo.error;
    ASSERT_NE(scene.getNode("model"), nullptr);
    EXPECT_EQ(scene.getNode("renamed"), nullptr);
    EXPECT_NE(scene.getNode("Keyframes"), nullptr);

    const auto redo = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo.success) << redo.error;
    EXPECT_NE(scene.getNode("renamed"), nullptr);
}

TEST_F(UndoHistoryTest, StaleUndoEntryIsDiscardedWithoutClearingOlderHistory) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto node_id = scene.addSplat("model", make_linear_test_splat(32));
    ASSERT_NE(node_id, lfs::core::NULL_NODE);
    const glm::mat4 after = glm::translate(glm::mat4{1.0f}, {1.0f, 0.0f, 0.0f});

    auto transform = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "transform.translate");
    transform->captureTransforms({"model"});
    scene.setNodeTransform(node_id, after);
    transform->captureAfter();
    ASSERT_TRUE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(transform)));

    auto selection = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.stroke");
    selection->captureSelection();
    std::vector<uint8_t> selected(32, 0);
    selected[3] = 1;
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask(selected)));
    selection->captureAfter();
    ASSERT_TRUE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(selection)));
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 2u);

    scene.replaceNodeModel("model", make_linear_test_splat(48));

    const auto stale = lfs::vis::op::undoHistory().undo();
    EXPECT_FALSE(stale.success);
    EXPECT_NE(stale.error.find("selection.stroke"), std::string::npos) << stale.error;
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoName(), "transform.translate");

    const auto undo_transform = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_transform.success) << undo_transform.error;
    EXPECT_EQ(scene.getNodeTransform(node_id), glm::mat4{1.0f});
}

TEST_F(UndoHistoryTest, SceneSnapshotTopologyReplayUsesUuidAcrossRename) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto node_id = scene.addSplat("Topology Target", make_test_splat({0.0f, 0.0f, 0.0f,
                                                                            1.0f, 0.0f, 0.0f,
                                                                            2.0f, 0.0f, 0.0f}));
    ASSERT_NE(node_id, lfs::core::NULL_NODE);
    const auto node_uuid = scene.getNodeUuid(node_id);

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "topology.uuid");
    snapshot->captureTopology();
    auto* node = scene.getNodeByUuid(node_uuid);
    ASSERT_NE(node, nullptr);
    node->model->soft_delete(make_uint8_mask({0, 1, 0}).to(DataType::Bool));
    scene.markPayloadDiverged(node_id);
    ASSERT_TRUE(scene.renameNode(node_id, "Renamed Topology Target"));
    snapshot->captureAfter();
    ASSERT_TRUE(lfs::vis::op::pushSceneSnapshotIfChanged(std::move(snapshot)));

    lfs::vis::op::undoHistory().undo();
    node = scene.getNodeByUuid(node_uuid);
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->name, "Renamed Topology Target");
    EXPECT_FALSE(node->model->has_deleted_mask());
    EXPECT_FALSE(node->payload_diverged);

    lfs::vis::op::undoHistory().redo();
    node = scene.getNodeByUuid(node_uuid);
    ASSERT_NE(node, nullptr);
    EXPECT_TRUE(node->model->has_deleted_mask());
    EXPECT_TRUE(node->payload_diverged);
}

TEST_F(UndoHistoryTest, ScopedDeleteUndoIgnoresSequencerProjectionNodes) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto parent = scene.addGroup("Parent");
    const auto projection = scene.addKeyframeGroup("Keyframes");
    const auto key = scene.addKeyframe("Keyframe 1", projection,
                                       std::make_unique<lfs::core::KeyframeData>());
    const auto nested_key = scene.addKeyframe("Nested Keyframe", parent,
                                              std::make_unique<lfs::core::KeyframeData>());
    ASSERT_NE(key, lfs::core::NULL_NODE);
    ASSERT_NE(nested_key, lfs::core::NULL_NODE);
    auto projection_uuid = scene.getNodeUuid(projection);
    auto key_uuid = scene.getNodeUuid(key);
    const auto nested_key_uuid = scene.getNodeUuid(nested_key);
    const auto sibling = scene.addGroup("Sibling", parent);
    const auto child_order = scene.getNodeById(parent)->children;
    ASSERT_EQ(child_order, (std::vector<lfs::core::NodeId>{nested_key, sibling}));
    const auto temporary = scene.addGroup("Temporary");
    const auto temporary_uuid = scene.getNodeUuid(temporary);
    const auto transform = glm::translate(glm::mat4{1.0f}, {0.1f, 0.0f, 0.0f});
    scene.setNodeTransform(temporary, transform);
    scene.setNodeVisibility(temporary, false);

    ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({temporary}, false));
    // Camera-key edits can come and go before the scene deletion is undone.
    const auto added_key = scene.addKeyframe("Added Keyframe", projection,
                                             std::make_unique<lfs::core::KeyframeData>());
    scene.removeNodeById(added_key, false);
    scene.removeNodeById(projection, false);
    const auto rebuilt_projection = scene.addKeyframeGroup("Keyframes");
    const auto rebuilt_key = scene.addKeyframe("Keyframe 1", rebuilt_projection,
                                               std::make_unique<lfs::core::KeyframeData>());
    projection_uuid = scene.getNodeUuid(rebuilt_projection);
    key_uuid = scene.getNodeUuid(rebuilt_key);
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto undo = lfs::vis::op::undoHistory().undo();
        ASSERT_TRUE(undo.success) << undo.error;
        const auto* restored = scene.getNodeByUuid(temporary_uuid);
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(scene.getNodeTransform(restored->id), transform);
        EXPECT_FALSE(restored->visible);
        ASSERT_NE(scene.getNodeByUuid(projection_uuid), nullptr);
        ASSERT_NE(scene.getNodeByUuid(key_uuid), nullptr);
        ASSERT_NE(scene.getNodeByUuid(nested_key_uuid), nullptr);
        EXPECT_EQ(scene.getNodeById(parent)->children, child_order);
        const auto redo = lfs::vis::op::undoHistory().redo();
        ASSERT_TRUE(redo.success) << redo.error;
        EXPECT_EQ(scene.getNodeByUuid(temporary_uuid), nullptr);
        EXPECT_NE(scene.getNodeByUuid(key_uuid), nullptr);
        EXPECT_NE(scene.getNodeByUuid(nested_key_uuid), nullptr);
        EXPECT_EQ(scene.getNodeById(parent)->children, child_order);
    }
}

TEST_F(UndoHistoryTest, ScopedDeleteUndoStillRejectsMissingSceneNodes) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto retained = scene.addGroup("Retained");
    const auto temporary = scene.addGroup("Temporary");
    const auto temporary_uuid = scene.getNodeUuid(temporary);
    ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({temporary}, false));
    scene.removeNodeById(retained, false);
    const auto undo = lfs::vis::op::undoHistory().undo();
    EXPECT_FALSE(undo.success);
    EXPECT_NE(undo.error.find("missing scoped node"), std::string::npos);
    EXPECT_EQ(scene.getNodeByUuid(temporary_uuid), nullptr);
}

TEST_F(UndoHistoryTest, UuidKeyedPlyPathAndTrainingBindingSurviveRenameDeleteUndo) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto model_id = scene.addSplat("Model", make_test_splat({0.0f, 0.0f, 0.0f}));
    ASSERT_NE(model_id, lfs::core::NULL_NODE);
    ASSERT_NE(scene.addGroup("Keeper"), lfs::core::NULL_NODE);
    const auto model_uuid = scene.getNodeUuid(model_id);
    const std::filesystem::path source_path = "history-model.ply";
    scene_manager->setPlyPath(model_uuid, source_path);
    scene.setTrainingModelNode(model_id);
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    ASSERT_TRUE(scene_manager->renamePLY("Model", "Renamed Model"));
    scene_manager->removePLY("Renamed Model");
    ASSERT_EQ(scene.getNodeByUuid(model_uuid), nullptr);
    EXPECT_TRUE(scene.getTrainingModelNodeUuid().is_nil());
    EXPECT_FALSE(scene_manager->getPlyPath(model_uuid).has_value());

    lfs::vis::op::undoHistory().undo();
    const auto* restored = scene.getNodeByUuid(model_uuid);
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->name, "Renamed Model");
    EXPECT_EQ(scene.getTrainingModelNodeUuid(), model_uuid);
    EXPECT_EQ(scene.getTrainingModelNodeId(), restored->id);
    EXPECT_EQ(scene.getTrainingModel(), restored->model.get());
    ASSERT_TRUE(scene_manager->getPlyPath(model_uuid).has_value());
    EXPECT_EQ(*scene_manager->getPlyPath(model_uuid), source_path);
}

TEST_F(UndoHistoryTest, SceneResetClearsHistory) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    int value = 0;
    lfs::vis::op::undoHistory().push(std::make_unique<CountingEntry>("before.clear", value, 1));
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);

    EXPECT_TRUE(scene_manager->clear());

    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    EXPECT_EQ(lfs::vis::op::undoHistory().redoCount(), 0u);
}

TEST_F(UndoHistoryTest, DeleteUndoRedoUndoPreservesNodeUuid) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    ASSERT_NE(scene.addGroup("sentinel"), lfs::core::NULL_NODE);
    const auto original_id = scene.addGroup("A");
    ASSERT_NE(original_id, lfs::core::NULL_NODE);
    const auto uuid = scene.getNodeUuid(original_id);
    ASSERT_FALSE(uuid.is_nil());
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager->removePLY("A");
    EXPECT_EQ(scene.getNodeIdByUuid(uuid), lfs::core::NULL_NODE);

    auto result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(result.success) << result.error;
    const auto first_restored_id = scene.getNodeIdByUuid(uuid);
    ASSERT_NE(first_restored_id, lfs::core::NULL_NODE);
    EXPECT_EQ(scene.getNodeByUuid(uuid)->uuid, uuid);

    result = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(scene.getNodeIdByUuid(uuid), lfs::core::NULL_NODE);

    result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(result.success) << result.error;
    const auto second_restored_id = scene.getNodeIdByUuid(uuid);
    ASSERT_NE(second_restored_id, lfs::core::NULL_NODE);
    EXPECT_NE(first_restored_id, second_restored_id);
    EXPECT_EQ(scene.getNodeByUuid(uuid)->uuid, uuid);
}

TEST_F(UndoHistoryTest, UndoDeleteRestoresUnloadedPayloadForHydration) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    for (const auto type : {lfs::core::NodeType::SPLAT,
                            lfs::core::NodeType::POINTCLOUD,
                            lfs::core::NodeType::MESH}) {
        SCOPED_TRACE(static_cast<int>(type));
        const auto uuid = lfs::core::generate_uuid_v4();
        const auto id = scene.restoreNodeWithUuid(lfs::core::Scene::RestoreNodeDesc{
            .uuid = uuid,
            .type = type,
            .name = "Pending " + std::to_string(static_cast<int>(type)),
            .payload_hydration = lfs::core::PayloadHydrationState::Unloaded,
        });
        ASSERT_NE(id, lfs::core::NULL_NODE);
        ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({id}, false));

        const auto undone = lfs::vis::op::undoHistory().undo();
        ASSERT_TRUE(undone.success) << undone.error;
        const auto* restored = scene.getNodeByUuid(uuid);
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored->payload_hydration,
                  lfs::core::PayloadHydrationState::Unloaded);
        const auto redone = lfs::vis::op::undoHistory().redo();
        ASSERT_TRUE(redone.success) << redone.error;
        EXPECT_EQ(scene.getNodeByUuid(uuid), nullptr);
    }
}

TEST_F(UndoHistoryTest, UndoDeleteFailsClosedWhenDeletedNameWasReused) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    ASSERT_NE(scene.addGroup("sentinel"), lfs::core::NULL_NODE);
    const auto a_id = scene.addGroup("A");
    ASSERT_NE(a_id, lfs::core::NULL_NODE);
    const auto a_uuid = scene.getNodeUuid(a_id);
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager->removePLY("A");
    ASSERT_EQ(scene.getNodeIdByUuid(a_uuid), lfs::core::NULL_NODE);

    const auto b_id = scene.addGroup("A");
    ASSERT_NE(b_id, lfs::core::NULL_NODE);
    const auto b_uuid = scene.getNodeUuid(b_id);

    const auto result = lfs::vis::op::undoHistory().undo();
    EXPECT_FALSE(result.success);
    EXPECT_NE(result.error.find("topology changed"), std::string::npos);
    EXPECT_EQ(scene.getNodeByUuid(a_uuid), nullptr);

    const auto* untouched_b = scene.getNodeById(b_id);
    ASSERT_NE(untouched_b, nullptr);
    EXPECT_EQ(untouched_b->name, "A");
    EXPECT_EQ(untouched_b->uuid, b_uuid);
    EXPECT_EQ(scene.getNodeIdByUuid(b_uuid), b_id);
}

TEST_F(UndoHistoryTest, SceneGraphPrevalidationRejectsMidTreeMissingPayloadBeforeRemoval) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    const auto root_id = scene.addGroup("root");
    const auto first_id = scene.addSplat("first", make_linear_test_splat(1), root_id);
    const auto second_id = scene.addSplat("second", make_linear_test_splat(1), root_id);
    ASSERT_NE(root_id, lfs::core::NULL_NODE);
    ASSERT_NE(first_id, lfs::core::NULL_NODE);
    ASSERT_NE(second_id, lfs::core::NULL_NODE);

    const auto root_uuid = scene.getNodeUuid(root_id);
    const auto first_uuid = scene.getNodeUuid(first_id);
    const auto second_uuid = scene.getNodeUuid(second_id);
    const auto options = lfs::vis::op::SceneGraphCaptureOptions{
        .mode = lfs::vis::op::SceneGraphCaptureMode::FULL,
        .include_selected_nodes = false,
        .include_scene_context = false,
    };
    auto desired = lfs::vis::op::SceneGraphPatchEntry::captureState(
        *scene_manager, {"root"}, options);
    ASSERT_EQ(desired.roots.size(), 1u);
    ASSERT_EQ(desired.roots.front().children.size(), 2u);
    desired.roots.front().children[1].type = lfs::core::NodeType::POINTCLOUD;
    desired.roots.front().children[1].model.reset();
    desired.roots.front().children[1].point_cloud.reset();

    lfs::vis::op::SceneGraphPatchEntry entry(
        *scene_manager,
        "corrupt snapshot",
        std::move(desired),
        lfs::vis::op::SceneGraphStateSnapshot{});

    EXPECT_THROW(entry.undo(), lfs::vis::op::HistoryCorruptionError);

    EXPECT_EQ(scene.getNodeCount(), 3u);
    EXPECT_EQ(scene.getNodeIdByUuid(root_uuid), root_id);
    EXPECT_EQ(scene.getNodeIdByUuid(first_uuid), first_id);
    EXPECT_EQ(scene.getNodeIdByUuid(second_uuid), second_id);
    ASSERT_NE(scene.getNodeById(root_id), nullptr);
    EXPECT_EQ(scene.getNodeById(root_id)->children,
              (std::vector<lfs::core::NodeId>{first_id, second_id}));
}

TEST_F(UndoHistoryTest, TopologyUndoRefillsNodeSelectionByUuid) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    ASSERT_NE(scene.addGroup("sentinel"), lfs::core::NULL_NODE);
    const auto parent_id = scene.addGroup("parent");
    const auto child_id = scene.addGroup("child", parent_id);
    ASSERT_NE(parent_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_id, lfs::core::NULL_NODE);
    const auto parent_uuid = scene.getNodeUuid(parent_id);
    const auto child_uuid = scene.getNodeUuid(child_id);
    scene_manager->selectNodesById({parent_id, child_id});
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager->removePLY("parent");
    EXPECT_FALSE(scene_manager->hasSelectedNode());

    const auto result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(result.success) << result.error;

    const auto restored_parent_id = scene.getNodeIdByUuid(parent_uuid);
    const auto restored_child_id = scene.getNodeIdByUuid(child_uuid);
    ASSERT_NE(restored_parent_id, lfs::core::NULL_NODE);
    ASSERT_NE(restored_child_id, lfs::core::NULL_NODE);
    EXPECT_NE(restored_parent_id, parent_id);
    EXPECT_NE(restored_child_id, child_id);
    EXPECT_EQ(scene.getNodeById(restored_child_id)->parent_id, restored_parent_id);
    EXPECT_TRUE(scene_manager->selectionState().isNodeSelected(restored_parent_id));
    EXPECT_TRUE(scene_manager->selectionState().isNodeSelected(restored_child_id));
    EXPECT_FALSE(scene_manager->selectionState().isNodeSelected(parent_id));
    EXPECT_FALSE(scene_manager->selectionState().isNodeSelected(child_id));
}

TEST_F(UndoHistoryTest, TopologyUndoRestoresPerNodeSelectionSlicesAndPreservesOtherRanges) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    const auto first_id = scene.addSplat("First", make_linear_test_splat(2));
    const auto second_id = scene.addSplat("Second", make_linear_test_splat(2));
    const auto hidden_id = scene.addSplat("Hidden", make_linear_test_splat(2));
    ASSERT_NE(first_id, lfs::core::NULL_NODE);
    ASSERT_NE(second_id, lfs::core::NULL_NODE);
    ASSERT_NE(hidden_id, lfs::core::NULL_NODE);
    const auto first_uuid = scene.getNodeUuid(first_id);
    const auto hidden_uuid = scene.getNodeUuid(hidden_id);
    scene.setNodeVisibility(hidden_id, false);
    scene.setSelectionMask(std::make_shared<Tensor>(
        make_uint8_mask({1, 0, 0, 0, 0, 3})));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager->removePLY("First");
    EXPECT_EQ(scene.getNodeIdByUuid(first_uuid), lfs::core::NULL_NODE);
    EXPECT_EQ(selection_mask_values(scene),
              (std::vector<uint8_t>{0, 0, 0, 3}));

    const auto result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(result.success) << result.error;

    const auto restored_first_id = scene.getNodeIdByUuid(first_uuid);
    ASSERT_NE(restored_first_id, lfs::core::NULL_NODE);
    EXPECT_NE(restored_first_id, first_id);
    EXPECT_EQ(selection_mask_values(scene),
              (std::vector<uint8_t>{0, 0, 0, 3, 1, 0}));

    const auto slices = scene.capturePerNodeSelectionSlices();
    ASSERT_TRUE(slices.contains(first_uuid));
    ASSERT_TRUE(slices.contains(hidden_uuid));
    EXPECT_EQ(slices.at(first_uuid).cpu().to_vector_uint8(),
              (std::vector<uint8_t>{1, 0}));
    EXPECT_EQ(slices.at(hidden_uuid).cpu().to_vector_uint8(),
              (std::vector<uint8_t>{0, 3}));
}

TEST_F(UndoHistoryTest, TopologyUndoAfterModelSwapRestoresSnapshotSelectionSlice) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    const auto model_id = scene.addSplat("Model", make_linear_test_splat(3));
    ASSERT_NE(model_id, lfs::core::NULL_NODE);
    const auto model_uuid = scene.getNodeUuid(model_id);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, 0, 2})));

    const auto options = lfs::vis::op::SceneGraphCaptureOptions{
        .mode = lfs::vis::op::SceneGraphCaptureMode::FULL,
        .include_selected_nodes = false,
        .include_scene_context = false,
    };
    auto before = lfs::vis::op::SceneGraphPatchEntry::captureState(
        *scene_manager, {"Model"}, options);

    auto previous = scene.swapNodeModel("Model", make_linear_test_splat(5));
    ASSERT_NE(previous, nullptr);
    scene.setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 4, 0, 5, 0})));
    auto after = lfs::vis::op::SceneGraphPatchEntry::captureState(
        *scene_manager, {"Model"}, options);

    lfs::vis::op::SceneGraphPatchEntry entry(
        *scene_manager, "swap topology", std::move(before), std::move(after));
    EXPECT_NO_THROW(entry.undo());

    const auto* restored = scene.getNodeByUuid(model_uuid);
    ASSERT_NE(restored, nullptr);
    ASSERT_NE(restored->model, nullptr);
    EXPECT_EQ(restored->model->size(), 3);
    EXPECT_EQ(selection_mask_values(scene),
              (std::vector<uint8_t>{1, 0, 2}));
}

TEST_F(UndoHistoryTest, SceneGraphPatchEntryRejectsTopologyChangedReplayBeforeMutation) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    ASSERT_NE(scene.addSplat("Model", make_linear_test_splat(1)),
              lfs::core::NULL_NODE);
    const auto options = lfs::vis::op::SceneGraphCaptureOptions{
        .mode = lfs::vis::op::SceneGraphCaptureMode::FULL,
        .include_selected_nodes = false,
        .include_scene_context = false,
    };
    auto before = lfs::vis::op::SceneGraphPatchEntry::captureState(
        *scene_manager, {"Model"}, options);
    const auto after_transform =
        glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, 4.0f, 5.0f));
    scene_manager->setNodeTransform("Model", after_transform);
    auto after = lfs::vis::op::SceneGraphPatchEntry::captureState(
        *scene_manager, {"Model"}, options);

    lfs::vis::op::SceneGraphPatchEntry entry(
        *scene_manager,
        "transform.change",
        std::move(before),
        std::move(after));
    ASSERT_NE(scene.addGroup("unexpected"), lfs::core::NULL_NODE);

    EXPECT_THROW(entry.undo(), lfs::vis::op::HistoryCorruptionError);
    EXPECT_EQ(scene_manager->getNodeTransform("Model"), after_transform);
}

TEST_F(UndoHistoryTest, DuplicateSelectedNodeClonesSliceUnderNewUuid) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    const auto source_id = scene.addSplat("Model", make_linear_test_splat(3));
    ASSERT_NE(source_id, lfs::core::NULL_NODE);
    const auto source_uuid = scene.getNodeUuid(source_id);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({0, 6, 0})));

    const std::string duplicate_name = scene_manager->duplicateNodeTree("Model");
    ASSERT_FALSE(duplicate_name.empty());
    const auto* duplicate = scene.getNode(duplicate_name);
    ASSERT_NE(duplicate, nullptr);
    const auto duplicate_uuid = duplicate->uuid;
    EXPECT_NE(duplicate_uuid, source_uuid);
    EXPECT_EQ(selection_mask_values(scene),
              (std::vector<uint8_t>{0, 6, 0, 0, 6, 0}));

    auto slices = scene.capturePerNodeSelectionSlices();
    ASSERT_TRUE(slices.contains(source_uuid));
    ASSERT_TRUE(slices.contains(duplicate_uuid));
    EXPECT_EQ(slices.at(source_uuid).cpu().to_vector_uint8(),
              slices.at(duplicate_uuid).cpu().to_vector_uint8());

    auto result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(scene.getNodeByUuid(duplicate_uuid), nullptr);
    EXPECT_EQ(selection_mask_values(scene),
              (std::vector<uint8_t>{0, 6, 0}));

    result = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(result.success) << result.error;
    ASSERT_NE(scene.getNodeByUuid(duplicate_uuid), nullptr);
    EXPECT_EQ(selection_mask_values(scene),
              (std::vector<uint8_t>{0, 6, 0, 0, 6, 0}));
}

TEST_F(UndoHistoryTest, DuplicateCompactsLabeledSliceWithLiveRows) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto source = scene.addSplat("Source", make_linear_test_splat(8));
    const auto other = scene.addSplat("Other", make_linear_test_splat(2));
    scene.getNodeById(source)->model->soft_delete(make_uint8_mask({1, 0, 1, 0, 0, 1, 0, 0}).to(lfs::core::DataType::Bool));
    scene.notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({0, 6, 0, 0, 9, 0, 0, 3, 0, 7})));
    const auto before = selection_mask_values(scene);
    const auto source_uuid = scene.getNodeUuid(source);
    const auto other_uuid = scene.getNodeUuid(other);
    const auto name = scene_manager->duplicateNodeTree("Source");
    ASSERT_FALSE(name.empty());
    const auto* copy = scene.getNode(name);
    ASSERT_NE(copy, nullptr);
    const auto copy_uuid = copy->uuid;
    ASSERT_EQ(copy->model->size(), 5u);
    auto slices = scene.capturePerNodeSelectionSlices();
    EXPECT_EQ(slices.at(source_uuid).cpu().to_vector_uint8(), (std::vector<uint8_t>{0, 6, 0, 0, 9, 0, 0, 3}));
    EXPECT_EQ(slices.at(other_uuid).cpu().to_vector_uint8(), (std::vector<uint8_t>{0, 7}));
    EXPECT_EQ(slices.at(copy_uuid).cpu().to_vector_uint8(), (std::vector<uint8_t>{6, 0, 9, 0, 3}));
    const auto after = selection_mask_values(scene);
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(selection_mask_values(scene), before);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_EQ(selection_mask_values(scene), after);
    ASSERT_TRUE(scene_manager->cutSelectedGaussians());
    EXPECT_EQ(scene.getNodeByUuid(source_uuid)->model->deleted().cpu().to_vector_bool(),
              (std::vector<bool>{true, true, true, false, true, true, false, true}));
    EXPECT_EQ(scene.getNodeByUuid(copy_uuid)->model->deleted().cpu().to_vector_bool(),
              (std::vector<bool>{true, false, true, false, true}));
    EXPECT_EQ(scene.getNodeByUuid(other_uuid)->model->deleted().cpu().to_vector_bool(),
              (std::vector<bool>{false, true}));
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(selection_mask_values(scene), after);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_EQ(scene.getNodeByUuid(copy_uuid)->model->visible_count(), 2u);
}

TEST_F(UndoHistoryTest, SceneGraphPatchPayloadCaptureIsOperationScoped) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const auto payload_bytes = [](const lfs::core::SplatData& model) {
        return model.means_raw().bytes() + model.sh0_raw().bytes() + model.shN_raw().bytes() +
               model.scaling_raw().bytes() + model.rotation_raw().bytes() + model.opacity_raw().bytes() +
               (model.has_deleted_mask() ? model.deleted().bytes() : 0u) +
               (model._densification_info.is_valid() ? model._densification_info.bytes() : 0u);
    };

    const auto graph_signature = [&] {
        std::vector<std::string> result;
        const auto visit = [&](const auto& self, const lfs::core::NodeId id) -> void {
            const auto* node = scene.getNodeById(id);
            if (!node) {
                return;
            }
            const auto parent_uuid = node->parent_id == lfs::core::NULL_NODE
                                         ? lfs::core::Uuid{}
                                         : scene.getNodeUuid(node->parent_id);
            std::string row = node->uuid.to_string() + "|" + parent_uuid.to_string() + "|" + node->name + "|" +
                              std::to_string(static_cast<int>(node->type)) + "|";
            if (node->model) {
                const auto means = node->model->means_raw().cpu().to_vector();
                row += std::to_string(node->model->size()) + "|";
                if (!means.empty()) {
                    row += std::to_string(means.front()) + "|" + std::to_string(means[means.size() - 3]);
                }
                if (node->model->has_deleted_mask()) {
                    row += "|" + std::to_string(node->model->deleted().count_nonzero());
                }
            }
            result.push_back(std::move(row));
            for (const auto child_id : node->children) {
                self(self, child_id);
            }
        };
        for (const auto root_id : scene.getRootNodes()) {
            visit(visit, root_id);
        }
        return result;
    };

    const auto check_round_trip = [&](const std::vector<std::string>& before,
                                      const std::vector<std::string>& after) {
        auto result = lfs::vis::op::undoHistory().undo();
        ASSERT_TRUE(result.success) << result.error;
        EXPECT_EQ(graph_signature(), before);
        result = lfs::vis::op::undoHistory().redo();
        ASSERT_TRUE(result.success) << result.error;
        EXPECT_EQ(graph_signature(), after);
        result = lfs::vis::op::undoHistory().undo();
        ASSERT_TRUE(result.success) << result.error;
        EXPECT_EQ(graph_signature(), before);
        result = lfs::vis::op::undoHistory().redo();
        ASSERT_TRUE(result.success) << result.error;
    };

    std::vector<lfs::core::NodeId> node_ids;
    node_ids.reserve(10);
    for (int i = 0; i < 10; ++i) {
        const auto id = scene.addSplat("model_" + std::to_string(i), make_linear_test_splat(10000));
        ASSERT_NE(id, lfs::core::NULL_NODE);
        node_ids.push_back(id);
    }

    const auto empty_group = scene.addGroup("empty_group");
    ASSERT_NE(empty_group, lfs::core::NULL_NODE);
    const auto empty_group_before = graph_signature();
    ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({empty_group}, false));
    const auto empty_group_after = graph_signature();
    ASSERT_EQ(lfs::vis::op::undoHistory().undoItems().back().metadata.label, "Delete Nodes");
    EXPECT_LT(lfs::vis::op::undoHistory().undoItems().back().estimated_bytes, 64u * 1024u);
    check_round_trip(empty_group_before, empty_group_after);

    const auto* deleted_node = scene.getNodeById(node_ids.front());
    ASSERT_NE(deleted_node, nullptr);
    ASSERT_NE(deleted_node->model, nullptr);
    const size_t deleted_payload_bytes = payload_bytes(*deleted_node->model);
    const auto delete_before = graph_signature();
    ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({node_ids.front()}, false));
    const auto delete_after = graph_signature();
    EXPECT_LE(lfs::vis::op::undoHistory().undoItems().back().estimated_bytes,
              deleted_payload_bytes * 3 / 2);
    check_round_trip(delete_before, delete_after);

    const auto* duplicate_source = scene.getNodeById(node_ids[1]);
    ASSERT_NE(duplicate_source, nullptr);
    ASSERT_NE(duplicate_source->model, nullptr);
    const size_t duplicate_payload_bytes = payload_bytes(*duplicate_source->model);
    const auto duplicate_before = graph_signature();
    ASSERT_FALSE(scene_manager->duplicateNodeTree(node_ids[1]).empty());
    const auto duplicate_after = graph_signature();
    EXPECT_LE(lfs::vis::op::undoHistory().undoItems().back().estimated_bytes,
              duplicate_payload_bytes * 3 / 2);
    check_round_trip(duplicate_before, duplicate_after);

    const auto group_before = graph_signature();
    ASSERT_TRUE(scene_manager->groupNodes({node_ids[2], node_ids[3]}));
    const auto group_after = graph_signature();
    EXPECT_LT(lfs::vis::op::undoHistory().undoItems().back().estimated_bytes, 64u * 1024u);
    check_round_trip(group_before, group_after);

    const auto grouped_id = [&] {
        for (const auto* node : scene.getNodes()) {
            if (node && node->type == lfs::core::NodeType::GROUP &&
                std::ranges::find(node->children, node_ids[2]) != node->children.end()) {
                return node->id;
            }
        }
        return lfs::core::NULL_NODE;
    }();
    ASSERT_NE(grouped_id, lfs::core::NULL_NODE);
    const auto ungroup_before = graph_signature();
    ASSERT_TRUE(scene_manager->ungroupNode(grouped_id));
    const auto ungroup_after = graph_signature();
    EXPECT_LT(lfs::vis::op::undoHistory().undoItems().back().estimated_bytes, 64u * 1024u);
    check_round_trip(ungroup_before, ungroup_after);

    const auto target_group = scene.addGroup("target_group");
    ASSERT_NE(target_group, lfs::core::NULL_NODE);
    const auto move_before = graph_signature();
    ASSERT_TRUE(scene_manager->moveNodes({node_ids[4]}, target_group, -1));
    const auto move_after = graph_signature();
    EXPECT_LT(lfs::vis::op::undoHistory().undoItems().back().estimated_bytes, 64u * 1024u);
    check_round_trip(move_before, move_after);
}

TEST_F(UndoHistoryTest, DeletingLastNodeRemainsUndoable) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_test_splat({0.0f, 0.0f, 0.0f}));
    scene_manager->getScene().markPayloadDiverged(scene_manager->getScene().getNodeIdByName("model"));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager->removePLY("model");

    EXPECT_EQ(scene_manager->getScene().getNodeCount(), 0u);
    EXPECT_EQ(scene_manager->getContentType(), lfs::vis::SceneManager::ContentType::Empty);
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);

    lfs::vis::op::undoHistory().undo();
    const auto* restored = scene_manager->getScene().getNode("model");
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->payload_diverged);
    EXPECT_EQ(scene_manager->getContentType(), lfs::vis::SceneManager::ContentType::SplatFiles);

    lfs::vis::op::undoHistory().redo();
    EXPECT_EQ(scene_manager->getScene().getNode("model"), nullptr);
    EXPECT_EQ(scene_manager->getContentType(), lfs::vis::SceneManager::ContentType::Empty);
}

TEST_F(UndoHistoryTest, DeleteKeepChildrenRestoresHierarchyOnUndo) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    const auto group_id = scene_manager->getScene().addGroup("group");
    scene_manager->getScene().addSplat("child", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager->removePLY("group", true);

    EXPECT_EQ(scene_manager->getScene().getNode("group"), nullptr);
    const auto* child = scene_manager->getScene().getNode("child");
    ASSERT_NE(child, nullptr);
    EXPECT_EQ(child->parent_id, lfs::core::NULL_NODE);

    lfs::vis::op::undoHistory().undo();
    const auto* restored_group = scene_manager->getScene().getNode("group");
    child = scene_manager->getScene().getNode("child");
    ASSERT_NE(restored_group, nullptr);
    ASSERT_NE(child, nullptr);
    EXPECT_EQ(child->parent_id, restored_group->id);

    lfs::vis::op::undoHistory().redo();
    EXPECT_EQ(scene_manager->getScene().getNode("group"), nullptr);
    child = scene_manager->getScene().getNode("child");
    ASSERT_NE(child, nullptr);
    EXPECT_EQ(child->parent_id, lfs::core::NULL_NODE);
}

TEST_F(UndoHistoryTest, MergeGroupNodeHandlesNameReferenceFromGroupNode) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto group_id = scene.addGroup("group");
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat(
        "child_b",
        make_test_splat({
            1.0f,
            0.0f,
            0.0f,
            2.0f,
            0.0f,
            0.0f,
        }),
        group_id);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const auto* group = scene.getNodeById(group_id);
    ASSERT_NE(group, nullptr);

    const auto merged_name = scene_manager->mergeGroupNode(group->name);

    EXPECT_EQ(merged_name, "group");
    const auto* merged = scene.getNode("group");
    ASSERT_NE(merged, nullptr);
    EXPECT_EQ(merged->type, lfs::core::NodeType::SPLAT);
    EXPECT_EQ(scene.getNodeById(child_a_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_b_id), nullptr);
    EXPECT_EQ(merged->gaussian_count.load(std::memory_order_acquire), 3u);
    EXPECT_EQ(scene.getTotalGaussianCount(), 3u);
}

TEST_F(UndoHistoryTest, MergeGroupHonorsTrainingRemovalPolicy) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    auto trainer_manager = std::make_unique<lfs::vis::TrainerManager>();
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());
    lfs::vis::services().set(trainer_manager.get());
    auto& scene = scene_manager->getScene();
    const auto group = scene.addGroup("group");
    const auto model = scene.addSplat("model", make_test_splat({0.f, 0.f, 0.f}), group);
    const auto cameras = scene.addCameraGroup("cameras", lfs::core::NULL_NODE, 1);
    scene.addCamera("image.png", cameras, make_test_camera("image.png", 1));
    scene.setTrainingModelNode(model);
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::Dataset);
    trainer_manager->setScene(&scene);
    trainer_manager->setTrainerFromCheckpoint(std::make_unique<lfs::training::Trainer>(scene), 0);
    ASSERT_FALSE(trainer_manager->canPerform(lfs::vis::TrainingAction::DeleteTrainingNode));
    EXPECT_TRUE(scene_manager->mergeGroupNode(group).empty());
    EXPECT_NE(scene.getNodeById(group), nullptr);
    EXPECT_NE(scene.getNodeById(model), nullptr);
    EXPECT_EQ(scene.getTrainingModelNodeId(), model);
    EXPECT_FALSE(lfs::vis::op::undoHistory().canUndo());
}

TEST_F(UndoHistoryTest, DeleteResultHonorsTrainingRemovalPolicy) {
    LFS_CUDA_BACKEND_OR_RETURN();
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    auto trainer_manager = std::make_unique<lfs::vis::TrainerManager>();
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());
    lfs::vis::services().set(trainer_manager.get());

    auto& scene = scene_manager->getScene();
    const auto root_id = scene.addGroup("root");
    const auto model_id = scene.addSplat("Model", make_test_splat({0.0f, 0.0f, 0.0f}), root_id);
    const auto unrelated_id = scene.addSplat("unrelated", make_test_splat({1.0f, 0.0f, 0.0f}));
    const auto cameras_id = scene.addGroup("Cameras");
    const auto train_group_id = scene.addCameraGroup("Training", cameras_id, 1);
    const auto val_group_id = scene.addCameraGroup("Validation", cameras_id, 1);
    const auto train_camera_id =
        scene.addCamera("train.png", train_group_id, make_test_camera("train.png", 1));
    const auto val_camera_id =
        scene.addCamera("val.png", val_group_id, make_test_camera("val.png", 2));
    scene.setCameraTrainingEnabled(val_camera_id, false);
    scene.setTrainingModelNode("Model");
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::Dataset);

    trainer_manager->setScene(&scene);
    trainer_manager->setTrainerFromCheckpoint(std::make_unique<lfs::training::Trainer>(scene), 0);
    ASSERT_FALSE(trainer_manager->canPerform(lfs::vis::TrainingAction::DeleteTrainingNode));

    const auto model_result = scene_manager->removePLYWithResult("Model");
    EXPECT_FALSE(model_result);
    EXPECT_NE(scene.getNodeById(model_id), nullptr);

    const auto ancestor_result = scene_manager->canRemoveNode(root_id);
    EXPECT_FALSE(ancestor_result);
    EXPECT_NE(scene.getNodeById(root_id), nullptr);

    const auto training_camera_result = scene_manager->removeNodeWithResult(train_camera_id);
    EXPECT_FALSE(training_camera_result);
    EXPECT_NE(scene.getNodeById(train_camera_id), nullptr);

    const auto validation_camera_result = scene_manager->removeNodeWithResult(val_camera_id);
    EXPECT_TRUE(validation_camera_result);
    EXPECT_EQ(scene.getNodeById(val_camera_id), nullptr);

    const auto unrelated_result = scene_manager->removeNodeWithResult(unrelated_id);
    EXPECT_TRUE(unrelated_result);
    EXPECT_EQ(scene.getNodeById(unrelated_id), nullptr);
}

TEST_F(UndoHistoryTest, TransientTrainingModelRemovalLeavesTrainerAndHistoryAlone) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    auto trainer_manager = std::make_unique<lfs::vis::TrainerManager>();
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());
    lfs::vis::services().set(trainer_manager.get());

    auto& scene = scene_manager->getScene();
    const auto model_id = scene.addSplat("Model", make_test_splat({0.0f, 0.0f, 0.0f}));
    const auto preview_id = scene.addSplat("Preview", make_test_splat({1.0f, 0.0f, 0.0f}));
    scene.getMutableNode("Preview")->transient = true;
    const auto cameras_id = scene.addGroup("Cameras");
    const auto train_group_id = scene.addCameraGroup("Training", cameras_id, 1);
    scene.addCamera("train.png", train_group_id, make_test_camera("train.png", 1));
    scene.setTrainingModelNode("Preview");
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::Dataset);

    trainer_manager->setScene(&scene);
    trainer_manager->setTrainerFromCheckpoint(std::make_unique<lfs::training::Trainer>(scene), 0);
    ASSERT_FALSE(trainer_manager->canPerform(lfs::vis::TrainingAction::DeleteTrainingNode));

    // A transient preview bound as the training model is not the trainer's
    // model: removing it keeps the trainer, clears the binding, and leaves
    // nothing to undo.
    ASSERT_TRUE(scene_manager->removePLYWithResult("Preview"));
    EXPECT_EQ(scene.getNodeById(preview_id), nullptr);
    EXPECT_TRUE(scene.getTrainingModelNodeUuid().is_nil());
    EXPECT_TRUE(trainer_manager->hasTrainer());
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);

    // Nor does removing a node above it.
    const auto group_id = scene.addGroup("Previews");
    scene.addSplat("Nested preview", make_test_splat({2.0f, 0.0f, 0.0f}), group_id);
    scene.getMutableNode("Nested preview")->transient = true;
    scene.setTrainingModelNode("Nested preview");
    ASSERT_TRUE(scene_manager->removePLYWithResult("Previews"));
    EXPECT_EQ(scene.getNodeById(group_id), nullptr);
    EXPECT_TRUE(trainer_manager->hasTrainer());

    scene.setTrainingModelNode("Model");
    EXPECT_FALSE(scene_manager->removePLYWithResult("Model"));
    EXPECT_NE(scene.getNodeById(model_id), nullptr);
}

TEST_F(UndoHistoryTest, TransientNodeKeepsItsFlagThroughUndoOfItsParentsRemoval) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto group_id = scene.addGroup("previews");
    scene.addSplat("preview", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    scene.getMutableNode("preview")->transient = true;
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    // The group is part of the document, so removing it is recorded together
    // with its transient child, which comes back still transient.
    scene_manager->removePLY("previews");
    EXPECT_EQ(scene.getNode("preview"), nullptr);
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    lfs::vis::op::undoHistory().undo();
    const auto* restored = scene.getNode("preview");
    ASSERT_NE(restored, nullptr);
    EXPECT_TRUE(restored->transient);

    // Removing the transient leaf on its own records nothing.
    scene_manager->removePLY("preview");
    EXPECT_EQ(scene.getNode("preview"), nullptr);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
}

TEST_F(UndoHistoryTest, TransientNodesStayOutOfOtherHistory) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    scene.addSplat("kept", make_test_splat({0.0f, 0.0f, 0.0f}));
    scene.addSplat("removed", make_test_splat({1.0f, 0.0f, 0.0f}));
    scene.addSplat("deleted", make_test_splat({2.0f, 0.0f, 0.0f}));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    // A single removal checks the whole scene before it is undone, and a
    // batch removal restores the whole root list.
    scene_manager->removePLY("removed");
    ASSERT_TRUE(scene_manager->removeNodesWithResult({"deleted"}, false));
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 2u);

    // Previews come, get renamed and go (here through the scene panel's batch
    // removal) without history, and the earlier entries still replay.
    scene.addSplat("preview", make_test_splat({3.0f, 0.0f, 0.0f}));
    scene.getMutableNode("preview")->transient = true;
    ASSERT_TRUE(scene_manager->renamePLY("preview", "renamed preview"));
    scene.addSplat("old preview", make_test_splat({4.0f, 0.0f, 0.0f}));
    scene.getMutableNode("old preview")->transient = true;
    ASSERT_TRUE(scene_manager->removeNodesWithResult({"old preview"}, false));
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 2u);

    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_NE(scene.getNode("deleted"), nullptr);
    EXPECT_NE(scene.getNode("renamed preview"), nullptr);
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_NE(scene.getNode("removed"), nullptr);
    EXPECT_NE(scene.getNode("renamed preview"), nullptr);
}

TEST_F(UndoHistoryTest, RemoveNodesWithResultValidatesAllBeforeDeletingAny) {
    LFS_CUDA_BACKEND_OR_RETURN();
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    auto trainer_manager = std::make_unique<lfs::vis::TrainerManager>();
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());
    lfs::vis::services().set(trainer_manager.get());

    auto& scene = scene_manager->getScene();
    const auto model_id = scene.addSplat("Model", make_test_splat({0.0f, 0.0f, 0.0f}));
    const auto free_id = scene.addSplat("free", make_test_splat({1.0f, 0.0f, 0.0f}));
    const auto cameras_id = scene.addGroup("Cameras");
    const auto train_group_id = scene.addCameraGroup("Training", cameras_id, 1);
    scene.addCamera("train.png", train_group_id, make_test_camera("train.png", 1));
    scene.setTrainingModelNode("Model");
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::Dataset);

    trainer_manager->setScene(&scene);
    trainer_manager->setTrainerFromCheckpoint(std::make_unique<lfs::training::Trainer>(scene), 0);
    ASSERT_FALSE(trainer_manager->canPerform(lfs::vis::TrainingAction::DeleteTrainingNode));

    const auto blocked = scene_manager->removeNodesWithResult({"free", "Model"}, false);
    EXPECT_FALSE(blocked);
    EXPECT_NE(scene.getNodeById(model_id), nullptr);
    EXPECT_NE(scene.getNodeById(free_id), nullptr);

    const auto parent_id = scene.addGroup("parent");
    const auto child_id = scene.addSplat("child", make_test_splat({2.0f, 0.0f, 0.0f}), parent_id);
    ASSERT_NE(scene.getNodeById(parent_id), nullptr);
    ASSERT_NE(scene.getNodeById(child_id), nullptr);

    const auto cascaded = scene_manager->removeNodesWithResult({"parent", "child"}, false);
    EXPECT_TRUE(cascaded) << (cascaded ? "" : cascaded.error());
    EXPECT_EQ(scene.getNodeById(parent_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_id), nullptr);
}

TEST_F(UndoHistoryTest, RemoveNodesWithResultUsesStableIdsForDuplicateNames) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto first_id = scene.restoreNodeWithUuid(lfs::core::Scene::RestoreNodeDesc{
        .uuid = lfs::core::generate_uuid_v4(),
        .type = lfs::core::NodeType::GROUP,
        .name = "duplicate",
    });
    const auto second_id = scene.restoreNodeWithUuid(lfs::core::Scene::RestoreNodeDesc{
        .uuid = lfs::core::generate_uuid_v4(),
        .type = lfs::core::NodeType::GROUP,
        .name = "duplicate",
    });
    ASSERT_NE(first_id, lfs::core::NULL_NODE);
    ASSERT_NE(second_id, lfs::core::NULL_NODE);
    ASSERT_NE(first_id, second_id);
    const auto first_child_id = scene.addSplat("first-child", make_test_splat({0.0f, 0.0f, 0.0f}), first_id);
    const auto second_child_id = scene.addSplat("second-child", make_test_splat({1.0f, 0.0f, 0.0f}), second_id);
    const auto first_uuid = scene.getNodeById(first_id)->uuid;
    const auto second_uuid = scene.getNodeById(second_id)->uuid;
    const auto first_child_uuid = scene.getNodeById(first_child_id)->uuid;
    const auto second_child_uuid = scene.getNodeById(second_child_id)->uuid;

    const auto result = scene_manager->removeNodesByIdsWithResult(
        std::vector<lfs::core::NodeId>{second_id}, false);
    ASSERT_TRUE(result) << (result ? "" : result.error());
    EXPECT_NE(scene.getNodeByUuid(first_uuid), nullptr);
    EXPECT_NE(scene.getNodeByUuid(first_child_uuid), nullptr);
    EXPECT_EQ(scene.getNodeByUuid(second_uuid), nullptr);
    EXPECT_EQ(scene.getNodeByUuid(second_child_uuid), nullptr);

    const auto undo_result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo_result.success) << undo_result.error;
    EXPECT_NE(scene.getNodeByUuid(first_uuid), nullptr);
    EXPECT_NE(scene.getNodeByUuid(first_child_uuid), nullptr);
    EXPECT_NE(scene.getNodeByUuid(second_uuid), nullptr);
    EXPECT_NE(scene.getNodeByUuid(second_child_uuid), nullptr);
}

TEST_F(UndoHistoryTest, RemoveNodesByIdValidatesWholeBatchBeforeDeletingAny) {
    LFS_CUDA_BACKEND_OR_RETURN();
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    auto trainer_manager = std::make_unique<lfs::vis::TrainerManager>();
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());
    lfs::vis::services().set(trainer_manager.get());

    auto& scene = scene_manager->getScene();
    const auto model_id = scene.addSplat("Model", make_test_splat({0.0f, 0.0f, 0.0f}));
    const auto free_id = scene.addSplat("free", make_test_splat({1.0f, 0.0f, 0.0f}));
    const auto cameras_id = scene.addGroup("Cameras");
    const auto train_group_id = scene.addCameraGroup("Training", cameras_id, 1);
    scene.addCamera("train.png", train_group_id, make_test_camera("train.png", 1));
    scene.setTrainingModelNode("Model");
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::Dataset);

    trainer_manager->setScene(&scene);
    trainer_manager->setTrainerFromCheckpoint(std::make_unique<lfs::training::Trainer>(scene), 0);
    ASSERT_FALSE(trainer_manager->canPerform(lfs::vis::TrainingAction::DeleteTrainingNode));

    const auto result = scene_manager->removeNodesByIdsWithResult(
        std::vector<lfs::core::NodeId>{free_id, model_id}, false);
    EXPECT_FALSE(result);
    EXPECT_NE(scene.getNodeById(free_id), nullptr);
    EXPECT_NE(scene.getNodeById(model_id), nullptr);
}

TEST_F(UndoHistoryTest, CameraDeleteUndoRepublishesCameraCount) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto cameras_id = scene.addGroup("Cameras");
    const auto train_group_id = scene.addCameraGroup("Training", cameras_id, 2);
    const auto cam_a = scene.addCamera("a.png", train_group_id, make_test_camera("a.png", 1));
    const auto cam_b = scene.addCamera("b.png", train_group_id, make_test_camera("b.png", 2));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::Dataset);

    ASSERT_EQ(scene_manager->publishLiveCameraCount(), 2u);
    EXPECT_EQ(lfs::vis::app_store().import_overlay_state.get().num_images, 2u);

    const auto* cam_a_node = scene.getNodeById(cam_a);
    ASSERT_NE(cam_a_node, nullptr);
    ASSERT_TRUE(scene_manager->removeNodeWithResult(cam_a));
    EXPECT_EQ(scene.getNodeById(cam_a), nullptr);
    EXPECT_NE(scene.getNodeById(cam_b), nullptr);
    EXPECT_EQ(scene.getAllCameras().size(), 1u);
    EXPECT_EQ(lfs::vis::app_store().import_overlay_state.get().num_images, 1u);

    ASSERT_TRUE(lfs::vis::op::undoHistory().canUndo());
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_NE(scene.getNode("a.png"), nullptr);
    EXPECT_EQ(scene.getAllCameras().size(), 2u);
    EXPECT_EQ(lfs::vis::app_store().import_overlay_state.get().num_images, 2u);

    ASSERT_TRUE(lfs::vis::op::undoHistory().canRedo());
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_EQ(scene.getNode("a.png"), nullptr);
    EXPECT_EQ(scene.getAllCameras().size(), 1u);
    EXPECT_EQ(lfs::vis::app_store().import_overlay_state.get().num_images, 1u);
}

TEST_F(UndoHistoryTest, DeletingCamerasRemovesTheirMasksAndUndoBringsThemBack) {
    using lfs::core::param::CameraMaskSpec;
    using lfs::core::param::MaskMode;
    const lfs::test::licht::TemporaryDirectory temporary("camera-mask-undo");
    const auto write_mask = [&](const std::string& name) {
        const auto path = temporary.path / name;
        const std::vector<std::uint8_t> pixels(64 * 64, 255);
        EXPECT_TRUE(lfs::core::save_png(path, pixels.data(), 64, 64, 1, 8, 0));
        return path;
    };

    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::ParameterManager parameters;
    ASSERT_TRUE(parameters.ensureLoaded());
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());
    lfs::vis::services().set(&parameters);

    auto& scene = scene_manager->getScene();
    const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 3);
    const auto add_camera = [&](const std::string& name, const int uid, const int camera_id) {
        return scene.addCamera(
            name, group,
            std::make_shared<lfs::core::Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 100.0f, 100.0f, 32.0f, 32.0f,
                Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE, name, std::filesystem::path{},
                std::filesystem::path{}, 64, 64, uid, camera_id));
    };
    ASSERT_NE(add_camera("a_lens1.png", 1, 1), lfs::core::NULL_NODE);
    ASSERT_NE(add_camera("a_lens2.png", 2, 2), lfs::core::NULL_NODE);
    ASSERT_NE(add_camera("b_lens2.png", 3, 2), lfs::core::NULL_NODE);

    const CameraMaskSpec first{.camera = "1", .file = write_mask("lens1.png")};
    const CameraMaskSpec second{.camera = "2", .file = write_mask("lens2.png")};
    const std::vector both{first, second};
    const auto assigned = scene_manager->setDatasetCameraMasks(both);
    ASSERT_TRUE(assigned) << lfs::format_for_developer(assigned.error());
    ASSERT_EQ(parameters.copyActiveParams().mask_mode, MaskMode::Ignore);
    const auto static_masks = [&](const char* const name) {
        const auto* const node = scene.getNode(name);
        return node && node->camera ? node->camera->extra_mask_paths() : std::vector<std::filesystem::path>{};
    };
    using Paths = std::vector<std::filesystem::path>;

    // Camera 2 still has an image, so its mask stays.
    ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({scene.getNodeIdByName("a_lens2.png")}));
    EXPECT_EQ(parameters.copyDatasetConfig().camera_masks, both);

    ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({scene.getNodeIdByName("b_lens2.png")}));
    EXPECT_EQ(parameters.copyDatasetConfig().camera_masks, std::vector{first});
    EXPECT_EQ(static_masks("a_lens1.png"), Paths{first.file});
    // The edit that a stale mask used to block.
    EXPECT_TRUE(scene_manager->setDatasetCameraMasks({first}));

    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(parameters.copyDatasetConfig().camera_masks, both);
    EXPECT_EQ(static_masks("b_lens2.png"), Paths{second.file});
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(static_masks("a_lens2.png"), Paths{second.file});
    EXPECT_EQ(parameters.copyActiveParams().mask_mode, MaskMode::Ignore);

    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_EQ(parameters.copyDatasetConfig().camera_masks, both);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_EQ(parameters.copyDatasetConfig().camera_masks, std::vector{first});

    // Without any mask left, masking that was only switched on for them goes off again.
    ASSERT_TRUE(scene_manager->removeNodesByIdsWithResult({scene.getNodeIdByName("a_lens1.png")}));
    EXPECT_TRUE(parameters.copyDatasetConfig().camera_masks.empty());
    EXPECT_EQ(parameters.copyActiveParams().mask_mode, MaskMode::None);
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(parameters.copyDatasetConfig().camera_masks, std::vector{first});
    EXPECT_EQ(parameters.copyActiveParams().mask_mode, MaskMode::Ignore);
}

TEST_F(UndoHistoryTest, UndoingACameraDeleteKeepsItsSourceDetails) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 1);
    auto camera = make_test_camera("frame.png", 1);
    camera->set_normal_path("/normals/frame.png");
    camera->set_prior_sizes({}, {.width = 32, .height = 16});
    camera->set_has_image(false);
    camera->set_has_alpha(true);
    camera->set_capture_seconds(1.5);
    ASSERT_NE(scene.addCamera("frame.png", group, std::move(camera)), lfs::core::NULL_NODE);

    const auto removed = scene_manager->removeNodesByIdsWithResult({group});
    ASSERT_TRUE(removed) << removed.error();
    ASSERT_EQ(scene.getNode("frame.png"), nullptr);
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);

    const auto* const node = scene.getNode("frame.png");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->camera, nullptr);
    EXPECT_EQ(node->camera->normal_path(), "/normals/frame.png");
    EXPECT_EQ(node->camera->normal_prior_size().width, 32);
    EXPECT_FALSE(node->camera->has_image());
    EXPECT_TRUE(node->camera->has_alpha());
    EXPECT_EQ(node->camera->capture_seconds(), 1.5);
}

TEST_F(UndoHistoryTest, RemoveDisabledCamerasRemovesOnlyDirectDisabledCameras) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 4);
    const auto enabled = scene.addCamera("enabled.png", group, make_test_camera("enabled.png", 1));
    const auto first_disabled = scene.addCamera("first-disabled.png", group, make_test_camera("first-disabled.png", 2));
    const auto second_disabled = scene.addCamera("second-disabled.png", group, make_test_camera("second-disabled.png", 3));
    const auto nested_group = scene.addCameraGroup("Nested", group, 1);
    const auto nested_disabled = scene.addCamera("nested.png", nested_group, make_test_camera("nested.png", 4));
    ASSERT_NE(group, lfs::core::NULL_NODE);
    ASSERT_NE(enabled, lfs::core::NULL_NODE);
    ASSERT_NE(first_disabled, lfs::core::NULL_NODE);
    ASSERT_NE(second_disabled, lfs::core::NULL_NODE);
    ASSERT_NE(nested_group, lfs::core::NULL_NODE);
    ASSERT_NE(nested_disabled, lfs::core::NULL_NODE);
    scene.setCameraTrainingEnabled(first_disabled, false);
    scene.setCameraTrainingEnabled(second_disabled, false);
    scene.setCameraTrainingEnabled(nested_disabled, false);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);

    const auto invalid_group = scene_manager->removeDisabledCamerasWithResult(enabled);
    ASSERT_FALSE(invalid_group);
    EXPECT_EQ(invalid_group.error().code(), lfs::ErrorCode::InvalidArgument);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    EXPECT_NE(scene.getNodeById(enabled), nullptr);
    EXPECT_NE(scene.getNodeById(first_disabled), nullptr);
    EXPECT_NE(scene.getNodeById(second_disabled), nullptr);
    EXPECT_NE(scene.getNodeById(nested_disabled), nullptr);

    const auto removal = scene_manager->removeDisabledCamerasWithResult(group);
    ASSERT_TRUE(removal) << (removal ? "" : lfs::format_for_developer(removal.error()));
    EXPECT_EQ(*removal, 2u);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_NE(scene.getNodeById(enabled), nullptr);
    EXPECT_EQ(scene.getNodeById(first_disabled), nullptr);
    EXPECT_EQ(scene.getNodeById(second_disabled), nullptr);
    EXPECT_NE(scene.getNodeById(nested_disabled), nullptr);

    const auto undo = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo.success) << undo.error;
    const auto* restored_first = scene.getNode("first-disabled.png");
    const auto* restored_second = scene.getNode("second-disabled.png");
    ASSERT_NE(restored_first, nullptr);
    ASSERT_NE(restored_second, nullptr);
    EXPECT_FALSE(restored_first->training_enabled);
    EXPECT_FALSE(restored_second->training_enabled);

    const auto redo = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo.success) << redo.error;
    EXPECT_EQ(scene.getNode("first-disabled.png"), nullptr);
    EXPECT_EQ(scene.getNode("second-disabled.png"), nullptr);

    const auto second_undo = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(second_undo.success) << second_undo.error;
    restored_first = scene.getNode("first-disabled.png");
    restored_second = scene.getNode("second-disabled.png");
    ASSERT_NE(restored_first, nullptr);
    ASSERT_NE(restored_second, nullptr);

    scene.setCameraTrainingEnabled(restored_first->id, true);
    scene.setCameraTrainingEnabled(restored_second->id, true);
    const auto no_op = scene_manager->removeDisabledCamerasWithResult(group);
    ASSERT_TRUE(no_op) << (no_op ? "" : lfs::format_for_developer(no_op.error()));
    EXPECT_EQ(*no_op, 0u);
    EXPECT_NE(scene.getNodeById(enabled), nullptr);
    EXPECT_NE(scene.getNode("first-disabled.png"), nullptr);
    EXPECT_NE(scene.getNode("second-disabled.png"), nullptr);
    EXPECT_NE(scene.getNodeById(nested_disabled), nullptr);
}

TEST_F(UndoHistoryTest, CameraBatchDeleteUndoRestoresOrderAndId) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    const auto cameras_id = scene.addGroup("Cameras");
    const auto training_id = scene.addCameraGroup("Training", cameras_id, 3);
    const auto first_id = scene.addCamera("first.png", training_id, make_test_camera("first.png", 1));
    const auto second_id = scene.addCamera("second.png", training_id, make_test_camera("second.png", 2));
    const auto third_id = scene.addCamera("third.png", training_id, make_test_camera("third.png", 3));
    ASSERT_NE(first_id, lfs::core::NULL_NODE);
    ASSERT_NE(second_id, lfs::core::NULL_NODE);
    ASSERT_NE(third_id, lfs::core::NULL_NODE);
    const auto expected_children = scene.getNodeById(training_id)->children;

    const auto remove_result = scene_manager->removeNodesByIdsWithResult({first_id}, false);
    ASSERT_TRUE(remove_result) << (remove_result ? "" : remove_result.error());
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);

    ASSERT_NE(scene.getNodeById(first_id), nullptr);
    EXPECT_EQ(scene.getNodeById(training_id)->children, expected_children);
    EXPECT_EQ(scene.getNodeById(second_id)->parent_id, training_id);
    EXPECT_EQ(scene.getNodeById(third_id)->parent_id, training_id);
}

TEST_F(UndoHistoryTest, DeleteUndoEntriesReplayAfterFreshIdRestore) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();

    const auto first_id = scene.addGroup("first");
    const auto second_id = scene.addGroup("second");
    ASSERT_NE(first_id, lfs::core::NULL_NODE);
    ASSERT_NE(second_id, lfs::core::NULL_NODE);
    const auto first_uuid = scene.getNodeUuid(first_id);
    const auto second_uuid = scene.getNodeUuid(second_id);

    ASSERT_TRUE(scene_manager->removeNodeWithResult(first_id));
    ASSERT_TRUE(scene_manager->removeNodeWithResult(second_id));
    auto result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(result.success) << result.error;
    result = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_NE(scene.getNodeByUuid(first_uuid), nullptr);
    EXPECT_NE(scene.getNodeByUuid(second_uuid), nullptr);
}

TEST_F(UndoHistoryTest, RenameNodeCreatesUndoableSceneGraphEntry) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("old_name", make_test_splat({0.0f, 0.0f, 0.0f}));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    ASSERT_TRUE(scene_manager->renamePLY("old_name", "new_name"));
    EXPECT_NE(scene_manager->getScene().getNode("new_name"), nullptr);
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_LT(lfs::vis::op::undoHistory().undoItems().front().estimated_bytes, 4096u);

    lfs::vis::op::undoHistory().undo();
    EXPECT_NE(scene_manager->getScene().getNode("old_name"), nullptr);
    EXPECT_EQ(scene_manager->getScene().getNode("new_name"), nullptr);

    lfs::vis::op::undoHistory().redo();
    EXPECT_EQ(scene_manager->getScene().getNode("old_name"), nullptr);
    EXPECT_NE(scene_manager->getScene().getNode("new_name"), nullptr);
}

TEST_F(UndoHistoryTest, SceneGraphMetadataUndoRedoRestoresPayloadDivergence) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());

    const auto node_id = scene_manager->getScene().addSplat(
        "model", make_test_splat({0.0f, 0.0f, 0.0f}));
    auto before = lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"model"});
    ASSERT_EQ(before.size(), 1u);

    scene_manager->getScene().markPayloadDiverged(node_id);
    auto after = lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"model"});
    ASSERT_EQ(after.size(), 1u);

    std::vector<lfs::vis::op::SceneGraphNodeMetadataDiff> diffs;
    diffs.push_back({.before = std::move(before.front()), .after = std::move(after.front())});
    lfs::vis::op::undoHistory().push(std::make_unique<lfs::vis::op::SceneGraphMetadataEntry>(
        *scene_manager, "payload.diverged", std::move(diffs)));

    ASSERT_TRUE(scene_manager->getScene().getNode("model")->payload_diverged);
    const auto undo = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo.success) << undo.error;
    EXPECT_FALSE(scene_manager->getScene().getNode("model")->payload_diverged);

    const auto redo = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo.success) << redo.error;
    EXPECT_TRUE(scene_manager->getScene().getNode("model")->payload_diverged);
}

TEST_F(UndoHistoryTest, CameraTrainingUndoRedoPublishesTrainingChange) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto group = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 1);
    const auto camera = scene.addCamera("frame.png", group, make_test_camera("frame.png", 1));
    ASSERT_NE(camera, lfs::core::NULL_NODE);

    auto before = lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"frame.png"});
    ASSERT_EQ(before.size(), 1u);
    scene.setCameraTrainingEnabled(camera, false);
    auto after = lfs::vis::op::SceneGraphMetadataEntry::captureNodes(*scene_manager, {"frame.png"});
    ASSERT_EQ(after.size(), 1u);
    lfs::vis::op::SceneGraphMetadataEntry entry(
        *scene_manager, "camera.training",
        {{.before = before.front(), .after = after.front()}});

    std::vector<std::uint32_t> changes;
    auto handler = lfs::core::events::state::SceneChanged::when(
        [&](const auto& event) { changes.push_back(event.mutation_flags); });
    (void)handler;
    constexpr std::uint32_t camera_training_changed = 1u << 9;

    entry.undo();
    ASSERT_EQ(changes.size(), 1u);
    EXPECT_NE(changes.back() & camera_training_changed, 0u);
    EXPECT_EQ(scene.getActiveCameraCount(), 1u);

    entry.redo();
    ASSERT_EQ(changes.size(), 2u);
    EXPECT_NE(changes.back() & camera_training_changed, 0u);
    EXPECT_EQ(scene.getActiveCameraCount(), 0u);
}

TEST_F(UndoHistoryTest, CameraTrainingMaskOperationUndoRedoRestoresExactTemporalPartialMask) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto static_group = scene.addCameraGroup(
        "Static training", lfs::core::NULL_NODE, 2);
    const auto static_first = scene.addCamera(
        "static-1.png", static_group, make_test_camera("static-1.png", 1));
    const auto static_second = scene.addCamera(
        "static-2.png", static_group, make_test_camera("static-2.png", 2));
    const auto dataset = scene.addDataset("Temporal");
    const auto temporal_group = scene.addCameraGroup("Temporal training", dataset, 2);
    auto temporal_first_camera = make_test_camera("temporal-1.png", 3);
    temporal_first_camera->set_capture_seconds(1.0);
    const auto temporal_first = scene.addCamera(
        "temporal-1.png", temporal_group, std::move(temporal_first_camera));
    auto temporal_second_camera = make_test_camera("temporal-2.png", 4);
    temporal_second_camera->set_capture_seconds(2.0);
    const auto temporal_second = scene.addCamera(
        "temporal-2.png", temporal_group, std::move(temporal_second_camera));

    const std::array flags{
        lfs::core::Scene::CameraTrainingFlag{.camera_id = static_first,
                                             .enabled = false},
        lfs::core::Scene::CameraTrainingFlag{.camera_id = static_second,
                                             .enabled = true},
        lfs::core::Scene::CameraTrainingFlag{.camera_id = temporal_first,
                                             .enabled = false},
        lfs::core::Scene::CameraTrainingFlag{.camera_id = temporal_second,
                                             .enabled = true},
    };
    const auto committed = scene_manager->setCameraTrainingFlagsWithHistory(flags);
    ASSERT_TRUE(committed) << committed.error().user_message();
    EXPECT_EQ(*committed,
              lfs::vis::SceneManager::CameraTrainingCommitOutcome::Changed);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_FALSE(scene.getNodeById(static_first)->training_enabled);
    EXPECT_TRUE(scene.getNodeById(static_second)->training_enabled);
    EXPECT_FALSE(scene.getNodeById(temporal_first)->training_enabled);
    EXPECT_TRUE(scene.getNodeById(temporal_second)->training_enabled);

    const auto undo = lfs::vis::op::undoHistory().undo();
    ASSERT_TRUE(undo.success) << undo.error;
    for (const auto id : {static_first, static_second, temporal_first,
                          temporal_second})
        EXPECT_TRUE(scene.getNodeById(id)->training_enabled);

    const auto redo = lfs::vis::op::undoHistory().redo();
    ASSERT_TRUE(redo.success) << redo.error;
    EXPECT_FALSE(scene.getNodeById(static_first)->training_enabled);
    EXPECT_TRUE(scene.getNodeById(static_second)->training_enabled);
    EXPECT_FALSE(scene.getNodeById(temporal_first)->training_enabled);
    EXPECT_TRUE(scene.getNodeById(temporal_second)->training_enabled);
}

TEST_F(UndoHistoryTest, ReparentNodeCreatesUndoableSceneGraphEntry) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    const auto parent_a = scene_manager->getScene().addGroup("A");
    const auto parent_b = scene_manager->getScene().addGroup("B");
    scene_manager->getScene().addSplat("child", make_test_splat({0.0f, 0.0f, 0.0f}), parent_a);
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    ASSERT_TRUE(scene_manager->reparentNode("child", "B"));
    auto* child = scene_manager->getScene().getNode("child");
    ASSERT_NE(child, nullptr);
    EXPECT_EQ(child->parent_id, parent_b);

    lfs::vis::op::undoHistory().undo();
    child = scene_manager->getScene().getNode("child");
    ASSERT_NE(child, nullptr);
    EXPECT_EQ(child->parent_id, parent_a);

    lfs::vis::op::undoHistory().redo();
    child = scene_manager->getScene().getNode("child");
    ASSERT_NE(child, nullptr);
    EXPECT_EQ(child->parent_id, parent_b);
}

TEST_F(UndoHistoryTest, AddGroupCreatesUndoableSceneGraphEntry) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    const auto group_name = scene_manager->addGroupNode("group");
    ASSERT_FALSE(group_name.empty());
    EXPECT_NE(scene_manager->getScene().getNode(group_name), nullptr);

    lfs::vis::op::undoHistory().undo();
    EXPECT_EQ(scene_manager->getScene().getNode(group_name), nullptr);

    lfs::vis::op::undoHistory().redo();
    EXPECT_NE(scene_manager->getScene().getNode(group_name), nullptr);
}

TEST_F(UndoHistoryTest, AnimatablePropertyWritesCreateUndoEntries) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_test_splat({0.0f, 0.0f, 0.0f}));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);

    node->visible = false;
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_FALSE(static_cast<bool>(node->visible));

    lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(static_cast<bool>(node->visible));

    lfs::vis::op::undoHistory().redo();
    EXPECT_FALSE(static_cast<bool>(node->visible));
}

TEST_F(UndoHistoryTest, RapidVisibilityChangesMergeIntoSingleUndoStep) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_test_splat({0.0f, 0.0f, 0.0f}));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_TRUE(static_cast<bool>(node->visible));

    scene_manager->setPLYVisibility("model", false);
    scene_manager->setPLYVisibility("model", true);
    scene_manager->setPLYVisibility("model", false);

    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoName(), "Set Visibility");
    EXPECT_FALSE(static_cast<bool>(node->visible));

    lfs::vis::op::undoHistory().undo();
    EXPECT_TRUE(static_cast<bool>(node->visible));

    lfs::vis::op::undoHistory().redo();
    EXPECT_FALSE(static_cast<bool>(node->visible));
}

TEST_F(UndoHistoryTest, RapidVisibilityCommandsMergeIntoSingleUndoStep) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    const auto node_id = scene_manager->getScene().addSplat(
        "model", make_test_splat({0.0f, 0.0f, 0.0f}));
    ASSERT_NE(node_id, lfs::core::NULL_NODE);

    lfs::core::events::cmd::SetNodeVisibilityById{.node_id = static_cast<std::int32_t>(node_id),
                                                  .visible = false}
        .emit();
    lfs::core::events::cmd::SetNodeVisibilityById{.node_id = static_cast<std::int32_t>(node_id),
                                                  .visible = true}
        .emit();
    lfs::core::events::cmd::SetNodeVisibilityById{.node_id = static_cast<std::int32_t>(node_id),
                                                  .visible = false}
        .emit();

    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoName(), "Set Visibility");
}

TEST_F(UndoHistoryTest, VisibilityCommandsOutsideMergeWindowStaySeparate) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    const auto node_id = scene_manager->getScene().addSplat(
        "model", make_test_splat({0.0f, 0.0f, 0.0f}));
    ASSERT_NE(node_id, lfs::core::NULL_NODE);

    lfs::core::events::cmd::SetNodeVisibilityById{.node_id = static_cast<std::int32_t>(node_id),
                                                  .visible = false}
        .emit();
    std::this_thread::sleep_for(std::chrono::milliseconds(650));
    lfs::core::events::cmd::SetNodeVisibilityById{.node_id = static_cast<std::int32_t>(node_id),
                                                  .visible = true}
        .emit();

    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 2u);
}

TEST_F(UndoHistoryTest, RapidLockChangesMergeIntoSingleUndoStep) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_test_splat({0.0f, 0.0f, 0.0f}));
    auto* node = scene_manager->getScene().getMutableNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_FALSE(static_cast<bool>(node->locked));

    lfs::core::events::cmd::SetNodeLocked{.name = "model", .locked = true}.emit();
    lfs::core::events::cmd::SetNodeLocked{.name = "model", .locked = false}.emit();
    lfs::core::events::cmd::SetNodeLocked{.name = "model", .locked = true}.emit();

    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoName(), "Set Lock State");
    EXPECT_TRUE(static_cast<bool>(node->locked));

    lfs::vis::op::undoHistory().undo();
    EXPECT_FALSE(static_cast<bool>(node->locked));

    lfs::vis::op::undoHistory().redo();
    EXPECT_TRUE(static_cast<bool>(node->locked));
}

TEST_F(UndoHistoryTest, DuplicateNodeCreatesUndoableSceneGraphEntry) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_test_splat({0.0f, 0.0f, 0.0f}));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const auto duplicate_name = scene_manager->duplicateNodeTree("model");
    ASSERT_FALSE(duplicate_name.empty());
    EXPECT_NE(scene_manager->getScene().getNode(duplicate_name), nullptr);

    lfs::vis::op::undoHistory().undo();
    EXPECT_EQ(scene_manager->getScene().getNode(duplicate_name), nullptr);

    lfs::vis::op::undoHistory().redo();
    EXPECT_NE(scene_manager->getScene().getNode(duplicate_name), nullptr);
}

TEST_F(UndoHistoryTest, DuplicateNodeCompactsSoftDeletedSplats) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_patterned_sh_rest_splat(4));
    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    const auto expected_sh_rest_row_0 = sh_rest_row_values(*node->model, 0);
    const auto expected_sh_rest_row_2 = sh_rest_row_values(*node->model, 2);
    node->model->soft_delete(make_uint8_mask({0, 1, 0, 1}).to(DataType::Bool));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const auto duplicate_name = scene_manager->duplicateNodeTree("model");
    ASSERT_FALSE(duplicate_name.empty());

    auto* duplicate = scene_manager->getScene().getNode(duplicate_name);
    ASSERT_NE(duplicate, nullptr);
    ASSERT_NE(duplicate->model, nullptr);
    EXPECT_EQ(duplicate->model->size(), 2);
    EXPECT_FALSE(duplicate->model->has_deleted_mask());
    EXPECT_EQ(mean_x_values(*duplicate->model), (std::vector<float>{0.0f, 2.0f}));
    EXPECT_EQ(sh_rest_row_values(*duplicate->model, 0), expected_sh_rest_row_0);
    EXPECT_EQ(sh_rest_row_values(*duplicate->model, 1), expected_sh_rest_row_2);

    lfs::vis::op::undoHistory().undo();
    EXPECT_EQ(scene_manager->getScene().getNode(duplicate_name), nullptr);

    lfs::vis::op::undoHistory().redo();
    auto* restored_duplicate = scene_manager->getScene().getNode(duplicate_name);
    ASSERT_NE(restored_duplicate, nullptr);
    ASSERT_NE(restored_duplicate->model, nullptr);
    EXPECT_EQ(restored_duplicate->model->size(), 2);
    EXPECT_FALSE(restored_duplicate->model->has_deleted_mask());
    EXPECT_EQ(mean_x_values(*restored_duplicate->model), (std::vector<float>{0.0f, 2.0f}));
    EXPECT_EQ(sh_rest_row_values(*restored_duplicate->model, 0), expected_sh_rest_row_0);
    EXPECT_EQ(sh_rest_row_values(*restored_duplicate->model, 1), expected_sh_rest_row_2);
}

TEST_F(UndoHistoryTest, DuplicateFullySoftDeletedSplatDoesNotPromoteChildren) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat("model", make_linear_test_splat(2));
    auto* node = scene_manager->getScene().getNode("model");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    const auto model_id = node->id;
    const auto cropbox_id = scene_manager->getScene().addCropBox("cropbox", model_id);
    ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);
    node->model->soft_delete(make_uint8_mask({1, 1}).to(DataType::Bool));
    scene_manager->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const auto duplicate_name = scene_manager->duplicateNodeTree("model");
    EXPECT_TRUE(duplicate_name.empty());
    EXPECT_EQ(scene_manager->getScene().getNode("model_copy"), nullptr);
    EXPECT_EQ(scene_manager->getScene().getNode("cropbox_copy"), nullptr);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);

    const auto* original_child = scene_manager->getScene().getNode("cropbox");
    ASSERT_NE(original_child, nullptr);
    EXPECT_EQ(original_child->parent_id, model_id);
}

TEST_F(UndoHistoryTest, SelectionSnapshotRestoresSelectionGroupsAndActiveGroup) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    scene_manager->getScene().addSplat(
        "model",
        make_test_splat({
            0.0f,
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            0.0f,
        }));

    const uint8_t second_group = scene_manager->getScene().addSelectionGroup("Second", {0.2f, 0.4f, 0.6f});
    scene_manager->getScene().setActiveSelectionGroup(second_group);
    scene_manager->getScene().setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, second_group})));

    auto snapshot = std::make_unique<lfs::vis::op::SceneSnapshot>(*scene_manager, "selection.groups");
    snapshot->captureSelection();

    scene_manager->getScene().renameSelectionGroup(second_group, "Renamed");
    scene_manager->getScene().setSelectionGroupColor(second_group, {0.8f, 0.1f, 0.2f});
    scene_manager->getScene().setSelectionGroupLocked(second_group, true);
    scene_manager->getScene().setActiveSelectionGroup(1);
    scene_manager->getScene().clearSelection();

    snapshot->captureAfter();
    lfs::vis::op::undoHistory().push(std::move(snapshot));

    ASSERT_EQ(scene_manager->getScene().getActiveSelectionGroup(), 1);
    ASSERT_FALSE(scene_manager->getScene().hasSelection());
    ASSERT_TRUE(scene_manager->getScene().isSelectionGroupLocked(second_group));
    const auto* mutated_group = scene_manager->getScene().getSelectionGroup(second_group);
    ASSERT_NE(mutated_group, nullptr);
    ASSERT_EQ(mutated_group->name, "Renamed");

    lfs::vis::op::undoHistory().undo();

    const auto* restored_group = scene_manager->getScene().getSelectionGroup(second_group);
    ASSERT_NE(restored_group, nullptr);
    EXPECT_EQ(restored_group->name, "Second");
    EXPECT_FLOAT_EQ(restored_group->color.x, 0.2f);
    EXPECT_FLOAT_EQ(restored_group->color.y, 0.4f);
    EXPECT_FLOAT_EQ(restored_group->color.z, 0.6f);
    EXPECT_FALSE(restored_group->locked);
    EXPECT_EQ(scene_manager->getScene().getActiveSelectionGroup(), second_group);
    EXPECT_EQ(selection_mask_values(scene_manager->getScene()), (std::vector<uint8_t>{1, second_group}));

    lfs::vis::op::undoHistory().redo();

    const auto* redone_group = scene_manager->getScene().getSelectionGroup(second_group);
    ASSERT_NE(redone_group, nullptr);
    EXPECT_EQ(redone_group->name, "Renamed");
    EXPECT_TRUE(redone_group->locked);
    EXPECT_EQ(scene_manager->getScene().getActiveSelectionGroup(), 1);
    EXPECT_TRUE(selection_mask_values(scene_manager->getScene()).empty());
}

// Catches a Deselect All that drops locked groups like the plain clearSelection() did.
TEST_F(UndoHistoryTest, DeselectAllKeepsLockedGroupsAndUndoes) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::screen::ScreenService rendering_manager_views;
    auto rendering_manager = std::make_unique<lfs::vis::RenderingManager>(rendering_manager_views);
    lfs::vis::services().set(scene_manager.get());
    lfs::vis::services().set(rendering_manager.get());

    auto& scene = scene_manager->getScene();
    scene.addSplat("model", make_test_splat({0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f}));
    const uint8_t locked_group = scene.addSelectionGroup("Locked", {0.2f, 0.4f, 0.6f});
    scene.setSelectionGroupLocked(locked_group, true);
    scene.setActiveSelectionGroup(1);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, locked_group, 1, 0})));

    std::optional<lfs::core::events::state::SelectionChanged> selection_event;
    const auto selection_handler = lfs::core::events::state::SelectionChanged::when(
        [&](const auto& event) { selection_event = event; });
    scene_manager->deselectAllGaussians();
    lfs::event::EventBridge::instance().unsubscribe(
        typeid(lfs::core::events::state::SelectionChanged), selection_handler);

    ASSERT_TRUE(selection_event.has_value());
    EXPECT_TRUE(selection_event->has_selection);
    EXPECT_EQ(selection_event->count, 1);
    EXPECT_TRUE(scene.hasSelection());
    EXPECT_EQ(scene.selectedCount(), 1u);
    EXPECT_EQ(selection_mask_values(scene), (std::vector<uint8_t>{0, locked_group, 0, 0}));

    lfs::vis::op::undoHistory().undo();
    EXPECT_EQ(selection_mask_values(scene), (std::vector<uint8_t>{1, locked_group, 1, 0}));

    scene.setSelectionGroupLocked(locked_group, false);
    scene_manager->deselectAllGaussians();
    EXPECT_FALSE(scene.hasSelection());
}

TEST_F(UndoHistoryTest, MirrorCreatesOneExactUndoStepForSingleMultiAndGroupSelection) {
    for (const auto axis : {lfs::core::MirrorAxis::X, lfs::core::MirrorAxis::Y, lfs::core::MirrorAxis::Z}) {
        for (const int mode : {0, 1, 2, 3}) {
            SCOPED_TRACE(mode);
            lfs::vis::op::undoHistory().clear();
            lfs::vis::SceneManager manager;
            lfs::vis::screen::ScreenService rendering_views;
            lfs::vis::RenderingManager rendering(rendering_views);
            lfs::vis::services().set(&manager);
            lfs::vis::services().set(&rendering);
            auto& scene = manager.getScene();
            const auto group = scene.addGroup("group");
            scene.addSplat("first", make_test_splat({0.1f, 0.2f, 0.3f, 1.7f, 2.8f, 3.9f, -0.6f, -0.7f, -0.8f}), group);
            scene.addSplat("second", make_test_splat({-2.1f, -2.2f, -2.3f, 4.7f, 4.8f, 4.9f}), group);
            manager.selectNodes(mode == 0   ? std::vector<std::string>{"first"}
                                : mode == 1 ? std::vector<std::string>{"first", "second"}
                                : mode == 2 ? std::vector<std::string>{"group"}
                                            : std::vector<std::string>{"group", "first"});
            auto snapshot = [&]() {
                std::vector<std::vector<uint8_t>> values;
                for (const auto* name : {"first", "second"}) {
                    const auto& model = *scene.getNode(name)->model;
                    for (const auto* field : {&model.means_raw(), &model.rotation_raw(), &model.scaling_raw(), &model.opacity_raw(), &model.sh0_raw(), &model.shN_raw()}) {
                        const auto host = field->cpu().contiguous();
                        const auto* bytes = static_cast<const uint8_t*>(host.data_ptr());
                        values.emplace_back(bytes, bytes + host.bytes());
                    }
                }
                return values;
            };
            lfs::vis::EditorContext editor;
            editor.update(&manager, nullptr);
            EXPECT_TRUE(editor.isToolAvailable(lfs::vis::ToolType::Mirror));
            const auto before = snapshot();
            lfs::vis::op::undoHistory().clear();
            ASSERT_TRUE(manager.executeMirror(axis));
            const auto after = snapshot();
            EXPECT_NE(before, after);
            if (mode == 0)
                EXPECT_EQ(before[6], after[6]);
            else
                EXPECT_NE(before[6], after[6]);
            ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
            EXPECT_EQ(lfs::vis::op::undoHistory().undoMemory().gpu_bytes, 0u);
            for (int repeat = 0; repeat < 3; ++repeat) {
                ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
                EXPECT_EQ(snapshot(), before);
                ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
                EXPECT_EQ(snapshot(), after);
            }
        }
    }
}

TEST_F(UndoHistoryTest, MirrorPreservesUnselectedDeletedAndLockedNodes) {
    lfs::vis::SceneManager manager;
    lfs::vis::screen::ScreenService rendering_views;
    lfs::vis::RenderingManager rendering(rendering_views);
    lfs::vis::services().set(&manager);
    lfs::vis::services().set(&rendering);
    auto& scene = manager.getScene();
    const auto id = scene.addSplat("model", make_linear_test_splat(4));
    manager.selectNodes({"model"});
    scene.getNodeById(id)->model->soft_delete(make_uint8_mask({0, 0, 0, 1}).to(DataType::Bool));
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, 0, 1, 1})));
    lfs::vis::op::undoHistory().clear();
    ASSERT_TRUE(manager.executeMirror(lfs::core::MirrorAxis::X));
    EXPECT_EQ(mean_x_values(*scene.getNodeById(id)->model), (std::vector<float>{2, 1, 0, 3}));
    ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(mean_x_values(*scene.getNodeById(id)->model), (std::vector<float>{0, 1, 2, 3}));
    scene.setNodeLocked("model", true);
    lfs::vis::op::undoHistory().clear();
    EXPECT_FALSE(manager.executeMirror(lfs::core::MirrorAxis::X));
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
}

TEST_F(UndoHistoryTest, SiblingReorderRestoresExactOrderBothWays) {
    for (const bool nested : {false, true}) {
        lfs::vis::SceneManager manager;
        lfs::vis::services().set(&manager);
        auto& scene = manager.getScene();
        const auto parent = nested ? scene.addGroup("container") : lfs::core::NULL_NODE;
        for (int i = 0; i < 5; ++i) {
            const auto id = scene.addGroup("item_" + std::to_string(i), parent);
            scene.setNodeTransform(id, glm::translate(glm::mat4(1.0f), glm::vec3(i, i * 2, -i)));
            scene.addGroup("child_" + std::to_string(i), id);
        }
        const auto siblings = [&]() {
            return nested ? scene.getNodeById(parent)->children : scene.getRootNodes();
        };
        for (int from = 0; from < 5; ++from) {
            for (int to = 0; to < 5; ++to) {
                if (from == to)
                    continue;
                SCOPED_TRACE(::testing::Message() << "nested=" << nested << " from=" << from << " to=" << to);
                auto& history = lfs::vis::op::undoHistory();
                history.clear();
                const auto before = siblings();
                const auto moved = before[from];
                const auto local = scene.getNodeById(moved)->local_transform.get();
                const auto world = scene.getWorldTransform(moved);
                auto after = before;
                after.erase(after.begin() + from);
                after.insert(after.begin() + to, moved);
                ASSERT_TRUE(manager.moveNode(moved, parent, to + (to > from ? 1 : 0)));
                ASSERT_EQ(siblings(), after);
                ASSERT_EQ(history.undoCount(), 1u);
                for (int repeat = 0; repeat < 2; ++repeat) {
                    ASSERT_TRUE(history.undo().success);
                    EXPECT_EQ(siblings(), before);
                    EXPECT_EQ(scene.getNodeById(moved)->local_transform.get(), local);
                    EXPECT_EQ(scene.getWorldTransform(moved), world);
                    ASSERT_TRUE(history.redo().success);
                    EXPECT_EQ(siblings(), after);
                    EXPECT_EQ(scene.getNodeById(moved)->local_transform.get(), local);
                    EXPECT_EQ(scene.getWorldTransform(moved), world);
                }
            }
        }
        lfs::vis::op::undoHistory().clear();
        lfs::vis::services().clear();
        lfs::event::EventBridge::instance().clear_all();
    }
}

TEST_F(UndoHistoryTest, GaussianDeletionRespectsInheritedLocks) {
    for (const std::string path : {"partial", "whole", "cut"}) {
        for (const std::string locked_name : {"", "model", "inner", "outer"}) {
            SCOPED_TRACE(path + ":" + locked_name);
            lfs::vis::op::undoHistory().clear();
            auto manager = std::make_unique<lfs::vis::SceneManager>();
            lfs::vis::services().set(manager.get());
            auto& scene = manager->getScene();
            const auto outer = scene.addGroup("outer");
            const auto inner = scene.addGroup("inner", outer);
            const auto model = scene.addSplat("model", make_linear_test_splat(4), inner);
            scene.addCropBox("helper", model);
            if (!locked_name.empty())
                scene.setNodeLocked(locked_name, true);
            scene.setSelectionMask(std::make_shared<Tensor>(
                path == "whole" ? make_uint8_mask({1, 1, 1, 1}) : make_uint8_mask({1, 0, 0, 0})));
            const auto before_selection = scene.getSelectionMask()->cpu().to_vector_uint8();
            const auto before_means = scene.getNodeById(model)->model->means_raw().cpu().to_vector();
            const auto history_count = lfs::vis::op::undoHistory().undoCount();
            bool succeeded = false;
            if (path == "cut") {
                succeeded = manager->cutSelectedGaussians();
            } else {
                const auto result = manager->deleteSelectedGaussiansWithHistory();
                succeeded = result.has_value();
                if (!locked_name.empty() && !result)
                    EXPECT_EQ(result.error(), "Cannot delete 'model': node is locked");
            }
            EXPECT_EQ(succeeded, locked_name.empty());
            const auto* node = scene.getNodeById(model);
            if (!locked_name.empty()) {
                EXPECT_NE(node, nullptr);
                if (!node) {
                    lfs::vis::op::undoHistory().clear();
                    lfs::vis::services().clear();
                    continue;
                }
                EXPECT_EQ(node->model->visible_count(), 4u);
                EXPECT_EQ(node->model->means_raw().cpu().to_vector(), before_means);
                EXPECT_NE(scene.getNode("helper"), nullptr);
                EXPECT_NE(scene.getSelectionMask(), nullptr);
                if (scene.getSelectionMask())
                    EXPECT_EQ(scene.getSelectionMask()->cpu().to_vector_uint8(), before_selection);
                EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), history_count);
            } else if (path == "whole") {
                EXPECT_EQ(node, nullptr);
                EXPECT_EQ(scene.getNode("helper"), nullptr);
            } else {
                ASSERT_NE(node, nullptr);
                EXPECT_EQ(node->model->means_raw().cpu().to_vector(), before_means);
                EXPECT_EQ(deleted_mask_values(*node->model), (std::vector<bool>{true, false, false, false}));
                EXPECT_NE(scene.getNode("helper"), nullptr);
            }
            lfs::vis::op::undoHistory().clear();
            lfs::vis::services().clear();
        }
    }
}

TEST_F(UndoHistoryTest, ConsolidatedGaussianDeletionRespectsInheritedLocks) {
    for (const std::string locked_name : {"", "model", "inner", "outer"}) {
        SCOPED_TRACE(locked_name);
        lfs::vis::op::undoHistory().clear();
        auto manager = std::make_unique<lfs::vis::SceneManager>();
        lfs::vis::services().set(manager.get());
        auto& scene = manager->getScene();
        const auto outer = scene.addGroup("outer");
        const auto inner = scene.addGroup("inner", outer);
        scene.addSplat("model", make_linear_test_splat(4), inner);
        scene.addSplat("other", make_linear_test_splat(1));
        ASSERT_EQ(scene.consolidateNodeModels(), 2u);
        ASSERT_TRUE(scene.isConsolidated());
        if (!locked_name.empty())
            scene.setNodeLocked(locked_name, true);
        scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, 0, 0, 0, 0})));
        const auto before = scene.getCombinedModel()->means_raw().cpu().to_vector();
        const auto result = manager->deleteSelectedGaussiansWithHistory();
        EXPECT_EQ(result.has_value(), locked_name.empty());
        const auto* combined = scene.getCombinedModel();
        ASSERT_NE(combined, nullptr);
        EXPECT_EQ(combined->means_raw().cpu().to_vector(), before);
        if (!locked_name.empty()) {
            if (!result)
                EXPECT_EQ(result.error(), "Cannot delete 'model': node is locked");
            EXPECT_EQ(combined->visible_count(), 5u);
            EXPECT_EQ(selection_mask_values(scene), (std::vector<uint8_t>{1, 0, 0, 0, 0}));
            EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
        } else {
            EXPECT_EQ(deleted_mask_values(*combined), (std::vector<bool>{true, false, false, false, false}));
        }
        lfs::vis::op::undoHistory().clear();
        lfs::vis::services().clear();
    }
}

TEST_F(UndoHistoryTest, CropCommandsRespectTargetLocks) {
    for (const bool ellipsoid : {false, true}) {
        for (const std::string route : {"explicit", "selected", "visible"}) {
            for (const std::string locked_name : {"", "model", "inner", "outer"}) {
                SCOPED_TRACE(std::to_string(ellipsoid) + ":" + route + ":" + locked_name);
                lfs::vis::op::undoHistory().clear();
                auto manager = std::make_unique<lfs::vis::SceneManager>();
                lfs::vis::services().set(manager.get());
                ASSERT_EQ(lfs::event::subscriber_count<lfs::core::events::cmd::CropPLY>(), 1u);
                ASSERT_EQ(lfs::event::subscriber_count<lfs::core::events::cmd::CropPLYEllipsoid>(), 1u);
                auto& scene = manager->getScene();
                const auto outer = scene.addGroup("outer");
                const auto inner = scene.addGroup("inner", outer);
                const auto model = scene.addSplat("model", make_linear_test_splat(4), inner);
                if (!locked_name.empty())
                    scene.setNodeLocked(locked_name, true);
                if (route == "selected")
                    manager->selectNode(model);
                const auto before = scene.getNodeById(model)->model->means_raw().cpu().to_vector();
                const auto target = route == "explicit" ? model : lfs::core::NULL_NODE;
                if (ellipsoid) {
                    lfs::core::events::cmd::CropPLYEllipsoid{
                        .world_transform = glm::mat4(1.0f),
                        .radii = glm::vec3(0.5f),
                        .inverse = false,
                        .target_node_id = target}
                        .emit();
                } else {
                    lfs::geometry::BoundingBox box;
                    box.setBounds(glm::vec3(-0.5f), glm::vec3(0.5f));
                    lfs::core::events::cmd::CropPLY{
                        .crop_box = box,
                        .inverse = false,
                        .target_node_id = target}
                        .emit();
                }
                const auto* node = scene.getNodeById(model);
                ASSERT_NE(node, nullptr);
                EXPECT_EQ(node->model->means_raw().cpu().to_vector(), before);
                if (!locked_name.empty()) {
                    EXPECT_EQ(node->model->visible_count(), 4u);
                    EXPECT_FALSE(node->model->has_deleted_mask());
                    EXPECT_FALSE(node->payload_diverged);
                    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
                } else {
                    EXPECT_EQ(deleted_mask_values(*node->model), (std::vector<bool>{false, true, true, true}));
                    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
                    EXPECT_EQ(node->model->visible_count(), 4u);
                    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
                    EXPECT_EQ(deleted_mask_values(*node->model), (std::vector<bool>{false, true, true, true}));
                }
                lfs::vis::op::undoHistory().clear();
                lfs::vis::services().clear();
                lfs::event::EventBridge::instance().clear_all();
            }
        }
    }
}

namespace {
    namespace combined = lfs::test::combined_model;

    // Two visible nodes of this size exceed the combined-model worker threshold.
    constexpr size_t kWorkerRows = 600'000;

    // Applies a mutation while a combined-model build is held in flight, checks that the
    // viewport's model query returns at once, then lets the builds land.
    template <typename Mutation>
    const lfs::core::SplatData* settleAfterMutationDuringBuild(lfs::core::Scene& scene,
                                                               combined::HeldWorker& worker,
                                                               Mutation&& mutate) {
        worker.hold();
        scene.requestCombinedModelBuild();
        EXPECT_TRUE(worker.waitEntered());
        mutate();
        const auto step = combined::combinedModelWithin(scene, worker);
        EXPECT_TRUE(step.prompt) << "getCombinedModel waited " << step.elapsed.count() << " ms for the worker";
        worker.release();
        return combined::settledCombinedModel(scene);
    }
} // namespace

TEST_F(UndoHistoryTest, VisibilityUndoRedoNeverWaitsForCombinedBuild) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto first = scene.addSplat("first", make_linear_test_splat(kWorkerRows));
    const auto second = scene.addSplat("second", make_linear_test_splat(kWorkerRows));
    combined::HeldWorker worker;
    scene.setCombinedModelAllocator(worker.allocator());
    const auto* first_model = scene.getNodeById(first)->model.get();

    // Hide, undo and redo while the two-node build is still held.
    scene.requestCombinedModelBuild();
    ASSERT_TRUE(worker.waitEntered());
    scene_manager->setNodeVisibility(second, false);
    auto step = combined::combinedModelWithin(scene, worker);
    EXPECT_TRUE(step.prompt) << "hide waited " << step.elapsed.count() << " ms";
    EXPECT_EQ(step.model, first_model);

    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_TRUE(scene.getNodeById(second)->visible);
    step = combined::combinedModelWithin(scene, worker);
    EXPECT_TRUE(step.prompt) << "undo waited " << step.elapsed.count() << " ms";
    EXPECT_EQ(step.model, first_model) << "the visible alias stays until the two-node build lands";
    EXPECT_EQ(scene.getVisibleNodeTransforms().size(), 1u);

    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_FALSE(scene.getNodeById(second)->visible);
    step = combined::combinedModelWithin(scene, worker);
    EXPECT_TRUE(step.prompt) << "redo waited " << step.elapsed.count() << " ms";
    EXPECT_EQ(step.model, first_model);

    worker.release();
    EXPECT_EQ(combined::settledCombinedModel(scene), first_model);
    EXPECT_FALSE(scene.combinedModelBuildPending());
    EXPECT_EQ(scene.getTransformIndices()->numel(), kWorkerRows);

    // Undo shows the node again; its build starts held and lands with both nodes.
    worker.hold();
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    step = combined::combinedModelWithin(scene, worker);
    EXPECT_TRUE(step.prompt);
    EXPECT_EQ(step.model, first_model);
    ASSERT_TRUE(worker.waitEntered());
    worker.release();
    const auto* both = combined::settledCombinedModel(scene);
    ASSERT_NE(both, nullptr);
    EXPECT_EQ(static_cast<size_t>(both->size()), 2 * kWorkerRows);
    EXPECT_EQ(scene.getVisibleNodeTransforms().size(), 2u);
    EXPECT_EQ(scene.getTransformIndices()->numel(), 2 * kWorkerRows);

    // Redo hides it while a fresh two-node build is held.
    const auto* hidden = settleAfterMutationDuringBuild(scene, worker, [] {
        EXPECT_TRUE(lfs::vis::op::undoHistory().redo().success);
    });
    EXPECT_EQ(hidden, first_model);
    EXPECT_EQ(scene.getTransformIndices()->numel(), kWorkerRows);
    EXPECT_EQ(scene.getVisibleSelectionIndices()->numel(), kWorkerRows);
}

TEST_F(UndoHistoryTest, CropApplyUndoRedoFollowsCombinedBuildInFlight) {
    constexpr size_t kept = 1000;
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    scene.addSplat("first", make_linear_test_splat(kWorkerRows));
    scene.addSplat("second", make_linear_test_splat(kWorkerRows));
    combined::HeldWorker worker;
    scene.setCombinedModelAllocator(worker.allocator());

    // Both visible nodes are cropped to their first `kept` rows (soft delete).
    const auto* cropped = settleAfterMutationDuringBuild(scene, worker, [] {
        lfs::geometry::BoundingBox box;
        box.setBounds(glm::vec3(-0.5f), glm::vec3(static_cast<float>(kept) - 0.5f, 0.5f, 0.5f));
        lfs::core::events::cmd::CropPLY{.crop_box = box, .inverse = false}.emit();
    });
    ASSERT_NE(cropped, nullptr);
    EXPECT_EQ(static_cast<size_t>(cropped->size()), 2 * kWorkerRows);
    EXPECT_EQ(cropped->visible_count(), 2 * kept);
    EXPECT_EQ(scene.getTransformIndices()->numel(), 2 * kWorkerRows);
    EXPECT_EQ(scene.getNode("first")->model->visible_count(), kept);
    EXPECT_EQ(scene.getNode("second")->model->visible_count(), kept);

    const auto* restored = settleAfterMutationDuringBuild(scene, worker, [] {
        EXPECT_TRUE(lfs::vis::op::undoHistory().undo().success);
    });
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(static_cast<size_t>(restored->size()), 2 * kWorkerRows);
    EXPECT_EQ(restored->visible_count(), 2 * kWorkerRows);

    const auto* recropped = settleAfterMutationDuringBuild(scene, worker, [] {
        EXPECT_TRUE(lfs::vis::op::undoHistory().redo().success);
    });
    ASSERT_NE(recropped, nullptr);
    EXPECT_EQ(static_cast<size_t>(recropped->size()), 2 * kWorkerRows);
    EXPECT_EQ(recropped->visible_count(), 2 * kept);
    EXPECT_EQ(scene.getTransformIndices()->numel(), 2 * kWorkerRows);
}

TEST_F(UndoHistoryTest, NodeDeleteAndDuplicateUndoFollowCombinedBuildInFlight) {
    auto scene_manager = std::make_unique<lfs::vis::SceneManager>();
    lfs::vis::services().set(scene_manager.get());
    auto& scene = scene_manager->getScene();
    const auto first = scene.addSplat("first", make_linear_test_splat(kWorkerRows));
    const auto second = scene.addSplat("second", make_linear_test_splat(kWorkerRows));
    combined::HeldWorker worker;
    scene.setCombinedModelAllocator(worker.allocator());
    const auto* first_model = scene.getNodeById(first)->model.get();

    const auto* after_delete = settleAfterMutationDuringBuild(scene, worker, [&] {
        EXPECT_TRUE(scene_manager->removeNodeWithResult(second));
    });
    EXPECT_EQ(after_delete, first_model);
    EXPECT_EQ(scene.getNode("second"), nullptr);
    EXPECT_EQ(scene.getTransformIndices()->numel(), kWorkerRows);

    // Undo restores the node; its two-node build starts held.
    worker.hold();
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    ASSERT_NE(scene.getNode("second"), nullptr);
    const auto restored_step = combined::combinedModelWithin(scene, worker);
    EXPECT_TRUE(restored_step.prompt);
    ASSERT_TRUE(worker.waitEntered());
    worker.release();
    const auto* restored = combined::settledCombinedModel(scene);
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(static_cast<size_t>(restored->size()), 2 * kWorkerRows);

    std::string duplicate;
    const auto* duplicated = settleAfterMutationDuringBuild(scene, worker, [&] {
        duplicate = scene_manager->duplicateNodeTree(std::string("first"));
    });
    ASSERT_FALSE(duplicate.empty());
    ASSERT_NE(duplicated, nullptr);
    EXPECT_EQ(static_cast<size_t>(duplicated->size()), 3 * kWorkerRows);
    EXPECT_EQ(scene.getVisibleNodeTransforms().size(), 3u);
    EXPECT_EQ(scene.getTransformIndices()->numel(), 3 * kWorkerRows);

    const auto* undone = settleAfterMutationDuringBuild(scene, worker, [] {
        EXPECT_TRUE(lfs::vis::op::undoHistory().undo().success);
    });
    EXPECT_EQ(scene.getNode(duplicate), nullptr);
    ASSERT_NE(undone, nullptr);
    EXPECT_EQ(static_cast<size_t>(undone->size()), 2 * kWorkerRows);
    EXPECT_EQ(scene.getVisibleNodeTransforms().size(), 2u);
    EXPECT_EQ(scene.getTransformIndices()->numel(), 2 * kWorkerRows);
}
